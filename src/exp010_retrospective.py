"""EXP010: Retrospective temporal validation (2022-2023 train -> 2024 val) & SUB002 audit."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exp007_linear_feasibility import build_lr_nonlinear_matrices
from src.exp008_tabular_nn import TabularEmbeddingMLP, encode_categoricals
from src.features import EXCLUDE_COLS, TARGET_COL, build_features, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP001_DIR = ROOT / "artifacts" / "exp001"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP005_DIR = ROOT / "artifacts" / "exp005"
EXP007_DIR = ROOT / "artifacts" / "exp007"
EXP008_DIR = ROOT / "artifacts" / "exp008"
EXP010_DIR = ROOT / "artifacts" / "exp010"

SEED = 42
TRAIN_SEASONS = (2022, 2023)
VAL_SEASON = 2024
RESOLVED_LR = 0.1199510023
EXP001_TREES = 610
EXP005_TREES = 330
NN_EPOCHS = 6
HARD_BUDGET_S = 1800.0
BOOTSTRAP_REPS = 1000


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))


def paired_match_bootstrap_ci(
    match_ids: np.ndarray,
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_new: np.ndarray,
    classes: list[str],
    n_boot: int = BOOTSTRAP_REPS,
    seed: int = SEED,
) -> dict[str, float]:
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    k = len(classes)
    y_idx = np.array([cls_to_idx[y] for y in y_true], dtype=np.int32)
    b_idx = np.array([cls_to_idx[y] for y in pred_base], dtype=np.int32)
    n_idx = np.array([cls_to_idx[y] for y in pred_new], dtype=np.int32)

    uniq_m, inv = np.unique(match_ids, return_inverse=True)
    n_matches = len(uniq_m)

    tp_b = np.zeros((n_matches, k), dtype=np.int32)
    fp_b = np.zeros((n_matches, k), dtype=np.int32)
    fn_b = np.zeros((n_matches, k), dtype=np.int32)
    tp_n = np.zeros((n_matches, k), dtype=np.int32)
    fp_n = np.zeros((n_matches, k), dtype=np.int32)
    fn_n = np.zeros((n_matches, k), dtype=np.int32)

    for c in range(k):
        yc = y_idx == c
        bc = b_idx == c
        nc = n_idx == c
        np.add.at(tp_b[:, c], inv, (yc & bc).astype(np.int32))
        np.add.at(fp_b[:, c], inv, ((~yc) & bc).astype(np.int32))
        np.add.at(fn_b[:, c], inv, (yc & (~bc)).astype(np.int32))
        np.add.at(tp_n[:, c], inv, (yc & nc).astype(np.int32))
        np.add.at(fp_n[:, c], inv, ((~yc) & nc).astype(np.int32))
        np.add.at(fn_n[:, c], inv, (yc & (~nc)).astype(np.int32))

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=float)
    for r in range(n_boot):
        draw = rng.integers(0, n_matches, size=n_matches)
        counts = np.bincount(draw, minlength=n_matches)
        tb = (counts[:, None] * tp_b).sum(axis=0)
        fb = (counts[:, None] * fp_b).sum(axis=0)
        nb = (counts[:, None] * fn_b).sum(axis=0)
        tn = (counts[:, None] * tp_n).sum(axis=0)
        fn_ = (counts[:, None] * fp_n).sum(axis=0)
        nn = (counts[:, None] * fn_n).sum(axis=0)

        denom_b = 2 * tb + fb + nb
        denom_n = 2 * tn + fn_ + nn
        f1_b = np.where(denom_b > 0, (2.0 * tb) / denom_b, 0.0).mean()
        f1_n = np.where(denom_n > 0, (2.0 * tn) / denom_n, 0.0).mean()
        deltas[r] = f1_n - f1_b

    obs_b = macro_f1(y_true, pred_base, classes)
    obs_n = macro_f1(y_true, pred_new, classes)
    return {
        "n_matches": int(n_matches),
        "observed_delta": float(obs_n - obs_b),
        "ci95_low": float(np.percentile(deltas, 2.5)),
        "ci95_high": float(np.percentile(deltas, 97.5)),
        "prob_positive": float((deltas > 0).mean()),
    }


def main() -> None:
    t0 = time.perf_counter()
    EXP010_DIR.mkdir(parents=True, exist_ok=True)

    rule = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    classes: list[str] = rule["classes"]
    prob_cols = [f"prob_{c}" for c in classes]
    mult_frozen = np.array([float(rule["multipliers"][c]) for c in classes], dtype=float)

    full_train = pd.read_csv(DATA_DIR / "train.csv")
    players, venues = load_reference_tables(DATA_DIR)
    train_df = full_train[full_train["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    val_df = full_train[full_train["season"] == VAL_SEASON].reset_index(drop=True)
    y_train_str = train_df[TARGET_COL].to_numpy()
    y_val_str = val_df[TARGET_COL].to_numpy()

    # Decision Rule B: 2022-2023 class priors with fixed alpha=0.6
    priors_22_23 = train_df[TARGET_COL].value_counts(normalize=True).reindex(classes).to_numpy()
    mult_22_23 = (priors_22_23[0] / priors_22_23) ** 0.6
    mult_22_23[0] = 1.0

    print("=== EXP010 Retrospective Split & Multipliers ===")
    print(f"Train 2022-2023: {len(train_df)} rows | Val 2024: {len(val_df)} rows (1150 matches)")
    print("Frozen EXP002 mults :", {c: round(float(mult_frozen[i]), 4) for i, c in enumerate(classes)})
    print("2022-2023 alpha=0.6 :", {c: round(float(mult_22_23[i]), 4) for i, c in enumerate(classes)})

    # Build EXP001 (74-feat) and EXP005 (95-feat, strictly past-only history_df=train_df)
    t_feat = time.perf_counter()
    X1_tr, cat1 = build_features(train_df, players, venues)
    X1_va, _ = build_features(val_df, players, venues)

    X5_tr, cat5 = build_features(
        train_df, players, venues, include_player_history=True, history_df=train_df, include_sequence_features=True
    )
    X5_va, _ = build_features(
        val_df, players, venues, include_player_history=True, history_df=train_df, include_sequence_features=True
    )
    feat_time = time.perf_counter() - t_feat

    # Verify zero leakage from 2024
    assert (X5_tr.loc[train_df["season"] == 2022, "batter_hist_n"] == 0).all()
    assert not (set(EXCLUDE_COLS) & set(X5_tr.columns))
    assert not (set(EXCLUDE_COLS) & set(X1_tr.columns))
    print(f"Features built in {feat_time:.2f}s | EXP001={X1_tr.shape[1]} | EXP005={X5_tr.shape[1]}")

    probs_2024: dict[str, np.ndarray] = {}
    timings: dict[str, float] = {"feature_build": round(feat_time, 2)}

    # 1. EXP001 Baseline CatBoost (fixed 610 trees, no 2024 eval_set)
    t_m = time.perf_counter()
    cb1 = CatBoostClassifier(
        loss_function="MultiClass",
        eval_metric="MultiClass",
        iterations=EXP001_TREES,
        learning_rate=RESOLVED_LR,
        max_ctr_complexity=1,
        one_hot_max_size=16,
        random_seed=SEED,
        task_type="CPU",
        thread_count=-1,
        train_dir=str(EXP010_DIR / "cb1_info"),
        verbose=150,
    )
    cb1.fit(Pool(X1_tr, y_train_str, cat_features=cat1))
    assert list(cb1.classes_) == classes
    probs_2024["EXP001"] = cb1.predict_proba(Pool(X1_va, cat_features=cat1))
    timings["EXP001"] = round(time.perf_counter() - t_m, 2)
    print(f"[EXP001] 2024 LogLoss={log_loss(y_val_str, probs_2024['EXP001'], labels=classes):.6f} ({timings['EXP001']:.1f}s)")

    # 2. EXP005 Sequence-Aware CatBoost (fixed 330 trees, no 2024 eval_set)
    if time.perf_counter() - t0 < HARD_BUDGET_S - 120:
        t_m = time.perf_counter()
        cb5 = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            iterations=EXP005_TREES,
            learning_rate=RESOLVED_LR,
            max_ctr_complexity=1,
            one_hot_max_size=16,
            random_seed=SEED,
            task_type="CPU",
            thread_count=-1,
            train_dir=str(EXP010_DIR / "cb5_info"),
            verbose=150,
        )
        cb5.fit(Pool(X5_tr, y_train_str, cat_features=cat5))
        assert list(cb5.classes_) == classes
        probs_2024["EXP005"] = cb5.predict_proba(Pool(X5_va, cat_features=cat5))
        timings["EXP005"] = round(time.perf_counter() - t_m, 2)
        print(f"[EXP005] 2024 LogLoss={log_loss(y_val_str, probs_2024['EXP005'], labels=classes):.6f} ({timings['EXP005']:.1f}s)")

    # 3. EXP007 Nonlinear Logistic Regression
    if time.perf_counter() - t0 < HARD_BUDGET_S - 60:
        t_m = time.perf_counter()
        X_lr_tr, X_lr_va = build_lr_nonlinear_matrices(X5_tr, X5_va, train_df, val_df, cat5)
        lr_nl = LogisticRegression(C=0.5, max_iter=250, solver="lbfgs", random_state=SEED)
        lr_nl.fit(X_lr_tr, y_train_str)
        assert list(lr_nl.classes_) == classes
        p_lr = lr_nl.predict_proba(X_lr_va).astype(np.float64)
        p_lr = p_lr / p_lr.sum(axis=1, keepdims=True)
        probs_2024["LR_Nonlinear"] = p_lr
        timings["LR_Nonlinear"] = round(time.perf_counter() - t_m, 2)
        print(f"[LR_NL ] 2024 LogLoss={log_loss(y_val_str, probs_2024['LR_Nonlinear'], labels=classes):.6f} ({timings['LR_Nonlinear']:.1f}s)")

    # 4. EXP008 Compact Tabular Embedding NN (fixed 6 epochs, no 2024 early stopping)
    if time.perf_counter() - t0 < HARD_BUDGET_S - 30:
        t_m = time.perf_counter()
        num_cols5 = [c for c in X5_tr.columns if c not in cat5]
        imp = SimpleImputer(strategy="median", add_indicator=True)
        scaler = StandardScaler()
        X_nn_tr_num = scaler.fit_transform(imp.fit_transform(X5_tr[num_cols5])).astype(np.float32)
        X_nn_va_num = scaler.transform(imp.transform(X5_va[num_cols5])).astype(np.float32)
        X_nn_tr_cat, X_nn_va_cat, emb_specs = encode_categoricals(X5_tr, X5_va, cat5)

        cls_to_idx = {c: i for i, c in enumerate(classes)}
        y_tr_idx = np.array([cls_to_idx[y] for y in y_train_str], dtype=np.int32)

        mlp = TabularEmbeddingMLP(
            num_dim=X_nn_tr_num.shape[1],
            emb_specs=emb_specs,
            hidden_dims=(192, 96),
            dropouts=(0.25, 0.20),
            n_classes=len(classes),
            seed=SEED,
        )
        n_tr = len(X_nn_tr_num)
        batch_size = 1024
        for ep in range(1, NN_EPOCHS + 1):
            perm = mlp.rng.permutation(n_tr)
            for s in range(0, n_tr, batch_size):
                b = perm[s : min(s + batch_size, n_tr)]
                _, cache = mlp.forward(X_nn_tr_num[b], X_nn_tr_cat[b], training=True, unk_mask_prob=0.05)
                mlp.backward_and_step(y_tr_idx[b], cache, lr=1e-3, weight_decay=1e-4)
        p_nn = mlp.predict_proba(X_nn_va_num, X_nn_va_cat)
        probs_2024["EXP008_NN"] = p_nn
        timings["EXP008_NN"] = round(time.perf_counter() - t_m, 2)
        print(f"[NN    ] 2024 LogLoss={log_loss(y_val_str, p_nn, labels=classes):.6f} ({timings['EXP008_NN']:.1f}s)")

    # Build predefined blend: 70% EXP005, 20% LR_Nonlinear, 10% NN
    if all(k in probs_2024 for k in ("EXP005", "LR_Nonlinear", "EXP008_NN")):
        p_blend_24 = (
            0.70 * probs_2024["EXP005"]
            + 0.20 * probs_2024["LR_Nonlinear"]
            + 0.10 * probs_2024["EXP008_NN"]
        )
        p_blend_24 = p_blend_24 / p_blend_24.sum(axis=1, keepdims=True)
        probs_2024["Blend_70_05_20_LR_10_NN"] = p_blend_24

    # === Evaluate 2024 under argmax, Frozen EXP002, and 2022-2023 alpha=0.6 ===
    print("\n=== 1. Retrospective 2024 Results (N=64,066, 1150 matches) ===")
    rows_24 = []
    preds_24_frozen = {}
    preds_24_22_23 = {}
    pcf1_24_frozen = {}
    pcf1_24_22_23 = {}
    for name, p in probs_2024.items():
        p_arg = np.array([classes[i] for i in np.argmax(p, axis=1)])
        p_frz = np.array([classes[i] for i in np.argmax(p * mult_frozen[None, :], axis=1)])
        p_223 = np.array([classes[i] for i in np.argmax(p * mult_22_23[None, :], axis=1)])
        preds_24_frozen[name] = p_frz
        preds_24_22_23[name] = p_223

        rep_f = classification_report(y_val_str, p_frz, labels=classes, output_dict=True, zero_division=0)
        rep_2 = classification_report(y_val_str, p_223, labels=classes, output_dict=True, zero_division=0)
        pcf1_24_frozen[name] = {c: rep_f[c]["f1-score"] for c in classes}
        pcf1_24_22_23[name] = {c: rep_2[c]["f1-score"] for c in classes}

        rows_24.append(
            {
                "model": name,
                "argmax_f1": macro_f1(y_val_str, p_arg, classes),
                "frozen_exp002_f1": macro_f1(y_val_str, p_frz, classes),
                "rule_22_23_f1": macro_f1(y_val_str, p_223, classes),
                "frozen_acc": float(accuracy_score(y_val_str, p_frz)),
                "logloss": float(log_loss(y_val_str, p, labels=classes)),
            }
        )
    print(pd.DataFrame(rows_24).round(6).to_string(index=False))

    print("\n=== 2. 2024 Per-Class F1 (Frozen EXP002 Rule) ===")
    print(pd.DataFrame(pcf1_24_frozen).T[classes].round(4).to_string())
    print("\n=== 3. 2024 Per-Class F1 (2022-2023 alpha=0.6 Rule) ===")
    print(pd.DataFrame(pcf1_24_22_23).T[classes].round(4).to_string())

    # Paired match-bootstrap CI on 2024
    m_24 = val_df["match_id"].to_numpy()
    boot_rows_24 = []
    if "Blend_70_05_20_LR_10_NN" in preds_24_frozen:
        for rule_name, pred_map in [("frozen_exp002", preds_24_frozen), ("rule_22_23", preds_24_22_23)]:
            for base_n, new_n in [
                ("EXP001", "EXP005"),
                ("EXP001", "Blend_70_05_20_LR_10_NN"),
                ("EXP005", "Blend_70_05_20_LR_10_NN"),
            ]:
                b = paired_match_bootstrap_ci(m_24, y_val_str, pred_map[base_n], pred_map[new_n], classes)
                boot_rows_24.append(
                    {
                        "rule": rule_name,
                        "comparison": f"{new_n} - {base_n}",
                        "delta_f1": b["observed_delta"],
                        "ci95_low": b["ci95_low"],
                        "ci95_high": b["ci95_high"],
                        "P(>0)": b["prob_positive"],
                    }
                )
        print("\n=== 4. Paired Match-Bootstrap CI on 2024 (B=1000, 1150 matches) ===")
        print(pd.DataFrame(boot_rows_24).round(6).to_string(index=False))

    # Unseen-player subsets on 2024 (unseen in 2022-2023)
    seen_bat = set(train_df["batter_id"])
    seen_ns = set(train_df["non_striker_id"])
    seen_bowl = set(train_df["bowler_id"])
    unseen_bat = ~val_df["batter_id"].isin(seen_bat).to_numpy()
    unseen_bowl = ~val_df["bowler_id"].isin(seen_bowl).to_numpy()
    unseen_any = (
        (~val_df["batter_id"].isin(seen_bat))
        | (~val_df["non_striker_id"].isin(seen_ns))
        | (~val_df["bowler_id"].isin(seen_bowl))
    ).to_numpy()
    all_seen = ~unseen_any

    unseen_rows_24 = []
    for sname, smask in [
        ("2024_all_seen", all_seen),
        ("2024_unseen_batter", unseen_bat),
        ("2024_unseen_bowler", unseen_bowl),
        ("2024_unseen_any_player", unseen_any),
    ]:
        row = {"subset": sname, "N": int(smask.sum())}
        for mname, p in probs_2024.items():
            row[f"{mname}_f1_frz"] = macro_f1(y_val_str[smask], preds_24_frozen[mname][smask], classes)
            row[f"{mname}_ll"] = float(log_loss(y_val_str[smask], p[smask], labels=classes))
        unseen_rows_24.append(row)
    print("\n=== 5. 2024 Unseen-Player Subsets (Frozen EXP002 Rule & LogLoss) ===")
    print(pd.DataFrame(unseen_rows_24).round(6).to_string(index=False))

    # === Evaluate the SAME simplified blend (70% EXP005, 20% LR_NL, 10% NN) on saved 2025 probs ===
    df25_1 = pd.read_csv(EXP001_DIR / "val_probs.csv")
    df25_5 = pd.read_csv(EXP005_DIR / "val_probs.csv")
    df25_7 = pd.read_csv(EXP007_DIR / "val_probs_lr.csv")
    df25_8 = pd.read_csv(EXP008_DIR / "val_probs_nn.csv")
    y25 = df25_1["label"].to_numpy()
    m25 = df25_1["match_id"].to_numpy()

    p25_1 = df25_1[prob_cols].to_numpy(dtype=float)
    p25_5 = df25_5[prob_cols].to_numpy(dtype=float)
    p25_7 = df25_7[[f"lr2_prob_{c}" for c in classes]].to_numpy(dtype=float)
    p25_7 = p25_7 / p25_7.sum(axis=1, keepdims=True)
    p25_8 = df25_8[prob_cols].to_numpy(dtype=float)
    p25_blend = 0.70 * p25_5 + 0.20 * p25_7 + 0.10 * p25_8
    p25_blend = p25_blend / p25_blend.sum(axis=1, keepdims=True)

    rows_25 = []
    preds_25_frz = {}
    for name, p in [
        ("EXP001", p25_1),
        ("EXP005", p25_5),
        ("LR_Nonlinear", p25_7),
        ("EXP008_NN", p25_8),
        ("Blend_70_05_20_LR_10_NN", p25_blend),
    ]:
        p_arg = np.array([classes[i] for i in np.argmax(p, axis=1)])
        p_frz = np.array([classes[i] for i in np.argmax(p * mult_frozen[None, :], axis=1)])
        preds_25_frz[name] = p_frz
        rows_25.append(
            {
                "model": name,
                "argmax_f1": macro_f1(y25, p_arg, classes),
                "frozen_exp002_f1": macro_f1(y25, p_frz, classes),
                "logloss": float(log_loss(y25, p, labels=classes)),
            }
        )
    print("\n=== 6. Same Simplified Blend on Saved 2025 Probabilities (N=64,328) ===")
    print(pd.DataFrame(rows_25).round(6).to_string(index=False))
    b25_vs_1 = paired_match_bootstrap_ci(m25, y25, preds_25_frz["EXP001"], preds_25_frz["Blend_70_05_20_LR_10_NN"], classes)
    b25_vs_5 = paired_match_bootstrap_ci(m25, y25, preds_25_frz["EXP005"], preds_25_frz["Blend_70_05_20_LR_10_NN"], classes)
    print(
        f"  2025 Bootstrap Blend - EXP001: delta={b25_vs_1['observed_delta']:+.6f}, "
        f"95% CI=[{b25_vs_1['ci95_low']:+.6f}, {b25_vs_1['ci95_high']:+.6f}], P(>0)={b25_vs_1['prob_positive']:.3f}"
    )
    print(
        f"  2025 Bootstrap Blend - EXP005: delta={b25_vs_5['observed_delta']:+.6f}, "
        f"95% CI=[{b25_vs_5['ci95_low']:+.6f}, {b25_vs_5['ci95_high']:+.6f}], P(>0)={b25_vs_5['prob_positive']:.3f}"
    )

    # Save 2024 probabilities & metrics
    out24 = val_df[["id", "match_id", "season", "label"]].copy()
    for name, p in probs_2024.items():
        for i, c in enumerate(classes):
            out24[f"{name}_prob_{c}"] = p[:, i]
    out24.to_csv(EXP010_DIR / "val24_probs.csv", index=False)

    total_time = time.perf_counter() - t0
    timings["total"] = round(total_time, 2)
    payload = {
        "experiment": "EXP010",
        "seed": SEED,
        "train_seasons": list(TRAIN_SEASONS),
        "val_season": VAL_SEASON,
        "mult_frozen_exp002": {c: float(mult_frozen[i]) for i, c in enumerate(classes)},
        "mult_22_23_alpha06": {c: float(mult_22_23[i]) for i, c in enumerate(classes)},
        "results_2024": rows_24,
        "per_class_f1_2024_frozen": pcf1_24_frozen,
        "per_class_f1_2024_22_23": pcf1_24_22_23,
        "bootstrap_2024": boot_rows_24,
        "unseen_2024": unseen_rows_24,
        "results_2025_simplified_blend": rows_25,
        "bootstrap_2025_simplified_blend": {"vs_exp001": b25_vs_1, "vs_exp005": b25_vs_5},
        "timings_seconds": timings,
    }
    (EXP010_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nTimings: {timings}")
    print(f"Saved EXP010 artifacts to {EXP010_DIR}")


if __name__ == "__main__":
    main()
