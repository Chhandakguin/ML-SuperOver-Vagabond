"""EXP005: Sequence-aware CatBoost as a controlled extension of EXP003."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import (
    EXCLUDE_COLS,
    OUTCOME_CLASSES,
    TARGET_COL,
    build_features,
    load_reference_tables,
)

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP003_DIR = ROOT / "artifacts" / "exp003"
EXP005_DIR = ROOT / "artifacts" / "exp005"
SEED = 42
TRAIN_SEASONS = (2022, 2023, 2024)
VAL_SEASON = 2025
SAMPLE_SEEDS = list(range(20))
BOOTSTRAP_REPS = 1000
NEW_FEATURES = [
    "this_over_prev2",
    "this_over_prev3",
    "this_over_streak_len",
    "this_over_extra_streak",
    "dew_x_bowl_style",
]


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
    """Cluster bootstrap over unique match_id values for paired Macro-F1 delta."""
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    k = len(classes)
    y_idx = np.array([cls_to_idx[y] for y in y_true], dtype=np.int32)
    b_idx = np.array([cls_to_idx[y] for y in pred_base], dtype=np.int32)
    n_idx = np.array([cls_to_idx[y] for y in pred_new], dtype=np.int32)

    # Precompute per-match TP/FP/FN vectors for O(M) per bootstrap draw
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
        # Sum counts across sampled matches (weighted by multiplicity)
        counts = np.bincount(draw, minlength=n_matches)
        # Vectorized weighted sum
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
        "n_boot": int(n_boot),
        "observed_delta": float(obs_n - obs_b),
        "boot_mean_delta": float(deltas.mean()),
        "boot_std_delta": float(deltas.std(ddof=1)),
        "ci95_low": float(np.percentile(deltas, 2.5)),
        "ci95_high": float(np.percentile(deltas, 97.5)),
        "prob_positive": float((deltas > 0).mean()),
    }


def twenty_seed_eval(
    match_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]
) -> dict[str, object]:
    df_tmp = pd.DataFrame({"match_id": match_ids, "y_true": y_true, "y_pred": y_pred})
    scores = []
    for s in SAMPLE_SEEDS:
        sub = df_tmp.groupby("match_id", sort=False).sample(n=1, random_state=s)
        scores.append(macro_f1(sub["y_true"].to_numpy(), sub["y_pred"].to_numpy(), classes))
    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores, ddof=1)),
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
        "scores": [round(x, 6) for x in scores],
    }


def main() -> None:
    t0 = time.perf_counter()
    EXP005_DIR.mkdir(parents=True, exist_ok=True)

    full_train = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    players, venues = load_reference_tables(DATA_DIR)

    train_df = full_train[full_train["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    val_df = full_train[full_train["season"] == VAL_SEASON].reset_index(drop=True)

    t_feat = time.perf_counter()
    X_train, cat_cols = build_features(
        train_df,
        players,
        venues,
        include_player_history=True,
        history_df=train_df,
        include_sequence_features=True,
    )
    X_val, _ = build_features(
        val_df,
        players,
        venues,
        include_player_history=True,
        history_df=train_df,
        include_sequence_features=True,
    )
    X_test, _ = build_features(
        test_df,
        players,
        venues,
        include_player_history=True,
        history_df=full_train,
        include_sequence_features=True,
    )
    feat_time = time.perf_counter() - t_feat

    y_train = train_df[TARGET_COL].to_numpy()
    y_val = val_df[TARGET_COL].to_numpy()

    # Pre-delivery, test availability, and EXP003 extension checks
    exp003_metrics = json.loads((EXP003_DIR / "metrics.json").read_text(encoding="utf-8"))
    exp003_feats = exp003_metrics["feature_names"]
    assert set(X_train.columns) - set(exp003_feats) == set(NEW_FEATURES)
    assert list(X_train.columns) == list(X_val.columns) == list(X_test.columns)
    assert not (set(EXCLUDE_COLS) & set(X_train.columns))
    assert len(set(train_df["match_id"]) & set(val_df["match_id"])) == 0
    for raw_df, X_mat in [(train_df, X_train), (val_df, X_val), (test_df, X_test)]:
        assert (X_mat.loc[raw_df["delivery"] <= 2, "this_over_prev2"] == "NONE").all()
        assert (X_mat.loc[raw_df["delivery"] <= 3, "this_over_prev3"] == "NONE").all()
        assert (X_mat.loc[raw_df["delivery"] == 1, "this_over_streak_len"] == 0).all()
        assert (X_mat["this_over_extra_streak"] <= X_mat["this_over_extras"]).all()

    print(
        f"EXP005 Features: {X_train.shape[1]} total ({len(cat_cols)} cat) | "
        f"Train: {len(X_train)} | Val: {len(X_val)} | feat_time={feat_time:.2f}s"
    )

    train_pool = Pool(X_train, y_train, cat_features=cat_cols)
    val_pool = Pool(X_val, y_val, cat_features=cat_cols)

    model = CatBoostClassifier(
        loss_function="MultiClass",
        eval_metric="MultiClass",
        iterations=1000,
        early_stopping_rounds=50,
        max_ctr_complexity=1,
        one_hot_max_size=16,
        random_seed=SEED,
        task_type="CPU",
        thread_count=-1,
        train_dir=str(EXP005_DIR / "catboost_info"),
        verbose=100,
    )

    t_fit = time.perf_counter()
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    fit_time = time.perf_counter() - t_fit

    classes = list(model.classes_)
    val_probs = model.predict_proba(val_pool)

    # Load frozen EXP002 rule & EXP003 validation predictions (development validation)
    rule = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    assert classes == rule["classes"]
    multipliers = np.array([float(rule["multipliers"][c]) for c in classes], dtype=float)

    exp002_df = pd.read_csv(EXP002_DIR / "val_adjusted_preds.csv")
    exp003_df = pd.read_csv(EXP003_DIR / "val_probs.csv")
    assert (exp003_df["id"].to_numpy() == val_df["id"].to_numpy()).all()
    assert (exp002_df["id"].to_numpy() == val_df["id"].to_numpy()).all()

    prob_cols = [f"prob_{c}" for c in classes]
    exp3_probs = exp003_df[prob_cols].to_numpy(dtype=float)
    exp3_argmax = exp003_df["pred_argmax"].to_numpy()
    exp3_adj = exp003_df["pred_exp002_rule"].to_numpy()
    eval_mask = (exp002_df["split"] == "eval").to_numpy()

    exp5_argmax = np.array([classes[i] for i in np.argmax(val_probs, axis=1)])
    exp5_adj = np.array([classes[i] for i in np.argmax(val_probs * multipliers[None, :], axis=1)])

    # Overall comparison
    exp3_ll = float(log_loss(y_val, exp3_probs, labels=classes))
    exp5_ll = float(log_loss(y_val, val_probs, labels=classes))
    exp3_ll_eval = float(log_loss(y_val[eval_mask], exp3_probs[eval_mask], labels=classes))
    exp5_ll_eval = float(log_loss(y_val[eval_mask], val_probs[eval_mask], labels=classes))

    summary_rows = [
        {
            "model_rule": "EXP003_argmax",
            "full_macro_f1": macro_f1(y_val, exp3_argmax, classes),
            "full_acc": float(accuracy_score(y_val, exp3_argmax)),
            "full_logloss": exp3_ll,
            "dev_eval_macro_f1": macro_f1(y_val[eval_mask], exp3_argmax[eval_mask], classes),
            "dev_eval_logloss": exp3_ll_eval,
        },
        {
            "model_rule": "EXP005_argmax",
            "full_macro_f1": macro_f1(y_val, exp5_argmax, classes),
            "full_acc": float(accuracy_score(y_val, exp5_argmax)),
            "full_logloss": exp5_ll,
            "dev_eval_macro_f1": macro_f1(y_val[eval_mask], exp5_argmax[eval_mask], classes),
            "dev_eval_logloss": exp5_ll_eval,
        },
        {
            "model_rule": "EXP003+EXP002_rule",
            "full_macro_f1": macro_f1(y_val, exp3_adj, classes),
            "full_acc": float(accuracy_score(y_val, exp3_adj)),
            "full_logloss": exp3_ll,
            "dev_eval_macro_f1": macro_f1(y_val[eval_mask], exp3_adj[eval_mask], classes),
            "dev_eval_logloss": exp3_ll_eval,
        },
        {
            "model_rule": "EXP005+EXP002_rule",
            "full_macro_f1": macro_f1(y_val, exp5_adj, classes),
            "full_acc": float(accuracy_score(y_val, exp5_adj)),
            "full_logloss": exp5_ll,
            "dev_eval_macro_f1": macro_f1(y_val[eval_mask], exp5_adj[eval_mask], classes),
            "dev_eval_logloss": exp5_ll_eval,
        },
    ]
    print("\n=== EXP005 vs EXP003 on 2025 Development Validation ===")
    print(pd.DataFrame(summary_rows).round(6).to_string(index=False))

    # Per-class precision, recall, F1
    rep_3 = classification_report(y_val, exp3_adj, labels=classes, output_dict=True, zero_division=0)
    rep_5 = classification_report(y_val, exp5_adj, labels=classes, output_dict=True, zero_division=0)
    per_class_rows = []
    for c in classes:
        per_class_rows.append(
            {
                "class": c,
                "support": int(rep_5[c]["support"]),
                "exp3_adj_f1": rep_3[c]["f1-score"],
                "exp5_adj_prec": rep_5[c]["precision"],
                "exp5_adj_rec": rep_5[c]["recall"],
                "exp5_adj_f1": rep_5[c]["f1-score"],
                "delta_f1": rep_5[c]["f1-score"] - rep_3[c]["f1-score"],
            }
        )
    print("\n=== Per-Class Performance (Full 2025, Frozen EXP002 Rule) ===")
    print(pd.DataFrame(per_class_rows).round(4).to_string(index=False))

    # Paired match-level bootstrap CI
    m_full = val_df["match_id"].to_numpy()
    m_eval = val_df.loc[eval_mask, "match_id"].to_numpy()
    boot_adj_full = paired_match_bootstrap_ci(m_full, y_val, exp3_adj, exp5_adj, classes)
    boot_arg_full = paired_match_bootstrap_ci(m_full, y_val, exp3_argmax, exp5_argmax, classes)
    boot_adj_eval = paired_match_bootstrap_ci(
        m_eval, y_val[eval_mask], exp3_adj[eval_mask], exp5_adj[eval_mask], classes
    )
    print("\n=== Paired Match-Level Bootstrap CI (EXP005 - EXP003 Macro-F1, B=1000) ===")
    for lbl, bres in [
        ("Full 2025 (EXP002 rule)", boot_adj_full),
        ("Full 2025 (argmax)     ", boot_arg_full),
        ("Dev Eval  (EXP002 rule)", boot_adj_eval),
    ]:
        print(
            f"  {lbl}: delta={bres['observed_delta']:+.6f} | "
            f"95% CI=[{bres['ci95_low']:+.6f}, {bres['ci95_high']:+.6f}] | "
            f"P(>0)={bres['prob_positive']:.3f}"
        )

    # Unseen-player subsets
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

    unseen_rows = []
    for sname, smask in [
        ("full25_all_seen", all_seen),
        ("full25_unseen_batter", unseen_bat),
        ("full25_unseen_bowler", unseen_bowl),
        ("full25_unseen_any_player", unseen_any),
        ("dev_eval_unseen_any", eval_mask & unseen_any),
    ]:
        f_3 = macro_f1(y_val[smask], exp3_adj[smask], classes)
        f_5 = macro_f1(y_val[smask], exp5_adj[smask], classes)
        ll_3 = float(log_loss(y_val[smask], exp3_probs[smask], labels=classes))
        ll_5 = float(log_loss(y_val[smask], val_probs[smask], labels=classes))
        unseen_rows.append(
            {
                "subset": sname,
                "N": int(smask.sum()),
                "exp3_adj_f1": f_3,
                "exp5_adj_f1": f_5,
                "delta_f1": f_5 - f_3,
                "exp3_ll": ll_3,
                "exp5_ll": ll_5,
                "delta_ll": ll_5 - ll_3,
            }
        )
    print("\n=== Unseen-Player Subsets (Frozen EXP002 Rule) ===")
    print(pd.DataFrame(unseen_rows).round(6).to_string(index=False))

    # 20-seed match-sampling stability
    stab_3_full = twenty_seed_eval(m_full, y_val, exp3_adj, classes)
    stab_5_full = twenty_seed_eval(m_full, y_val, exp5_adj, classes)
    stab_3_eval = twenty_seed_eval(m_eval, y_val[eval_mask], exp3_adj[eval_mask], classes)
    stab_5_eval = twenty_seed_eval(m_eval, y_val[eval_mask], exp5_adj[eval_mask], classes)
    print("\n=== 20-Seed Match-Sampling Stability (Frozen EXP002 Rule) ===")
    print(
        f"Full 2025 (N=1150): EXP003={stab_3_full['mean']:.6f} (std={stab_3_full['std']:.6f}) | "
        f"EXP005={stab_5_full['mean']:.6f} (std={stab_5_full['std']:.6f})"
    )
    print(
        f"Dev Eval  (N=575) : EXP003={stab_3_eval['mean']:.6f} (std={stab_3_eval['std']:.6f}) | "
        f"EXP005={stab_5_eval['mean']:.6f} (std={stab_5_eval['std']:.6f})"
    )

    # Residual streak calibration: EXP003 vs EXP005
    cal_rows = []
    d_in_mask = (val_df["delivery"] > 1).to_numpy()
    last_arr = X_val["this_over_last"].to_numpy()
    slen_arr = X_val["this_over_streak_len"].to_numpy()
    for tok, lbl in [(".", "dot"), ("1", "single"), ("4", "four"), ("6", "six"), ("W", "wicket"), ("wd", "extra")]:
        c_idx = classes.index(lbl)
        y_is = (y_val == lbl).astype(float)
        for bname, bcond in [("len==1", slen_arr == 1), ("len>=2", slen_arr >= 2), ("len>=3", slen_arr >= 3)]:
            m = d_in_mask & (last_arr == tok) & bcond
            if m.sum() >= 25:
                act = float(y_is[m].mean() * 100.0)
                p3 = float(exp3_probs[m, c_idx].mean() * 100.0)
                p5 = float(val_probs[m, c_idx].mean() * 100.0)
                cal_rows.append(
                    {
                        "slice": f"{tok} {bname}",
                        "N": int(m.sum()),
                        "actual%": act,
                        "exp3_pred%": p3,
                        "exp3_gap_pp": act - p3,
                        "exp5_pred%": p5,
                        "exp5_gap_pp": act - p5,
                    }
                )
    is_spin = X_val["bowler_bowl_style"].isin(["left_arm_spin", "leg_spin", "off_spin"]).to_numpy()
    is_pace = X_val["bowler_bowl_style"].isin(["left_fast", "right_fast", "right_medium"]).to_numpy()
    dew_arr = val_df["dew"].to_numpy()
    ext_idx = classes.index("extra")
    y_ext = (y_val == "extra").astype(float)
    for sg_name, sg_m in [("pace", is_pace), ("spin", is_spin)]:
        for dw in (0, 1):
            m = sg_m & (dew_arr == dw)
            act = float(y_ext[m].mean() * 100.0)
            p3 = float(exp3_probs[m, ext_idx].mean() * 100.0)
            p5 = float(val_probs[m, ext_idx].mean() * 100.0)
            cal_rows.append(
                {
                    "slice": f"{sg_name} dew={dw} extra",
                    "N": int(m.sum()),
                    "actual%": act,
                    "exp3_pred%": p3,
                    "exp3_gap_pp": act - p3,
                    "exp5_pred%": p5,
                    "exp5_gap_pp": act - p5,
                }
            )
    print("\n=== Residual Streak & Dew Calibration (Actual% - Pred%) ===")
    print(pd.DataFrame(cal_rows).round(2).to_string(index=False))

    # Feature importance
    importances = model.get_feature_importance(train_pool, type="PredictionValuesChange")
    fi_df = (
        pd.DataFrame({"feature": X_train.columns, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    fi_df["rank"] = fi_df.index + 1
    print("\n=== Top 25 Feature Importances (EXP005) ===")
    print(fi_df[["rank", "feature", "importance"]].head(25).round(4).to_string(index=False))
    print("\n=== New Feature Ranks & Importances ===")
    print(fi_df[fi_df["feature"].isin(NEW_FEATURES)][["rank", "feature", "importance"]].round(4).to_string(index=False))

    # Save artifacts
    model.save_model(str(EXP005_DIR / "model.cbm"))
    val_out = pd.DataFrame(
        {
            "id": val_df["id"].to_numpy(),
            "match_id": val_df["match_id"].to_numpy(),
            "season": val_df["season"].to_numpy(),
            "label": y_val,
            "pred_argmax": exp5_argmax,
            "pred_exp002_rule": exp5_adj,
            **{f"prob_{c}": val_probs[:, i] for i, c in enumerate(classes)},
        }
    )
    val_out.to_csv(EXP005_DIR / "val_probs.csv", index=False)

    total_time = time.perf_counter() - t0
    metrics_payload = {
        "experiment": "EXP005",
        "seed": SEED,
        "train_seasons": list(TRAIN_SEASONS),
        "val_season": VAL_SEASON,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_features": int(X_train.shape[1]),
        "new_features": NEW_FEATURES,
        "cat_features": cat_cols,
        "feature_names": list(X_train.columns),
        "best_iteration": int(model.get_best_iteration()),
        "tree_count": int(model.tree_count_),
        "learning_rate": float(model.get_all_params()["learning_rate"]),
        "summary_comparison": summary_rows,
        "per_class_exp002_rule": per_class_rows,
        "paired_bootstrap_ci": {
            "full_2025_exp002_rule": boot_adj_full,
            "full_2025_argmax": boot_arg_full,
            "dev_eval_exp002_rule": boot_adj_eval,
        },
        "unseen_player_subsets": unseen_rows,
        "twenty_seed_stability": {
            "exp3_full_2025": stab_3_full,
            "exp5_full_2025": stab_5_full,
            "exp3_dev_eval": stab_3_eval,
            "exp5_dev_eval": stab_5_eval,
        },
        "residual_calibration": cal_rows,
        "feature_importance": fi_df.to_dict(orient="records"),
        "runtime_seconds": {
            "feature_engineering": round(feat_time, 2),
            "model_fit": round(fit_time, 2),
            "total": round(total_time, 2),
        },
    }
    (EXP005_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\nRuntime: feat={feat_time:.2f}s | fit={fit_time:.2f}s | total={total_time:.2f}s")
    print(f"Saved EXP005 artifacts to {EXP005_DIR}")


if __name__ == "__main__":
    main()
