"""SUB002: Refit EXP010-supported simplified 3-family ensemble on 2022-2025 data."""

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
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exp007_linear_feasibility import build_lr_nonlinear_matrices
from src.exp008_tabular_nn import TabularEmbeddingMLP, encode_categoricals
from src.features import EXCLUDE_COLS, TARGET_COL, build_features, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP005_DIR = ROOT / "artifacts" / "exp005"
SUB001_DIR = ROOT / "artifacts" / "sub001"
SUB002_DIR = ROOT / "artifacts" / "sub002"

SEED = 42
TRAIN_SEASONS = [2022, 2023, 2024, 2025]
TEST_SEASON = 2026
EXP005_TREES = 330
RESOLVED_LR = 0.1199510023
NN_EPOCHS = 6
BLEND_WEIGHTS = {"CatBoost_EXP005": 0.70, "LR_Nonlinear": 0.20, "EXP008_NN": 0.10}


def verify_prob_matrix(name: str, probs: np.ndarray, n_rows: int, n_classes: int) -> dict[str, float]:
    assert probs.shape == (n_rows, n_classes), f"{name} shape mismatch: {probs.shape}"
    assert np.all(np.isfinite(probs)), f"{name} has NaN/Inf probabilities"
    assert np.all((probs >= 0.0) & (probs <= 1.0)), f"{name} probs outside [0, 1]"
    sums = probs.sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-10), f"{name} row sums deviate from 1.0"
    return {"min_sum": float(sums.min()), "max_sum": float(sums.max())}


def main() -> None:
    t0 = time.perf_counter()
    SUB002_DIR.mkdir(parents=True, exist_ok=True)

    rule = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    classes: list[str] = rule["classes"]
    multipliers = np.array([float(rule["multipliers"][c]) for c in classes], dtype=float)
    exp005_feats = json.loads((EXP005_DIR / "metrics.json").read_text(encoding="utf-8"))["feature_names"]

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    players, venues = load_reference_tables(DATA_DIR)

    assert sorted(train_df["season"].unique().tolist()) == TRAIN_SEASONS
    assert sorted(test_df["season"].unique().tolist()) == [TEST_SEASON]

    # Leakage-safe feature construction (strictly season < row_season)
    t_feat = time.perf_counter()
    X_train, cat_cols = build_features(
        train_df,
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
        history_df=train_df,
        include_sequence_features=True,
    )
    feat_time = time.perf_counter() - t_feat

    # Feature ordering, leakage, and unseen-player verification
    assert list(X_train.columns) == list(X_test.columns) == exp005_feats
    assert not (set(EXCLUDE_COLS) & set(X_train.columns))
    assert (X_train.loc[train_df["season"] == 2022, "batter_hist_n"] == 0).all()
    assert (X_train.loc[train_df["season"] == 2022, "bowler_hist_n"] == 0).all()
    unseen_te_bat = ~test_df["batter_id"].isin(set(train_df["batter_id"]))
    unseen_te_bowl = ~test_df["bowler_id"].isin(set(train_df["bowler_id"]))
    assert (X_test.loc[unseen_te_bat, "batter_hist_n"] == 0).all()
    assert (X_test.loc[unseen_te_bowl, "bowler_hist_n"] == 0).all()

    y_train_str = train_df[TARGET_COL].to_numpy()
    print(
        f"SUB002 Refit: train={len(X_train)}, test={len(X_test)}, "
        f"features={X_train.shape[1]} ({len(cat_cols)} cat), feat_time={feat_time:.2f}s"
    )

    # 1. EXP005 CatBoost (fixed 330 trees, lr=0.1199510023, seed=42)
    t_cb = time.perf_counter()
    train_pool = Pool(X_train, y_train_str, cat_features=cat_cols)
    test_pool = Pool(X_test, cat_features=cat_cols)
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
        train_dir=str(SUB002_DIR / "catboost_info"),
        verbose=100,
    )
    cb5.fit(train_pool)
    assert list(cb5.classes_) == classes
    assert int(cb5.tree_count_) == EXP005_TREES
    p_cb = cb5.predict_proba(test_pool).astype(np.float64)
    p_cb = p_cb / p_cb.sum(axis=1, keepdims=True)
    cb_time = time.perf_counter() - t_cb
    cb_chk = verify_prob_matrix("CatBoost_EXP005", p_cb, len(test_df), len(classes))
    cb5.save_model(str(SUB002_DIR / "catboost_exp005.cbm"))
    print(f"[1/3 CatBoost EXP005] done in {cb_time:.2f}s | {cb_chk}")

    # 2. EXP007 Nonlinear LR (fit preprocessing & model strictly on 2022-2025)
    t_lr = time.perf_counter()
    X_lr_tr, X_lr_te = build_lr_nonlinear_matrices(X_train, X_test, train_df, test_df, cat_cols)
    lr_nl = LogisticRegression(C=0.5, max_iter=250, solver="lbfgs", random_state=SEED)
    lr_nl.fit(X_lr_tr, y_train_str)
    assert list(lr_nl.classes_) == classes
    p_lr = lr_nl.predict_proba(X_lr_te).astype(np.float64)
    p_lr = p_lr / p_lr.sum(axis=1, keepdims=True)
    lr_time = time.perf_counter() - t_lr
    lr_chk = verify_prob_matrix("LR_Nonlinear", p_lr, len(test_df), len(classes))
    print(f"[2/3 LR_Nonlinear] shape={X_lr_tr.shape}, done in {lr_time:.2f}s | {lr_chk}")

    # 3. EXP008 Tabular Embedding NN (fixed 6 epochs, preprocessing & vocab strictly on 2022-2025)
    t_nn = time.perf_counter()
    num_cols = [c for c in X_train.columns if c not in cat_cols]
    imp = SimpleImputer(strategy="median", add_indicator=True)
    scaler = StandardScaler()
    X_nn_tr_num = scaler.fit_transform(imp.fit_transform(X_train[num_cols])).astype(np.float32)
    X_nn_te_num = scaler.transform(imp.transform(X_test[num_cols])).astype(np.float32)
    X_nn_tr_cat, X_nn_te_cat, emb_specs = encode_categoricals(X_train, X_test, cat_cols)

    assert int((X_nn_te_cat[:, cat_cols.index("batter_id")] == 0).sum()) == int(unseen_te_bat.sum())
    assert int((X_nn_te_cat[:, cat_cols.index("bowler_id")] == 0).sum()) == int(unseen_te_bowl.sum())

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
        ep_loss = []
        for s in range(0, n_tr, batch_size):
            b = perm[s : min(s + batch_size, n_tr)]
            _, cache = mlp.forward(X_nn_tr_num[b], X_nn_tr_cat[b], training=True, unk_mask_prob=0.05)
            ep_loss.append(mlp.backward_and_step(y_tr_idx[b], cache, lr=1e-3, weight_decay=1e-4))
        print(f"  [NN Epoch {ep}/{NN_EPOCHS}] train_ce={np.mean(ep_loss):.5f}")

    p_nn = mlp.predict_proba(X_nn_te_num, X_nn_te_cat)
    nn_time = time.perf_counter() - t_nn
    nn_chk = verify_prob_matrix("EXP008_NN", p_nn, len(test_df), len(classes))
    print(f"[3/3 EXP008_NN] done in {nn_time:.2f}s | {nn_chk}")

    # Combine probabilities: 0.70 * CatBoost + 0.20 * LR + 0.10 * NN
    p_ens = 0.70 * p_cb + 0.20 * p_lr + 0.10 * p_nn
    p_ens = p_ens / p_ens.sum(axis=1, keepdims=True)
    ens_chk = verify_prob_matrix("Ensemble", p_ens, len(test_df), len(classes))

    pred_argmax = np.array([classes[i] for i in np.argmax(p_ens, axis=1)])
    pred_label = np.array([classes[i] for i in np.argmax(p_ens * multipliers[None, :], axis=1)])

    # Save individual & ensemble probabilities + submission CSV
    indiv_out = pd.DataFrame({"id": test_df["id"].to_numpy()})
    for prefix, mat in [("cb", p_cb), ("lr", p_lr), ("nn", p_nn)]:
        for i, c in enumerate(classes):
            indiv_out[f"{prefix}_prob_{c}"] = mat[:, i]
    indiv_path = SUB002_DIR / "test_probs_individual.csv"
    indiv_out.to_csv(indiv_path, index=False)

    ens_out = pd.DataFrame(
        {
            "id": test_df["id"].to_numpy(),
            "pred_argmax": pred_argmax,
            "pred_label": pred_label,
            **{f"prob_{c}": p_ens[:, i] for i, c in enumerate(classes)},
        }
    )
    ens_path = SUB002_DIR / "test_probs_ensemble.csv"
    ens_out.to_csv(ens_path, index=False)

    sub_df = pd.DataFrame({"id": test_df["id"].to_numpy(), "label": pred_label})
    sub_path = SUB002_DIR / "submission.csv"
    sub_df.to_csv(sub_path, index=False)

    # Rigorous verification checks
    sub_loaded = pd.read_csv(sub_path)
    sub001_df = pd.read_csv(SUB001_DIR / "submission.csv")
    assert (sub001_df["id"].to_numpy() == sub_loaded["id"].to_numpy()).all()

    checks = {
        "row_count": int(len(sub_loaded)),
        "exact_30000_rows": bool(len(sub_loaded) == 30000),
        "columns_match_sample": bool(list(sub_loaded.columns) == list(sample_sub.columns)),
        "ids_match_test_exact": bool((sub_loaded["id"] == test_df["id"]).all()),
        "ids_match_sample_exact": bool((sub_loaded["id"] == sample_sub["id"]).all()),
        "duplicate_ids": int(sub_loaded["id"].duplicated().sum()),
        "missing_values": int(sub_loaded.isna().sum().sum()),
        "all_labels_valid": bool(set(sub_loaded["label"]).issubset(set(classes))),
        "prob_checks": {
            "CatBoost_EXP005": cb_chk,
            "LR_Nonlinear": lr_chk,
            "EXP008_NN": nn_chk,
            "Ensemble": ens_chk,
        },
    }
    assert all(
        [
            checks["exact_30000_rows"],
            checks["columns_match_sample"],
            checks["ids_match_test_exact"],
            checks["ids_match_sample_exact"],
            checks["duplicate_ids"] == 0,
            checks["missing_values"] == 0,
            checks["all_labels_valid"],
        ]
    ), f"Verification failed: {checks}"

    # Disagreement with SUB001
    disagree_rate = float((sub_loaded["label"].to_numpy() != sub001_df["label"].to_numpy()).mean() * 100.0)
    disagree_count = int((sub_loaded["label"].to_numpy() != sub001_df["label"].to_numpy()).sum())
    ct_sub = pd.crosstab(sub001_df["label"], sub_loaded["label"]).reindex(index=classes, columns=classes, fill_value=0)

    adj_counts = sub_loaded["label"].value_counts().reindex(classes, fill_value=0)
    adj_pcts = (adj_counts / len(sub_loaded) * 100.0).round(4)
    arg_counts = pd.Series(pred_argmax).value_counts().reindex(classes, fill_value=0)
    arg_pcts = (arg_counts / len(pred_argmax) * 100.0).round(4)
    sub1_counts = sub001_df["label"].value_counts().reindex(classes, fill_value=0)
    sub1_pcts = (sub1_counts / len(sub001_df) * 100.0).round(4)

    total_time = time.perf_counter() - t0
    meta = {
        "submission": "SUB002",
        "train_seasons": TRAIN_SEASONS,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(X_train.shape[1]),
        "blend_weights": BLEND_WEIGHTS,
        "decision_rule": rule["rule_name"],
        "multipliers": rule["multipliers"],
        "verification_checks": checks,
        "disagreement_vs_sub001": {"count": disagree_count, "pct": round(disagree_rate, 4)},
        "class_distribution": {
            c: {
                "sub001_count": int(sub1_counts[c]),
                "sub001_pct": float(sub1_pcts[c]),
                "sub002_argmax_count": int(arg_counts[c]),
                "sub002_argmax_pct": float(arg_pcts[c]),
                "sub002_count": int(adj_counts[c]),
                "sub002_pct": float(adj_pcts[c]),
            }
            for c in classes
        },
        "runtime_seconds": {
            "feature_engineering": round(feat_time, 2),
            "catboost_exp005": round(cb_time, 2),
            "lr_nonlinear": round(lr_time, 2),
            "exp008_nn": round(nn_time, 2),
            "total": round(total_time, 2),
        },
    }
    (SUB002_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== SUB002 Predicted Class Distribution vs SUB001 (N=30,000) ===")
    dist_df = pd.DataFrame(
        {
            "SUB001_cnt": sub1_counts,
            "SUB001_%": sub1_pcts,
            "SUB002_arg_cnt": arg_counts,
            "SUB002_arg_%": arg_pcts,
            "SUB002_cnt": adj_counts,
            "SUB002_%": adj_pcts,
        }
    )
    print(dist_df.to_string())
    print(f"\nDisagreement SUB002 vs SUB001: {disagree_count}/30000 ({disagree_rate:.2f}%)")
    print("Transition table (rows=SUB001, cols=SUB002):")
    print(ct_sub.to_string())
    print(f"\nRuntime: feat={feat_time:.2f}s | cb={cb_time:.2f}s | lr={lr_time:.2f}s | nn={nn_time:.2f}s | total={total_time:.2f}s")
    print(f"Saved SUB002 artifacts to {SUB002_DIR}")


if __name__ == "__main__":
    main()
