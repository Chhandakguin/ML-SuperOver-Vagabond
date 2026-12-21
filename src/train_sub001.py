"""SUB001: Refit EXP001 CatBoost on all 2022-2025 data and apply EXP002 decision rule."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import EXCLUDE_COLS, TARGET_COL, build_features, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP001_DIR = ROOT / "artifacts" / "exp001"
EXP002_DIR = ROOT / "artifacts" / "exp002"
SUB001_DIR = ROOT / "artifacts" / "sub001"
SEED = 42
FIXED_TREES = 610
RESOLVED_LR = 0.1199510023


def main() -> None:
    t0 = time.perf_counter()
    SUB001_DIR.mkdir(parents=True, exist_ok=True)

    # Verify EXP001 resolved params and load EXP002 decision rule unchanged
    exp001_model = CatBoostClassifier()
    exp001_model.load_model(str(EXP001_DIR / "model.cbm"))
    exp001_params = exp001_model.get_all_params()
    assert int(exp001_model.tree_count_) == FIXED_TREES
    assert np.isclose(float(exp001_params["learning_rate"]), RESOLVED_LR, atol=1e-9)

    rule = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    rule_classes: list[str] = rule["classes"]
    multipliers = np.array([float(rule["multipliers"][c]) for c in rule_classes], dtype=float)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    players, venues = load_reference_tables(DATA_DIR)

    assert sorted(train_df["season"].unique().tolist()) == [2022, 2023, 2024, 2025]
    assert sorted(test_df["season"].unique().tolist()) == [2026]

    t_feat = time.perf_counter()
    X_train, cat_cols = build_features(train_df, players, venues)
    X_test, _ = build_features(test_df, players, venues)
    y_train = train_df[TARGET_COL].to_numpy()
    feat_time = time.perf_counter() - t_feat

    assert list(X_train.columns) == list(X_test.columns)
    assert not (set(EXCLUDE_COLS) & set(X_train.columns))

    print(
        f"SUB001 Refit Config: rows={len(X_train)}, test_rows={len(X_test)}, "
        f"features={X_train.shape[1]} ({len(cat_cols)} cat), "
        f"trees={FIXED_TREES}, lr={RESOLVED_LR}, seed={SEED}"
    )

    train_pool = Pool(X_train, y_train, cat_features=cat_cols)
    test_pool = Pool(X_test, cat_features=cat_cols)

    model = CatBoostClassifier(
        loss_function="MultiClass",
        eval_metric="MultiClass",
        iterations=FIXED_TREES,
        learning_rate=RESOLVED_LR,
        max_ctr_complexity=1,
        one_hot_max_size=16,
        random_seed=SEED,
        task_type="CPU",
        thread_count=-1,
        train_dir=str(SUB001_DIR / "catboost_info"),
        verbose=100,
    )

    t_fit = time.perf_counter()
    model.fit(train_pool)
    fit_time = time.perf_counter() - t_fit

    classes = list(model.classes_)
    assert classes == rule_classes, f"Class order mismatch: {classes} vs {rule_classes}"
    assert int(model.tree_count_) == FIXED_TREES

    t_pred = time.perf_counter()
    test_probs = model.predict_proba(test_pool)
    pred_time = time.perf_counter() - t_pred

    prob_sums = test_probs.sum(axis=1)
    assert np.allclose(prob_sums, 1.0, atol=1e-5)

    argmax_idx = np.argmax(test_probs, axis=1)
    adj_idx = np.argmax(test_probs * multipliers[None, :], axis=1)
    pred_argmax = np.array([classes[i] for i in argmax_idx])
    pred_label = np.array([classes[i] for i in adj_idx])

    # Save model, test probabilities, and submission CSV
    model_path = SUB001_DIR / "model.cbm"
    model.save_model(str(model_path))

    prob_cols = {f"prob_{c}": test_probs[:, i] for i, c in enumerate(classes)}
    probs_out = pd.DataFrame(
        {
            "id": test_df["id"].to_numpy(),
            "pred_argmax": pred_argmax,
            "pred_label": pred_label,
            **prob_cols,
        }
    )
    probs_path = SUB001_DIR / "test_probs.csv"
    probs_out.to_csv(probs_path, index=False)

    sub_df = pd.DataFrame({"id": test_df["id"].to_numpy(), "label": pred_label})
    sub_path = SUB001_DIR / "submission.csv"
    sub_df.to_csv(sub_path, index=False)

    # Rigorous verification checks
    sub_loaded = pd.read_csv(sub_path)
    valid_labels = set(classes)
    checks = {
        "row_count": int(len(sub_loaded)),
        "exact_30000_rows": bool(len(sub_loaded) == 30000),
        "columns_match_sample": bool(list(sub_loaded.columns) == list(sample_sub.columns)),
        "ids_match_test_exact": bool((sub_loaded["id"] == test_df["id"]).all()),
        "ids_match_sample_exact": bool((sub_loaded["id"] == sample_sub["id"]).all()),
        "duplicate_ids": int(sub_loaded["id"].duplicated().sum()),
        "missing_values": int(sub_loaded.isna().sum().sum()),
        "all_labels_valid": bool(set(sub_loaded["label"]).issubset(valid_labels)),
        "prob_sum_min": float(prob_sums.min()),
        "prob_sum_max": float(prob_sums.max()),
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
    ), f"Submission verification failed: {checks}"

    adj_counts = sub_loaded["label"].value_counts().reindex(classes, fill_value=0)
    adj_pcts = (adj_counts / len(sub_loaded) * 100.0).round(4)
    arg_counts = pd.Series(pred_argmax).value_counts().reindex(classes, fill_value=0)
    arg_pcts = (arg_counts / len(pred_argmax) * 100.0).round(4)

    total_time = time.perf_counter() - t0
    meta = {
        "submission": "SUB001",
        "source_experiments": ["EXP001", "EXP002"],
        "train_seasons": [2022, 2023, 2024, 2025],
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(X_train.shape[1]),
        "cat_features": cat_cols,
        "fixed_trees": FIXED_TREES,
        "learning_rate": RESOLVED_LR,
        "seed": SEED,
        "decision_rule": rule["rule_name"],
        "multipliers": rule["multipliers"],
        "verification_checks": checks,
        "test_pred_distribution_adjusted": {
            c: {"count": int(adj_counts[c]), "pct": float(adj_pcts[c])} for c in classes
        },
        "test_pred_distribution_argmax": {
            c: {"count": int(arg_counts[c]), "pct": float(arg_pcts[c])} for c in classes
        },
        "runtime_seconds": {
            "feature_engineering": round(feat_time, 2),
            "model_fit": round(fit_time, 2),
            "test_predict": round(pred_time, 2),
            "total": round(total_time, 2),
        },
        "artifacts": {
            "model_path": str(model_path.relative_to(ROOT)),
            "test_probs_path": str(probs_path.relative_to(ROOT)),
            "submission_path": str(sub_path.relative_to(ROOT)),
        },
    }
    (SUB001_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== Verification Checks ===")
    for k, v in checks.items():
        print(f"  {k}: {v}")

    print("\n=== 2026 Test Predicted Class Distribution ===")
    dist_df = pd.DataFrame(
        {
            "argmax_count": arg_counts,
            "argmax_%": arg_pcts,
            "sub001_adj_count": adj_counts,
            "sub001_adj_%": adj_pcts,
        }
    )
    print(dist_df.to_string())
    print(
        f"\nRuntime: feat={feat_time:.2f}s | fit={fit_time:.2f}s | "
        f"pred={pred_time:.2f}s | total={total_time:.2f}s"
    )
    print(f"Saved SUB001 artifacts to: {SUB001_DIR}")


if __name__ == "__main__":
    main()
