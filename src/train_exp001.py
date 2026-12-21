"""EXP001: Reproducible CatBoost multiclass baseline (CPU, seed 42, early stopping)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import EXCLUDE_COLS, TARGET_COL, build_features, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
ARTIFACT_DIR = ROOT / "artifacts" / "exp001"
SEED = 42
TRAIN_SEASONS = (2022, 2023, 2024)
VAL_SEASON = 2025
SAMPLE_SEEDS = list(range(20))


def run_leakage_and_integrity_checks(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
) -> dict[str, object]:
    """Verify strict pre-delivery, schema parity, split isolation, and anomaly preservation."""
    overlap_matches = len(set(train_df["match_id"]) & set(val_df["match_id"]))
    overlap_ids = len(set(train_df["id"]) & set(val_df["id"]))
    forbidden_train = sorted(set(EXCLUDE_COLS) & set(X_train.columns))
    forbidden_val = sorted(set(EXCLUDE_COLS) & set(X_val.columns))
    schema_parity = (
        list(X_train.columns) == list(X_val.columns) == list(X_test.columns)
    )

    this_over_len_ok = bool(
        (X_train["this_over_len"].to_numpy() == (train_df["delivery"].to_numpy() - 1)).all()
        and (X_val["this_over_len"].to_numpy() == (val_df["delivery"].to_numpy() - 1)).all()
        and (X_test["this_over_len"].to_numpy() == (test_df["delivery"].to_numpy() - 1)).all()
    )

    checks = {
        "match_id_overlap_train_val": overlap_matches,
        "id_overlap_train_val": overlap_ids,
        "forbidden_cols_in_X_train": forbidden_train,
        "forbidden_cols_in_X_val": forbidden_val,
        "train_val_test_feature_schema_parity": schema_parity,
        "this_over_len_equals_delivery_minus_1": this_over_len_ok,
        "preserved_neg_score_train": int((X_train["score"] < 0).sum()),
        "preserved_neg_score_val": int((X_val["score"] < 0).sum()),
        "preserved_bowler_balls_gt_24_train": int((X_train["bowler_balls"] > 24).sum()),
        "preserved_bowler_balls_gt_24_val": int((X_val["bowler_balls"] > 24).sum()),
        "preserved_nan_temp_train": int(X_train["temperature_c"].isna().sum()),
        "preserved_nan_temp_val": int(X_val["temperature_c"].isna().sum()),
        "preserved_nan_target_train": int(X_train["target"].isna().sum()),
        "preserved_nan_target_val": int(X_val["target"].isna().sum()),
    }

    assert overlap_matches == 0, f"Match overlap detected: {overlap_matches}"
    assert overlap_ids == 0, f"ID overlap detected: {overlap_ids}"
    assert not forbidden_train and not forbidden_val, "Forbidden columns leaked into X"
    assert schema_parity, "Train/Val/Test feature schemas do not match"
    assert this_over_len_ok, "this_over_len != delivery - 1 detected"
    return checks


def main() -> None:
    t0 = time.perf_counter()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    full_train = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    players, venues = load_reference_tables(DATA_DIR)

    train_df = full_train[full_train["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    val_df = full_train[full_train["season"] == VAL_SEASON].reset_index(drop=True)

    t_feat_start = time.perf_counter()
    X_train, cat_cols = build_features(train_df, players, venues)
    X_val, _ = build_features(val_df, players, venues)
    X_test, _ = build_features(test_df, players, venues)
    y_train = train_df[TARGET_COL].to_numpy()
    y_val = val_df[TARGET_COL].to_numpy()
    feat_time = time.perf_counter() - t_feat_start

    checks = run_leakage_and_integrity_checks(
        train_df, val_df, test_df, X_train, X_val, X_test
    )

    print("=== Leakage & Integrity Checks ===")
    for k, v in checks.items():
        print(f"  {k}: {v}")
    print(
        f"Features: {X_train.shape[1]} total ({len(cat_cols)} categorical) | "
        f"Train: {len(X_train)} | Val: {len(X_val)} | Feature build time: {feat_time:.2f}s"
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
        train_dir=str(ARTIFACT_DIR / "catboost_info"),
        verbose=100,
    )

    t_fit_start = time.perf_counter()
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    fit_time = time.perf_counter() - t_fit_start

    classes = list(model.classes_)
    val_probs = model.predict_proba(val_pool)
    val_pred_idx = np.argmax(val_probs, axis=1)
    val_pred = np.array([classes[i] for i in val_pred_idx])

    macro_f1 = float(f1_score(y_val, val_pred, labels=classes, average="macro", zero_division=0))
    acc = float(accuracy_score(y_val, val_pred))
    m_logloss = float(log_loss(y_val, val_probs, labels=classes))

    report_dict = classification_report(
        y_val, val_pred, labels=classes, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_val, val_pred, labels=classes, digits=4, zero_division=0
    )
    cm = confusion_matrix(y_val, val_pred, labels=classes)

    pred_counts = pd.Series(val_pred).value_counts().reindex(classes, fill_value=0)
    pred_pcts = (pred_counts / len(val_pred) * 100.0).round(4)
    true_counts = pd.Series(y_val).value_counts().reindex(classes, fill_value=0)
    true_pcts = (true_counts / len(y_val) * 100.0).round(4)

    # 20 seeded one-delivery-per-match validation samples on 2025
    val_eval_frame = pd.DataFrame(
        {"match_id": val_df["match_id"].to_numpy(), "y_true": y_val, "y_pred": val_pred}
    )
    sample_f1s: list[float] = []
    for s in SAMPLE_SEEDS:
        sub = val_eval_frame.groupby("match_id", sort=False).sample(n=1, random_state=s)
        f1_s = float(
            f1_score(sub["y_true"], sub["y_pred"], labels=classes, average="macro", zero_division=0)
        )
        sample_f1s.append(f1_s)

    importances = model.get_feature_importance(train_pool, type="PredictionValuesChange")
    fi_df = (
        pd.DataFrame({"feature": X_train.columns, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    # Save model & validation probabilities
    model_path = ARTIFACT_DIR / "model.cbm"
    model.save_model(str(model_path))

    prob_cols = {f"prob_{cls}": val_probs[:, i] for i, cls in enumerate(classes)}
    val_out = pd.DataFrame(
        {
            "id": val_df["id"].to_numpy(),
            "match_id": val_df["match_id"].to_numpy(),
            "season": val_df["season"].to_numpy(),
            "label": y_val,
            "pred_label": val_pred,
            **prob_cols,
        }
    )
    probs_path = ARTIFACT_DIR / "val_probs.csv"
    val_out.to_csv(probs_path, index=False)

    total_time = time.perf_counter() - t0
    metrics_payload = {
        "experiment": "EXP001",
        "model": "CatBoostClassifier",
        "seed": SEED,
        "train_seasons": list(TRAIN_SEASONS),
        "val_season": VAL_SEASON,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_features": int(X_train.shape[1]),
        "cat_features": cat_cols,
        "feature_names": list(X_train.columns),
        "best_iteration": int(model.get_best_iteration()),
        "tree_count": int(model.tree_count_),
        "classes": classes,
        "val_macro_f1": macro_f1,
        "val_accuracy": acc,
        "val_multiclass_log_loss": m_logloss,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "predicted_class_counts": {k: int(v) for k, v in pred_counts.items()},
        "predicted_class_pcts": {k: float(v) for k, v in pred_pcts.items()},
        "true_class_counts": {k: int(v) for k, v in true_counts.items()},
        "true_class_pcts": {k: float(v) for k, v in true_pcts.items()},
        "one_per_match_seeds": SAMPLE_SEEDS,
        "one_per_match_macro_f1s": sample_f1s,
        "one_per_match_mean_macro_f1": float(np.mean(sample_f1s)),
        "one_per_match_std_macro_f1": float(np.std(sample_f1s, ddof=1)),
        "one_per_match_min_macro_f1": float(np.min(sample_f1s)),
        "one_per_match_max_macro_f1": float(np.max(sample_f1s)),
        "feature_importance": fi_df.to_dict(orient="records"),
        "leakage_checks": checks,
        "runtime_seconds": {
            "feature_engineering": round(feat_time, 2),
            "model_fit": round(fit_time, 2),
            "total": round(total_time, 2),
        },
        "artifacts": {
            "model_path": str(model_path.relative_to(ROOT)),
            "val_probs_path": str(probs_path.relative_to(ROOT)),
        },
    }
    metrics_path = ARTIFACT_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("\n=== Validation Metrics (2025 full, N=64328) ===")
    print(f"Best iteration: {model.get_best_iteration()} (trees: {model.tree_count_})")
    print(f"Macro-F1:            {macro_f1:.6f}")
    print(f"Accuracy:            {acc:.6f}")
    print(f"Multiclass Log Loss: {m_logloss:.6f}")

    print("\n=== Per-Class Report ===")
    print(report_text)

    print("=== Confusion Matrix (rows=true, cols=pred) ===")
    cm_df = pd.DataFrame(cm, index=classes, columns=classes)
    print(cm_df.to_string())

    print("\n=== Predicted vs True Class Distribution ===")
    dist_df = pd.DataFrame(
        {
            "true_count": true_counts,
            "true_%": true_pcts,
            "pred_count": pred_counts,
            "pred_%": pred_pcts,
        }
    )
    print(dist_df.to_string())

    print("\n=== 20-Seed One-Delivery-Per-Match Validation (N=1150 each) ===")
    print(
        f"Mean Macro-F1: {np.mean(sample_f1s):.6f} | Std: {np.std(sample_f1s, ddof=1):.6f} | "
        f"Min: {np.min(sample_f1s):.6f} | Max: {np.max(sample_f1s):.6f}"
    )
    print("Per-seed Macro-F1s:", [round(x, 6) for x in sample_f1s])

    print("\n=== Top 25 Feature Importances (PredictionValuesChange) ===")
    print(fi_df.head(25).round(4).to_string(index=False))

    print(
        f"\nRuntime: feat={feat_time:.2f}s | fit={fit_time:.2f}s | total={total_time:.2f}s"
    )
    print(f"Saved artifacts to: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
