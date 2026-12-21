"""Refit full 2022-2025 CatBoost models needed for EXP6 & C3/6M_Regime (EXP003 and EXP_B_OOF_COND)."""

from __future__ import annotations

import argparse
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

from src.exp018_features import build_exp018_features
from src.features import EXCLUDE_COLS, OUTCOME_CLASSES, TARGET_COL, build_features, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP003_METRICS = ROOT / "artifacts" / "exp003" / "metrics.json"
EXP018B_METRICS = ROOT / "artifacts" / "exp018" / "exp_b_oof_cond" / "metrics.json"

SEED = 42
TRAIN_SEASONS = [2022, 2023, 2024, 2025]


def save_test_probs(out_dir: Path, test_df: pd.DataFrame, probs: np.ndarray, classes: list[str]) -> None:
    probs = probs / probs.sum(axis=1, keepdims=True)
    assert np.isfinite(probs).all()
    assert probs.shape == (len(test_df), len(classes))
    df_out = pd.DataFrame(probs, columns=[f"prob_{c}" for c in classes])
    df_out.insert(0, "id", test_df["id"].values)
    df_out.to_csv(out_dir / "test_probs.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["exp003", "exp_b"], required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    players, venues = load_reference_tables(DATA_DIR)
    assert sorted(train_df["season"].unique().tolist()) == TRAIN_SEASONS
    classes = list(OUTCOME_CLASSES)
    y_train = train_df[TARGET_COL].to_numpy()

    if args.model == "exp003":
        out_dir = ROOT / "artifacts" / "exp003_full"
        out_dir.mkdir(parents=True, exist_ok=True)
        m3 = json.loads(EXP003_METRICS.read_text(encoding="utf-8"))
        trees = int(m3["tree_count"])  # 459
        lr = float(m3["learning_rate"])  # 0.1199510023
        exp3_feats = m3["feature_names"]

        t_f = time.perf_counter()
        X_tr, cat_cols = build_features(train_df, players, venues, include_player_history=True, history_df=train_df)
        X_te, _ = build_features(test_df, players, venues, include_player_history=True, history_df=train_df)
        feat_s = time.perf_counter() - t_f
        assert list(X_tr.columns) == list(X_te.columns) == exp3_feats
        assert not (set(EXCLUDE_COLS) & set(X_tr.columns))

        print(f"Refitting EXP003 full 2022-2025: rows={len(X_tr)}, feats={X_tr.shape[1]}, trees={trees}, lr={lr:.6f}")
        tr_pool = Pool(X_tr, y_train, cat_features=cat_cols)
        te_pool = Pool(X_te, cat_features=cat_cols)
        cb = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            iterations=trees,
            learning_rate=lr,
            max_ctr_complexity=1,
            one_hot_max_size=16,
            random_seed=SEED,
            task_type="CPU",
            thread_count=-1,
            train_dir=str(out_dir / "catboost_info"),
            verbose=100,
        )
        t_fit = time.perf_counter()
        cb.fit(tr_pool)
        fit_s = time.perf_counter() - t_fit
        assert list(cb.classes_) == classes

        probs = cb.predict_proba(te_pool)
        cb.save_model(str(out_dir / "model.cbm"))
        save_test_probs(out_dir, test_df, probs, classes)
        meta = {
            "model": "EXP003_full_2022_2025",
            "trees": trees,
            "learning_rate": lr,
            "n_train": int(len(X_tr)),
            "n_features": int(X_tr.shape[1]),
            "feat_s": round(feat_s, 2),
            "fit_s": round(fit_s, 2),
            "total_s": round(time.perf_counter() - t0, 2),
        }
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"EXP003 full refit DONE in {meta['total_s']:.1f}s (fit={fit_s:.1f}s)")

    elif args.model == "exp_b":
        out_dir = ROOT / "artifacts" / "exp018_full"
        out_dir.mkdir(parents=True, exist_ok=True)
        mb = json.loads(EXP018B_METRICS.read_text(encoding="utf-8"))
        trees = int(mb["tree_count"])  # 454
        lr = float(mb["learning_rate"])  # 0.1199510023

        t_f = time.perf_counter()
        X_tr, X_te, cat_cols, audit = build_exp018_features(train_df, test_df, players, venues, n_folds=5, seed=SEED)
        feat_s = time.perf_counter() - t_f
        assert X_te is not None
        assert list(X_tr.columns) == list(X_te.columns)
        assert not (set(EXCLUDE_COLS) & set(X_tr.columns))

        print(f"Refitting EXP_B_OOF_COND full 2022-2025: rows={len(X_tr)}, feats={X_tr.shape[1]}, trees={trees}, lr={lr:.6f}")
        tr_pool = Pool(X_tr, y_train, cat_features=cat_cols)
        te_pool = Pool(X_te, cat_features=cat_cols)
        cb = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            iterations=trees,
            learning_rate=lr,
            max_ctr_complexity=1,
            one_hot_max_size=16,
            random_seed=SEED,
            task_type="CPU",
            thread_count=-1,
            train_dir=str(out_dir / "catboost_info"),
            verbose=100,
        )
        t_fit = time.perf_counter()
        cb.fit(tr_pool)
        fit_s = time.perf_counter() - t_fit
        assert list(cb.classes_) == classes

        probs = cb.predict_proba(te_pool)
        cb.save_model(str(out_dir / "model.cbm"))
        save_test_probs(out_dir, test_df, probs, classes)
        meta = {
            "model": "EXP_B_OOF_COND_full_2022_2025",
            "trees": trees,
            "learning_rate": lr,
            "n_train": int(len(X_tr)),
            "n_features": int(X_tr.shape[1]),
            "feat_s": round(feat_s, 2),
            "fit_s": round(fit_s, 2),
            "total_s": round(time.perf_counter() - t0, 2),
            "oof_audit": audit,
        }
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"EXP_B full refit DONE in {meta['total_s']:.1f}s (fit={fit_s:.1f}s)")


if __name__ == "__main__":
    main()

