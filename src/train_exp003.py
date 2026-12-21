"""EXP003: CatBoost with leakage-safe historical batter/bowler outcome profiles."""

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
EXP001_DIR = ROOT / "artifacts" / "exp001"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP003_DIR = ROOT / "artifacts" / "exp003"
SEED = 42
TRAIN_SEASONS = (2022, 2023, 2024)
VAL_SEASON = 2025
SAMPLE_SEEDS = list(range(20))


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))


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
    EXP003_DIR.mkdir(parents=True, exist_ok=True)

    full_train = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    players, venues = load_reference_tables(DATA_DIR)

    train_df = full_train[full_train["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    val_df = full_train[full_train["season"] == VAL_SEASON].reset_index(drop=True)

    # Strictly use train_df (2022-2024) as history_df so 2025 labels are never accessible
    t_feat = time.perf_counter()
    X_train, cat_cols = build_features(
        train_df, players, venues, include_player_history=True, history_df=train_df
    )
    X_val, _ = build_features(
        val_df, players, venues, include_player_history=True, history_df=train_df
    )
    X_test, _ = build_features(
        test_df, players, venues, include_player_history=True, history_df=full_train
    )
    feat_time = time.perf_counter() - t_feat

    y_train = train_df[TARGET_COL].to_numpy()
    y_val = val_df[TARGET_COL].to_numpy()

    # Leakage & integrity verification
    assert list(X_train.columns) == list(X_val.columns) == list(X_test.columns)
    assert not (set(EXCLUDE_COLS) & set(X_train.columns))
    assert len(set(train_df["match_id"]) & set(val_df["match_id"])) == 0
    assert (X_train.loc[train_df["season"] == 2022, "batter_hist_n"] == 0).all()
    assert (X_train.loc[train_df["season"] == 2022, "bowler_hist_n"] == 0).all()

    bat_pcols = [f"batter_hist_prob_{c}" for c in OUTCOME_CLASSES]
    bowl_pcols = [f"bowler_hist_prob_{c}" for c in OUTCOME_CLASSES]
    assert np.allclose(X_train[bat_pcols].sum(axis=1), 1.0)
    assert np.allclose(X_train[bowl_pcols].sum(axis=1), 1.0)
    assert np.allclose(X_val[bat_pcols].sum(axis=1), 1.0)
    assert np.allclose(X_val[bowl_pcols].sum(axis=1), 1.0)

    print(
        f"EXP003 Features: {X_train.shape[1]} total ({len(cat_cols)} cat) | "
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
        train_dir=str(EXP003_DIR / "catboost_info"),
        verbose=100,
    )

    t_fit = time.perf_counter()
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    fit_time = time.perf_counter() - t_fit

    classes = list(model.classes_)
    val_probs = model.predict_proba(val_pool)

    # Load frozen EXP002 decision rule & baseline EXP001/EXP002 validation predictions
    rule = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    assert classes == rule["classes"], f"Class order mismatch: {classes} vs {rule['classes']}"
    multipliers = np.array([float(rule["multipliers"][c]) for c in classes], dtype=float)

    exp002_df = pd.read_csv(EXP002_DIR / "val_adjusted_preds.csv")
    assert (exp002_df["id"].to_numpy() == val_df["id"].to_numpy()).all()
    exp001_probs_df = pd.read_csv(EXP001_DIR / "val_probs.csv")
    assert (exp001_probs_df["id"].to_numpy() == val_df["id"].to_numpy()).all()

    prob_cols = [f"prob_{c}" for c in classes]
    base_probs = exp001_probs_df[prob_cols].to_numpy(dtype=float)
    base_argmax = exp001_probs_df["pred_label"].to_numpy()
    base_adj = exp002_df["pred_adjusted"].to_numpy()
    eval_mask = (exp002_df["split"] == "eval").to_numpy()

    exp3_argmax = np.array([classes[i] for i in np.argmax(val_probs, axis=1)])
    exp3_adj = np.array([classes[i] for i in np.argmax(val_probs * multipliers[None, :], axis=1)])

    # Overall comparisons (Full 2025 and untouched EXP002 eval subset)
    base_ll = float(log_loss(y_val, base_probs, labels=classes))
    exp3_ll = float(log_loss(y_val, val_probs, labels=classes))
    base_ll_eval = float(log_loss(y_val[eval_mask], base_probs[eval_mask], labels=classes))
    exp3_ll_eval = float(log_loss(y_val[eval_mask], val_probs[eval_mask], labels=classes))

    summary_rows = [
        {
            "model_rule": "EXP001_argmax",
            "full_macro_f1": macro_f1(y_val, base_argmax, classes),
            "full_acc": float(accuracy_score(y_val, base_argmax)),
            "full_logloss": base_ll,
            "eval_macro_f1": macro_f1(y_val[eval_mask], base_argmax[eval_mask], classes),
            "eval_logloss": base_ll_eval,
        },
        {
            "model_rule": "EXP003_argmax",
            "full_macro_f1": macro_f1(y_val, exp3_argmax, classes),
            "full_acc": float(accuracy_score(y_val, exp3_argmax)),
            "full_logloss": exp3_ll,
            "eval_macro_f1": macro_f1(y_val[eval_mask], exp3_argmax[eval_mask], classes),
            "eval_logloss": exp3_ll_eval,
        },
        {
            "model_rule": "EXP001+EXP002_rule",
            "full_macro_f1": macro_f1(y_val, base_adj, classes),
            "full_acc": float(accuracy_score(y_val, base_adj)),
            "full_logloss": base_ll,
            "eval_macro_f1": macro_f1(y_val[eval_mask], base_adj[eval_mask], classes),
            "eval_logloss": base_ll_eval,
        },
        {
            "model_rule": "EXP003+EXP002_rule",
            "full_macro_f1": macro_f1(y_val, exp3_adj, classes),
            "full_acc": float(accuracy_score(y_val, exp3_adj)),
            "full_logloss": exp3_ll,
            "eval_macro_f1": macro_f1(y_val[eval_mask], exp3_adj[eval_mask], classes),
            "eval_logloss": exp3_ll_eval,
        },
    ]

    print("\n=== Comparison on Identical 2025 Validation Rows ===")
    print(pd.DataFrame(summary_rows).round(6).to_string(index=False))

    # Per-class F1 comparison with frozen EXP002 rule
    rep_base_adj = classification_report(
        y_val, base_adj, labels=classes, output_dict=True, zero_division=0
    )
    rep_exp3_adj = classification_report(
        y_val, exp3_adj, labels=classes, output_dict=True, zero_division=0
    )
    per_class_rows = []
    for c in classes:
        per_class_rows.append(
            {
                "class": c,
                "support": int(rep_exp3_adj[c]["support"]),
                "base_adj_f1": rep_base_adj[c]["f1-score"],
                "exp3_adj_prec": rep_exp3_adj[c]["precision"],
                "exp3_adj_rec": rep_exp3_adj[c]["recall"],
                "exp3_adj_f1": rep_exp3_adj[c]["f1-score"],
                "delta_f1": rep_exp3_adj[c]["f1-score"] - rep_base_adj[c]["f1-score"],
            }
        )
    print("\n=== Per-Class Performance (Full 2025, Frozen EXP002 Rule) ===")
    print(pd.DataFrame(per_class_rows).round(4).to_string(index=False))

    # Unseen-player performance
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
        ("eval_unseen_any_player", eval_mask & unseen_any),
    ]:
        f_b = macro_f1(y_val[smask], base_adj[smask], classes)
        f_3 = macro_f1(y_val[smask], exp3_adj[smask], classes)
        ll_b = float(log_loss(y_val[smask], base_probs[smask], labels=classes))
        ll_3 = float(log_loss(y_val[smask], val_probs[smask], labels=classes))
        unseen_rows.append(
            {
                "subset": sname,
                "N": int(smask.sum()),
                "base_adj_f1": f_b,
                "exp3_adj_f1": f_3,
                "delta_f1": f_3 - f_b,
                "base_ll": ll_b,
                "exp3_ll": ll_3,
                "delta_ll": ll_3 - ll_b,
            }
        )
    print("\n=== Unseen-Player Subsets (Frozen EXP002 Rule) ===")
    print(pd.DataFrame(unseen_rows).round(6).to_string(index=False))

    # 20-seed match-sampling stability
    m_full = val_df["match_id"].to_numpy()
    m_eval = val_df.loc[eval_mask, "match_id"].to_numpy()
    stab_base_full = twenty_seed_eval(m_full, y_val, base_adj, classes)
    stab_exp3_full = twenty_seed_eval(m_full, y_val, exp3_adj, classes)
    stab_base_eval = twenty_seed_eval(m_eval, y_val[eval_mask], base_adj[eval_mask], classes)
    stab_exp3_eval = twenty_seed_eval(m_eval, y_val[eval_mask], exp3_adj[eval_mask], classes)

    print("\n=== 20-Seed Match-Sampling Stability (Frozen EXP002 Rule) ===")
    print(
        f"Full 2025  (N=1150): EXP001+002={stab_base_full['mean']:.6f} (std={stab_base_full['std']:.6f}) | "
        f"EXP003+002={stab_exp3_full['mean']:.6f} (std={stab_exp3_full['std']:.6f})"
    )
    print(
        f"Eval Split (N=575) : EXP001+002={stab_base_eval['mean']:.6f} (std={stab_base_eval['std']:.6f}) | "
        f"EXP003+002={stab_exp3_eval['mean']:.6f} (std={stab_exp3_eval['std']:.6f})"
    )

    importances = model.get_feature_importance(train_pool, type="PredictionValuesChange")
    fi_df = (
        pd.DataFrame({"feature": X_train.columns, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    print("\n=== Top 25 Feature Importances (EXP003) ===")
    print(fi_df.head(25).round(4).to_string(index=False))

    # Save artifacts
    model_path = EXP003_DIR / "model.cbm"
    model.save_model(str(model_path))

    val_out = pd.DataFrame(
        {
            "id": val_df["id"].to_numpy(),
            "match_id": val_df["match_id"].to_numpy(),
            "season": val_df["season"].to_numpy(),
            "label": y_val,
            "pred_argmax": exp3_argmax,
            "pred_exp002_rule": exp3_adj,
            **{f"prob_{c}": val_probs[:, i] for i, c in enumerate(classes)},
        }
    )
    val_out.to_csv(EXP003_DIR / "val_probs.csv", index=False)

    total_time = time.perf_counter() - t0
    metrics_payload = {
        "experiment": "EXP003",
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
        "learning_rate": float(model.get_all_params()["learning_rate"]),
        "summary_comparison": summary_rows,
        "per_class_exp002_rule": per_class_rows,
        "unseen_player_subsets": unseen_rows,
        "twenty_seed_stability": {
            "base_full_2025": stab_base_full,
            "exp3_full_2025": stab_exp3_full,
            "base_eval_split": stab_base_eval,
            "exp3_eval_split": stab_exp3_eval,
        },
        "feature_importance": fi_df.to_dict(orient="records"),
        "runtime_seconds": {
            "feature_engineering": round(feat_time, 2),
            "model_fit": round(fit_time, 2),
            "total": round(total_time, 2),
        },
    }
    (EXP003_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\nRuntime: feat={feat_time:.2f}s | fit={fit_time:.2f}s | total={total_time:.2f}s")
    print(f"Saved EXP003 artifacts to {EXP003_DIR}")


if __name__ == "__main__":
    main()
