"""EXP018 runner: Controlled Experiment A (max_ctr_complexity=2), B (OOF conditional profiles), and C (combine/blend)."""

from __future__ import annotations

import argparse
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

from src.exp014_distribution_shift import weighted_macro_f1
from src.exp014_phase3_prototype import estimate_source_to_target_weights
from src.exp018_features import CONDITIONAL_SPECS, build_exp018_features
from src.features import EXCLUDE_COLS, OUTCOME_CLASSES, TARGET_COL, build_features, load_reference_tables
from src.train_exp005 import paired_match_bootstrap_ci

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP005_DIR = ROOT / "artifacts" / "exp005"
EXP007_DIR = ROOT / "artifacts" / "exp007"
EXP008_DIR = ROOT / "artifacts" / "exp008"
EXP011_DIR = ROOT / "artifacts" / "exp011"
EXP018_DIR = ROOT / "artifacts" / "exp018"

SEED = 42
TRAIN_SEASONS = (2022, 2023, 2024)
VAL_SEASON = 2025


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))


def load_eval_context(raw_train: pd.DataFrame, raw_test: pd.DataFrame, players: pd.DataFrame, venues: pd.DataFrame) -> dict[str, object]:
    """Load frozen validation artifacts, rules, SUB002 baseline probs, and test-like weights."""
    train_df = raw_train[raw_train["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    val_df = raw_train[raw_train["season"] == VAL_SEASON].reset_index(drop=True)

    rule_002 = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    rule_011 = json.loads((EXP011_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    classes: list[str] = rule_002["classes"]
    assert classes == list(OUTCOME_CLASSES)
    pcols = [f"prob_{c}" for c in classes]
    m002 = np.array([float(rule_002["multipliers"][c]) for c in classes], dtype=np.float64)
    m011 = np.array([float(rule_011["multipliers"][c]) for c in classes], dtype=np.float64)

    df2 = pd.read_csv(EXP002_DIR / "val_adjusted_preds.csv")
    df5 = pd.read_csv(EXP005_DIR / "val_probs.csv")
    df7 = pd.read_csv(EXP007_DIR / "val_probs_lr.csv")
    df8 = pd.read_csv(EXP008_DIR / "val_probs_nn.csv")
    assert (df5["id"].to_numpy() == val_df["id"].to_numpy()).all()
    assert (df2["id"].to_numpy() == val_df["id"].to_numpy()).all()
    assert (df7["id"].to_numpy() == val_df["id"].to_numpy()).all()
    assert (df8["id"].to_numpy() == val_df["id"].to_numpy()).all()

    eval_mask = (df2["split"] == "eval").to_numpy()
    p5 = df5[pcols].to_numpy(dtype=np.float64, copy=True)
    p5 = p5 / p5.sum(axis=1, keepdims=True)
    p7 = df7[[f"lr2_prob_{c}" for c in classes]].to_numpy(dtype=np.float64, copy=True)
    p7 = p7 / p7.sum(axis=1, keepdims=True)
    p8 = df8[pcols].to_numpy(dtype=np.float64, copy=True)
    p8 = p8 / p8.sum(axis=1, keepdims=True)
    p_sub002 = 0.70 * p5 + 0.20 * p7 + 0.10 * p8
    p_sub002 = p_sub002 / p_sub002.sum(axis=1, keepdims=True)

    # Unseen player masks vs 2022-2024 training set
    seen_bat = set(train_df["batter_id"].unique())
    seen_bwl = set(train_df["bowler_id"].unique())
    seen_ns = set(train_df["non_striker_id"].unique())
    unseen_bat = ~val_df["batter_id"].isin(seen_bat).to_numpy()
    unseen_bwl = ~val_df["bowler_id"].isin(seen_bwl).to_numpy()
    unseen_any = (
        unseen_bat | unseen_bwl | (~val_df["non_striker_id"].isin(seen_ns).to_numpy())
    )

    w_test25, auc25, ess25 = estimate_source_to_target_weights(val_df, raw_test, players, venues)

    return {
        "train_df": train_df,
        "val_df": val_df,
        "y_tr": train_df[TARGET_COL].to_numpy(),
        "y_va": val_df[TARGET_COL].to_numpy(),
        "m_va": val_df["match_id"].to_numpy(),
        "classes": classes,
        "pcols": pcols,
        "m002": m002,
        "m011": m011,
        "eval_mask": eval_mask,
        "p5": p5,
        "p7": p7,
        "p8": p8,
        "p_sub002": p_sub002,
        "w_test25": w_test25,
        "test_w_auc": float(auc25),
        "test_w_ess": float(ess25),
        "unseen_masks": {
            "unseen_batter": unseen_bat,
            "unseen_bowler": unseen_bwl,
            "unseen_any": unseen_any,
        },
    }


def evaluate_probs(name: str, probs: np.ndarray, ctx: dict[str, object]) -> dict[str, object]:
    """Comprehensive standardized evaluation against EXP005 and SUB002."""
    classes: list[str] = ctx["classes"]  # type: ignore[assignment]
    y_va: np.ndarray = ctx["y_va"]  # type: ignore[assignment]
    m_va: np.ndarray = ctx["m_va"]  # type: ignore[assignment]
    eval_mask: np.ndarray = ctx["eval_mask"]  # type: ignore[assignment]
    w_test: np.ndarray = ctx["w_test25"]  # type: ignore[assignment]
    m002: np.ndarray = ctx["m002"]  # type: ignore[assignment]
    m011: np.ndarray = ctx["m011"]  # type: ignore[assignment]
    p5: np.ndarray = ctx["p5"]  # type: ignore[assignment]
    p7: np.ndarray = ctx["p7"]  # type: ignore[assignment]
    p8: np.ndarray = ctx["p8"]  # type: ignore[assignment]
    p_sub: np.ndarray = ctx["p_sub002"]  # type: ignore[assignment]
    unseen_masks: dict[str, np.ndarray] = ctx["unseen_masks"]  # type: ignore[assignment]

    p = np.asarray(probs, dtype=np.float64)
    p = p / p.sum(axis=1, keepdims=True)
    assert np.isfinite(p).all()

    pred_arg = np.array([classes[i] for i in np.argmax(p, axis=1)])
    pred_002 = np.array([classes[i] for i in np.argmax(p * m002[None, :], axis=1)])
    pred_011 = np.array([classes[i] for i in np.argmax(p * m011[None, :], axis=1)])

    p5_pred_002 = np.array([classes[i] for i in np.argmax(p5 * m002[None, :], axis=1)])
    p5_pred_011 = np.array([classes[i] for i in np.argmax(p5 * m011[None, :], axis=1)])
    sub_pred_002 = np.array([classes[i] for i in np.argmax(p_sub * m002[None, :], axis=1)])
    sub_pred_011 = np.array([classes[i] for i in np.argmax(p_sub * m011[None, :], axis=1)])

    rep_002 = classification_report(y_va, pred_002, labels=classes, output_dict=True, zero_division=0)
    rep_011 = classification_report(y_va, pred_011, labels=classes, output_dict=True, zero_division=0)
    rep_5_002 = classification_report(y_va, p5_pred_002, labels=classes, output_dict=True, zero_division=0)

    # Blend checks with SUB002 (replace EXP005 70/20/10, and 50/50 blend CB+EXP005 inside 70/20/10)
    p_rep = 0.70 * p + 0.20 * p7 + 0.10 * p8
    p_rep /= p_rep.sum(axis=1, keepdims=True)
    rep_pred_002 = np.array([classes[i] for i in np.argmax(p_rep * m002[None, :], axis=1)])
    rep_pred_011 = np.array([classes[i] for i in np.argmax(p_rep * m011[None, :], axis=1)])

    p_half = 0.35 * p + 0.35 * p5 + 0.20 * p7 + 0.10 * p8
    p_half /= p_half.sum(axis=1, keepdims=True)
    half_pred_002 = np.array([classes[i] for i in np.argmax(p_half * m002[None, :], axis=1)])
    half_pred_011 = np.array([classes[i] for i in np.argmax(p_half * m011[None, :], axis=1)])

    unseen_res = {}
    for uname, umask in unseen_masks.items():
        unseen_res[uname] = {
            "n": int(umask.sum()),
            "logloss": float(log_loss(y_va[umask], p[umask], labels=classes)),
            "exp002_f1": macro_f1(y_va[umask], pred_002[umask], classes),
            "exp005_logloss": float(log_loss(y_va[umask], p5[umask], labels=classes)),
            "exp005_exp002_f1": macro_f1(y_va[umask], p5_pred_002[umask], classes),
        }

    return {
        "model": name,
        "full_logloss": float(log_loss(y_va, p, labels=classes)),
        "dev_eval_logloss": float(log_loss(y_va[eval_mask], p[eval_mask], labels=classes)),
        "test_weighted_logloss": float(log_loss(y_va, p, labels=classes, sample_weight=w_test)),
        "argmax_f1": macro_f1(y_va, pred_arg, classes),
        "exp002_f1": macro_f1(y_va, pred_002, classes),
        "exp002_eval_f1": macro_f1(y_va[eval_mask], pred_002[eval_mask], classes),
        "exp002_test_w_f1": weighted_macro_f1(y_va, pred_002, classes, w_test),
        "exp002_acc": float(accuracy_score(y_va, pred_002)),
        "exp011_f1": macro_f1(y_va, pred_011, classes),
        "exp011_eval_f1": macro_f1(y_va[eval_mask], pred_011[eval_mask], classes),
        "exp011_test_w_f1": weighted_macro_f1(y_va, pred_011, classes, w_test),
        "per_class_f1_002": {c: float(rep_002[c]["f1-score"]) for c in classes},
        "per_class_delta_vs_exp005_002": {c: float(rep_002[c]["f1-score"] - rep_5_002[c]["f1-score"]) for c in classes},
        "per_class_f1_011": {c: float(rep_011[c]["f1-score"]) for c in classes},
        "unseen": unseen_res,
        "bootstrap_vs_exp005": {
            "exp002": paired_match_bootstrap_ci(m_va, y_va, p5_pred_002, pred_002, classes),
            "exp011": paired_match_bootstrap_ci(m_va, y_va, p5_pred_011, pred_011, classes),
        },
        "blend_replace_exp005": {
            "logloss": float(log_loss(y_va, p_rep, labels=classes)),
            "test_w_logloss": float(log_loss(y_va, p_rep, labels=classes, sample_weight=w_test)),
            "exp002_f1": macro_f1(y_va, rep_pred_002, classes),
            "exp011_f1": macro_f1(y_va, rep_pred_011, classes),
            "exp011_test_w_f1": weighted_macro_f1(y_va, rep_pred_011, classes, w_test),
            "bootstrap_002_vs_sub002": paired_match_bootstrap_ci(m_va, y_va, sub_pred_002, rep_pred_002, classes),
            "bootstrap_011_vs_sub002": paired_match_bootstrap_ci(m_va, y_va, sub_pred_011, rep_pred_011, classes),
        },
        "blend_half_plus_sub002": {
            "logloss": float(log_loss(y_va, p_half, labels=classes)),
            "test_w_logloss": float(log_loss(y_va, p_half, labels=classes, sample_weight=w_test)),
            "exp002_f1": macro_f1(y_va, half_pred_002, classes),
            "exp011_f1": macro_f1(y_va, half_pred_011, classes),
            "exp011_test_w_f1": weighted_macro_f1(y_va, half_pred_011, classes, w_test),
            "bootstrap_002_vs_sub002": paired_match_bootstrap_ci(m_va, y_va, sub_pred_002, half_pred_002, classes),
            "bootstrap_011_vs_sub002": paired_match_bootstrap_ci(m_va, y_va, sub_pred_011, half_pred_011, classes),
        },
    }


def train_and_save_catboost(
    stage_name: str,
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    cat_cols: list[str],
    ctx: dict[str, object],
    max_ctr_complexity: int,
    feat_time: float,
    extra_meta: dict[str, object] | None = None,
) -> dict[str, object]:
    """Train CatBoost with identical EXP005 hyperparameters except max_ctr_complexity & features."""
    out_dir = EXP018_DIR / stage_name.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    y_tr: np.ndarray = ctx["y_tr"]  # type: ignore[assignment]
    y_va: np.ndarray = ctx["y_va"]  # type: ignore[assignment]
    val_df: pd.DataFrame = ctx["val_df"]  # type: ignore[assignment]
    classes: list[str] = ctx["classes"]  # type: ignore[assignment]
    pcols: list[str] = ctx["pcols"]  # type: ignore[assignment]

    assert not (set(EXCLUDE_COLS) & set(X_tr.columns))
    assert list(X_tr.columns) == list(X_va.columns)

    tr_pool = Pool(X_tr, y_tr, cat_features=cat_cols)
    va_pool = Pool(X_va, y_va, cat_features=cat_cols)

    model = CatBoostClassifier(
        loss_function="MultiClass",
        eval_metric="MultiClass",
        iterations=1000,
        early_stopping_rounds=50,
        max_ctr_complexity=max_ctr_complexity,
        one_hot_max_size=16,
        random_seed=SEED,
        task_type="CPU",
        thread_count=-1,
        train_dir=str(out_dir / "catboost_info"),
        verbose=100,
    )

    t_fit = time.perf_counter()
    model.fit(tr_pool, eval_set=va_pool, use_best_model=True)
    fit_time = time.perf_counter() - t_fit
    assert list(model.classes_) == classes

    val_probs = model.predict_proba(va_pool)
    model.save_model(str(out_dir / "model.cbm"))

    prob_df = pd.DataFrame(val_probs, columns=pcols)
    prob_df.insert(0, "id", val_df["id"].values)
    prob_df.insert(1, "match_id", val_df["match_id"].values)
    prob_df.insert(2, "label", val_df["label"].values)
    prob_df.to_csv(out_dir / "val_probs.csv", index=False)

    res = evaluate_probs(stage_name, val_probs, ctx)
    fi = model.get_feature_importance(tr_pool)
    fi_df = (
        pd.DataFrame({"feature": list(X_tr.columns), "importance": fi})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    metrics = {
        "stage": stage_name,
        "seed": SEED,
        "n_train": int(len(X_tr)),
        "n_val": int(len(X_va)),
        "n_features": int(X_tr.shape[1]),
        "n_cat_features": int(len(cat_cols)),
        "max_ctr_complexity": int(max_ctr_complexity),
        "best_iteration": int(model.get_best_iteration()),
        "tree_count": int(model.tree_count_),
        "learning_rate": float(model.get_all_params().get("learning_rate", np.nan)),
        "runtime_seconds": {"feature_engineering": round(feat_time, 2), "model_fit": round(fit_time, 2)},
        "results": res,
        "top_25_features": fi_df.head(25).to_dict(orient="records"),
        "extra_meta": extra_meta or {},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(
        f"\n[{stage_name}] best_iter={metrics['best_iteration']} trees={metrics['tree_count']} "
        f"fit={fit_time:.1f}s | LL={res['full_logloss']:.6f} (testW={res['test_weighted_logloss']:.6f}) | "
        f"EXP002_F1={res['exp002_f1']:.6f} (eval={res['exp002_eval_f1']:.6f}, testW={res['exp002_test_w_f1']:.6f}) | "
        f"EXP011_F1={res['exp011_f1']:.6f} | SUB_rep_002={res['blend_replace_exp005']['exp002_f1']:.6f} | "
        f"SUB_rep_011={res['blend_replace_exp005']['exp011_f1']:.6f}"
    )
    print("  Per-class F1 (EXP002) & delta vs EXP005:")
    for c in classes:
        print(
            f"    {c:7s}: {res['per_class_f1_002'][c]:.4f} "
            f"({res['per_class_delta_vs_exp005_002'][c]:+.4f})"
        )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["A", "B", "C", "summary"], required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    EXP018_DIR.mkdir(parents=True, exist_ok=True)
    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    raw_test = pd.read_csv(DATA_DIR / "test.csv")
    players, venues = load_reference_tables(DATA_DIR)
    ctx = load_eval_context(raw_train, raw_test, players, venues)
    train_df: pd.DataFrame = ctx["train_df"]  # type: ignore[assignment]
    val_df: pd.DataFrame = ctx["val_df"]  # type: ignore[assignment]

    # Save control EXP005 metrics for reference
    ctrl_res = evaluate_probs("EXP005_Control", ctx["p5"], ctx)  # type: ignore[arg-type]
    print(
        f"[Control EXP005] LL={ctrl_res['full_logloss']:.6f} (testW={ctrl_res['test_weighted_logloss']:.6f}) | "
        f"EXP002_F1={ctrl_res['exp002_f1']:.6f} (eval={ctrl_res['exp002_eval_f1']:.6f}, testW={ctrl_res['exp002_test_w_f1']:.6f}) | "
        f"EXP011_F1={ctrl_res['exp011_f1']:.6f} | SUB002_002={ctrl_res['blend_replace_exp005']['exp002_f1']:.6f} | "
        f"SUB002_011={ctrl_res['blend_replace_exp005']['exp011_f1']:.6f}"
    )

    if args.stage == "A":
        t_feat = time.perf_counter()
        X_tr, cat_cols = build_features(
            train_df, players, venues, include_player_history=True, history_df=train_df, include_sequence_features=True
        )
        X_va, _ = build_features(
            val_df, players, venues, include_player_history=True, history_df=train_df, include_sequence_features=True
        )
        feat_s = time.perf_counter() - t_feat
        train_and_save_catboost("EXP_A_CTR2", X_tr, X_va, cat_cols, ctx, max_ctr_complexity=2, feat_time=feat_s)

    elif args.stage == "B":
        t_feat = time.perf_counter()
        X_tr, X_va, cat_cols, audit = build_exp018_features(train_df, val_df, players, venues, n_folds=5, seed=SEED)
        feat_s = time.perf_counter() - t_feat
        assert X_va is not None
        train_and_save_catboost(
            "EXP_B_OOF_COND",
            X_tr,
            X_va,
            cat_cols,
            ctx,
            max_ctr_complexity=1,
            feat_time=feat_s,
            extra_meta=audit,
        )

    elif args.stage == "C":
        # Combined CTR=2 + OOF conditional profiles, plus weighted blends across A, B, C, EXP005, LR2, NN
        t_feat = time.perf_counter()
        X_tr, X_va, cat_cols, audit = build_exp018_features(train_df, val_df, players, venues, n_folds=5, seed=SEED)
        feat_s = time.perf_counter() - t_feat
        assert X_va is not None
        train_and_save_catboost(
            "EXP_C_COMB_CTR2_COND",
            X_tr,
            X_va,
            cat_cols,
            ctx,
            max_ctr_complexity=2,
            feat_time=feat_s,
            extra_meta=audit,
        )

    elif args.stage == "summary":
        # Compare all saved stages + blends against EXP005 and SUB002
        pcols: list[str] = ctx["pcols"]  # type: ignore[assignment]
        rows = []
        probs_map: dict[str, np.ndarray] = {"EXP005": ctx["p5"]}  # type: ignore[dict-item]
        for sub_name, label in [
            ("exp_a_ctr2", "EXP_A_CTR2"),
            ("exp_b_oof_cond", "EXP_B_OOF_COND"),
            ("exp_c_comb_ctr2_cond", "EXP_C_COMB_CTR2_COND"),
        ]:
            pfile = EXP018_DIR / sub_name / "val_probs.csv"
            if pfile.exists():
                dfp = pd.read_csv(pfile)
                assert (dfp["id"].to_numpy() == val_df["id"].to_numpy()).all()
                probs_map[label] = dfp[pcols].to_numpy(dtype=np.float64)

        for k, pr in probs_map.items():
            r = evaluate_probs(k, pr, ctx)
            rows.append({
                "model": k,
                "full_LL": r["full_logloss"],
                "testW_LL": r["test_weighted_logloss"],
                "argmax_F1": r["argmax_f1"],
                "exp002_F1": r["exp002_f1"],
                "exp002_eval_F1": r["exp002_eval_f1"],
                "exp002_testW_F1": r["exp002_test_w_f1"],
                "exp011_F1": r["exp011_f1"],
                "blend70_002_F1": r["blend_replace_exp005"]["exp002_f1"],
                "blend70_011_F1": r["blend_replace_exp005"]["exp011_f1"],
                "blend70_LL": r["blend_replace_exp005"]["logloss"],
            })
        if "EXP_A_CTR2" in probs_map and "EXP_B_OOF_COND" in probs_map:
            p_ab = 0.5 * probs_map["EXP_A_CTR2"] + 0.5 * probs_map["EXP_B_OOF_COND"]
            r_ab = evaluate_probs("Blend_50A_50B", p_ab, ctx)
            rows.append({
                "model": "Blend_50A_50B",
                "full_LL": r_ab["full_logloss"],
                "testW_LL": r_ab["test_weighted_logloss"],
                "argmax_F1": r_ab["argmax_f1"],
                "exp002_F1": r_ab["exp002_f1"],
                "exp002_eval_F1": r_ab["exp002_eval_f1"],
                "exp002_testW_F1": r_ab["exp002_test_w_f1"],
                "exp011_F1": r_ab["exp011_f1"],
                "blend70_002_F1": r_ab["blend_replace_exp005"]["exp002_f1"],
                "blend70_011_F1": r_ab["blend_replace_exp005"]["exp011_f1"],
                "blend70_LL": r_ab["blend_replace_exp005"]["logloss"],
            })
        print(pd.DataFrame(rows).round(6).to_string(index=False))

    print(f"\nStage {args.stage} elapsed: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
