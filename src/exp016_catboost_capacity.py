"""EXP016: Controlled CatBoost capacity and regularization optimization (25-minute hard budget)."""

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

from src.exp014_distribution_shift import weighted_macro_f1
from src.exp014_phase3_prototype import estimate_source_to_target_weights
from src.features import EXCLUDE_COLS, TARGET_COL, build_features, load_reference_tables
from src.train_exp005 import paired_match_bootstrap_ci

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP005_DIR = ROOT / "artifacts" / "exp005"
EXP007_DIR = ROOT / "artifacts" / "exp007"
EXP008_DIR = ROOT / "artifacts" / "exp008"
EXP010_DIR = ROOT / "artifacts" / "exp010"
EXP011_DIR = ROOT / "artifacts" / "exp011"
EXP016_DIR = ROOT / "artifacts" / "exp016"

SEED = 42
TRAIN_SEASONS = (2022, 2023, 2024)
VAL_SEASON = 2025
TOTAL_BUDGET_S = 1500.0  # 25 minutes hard wall-clock budget


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))


class BudgetTrajectoryCallback:
    """Monitor checkpoint losses, enforce 25-min wall clock, and stop unpromising trajectories early."""

    def __init__(
        self,
        name: str,
        t_global_start: float,
        cutoff_elapsed_s: float,
        exp005_val_ll: float,
        check_unpromising: bool = True,
        min_iters_before_gate: int = 750,
    ) -> None:
        self.name = name
        self.t_global_start = t_global_start
        self.t_fit_start = time.perf_counter()
        self.cutoff_elapsed_s = cutoff_elapsed_s
        self.exp005_val_ll = exp005_val_ll
        self.check_unpromising = check_unpromising
        self.min_iters_before_gate = min_iters_before_gate
        self.checkpoints: list[dict[str, float]] = []
        self.stop_reason = "completed_or_early_stop"

    def after_iteration(self, info) -> bool:
        it = int(info.iteration)
        tr_ll = float(info.metrics["learn"]["MultiClass"][-1])
        va_ll = None
        if "validation" in info.metrics and "MultiClass" in info.metrics["validation"]:
            va_ll = float(info.metrics["validation"]["MultiClass"][-1])

        elapsed_global = time.perf_counter() - self.t_global_start
        elapsed_fit = time.perf_counter() - self.t_fit_start

        if it == 1 or it % 50 == 0:
            rec = {
                "iter": it,
                "train_ll": round(tr_ll, 6),
                "val_ll": round(va_ll, 6) if va_ll is not None else None,
                "elapsed_fit_s": round(elapsed_fit, 1),
            }
            self.checkpoints.append(rec)
            va_str = f"{va_ll:.6f}" if va_ll is not None else "N/A"
            print(
                f"  [{self.name}] iter={it:4d} | tr={tr_ll:.6f} | va={va_str} | "
                f"fit={elapsed_fit:6.1f}s | total={elapsed_global:6.1f}s",
                flush=True,
            )

        if elapsed_global >= self.cutoff_elapsed_s:
            self.stop_reason = f"budget_cutoff_at_iter_{it}"
            print(f"  [{self.name}] Budget guard reached at iter={it} ({elapsed_global:.1f}s)", flush=True)
            return False

        # Early trajectory gate: at iter >= 750 (effective lr*iter >= 37.5, matching EXP005 peak 39.5),
        # stop if validation loss is strictly worse than EXP005 (1.313623) and flattening (<0.0005 gain over 100 trees)
        if (
            self.check_unpromising
            and va_ll is not None
            and it >= self.min_iters_before_gate
            and it % 50 == 0
            and len(self.checkpoints) >= 3
        ):
            best_va = min(c["val_ll"] for c in self.checkpoints if c["val_ll"] is not None)
            prev_100 = [c["val_ll"] for c in self.checkpoints if c["iter"] == it - 100 and c["val_ll"] is not None]
            if prev_100 and best_va > self.exp005_val_ll + 0.0002 and (prev_100[0] - va_ll) < 0.0005:
                self.stop_reason = f"unpromising_trajectory_at_iter_{it}"
                print(
                    f"  [{self.name}] Early trajectory gate triggered at iter={it}: "
                    f"best_va={best_va:.6f} > EXP005 ({self.exp005_val_ll:.6f}), 100-iter delta={prev_100[0] - va_ll:.6f}",
                    flush=True,
                )
                return False

        return True


def evaluate_probs_full(
    name: str,
    probs: np.ndarray,
    y_val: np.ndarray,
    m_val: np.ndarray,
    eval_mask: np.ndarray,
    test_weights: np.ndarray,
    classes: list[str],
    m002: np.ndarray,
    m011: np.ndarray,
    base_cb5_preds_002: np.ndarray,
    base_cb5_preds_011: np.ndarray,
    p_lr2: np.ndarray,
    p_nn: np.ndarray,
    p_sub002: np.ndarray,
) -> dict[str, object]:
    p = probs / probs.sum(axis=1, keepdims=True)
    pred_arg = np.array([classes[i] for i in np.argmax(p, axis=1)])
    pred_002 = np.array([classes[i] for i in np.argmax(p * m002[None, :], axis=1)])
    pred_011 = np.array([classes[i] for i in np.argmax(p * m011[None, :], axis=1)])

    rep_002 = classification_report(y_val, pred_002, labels=classes, output_dict=True, zero_division=0)
    rep_011 = classification_report(y_val, pred_011, labels=classes, output_dict=True, zero_division=0)

    b_vs_cb5_002 = paired_match_bootstrap_ci(m_val, y_val, base_cb5_preds_002, pred_002, classes)
    b_vs_cb5_011 = paired_match_bootstrap_ci(m_val, y_val, base_cb5_preds_011, pred_011, classes)

    # Ensemble compatibility with SUB002 (replace EXP005 in 70/20/10 blend, and 50/50 split with EXP005)
    p_sub_002_pred = np.array([classes[i] for i in np.argmax(p_sub002 * m002[None, :], axis=1)])
    p_sub_011_pred = np.array([classes[i] for i in np.argmax(p_sub002 * m011[None, :], axis=1)])

    p_rep_blend = 0.70 * p + 0.20 * p_lr2 + 0.10 * p_nn
    p_rep_blend /= p_rep_blend.sum(axis=1, keepdims=True)
    rep_b_002 = np.array([classes[i] for i in np.argmax(p_rep_blend * m002[None, :], axis=1)])
    rep_b_011 = np.array([classes[i] for i in np.argmax(p_rep_blend * m011[None, :], axis=1)])

    b_ens_002 = paired_match_bootstrap_ci(m_val, y_val, p_sub_002_pred, rep_b_002, classes)
    b_ens_011 = paired_match_bootstrap_ci(m_val, y_val, p_sub_011_pred, rep_b_011, classes)

    return {
        "model": name,
        "full_logloss": float(log_loss(y_val, p, labels=classes)),
        "dev_eval_logloss": float(log_loss(y_val[eval_mask], p[eval_mask], labels=classes)),
        "test_weighted_logloss": float(log_loss(y_val, p, labels=classes, sample_weight=test_weights)),
        "argmax_f1": macro_f1(y_val, pred_arg, classes),
        "exp002_f1": macro_f1(y_val, pred_002, classes),
        "exp002_eval_f1": macro_f1(y_val[eval_mask], pred_002[eval_mask], classes),
        "exp002_test_w_f1": weighted_macro_f1(y_val, pred_002, classes, test_weights),
        "exp011_f1": macro_f1(y_val, pred_011, classes),
        "exp011_eval_f1": macro_f1(y_val[eval_mask], pred_011[eval_mask], classes),
        "exp011_test_w_f1": weighted_macro_f1(y_val, pred_011, classes, test_weights),
        "exp011_acc": float(accuracy_score(y_val, pred_011)),
        "per_class_f1_002": {c: float(rep_002[c]["f1-score"]) for c in classes},
        "per_class_f1_011": {c: float(rep_011[c]["f1-score"]) for c in classes},
        "bootstrap_vs_exp005": {"exp002": b_vs_cb5_002, "exp011": b_vs_cb5_011},
        "blend_replace_exp005": {
            "logloss": float(log_loss(y_val, p_rep_blend, labels=classes)),
            "test_w_logloss": float(log_loss(y_val, p_rep_blend, labels=classes, sample_weight=test_weights)),
            "exp002_f1": macro_f1(y_val, rep_b_002, classes),
            "exp011_f1": macro_f1(y_val, rep_b_011, classes),
            "exp011_test_w_f1": weighted_macro_f1(y_val, rep_b_011, classes, test_weights),
            "bootstrap_002_vs_sub002": b_ens_002,
            "bootstrap_011_vs_sub002": b_ens_011,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    EXP016_DIR.mkdir(parents=True, exist_ok=True)

    # Pre-training computational cost estimate based on EXP005/SUB002 observed rates
    print("=== 0. Pre-Training Computational Cost Estimate (25-min = 1,500s Budget) ===")
    print("  EXP005 observed rate (192k x 95, depth=6): 380 trees in 648.6s (~1.71s/tree).")
    print("  Config A (depth=6, lr=0.05, l2=10, max=1200): ~650-900 trees => est. ~18-25 min.")
    print("  Config B (depth=7, lr=0.05, l2=10, max=1200): ~2.5-3.0s/tree => est. ~30-45 min (high budget risk).")
    print("  2024 Retrospective (128k x 95, depth=6): ~1.20s/tree => ~750 trees est. ~15 min.")
    print("  Plan: Run Config A first under 1,500s budget; checkpoint via callback & ntree_end; prioritize 2024 if A improves meaningfully.\n")

    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    raw_test = pd.read_csv(DATA_DIR / "test.csv")
    players, venues = load_reference_tables(DATA_DIR)

    train_df = raw_train[raw_train["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    val_df = raw_train[raw_train["season"] == VAL_SEASON].reset_index(drop=True)

    t_feat = time.perf_counter()
    X_tr, cat_cols = build_features(
        train_df, players, venues, include_player_history=True, history_df=train_df, include_sequence_features=True
    )
    X_va, _ = build_features(
        val_df, players, venues, include_player_history=True, history_df=train_df, include_sequence_features=True
    )
    feat_s = time.perf_counter() - t_feat
    assert not (set(EXCLUDE_COLS) & set(X_tr.columns))

    y_tr = train_df[TARGET_COL].to_numpy()
    y_va = val_df[TARGET_COL].to_numpy()
    m_va = val_df["match_id"].to_numpy()

    rule_002 = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    rule_011 = json.loads((EXP011_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    classes: list[str] = rule_002["classes"]
    pcols = [f"prob_{c}" for c in classes]
    m002 = np.array([float(rule_002["multipliers"][c]) for c in classes], dtype=np.float64)
    m011 = np.array([float(rule_011["multipliers"][c]) for c in classes], dtype=np.float64)

    # Load EXP002 split + EXP005, EXP007, EXP008 saved probabilities
    df2 = pd.read_csv(EXP002_DIR / "val_adjusted_preds.csv")
    df5 = pd.read_csv(EXP005_DIR / "val_probs.csv")
    df7 = pd.read_csv(EXP007_DIR / "val_probs_lr.csv")
    df8 = pd.read_csv(EXP008_DIR / "val_probs_nn.csv")
    assert (df5["id"].to_numpy() == val_df["id"].to_numpy()).all()
    eval_mask = (df2["split"] == "eval").to_numpy()

    p5 = df5[pcols].to_numpy(dtype=np.float64)
    p7 = df7[[f"lr2_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    p7 = p7 / p7.sum(axis=1, keepdims=True)
    p8 = df8[pcols].to_numpy(dtype=np.float64)
    p_sub002 = 0.70 * p5 + 0.20 * p7 + 0.10 * p8
    p_sub002 = p_sub002 / p_sub002.sum(axis=1, keepdims=True)

    exp005_ll = float(log_loss(y_va, p5, labels=classes))
    exp005_pred_002 = np.array([classes[i] for i in np.argmax(p5 * m002[None, :], axis=1)])
    exp005_pred_011 = np.array([classes[i] for i in np.argmax(p5 * m011[None, :], axis=1)])

    # Test-like validation weights (EXP014 protocol)
    w_test25, auc25, ess25 = estimate_source_to_target_weights(val_df, raw_test, players, venues)
    print(f"2025->test weights computed: AUC={auc25:.4f}, ESS={ess25:.2f}% | feat_s={feat_s:.2f}s")

    exp005_eval = evaluate_probs_full(
        "EXP005_Control",
        p5, y_va, m_va, eval_mask, w_test25, classes, m002, m011,
        exp005_pred_002, exp005_pred_011, p7, p8, p_sub002,
    )
    print(
        f"EXP005 Control -> LL={exp005_eval['full_logloss']:.6f} | EXP002_F1={exp005_eval['exp002_f1']:.6f} | "
        f"EXP011_F1={exp005_eval['exp011_f1']:.6f} | testW_011={exp005_eval['exp011_test_w_f1']:.6f} | "
        f"SUB002_011={exp005_eval['blend_replace_exp005']['exp011_f1']:.6f}"
    )

    tr_pool = Pool(X_tr, y_tr, cat_features=cat_cols)
    va_pool = Pool(X_va, y_va, cat_features=cat_cols)

    # === 1. Train Config A (depth=6, learning_rate=0.05, l2_leaf_reg=10) ===
    print("\n=== 1. Training Config A (depth=6, lr=0.05, l2_leaf_reg=10, max_iter=1200, es=60) ===")
    cb_a_log = BudgetTrajectoryCallback(
        "Config_A_2025", t0, cutoff_elapsed_s=TOTAL_BUDGET_S - 180.0, exp005_val_ll=exp005_ll, check_unpromising=True, min_iters_before_gate=750
    )
    model_a = CatBoostClassifier(
        loss_function="MultiClass",
        eval_metric="MultiClass",
        iterations=1200,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=10,
        early_stopping_rounds=60,
        max_ctr_complexity=1,
        one_hot_max_size=16,
        random_seed=SEED,
        task_type="CPU",
        thread_count=-1,
        train_dir=str(EXP016_DIR / "cb_a_info"),
        verbose=False,
    )
    t_a = time.perf_counter()
    model_a.fit(tr_pool, eval_set=va_pool, use_best_model=True, callbacks=[cb_a_log])
    fit_a_s = time.perf_counter() - t_a
    assert list(model_a.classes_) == classes

    best_iter_a = int(model_a.get_best_iteration())
    tree_cnt_a = int(model_a.tree_count_)
    print(
        f"Config A finished in {fit_a_s:.1f}s | stop_reason={cb_a_log.stop_reason} | "
        f"best_iter={best_iter_a} | tree_count={tree_cnt_a}"
    )

    model_a.save_model(str(EXP016_DIR / "model_a.cbm"))
    probs_a = model_a.predict_proba(va_pool)
    eval_a = evaluate_probs_full(
        "Config_A", probs_a, y_va, m_va, eval_mask, w_test25, classes, m002, m011,
        exp005_pred_002, exp005_pred_011, p7, p8, p_sub002,
    )

    # Checkpoint learning curve (LogLoss & Macro-F1 at tree counts [200, 400, ..., tree_cnt_a])
    ckpt_rows = []
    ckpt_iters = [k for k in range(200, tree_cnt_a, 200)] + [tree_cnt_a]
    for k in ckpt_iters:
        pk = model_a.predict_proba(va_pool, ntree_start=0, ntree_end=k)
        pk /= pk.sum(axis=1, keepdims=True)
        pr002 = np.array([classes[i] for i in np.argmax(pk * m002[None, :], axis=1)])
        pr011 = np.array([classes[i] for i in np.argmax(pk * m011[None, :], axis=1)])
        ckpt_rows.append(
            {
                "trees": int(k),
                "val_logloss": float(log_loss(y_va, pk, labels=classes)),
                "exp002_f1": macro_f1(y_va, pr002, classes),
                "exp011_f1": macro_f1(y_va, pr011, classes),
                "exp011_test_w_f1": weighted_macro_f1(y_va, pr011, classes, w_test25),
            }
        )
    print("\n=== Config A Checkpoint Evaluation Curve (2025) ===")
    print(pd.DataFrame(ckpt_rows).round(6).to_string(index=False))

    # Save Config A probabilities
    out_a = val_df[["id", "match_id", "season", "label"]].copy()
    for j, c in enumerate(classes):
        out_a[f"prob_{c}"] = probs_a[:, j]
    out_a.to_csv(EXP016_DIR / "val25_probs_a.csv", index=False)

    print("\n=== Config A vs EXP005 Control (2025) ===")
    print(
        f"  Config_A -> LL={eval_a['full_logloss']:.6f} (dLL={eval_a['full_logloss']-exp005_ll:+.6f}) | "
        f"EXP002_F1={eval_a['exp002_f1']:.6f} (d={eval_a['exp002_f1']-exp005_eval['exp002_f1']:+.6f}) | "
        f"EXP011_F1={eval_a['exp011_f1']:.6f} (d={eval_a['exp011_f1']-exp005_eval['exp011_f1']:+.6f}) | "
        f"testW_011={eval_a['exp011_test_w_f1']:.6f}"
    )
    print(
        f"  Blend (70% A + 20% LR + 10% NN) -> LL={eval_a['blend_replace_exp005']['logloss']:.6f} | "
        f"EXP011_F1={eval_a['blend_replace_exp005']['exp011_f1']:.6f} (vs SUB002_011={exp005_eval['blend_replace_exp005']['exp011_f1']:.6f})"
    )

    # Gate decision: remaining budget & meaningful improvement check
    rem_s = TOTAL_BUDGET_S - (time.perf_counter() - t0)
    a_meaningful = (eval_a["full_logloss"] <= exp005_ll - 0.0020) or (eval_a["exp011_f1"] >= exp005_eval["exp011_f1"] + 0.0020)

    retro_2024_res = None
    eval_b = None
    ckpt_b_rows = []
    cb_b_log = None
    cb_24_log = None

    if a_meaningful and rem_s >= 300.0:
        # Prioritize retrospective 2024 confirmation (2022-2023 -> 2024) using Config A fixed tree count
        print(f"\n=== 2. Retrospective 2024 Confirmation for Config A (rem_budget={rem_s:.1f}s, trees={tree_cnt_a}) ===")
        tr23_df = raw_train[raw_train["season"] <= 2023].reset_index(drop=True)
        va24_df = raw_train[raw_train["season"] == 2024].reset_index(drop=True)
        X23, _ = build_features(tr23_df, players, venues, include_player_history=True, history_df=tr23_df, include_sequence_features=True)
        X24, _ = build_features(va24_df, players, venues, include_player_history=True, history_df=tr23_df, include_sequence_features=True)
        y23 = tr23_df[TARGET_COL].to_numpy()
        y24 = va24_df[TARGET_COL].to_numpy()
        m24 = va24_df["match_id"].to_numpy()

        df24_p = pd.read_csv(EXP010_DIR / "val24_probs.csv")
        assert (df24_p["id"].to_numpy() == va24_df["id"].to_numpy()).all()
        p24_cb5 = df24_p[[f"EXP005_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
        p24_lr2 = df24_p[[f"LR_Nonlinear_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
        p24_nn = df24_p[[f"EXP008_NN_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
        p24_sub = df24_p[[f"Blend_70_05_20_LR_10_NN_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
        p24_sub = p24_sub / p24_sub.sum(axis=1, keepdims=True)

        w_test24, _, _ = estimate_source_to_target_weights(va24_df, raw_test, players, venues)
        p24_5_002 = np.array([classes[i] for i in np.argmax(p24_cb5 * m002[None, :], axis=1)])
        p24_5_011 = np.array([classes[i] for i in np.argmax(p24_cb5 * m011[None, :], axis=1)])

        cb_24_log = BudgetTrajectoryCallback(
            "Config_A_2024", t0, cutoff_elapsed_s=TOTAL_BUDGET_S - 90.0, exp005_val_ll=float(log_loss(y24, p24_cb5, labels=classes)), check_unpromising=False
        )
        m24_a = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            iterations=tree_cnt_a,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=10,
            max_ctr_complexity=1,
            one_hot_max_size=16,
            random_seed=SEED,
            task_type="CPU",
            thread_count=-1,
            train_dir=str(EXP016_DIR / "cb_a24_info"),
            verbose=False,
        )
        m24_a.fit(Pool(X23, y23, cat_features=cat_cols), callbacks=[cb_24_log])
        probs24_a = m24_a.predict_proba(Pool(X24, cat_features=cat_cols))
        out24 = va24_df[["id", "match_id", "season", "label"]].copy()
        for j, c in enumerate(classes):
            out24[f"prob_{c}"] = probs24_a[:, j]
        out24.to_csv(EXP016_DIR / "val24_probs_a.csv", index=False)

        eval24_mask = np.ones(len(y24), dtype=bool)
        eval24_5 = evaluate_probs_full("EXP005_2024", p24_cb5, y24, m24, eval24_mask, w_test24, classes, m002, m011, p24_5_002, p24_5_011, p24_lr2, p24_nn, p24_sub)
        eval24_a = evaluate_probs_full("Config_A_2024", probs24_a, y24, m24, eval24_mask, w_test24, classes, m002, m011, p24_5_002, p24_5_011, p24_lr2, p24_nn, p24_sub)
        retro_2024_res = {"exp005": eval24_5, "config_a": eval24_a, "actual_trees": int(m24_a.tree_count_)}
        print(
            f"  2024 Config_A ({m24_a.tree_count_} trees) -> LL={eval24_a['full_logloss']:.6f} (vs EXP005 {eval24_5['full_logloss']:.6f}) | "
            f"EXP011_F1={eval24_a['exp011_f1']:.6f} (vs {eval24_5['exp011_f1']:.6f}) | "
            f"Blend_011={eval24_a['blend_replace_exp005']['exp011_f1']:.6f} (vs SUB002 {eval24_5['blend_replace_exp005']['exp011_f1']:.6f})"
        )

    elif rem_s >= 300.0:
        # Config A did not improve meaningfully; test Config B within remaining budget
        print(f"\n=== 2. Training Config B (depth=7, lr=0.05, l2=10) within remaining budget ({rem_s:.1f}s) ===")
        cb_b_log = BudgetTrajectoryCallback(
            "Config_B_2025", t0, cutoff_elapsed_s=TOTAL_BUDGET_S - 90.0, exp005_val_ll=exp005_ll, check_unpromising=True, min_iters_before_gate=600
        )
        model_b = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            iterations=1200,
            learning_rate=0.05,
            depth=7,
            l2_leaf_reg=10,
            early_stopping_rounds=60,
            max_ctr_complexity=1,
            one_hot_max_size=16,
            random_seed=SEED,
            task_type="CPU",
            thread_count=-1,
            train_dir=str(EXP016_DIR / "cb_b_info"),
            verbose=False,
        )
        model_b.fit(tr_pool, eval_set=va_pool, use_best_model=True, callbacks=[cb_b_log])
        model_b.save_model(str(EXP016_DIR / "model_b.cbm"))
        probs_b = model_b.predict_proba(va_pool)
        eval_b = evaluate_probs_full(
            "Config_B", probs_b, y_va, m_va, eval_mask, w_test25, classes, m002, m011,
            exp005_pred_002, exp005_pred_011, p7, p8, p_sub002,
        )
        print(
            f"  Config_B (trees={model_b.tree_count_}, reason={cb_b_log.stop_reason}) -> "
            f"LL={eval_b['full_logloss']:.6f} | EXP002_F1={eval_b['exp002_f1']:.6f} | EXP011_F1={eval_b['exp011_f1']:.6f}"
        )
    else:
        print(f"\n=== 2. Remaining budget ({rem_s:.1f}s < 300s) insufficient for 2024 confirmation or Config B; stopping cleanly ===")

    payload = {
        "experiment": "EXP016",
        "seed": SEED,
        "total_budget_s": TOTAL_BUDGET_S,
        "cost_estimate_notes": "EXP005 ~1.71s/tree on 192k rows; Config A est ~18-25 min; Config B est ~30-45 min",
        "exp005_control": exp005_eval,
        "config_a": {
            "params": {"depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 10, "max_iterations": 1200, "early_stopping_rounds": 60},
            "best_iter": best_iter_a,
            "tree_count": tree_cnt_a,
            "fit_seconds": round(fit_a_s, 2),
            "stop_reason": cb_a_log.stop_reason,
            "trajectory": cb_a_log.checkpoints,
            "checkpoint_metrics": ckpt_rows,
            "eval_2025": eval_a,
        },
        "config_a_2024_retro": retro_2024_res,
        "config_b_2025": eval_b,
        "config_b_stop_reason": cb_b_log.stop_reason if cb_b_log else "not_run_budget_or_prioritized_2024",
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (EXP016_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved EXP016 artifacts to {EXP016_DIR} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
