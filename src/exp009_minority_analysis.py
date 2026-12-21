"""EXP009: Targeted minority-class error analysis (double & extra) + binary specialists."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import TARGET_COL, build_features, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP006_DIR = ROOT / "artifacts" / "exp006"
EXP007_DIR = ROOT / "artifacts" / "exp007"
EXP008_DIR = ROOT / "artifacts" / "exp008"
EXP009_DIR = ROOT / "artifacts" / "exp009"

SEED = 42
TRAIN_SEASONS = (2022, 2023, 2024)
VAL_SEASON = 2025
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


def calibration_bins(y_bin: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Quantile calibration summary for binary probability predictions."""
    q = pd.qcut(p, q=n_bins, duplicates="drop")
    tmp = pd.DataFrame({"y": y_bin, "p": p, "bin": q})
    out = tmp.groupby("bin", observed=True).agg(
        N=("y", "count"),
        mean_pred=("p", "mean"),
        actual_rate=("y", "mean"),
    )
    out["gap_pp"] = (out["actual_rate"] - out["mean_pred"]) * 100.0
    out["mean_pred%"] = out["mean_pred"] * 100.0
    out["actual%"] = out["actual_rate"] * 100.0
    return out[["N", "mean_pred%", "actual%", "gap_pp"]].round(3)


def main() -> None:
    t0 = time.perf_counter()
    EXP009_DIR.mkdir(parents=True, exist_ok=True)

    rule = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    classes: list[str] = rule["classes"]
    prob_cols = [f"prob_{c}" for c in classes]
    multipliers = np.array([float(rule["multipliers"][c]) for c in classes], dtype=float)

    full_train = pd.read_csv(DATA_DIR / "train.csv")
    players, venues = load_reference_tables(DATA_DIR)
    train_df = full_train[full_train["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    val_df = full_train[full_train["season"] == VAL_SEASON].reset_index(drop=True)

    df2 = pd.read_csv(EXP002_DIR / "val_adjusted_preds.csv")
    df6 = pd.read_csv(EXP006_DIR / "val_probs_ens_01_03_05.csv")
    df7 = pd.read_csv(EXP007_DIR / "val_probs_lr.csv")
    df8 = pd.read_csv(EXP008_DIR / "val_probs_nn.csv")

    for name, d in [("EXP002", df2), ("EXP006", df6), ("EXP007", df7), ("EXP008", df8)]:
        assert (d["id"].to_numpy() == val_df["id"].to_numpy()).all(), f"ID mismatch in {name}"
        assert (d["label"].to_numpy() == val_df["label"].to_numpy()).all(), f"label mismatch in {name}"

    p_exp6 = df6[prob_cols].to_numpy(dtype=float)
    p_lr2 = df7[[f"lr2_prob_{c}" for c in classes]].to_numpy(dtype=float)
    p_lr2 = p_lr2 / p_lr2.sum(axis=1, keepdims=True)
    p_nn = df8[prob_cols].to_numpy(dtype=float)

    # Strongest EXP008 ensemble: 0.70*EXP006 + 0.20*LR_NL + 0.10*NN
    p_ens8 = 0.70 * p_exp6 + 0.20 * p_lr2 + 0.10 * p_nn
    p_ens8 = p_ens8 / p_ens8.sum(axis=1, keepdims=True)

    y_val = val_df["label"].to_numpy()
    m_full = val_df["match_id"].to_numpy()
    eval_mask = (df2["split"] == "eval").to_numpy()
    m_eval = m_full[eval_mask]

    pred_ens8_arg = np.array([classes[i] for i in np.argmax(p_ens8, axis=1)])
    pred_ens8_adj = np.array([classes[i] for i in np.argmax(p_ens8 * multipliers[None, :], axis=1)])

    print("=== 1. EXP008 Strongest Ensemble Baseline (EXP6_70_LR2_20_NN_10) ===")
    print(
        f"Full 2025: EXP002 Macro-F1={macro_f1(y_val, pred_ens8_adj, classes):.6f} | "
        f"argmax F1={macro_f1(y_val, pred_ens8_arg, classes):.6f} | "
        f"LogLoss={log_loss(y_val, p_ens8, labels=classes):.6f} | "
        f"DevEval F1={macro_f1(y_val[eval_mask], pred_ens8_adj[eval_mask], classes):.6f}"
    )

    # Build 95-feature matrix for diagnostics & lightweight specialists
    X_train, cat_cols = build_features(
        train_df, players, venues, include_player_history=True, history_df=train_df, include_sequence_features=True
    )
    X_val, _ = build_features(
        val_df, players, venues, include_player_history=True, history_df=train_df, include_sequence_features=True
    )

    diag = X_val.copy()
    diag["label"] = y_val
    diag["pred_arg"] = pred_ens8_arg
    diag["pred_adj"] = pred_ens8_adj
    for i, c in enumerate(classes):
        diag[f"p_{c}"] = p_ens8[:, i]

    # === 2. Double & Extra: TP vs FN vs FP ===
    print("\n=== 2. TP vs FN vs FP Profiles (Frozen EXP002 Rule) ===")
    prof_cols = [
        "p_double", "p_single", "p_dot", "p_extra",
        "batter_balls", "required_run_rate", "over", "ball", "dew",
        "boundary_m", "this_over_len", "this_over_extra_streak",
        "batter_hist_prob_double", "bowler_hist_prob_extra",
    ]
    for target_cls in ("double", "extra"):
        tp = diag[(diag["label"] == target_cls) & (diag["pred_adj"] == target_cls)]
        fn = diag[(diag["label"] == target_cls) & (diag["pred_adj"] != target_cls)]
        fp = diag[(diag["label"] != target_cls) & (diag["pred_adj"] == target_cls)]
        print(f"\n--- {target_cls.upper()} (TP={len(tp)}, FN={len(fn)}, FP={len(fp)}) ---")
        prof = pd.DataFrame({
            "TP_mean": tp[prof_cols].mean(),
            "FN_mean": fn[prof_cols].mean(),
            "FP_mean": fp[prof_cols].mean(),
        }).round(4)
        print(prof.to_string())
        print("  FN predicted as:", fn["pred_adj"].value_counts().to_dict())
        print("  FP true labels :", fp["label"].value_counts().to_dict())

    # === 3. Double vs Single Confusion Deep Dive ===
    print("\n=== 3. DOUBLE vs SINGLE Confusion Breakdown ===")
    dbl = diag[diag["label"] == "double"]
    sgl = diag[diag["label"] == "single"]
    print("True double (N=4111) argmax preds:", dbl["pred_arg"].value_counts().to_dict())
    print("True double (N=4111) EXP002 preds:", dbl["pred_adj"].value_counts().to_dict())
    ds_mask = np.isin(y_val, ["double", "single"])
    y_ds = (y_val[ds_mask] == "double").astype(int)
    p_d_given_ds = p_ens8[ds_mask, classes.index("double")] / (
        p_ens8[ds_mask, classes.index("double")] + p_ens8[ds_mask, classes.index("single")]
    )
    print(
        f"Double vs Single separability (N={ds_mask.sum()}, double%={y_ds.mean()*100:.2f}%): "
        f"ROC-AUC={roc_auc_score(y_ds, p_d_given_ds):.4f}, PR-AUC={average_precision_score(y_ds, p_d_given_ds):.4f}"
    )

    # === 4. High-Probability Feature Combinations (2025 & 2022-2024 consistency) ===
    print("\n=== 4. Feature Combinations Where double / extra Are Unusually Probable ===")
    tr_diag = X_train.copy()
    tr_diag["label"] = train_df["label"].to_numpy()

    def slice_report(cond_name: str, cond_tr, cond_va, cls_name: str) -> None:
        r_tr = (tr_diag.loc[cond_tr, "label"] == cls_name).mean() * 100
        r_va = (diag.loc[cond_va, "label"] == cls_name).mean() * 100
        p_va = diag.loc[cond_va, f"p_{cls_name}"].mean() * 100
        print(
            f"  [{cls_name:6s}] {cond_name:42s}: "
            f"22-24={r_tr:5.2f}% (N={int(cond_tr.sum()):5d}) | "
            f"2025={r_va:5.2f}% (N={int(cond_va.sum()):5d}) | pred={p_va:5.2f}%"
        )

    for cond_name, c_tr, c_va in [
        ("Overall baseline", pd.Series(True, index=tr_diag.index), pd.Series(True, index=diag.index)),
        ("prev_ball=='2' & field=='wide_line_field'", (tr_diag["prev_ball"]=="2")&(tr_diag["field_plan"]=="wide_line_field"), (diag["prev_ball"]=="2")&(diag["field_plan"]=="wide_line_field")),
        ("prev_ball=='2' & pitch!='slow'", (tr_diag["prev_ball"]=="2")&(tr_diag["pitch"]!="slow"), (diag["prev_ball"]=="2")&(diag["pitch"]!="slow")),
        ("prev_ball=='2' & ball==1", (tr_diag["prev_ball"]=="2")&(tr_diag["ball"]==1), (diag["prev_ball"]=="2")&(diag["ball"]==1)),
        ("pitch=='flat' & field=='wide_line' & bb>=6", (tr_diag["pitch"]=="flat")&(tr_diag["field_plan"]=="wide_line_field")&(tr_diag["batter_balls"]>=6), (diag["pitch"]=="flat")&(diag["field_plan"]=="wide_line_field")&(diag["batter_balls"]>=6)),
        ("boundary_m>=70 & prev_ball=='2'", (tr_diag["boundary_m"]>=70)&(tr_diag["prev_ball"]=="2"), (diag["boundary_m"]>=70)&(diag["prev_ball"]=="2")),
        ("pitch=='slow' & wickets>=7", (tr_diag["pitch"]=="slow")&(tr_diag["wickets"]>=7), (diag["pitch"]=="slow")&(diag["wickets"]>=7)),
    ]:
        slice_report(cond_name, c_tr, c_va, "double")

    for cond_name, c_tr, c_va in [
        ("Overall baseline", pd.Series(True, index=tr_diag.index), pd.Series(True, index=diag.index)),
        ("this_over_extra_streak >= 3", tr_diag["this_over_extra_streak"]>=3, diag["this_over_extra_streak"]>=3),
        ("prev=='wd' & dew==1", (tr_diag["prev_ball"]=="wd")&(tr_diag["dew"]==1), (diag["prev_ball"]=="wd")&(diag["dew"]==1)),
        ("prev=='wd' & field=='wide_line_field'", (tr_diag["prev_ball"]=="wd")&(tr_diag["field_plan"]=="wide_line_field"), (diag["prev_ball"]=="wd")&(diag["field_plan"]=="wide_line_field")),
        ("dew==1 & field=='wide_line_field'", (tr_diag["dew"]==1)&(tr_diag["field_plan"]=="wide_line_field"), (diag["dew"]==1)&(diag["field_plan"]=="wide_line_field")),
        ("dew==1 & spin", (tr_diag["dew"]==1)&(tr_diag["bowler_bowl_style"].isin(["off_spin","leg_spin","left_arm_spin"])), (diag["dew"]==1)&(diag["bowler_bowl_style"].isin(["off_spin","leg_spin","left_arm_spin"]))),
        ("bowler_hist_prob_extra >= 0.08 & prev=='wd'", (tr_diag["bowler_hist_prob_extra"]>=0.08)&(tr_diag["prev_ball"]=="wd"), (diag["bowler_hist_prob_extra"]>=0.08)&(diag["prev_ball"]=="wd")),
    ]:
        slice_report(cond_name, c_tr, c_va, "extra")

    # === 5. Calibration & Precision-Recall Curves ===
    print("\n=== 5. Calibration & Precision-Recall Analysis (EXP008 Ensemble) ===")
    cal_summary = {}
    for cls_name in ("double", "extra"):
        yb = (y_val == cls_name).astype(int)
        pc = p_ens8[:, classes.index(cls_name)]
        pr_auc = float(average_precision_score(yb, pc))
        roc_auc = float(roc_auc_score(yb, pc))
        brier = float(brier_score_loss(yb, pc))
        prec, rec, thr = precision_recall_curve(yb, pc)
        f1s = np.where((prec + rec) > 0, 2 * prec * rec / (prec + rec), 0.0)
        best_idx = int(np.argmax(f1s))
        best_f1 = float(f1s[best_idx])
        best_thr = float(thr[min(best_idx, len(thr) - 1)])

        # Precision at target recall levels
        p_at_r = {}
        for r_tgt in (0.10, 0.20, 0.30, 0.50):
            mask_r = rec >= r_tgt
            p_at_r[f"P@R={int(r_tgt*100)}%"] = float(np.max(prec[mask_r])) if mask_r.any() else 0.0

        cb = calibration_bins(yb, pc, n_bins=10)
        ece = float((cb["N"] / len(yb) * np.abs(cb["gap_pp"])).sum())
        cal_summary[cls_name] = {
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "brier": brier,
            "ece_pp": ece,
            "max_binary_f1": best_f1,
            "best_thr": best_thr,
            **p_at_r,
        }
        print(f"\n--- {cls_name.upper()} PR-AUC={pr_auc:.4f}, ROC-AUC={roc_auc:.4f}, Brier={brier:.4f}, ECE={ece:.3f} pp, MaxBinaryF1={best_f1:.4f} (@thr={best_thr:.4f}) ---")
        print("  " + ", ".join(f"{k}={v:.4f}" for k, v in p_at_r.items()))
        print(cb.to_string())

    # === 6. Lightweight Binary Specialist Classifiers (< 5 min) ===
    print("\n=== 6. Lightweight Binary Specialist Classifiers (LightGBM) ===")
    t_sp = time.perf_counter()
    X_tr_lgb = X_train.copy()
    X_va_lgb = X_val.copy()
    num_cols_lgb = [c for c in X_tr_lgb.columns if c not in cat_cols]
    for c in num_cols_lgb:
        X_tr_lgb[c] = X_tr_lgb[c].astype(np.float32)
        X_va_lgb[c] = X_va_lgb[c].astype(np.float32)
    for c in cat_cols:
        uniq = sorted(X_tr_lgb[c].astype(str).unique())
        mapping = {v: i for i, v in enumerate(uniq)}
        X_tr_lgb[c] = X_tr_lgb[c].astype(str).map(mapping).fillna(-1).astype(np.int32)
        X_va_lgb[c] = X_va_lgb[c].astype(str).map(mapping).fillna(-1).astype(np.int32)

    lgb_kw = dict(
        n_estimators=250,
        learning_rate=0.06,
        num_leaves=31,
        subsample_for_bin=100000,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )

    # Specialist 1: double one-vs-rest
    y_tr_dbl = (train_df["label"].to_numpy() == "double").astype(int)
    sp_dbl = LGBMClassifier(**lgb_kw)
    sp_dbl.fit(X_tr_lgb, y_tr_dbl, categorical_feature=cat_cols)
    p_sp_dbl = sp_dbl.predict_proba(X_va_lgb)[:, 1]

    # Specialist 2: extra one-vs-rest
    y_tr_ext = (train_df["label"].to_numpy() == "extra").astype(int)
    sp_ext = LGBMClassifier(**lgb_kw)
    sp_ext.fit(X_tr_lgb, y_tr_ext, categorical_feature=cat_cols)
    p_sp_ext = sp_ext.predict_proba(X_va_lgb)[:, 1]

    # Specialist 3: double vs single conditional classifier
    ds_tr_mask = np.isin(train_df["label"].to_numpy(), ["double", "single"])
    y_tr_ds = (train_df.loc[ds_tr_mask, "label"].to_numpy() == "double").astype(int)
    sp_ds = LGBMClassifier(**lgb_kw)
    sp_ds.fit(X_tr_lgb.loc[ds_tr_mask], y_tr_ds, categorical_feature=cat_cols)
    p_sp_d_given_ds = sp_ds.predict_proba(X_va_lgb)[:, 1]

    # Convert conditional P(double | double or single) to marginal P(double) via P_ens8(double or single)
    idx_d = classes.index("double")
    idx_s = classes.index("single")
    idx_e = classes.index("extra")
    p_ens_ds_sum = p_ens8[:, idx_d] + p_ens8[:, idx_s]
    p_cond_dbl_marginal = p_ens_ds_sum * p_sp_d_given_ds

    sp_time = time.perf_counter() - t_sp
    print(f"Trained 3 LightGBM specialists in {sp_time:.2f}s")

    # Binary complementarity metrics
    yb_d = (y_val == "double").astype(int)
    yb_e = (y_val == "extra").astype(int)
    print(
        f"  DOUBLE PR-AUC: EXP008={average_precision_score(yb_d, p_ens8[:, idx_d]):.4f} | "
        f"LGB_OvR={average_precision_score(yb_d, p_sp_dbl):.4f} | "
        f"LGB_CondDS={average_precision_score(yb_d, p_cond_dbl_marginal):.4f} | "
        f"Blend(80/20 OvR)={average_precision_score(yb_d, 0.8*p_ens8[:, idx_d] + 0.2*p_sp_dbl):.4f} | "
        f"Blend(80/20 CondDS)={average_precision_score(yb_d, 0.8*p_ens8[:, idx_d] + 0.2*p_cond_dbl_marginal):.4f}"
    )
    print(
        f"  EXTRA  PR-AUC: EXP008={average_precision_score(yb_e, p_ens8[:, idx_e]):.4f} | "
        f"LGB_OvR={average_precision_score(yb_e, p_sp_ext):.4f} | "
        f"Blend(80/20 OvR)={average_precision_score(yb_e, 0.8*p_ens8[:, idx_e] + 0.2*p_sp_ext):.4f}"
    )

    # Test injecting specialist probabilities into 7-class simplex + frozen EXP002 rule
    spec_configs = {}
    for w in (0.15, 0.30):
        # A: blend extra OvR
        pA = p_ens8.copy()
        pA[:, idx_e] = (1 - w) * p_ens8[:, idx_e] + w * p_sp_ext
        pA /= pA.sum(axis=1, keepdims=True)
        spec_configs[f"Spec_Extra_w{int(w*100)}"] = pA

        # B: blend double OvR
        pB = p_ens8.copy()
        pB[:, idx_d] = (1 - w) * p_ens8[:, idx_d] + w * p_sp_dbl
        pB /= pB.sum(axis=1, keepdims=True)
        spec_configs[f"Spec_DoubleOvR_w{int(w*100)}"] = pB

        # C: split P_ens(double+single) using conditional double-vs-single specialist
        pC = p_ens8.copy()
        pC[:, idx_d] = (1 - w) * p_ens8[:, idx_d] + w * p_cond_dbl_marginal
        pC[:, idx_s] = (1 - w) * p_ens8[:, idx_s] + w * (p_ens_ds_sum * (1.0 - p_sp_d_given_ds))
        pC /= pC.sum(axis=1, keepdims=True)
        spec_configs[f"Spec_CondDS_w{int(w*100)}"] = pC

        # D: combine Extra OvR + CondDS
        pD = pC.copy()
        pD[:, idx_e] = (1 - w) * p_ens8[:, idx_e] + w * p_sp_ext
        pD /= pD.sum(axis=1, keepdims=True)
        spec_configs[f"Spec_Both_w{int(w*100)}"] = pD

    spec_rows = []
    boot_rows = []
    for sname, p_s in spec_configs.items():
        pred_s = np.array([classes[i] for i in np.argmax(p_s * multipliers[None, :], axis=1)])
        rep_s = classification_report(y_val, pred_s, labels=classes, output_dict=True, zero_division=0)
        f1_full = macro_f1(y_val, pred_s, classes)
        f1_eval = macro_f1(y_val[eval_mask], pred_s[eval_mask], classes)
        ll_full = float(log_loss(y_val, p_s, labels=classes))
        b_full = paired_match_bootstrap_ci(m_full, y_val, pred_ens8_adj, pred_s, classes)
        b_eval = paired_match_bootstrap_ci(
            m_eval, y_val[eval_mask], pred_ens8_adj[eval_mask], pred_s[eval_mask], classes
        )
        spec_rows.append(
            {
                "config": sname,
                "full_f1": f1_full,
                "dev_eval_f1": f1_eval,
                "full_ll": ll_full,
                "double_f1": rep_s["double"]["f1-score"],
                "extra_f1": rep_s["extra"]["f1-score"],
                "single_f1": rep_s["single"]["f1-score"],
                "delta_full_f1": b_full["observed_delta"],
                "ci95_full": f"[{b_full['ci95_low']:+.6f}, {b_full['ci95_high']:+.6f}]",
                "P(>0)_full": b_full["prob_positive"],
                "delta_eval_f1": b_eval["observed_delta"],
            }
        )
        boot_rows.append({"config": sname, "full": b_full, "eval": b_eval})

    print("\n=== 7. Specialist Integration vs EXP008 Ensemble (Frozen EXP002 Rule) ===")
    print(pd.DataFrame(spec_rows).round(6).to_string(index=False))

    total_time = time.perf_counter() - t0
    payload = {
        "experiment": "EXP009",
        "seed": SEED,
        "base_ensemble": "EXP6_70_LR2_20_NN_10",
        "base_full_macro_f1": macro_f1(y_val, pred_ens8_adj, classes),
        "base_dev_eval_macro_f1": macro_f1(y_val[eval_mask], pred_ens8_adj[eval_mask], classes),
        "base_full_logloss": float(log_loss(y_val, p_ens8, labels=classes)),
        "calibration_and_pr": cal_summary,
        "specialist_comparison": spec_rows,
        "specialist_bootstrap": boot_rows,
        "runtime_seconds": {"specialists": round(sp_time, 2), "total": round(total_time, 2)},
    }
    (EXP009_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nTotal runtime: {total_time:.2f}s | Saved EXP009 metrics to {EXP009_DIR}")


if __name__ == "__main__":
    main()
