"""EXP021: Final Adaptive Macro-F1 Decision Policy (Phase A systematic corrections + Phase B context-dependent Macro-F1 + Phase C selection)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import classification_report, log_loss
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exp011_decision_rule import macro_f1_idx, paired_match_bootstrap_ci
from src.exp014_distribution_shift import weighted_macro_f1
from src.exp014_phase3_prototype import estimate_source_to_target_weights
from src.features import OUTCOME_CLASSES, build_features, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP001_DIR = ROOT / "artifacts" / "exp001"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP003_DIR = ROOT / "artifacts" / "exp003"
EXP005_DIR = ROOT / "artifacts" / "exp005"
EXP007_DIR = ROOT / "artifacts" / "exp007"
EXP008_DIR = ROOT / "artifacts" / "exp008"
EXP010_DIR = ROOT / "artifacts" / "exp010"
EXP011_DIR = ROOT / "artifacts" / "exp011"
EXP018_DIR = ROOT / "artifacts" / "exp018"
EXP020_DIR = ROOT / "artifacts" / "exp020"
EXP021_DIR = ROOT / "artifacts" / "exp021"
FINAL_OPT_DIR = ROOT / "artifacts" / "final_opt"

SEED = 42


def norm_p(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64, copy=True), 1e-12, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def build_phase_a_matrix(raw_df: pd.DataFrame, X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Pre-delivery indicators for empirically verified residual patterns (accounting for overlap jointly)."""
    is_inn2 = (raw_df["innings"].to_numpy() == 2).astype(float)
    rrr = np.where(is_inn2 == 1, np.clip(X["required_run_rate"].fillna(12.0).to_numpy(dtype=float), -10.0, 60.0), 12.0)
    runs_req = np.where(is_inn2 == 1, X["runs_required"].fillna(99.0).to_numpy(dtype=float), 99.0)

    to_ex = X["this_over_extras"].to_numpy(dtype=float)
    st = X["this_over_extra_streak"].to_numpy(dtype=float)
    dew = raw_df["dew"].fillna(0).to_numpy(dtype=float)
    bb = raw_df["batter_balls"].to_numpy(dtype=float)
    tow = X["this_over_wickets"].to_numpy(dtype=float)
    bw = raw_df["bowler_wickets"].to_numpy(dtype=float)
    last_tok = X["this_over_last"].astype(str).to_numpy()
    to_3s = X["this_over_threes"].to_numpy(dtype=float)

    feats = {
        "rrr_le6": ((is_inn2 == 1) & (rrr <= 6.0)).astype(float),
        "runs_req_eq1": ((is_inn2 == 1) & (runs_req == 1.0)).astype(float),
        "runs_req_le0": ((is_inn2 == 1) & (runs_req <= 0.0)).astype(float),
        "ex1_st0": ((to_ex == 1) & (st == 0)).astype(float),
        "ex1_st0_dew": (((to_ex == 1) & (st == 0)) * dew).astype(float),
        "ex2_st0": ((to_ex == 2) & (st == 0)).astype(float),
        "ex4p_st1": ((to_ex >= 4) & (st > 0)).astype(float),
        "prev_3_last": (last_tok == "3").astype(float),
        "to_threes_gt0": (to_3s > 0).astype(float),
        "bb_le2_tow2p_bw2p": ((bb <= 2) & (tow >= 2) & (bw >= 2)).astype(float),
        "bb_ge3_tow1_bw2p": ((bb >= 3) & (tow == 1) & (bw >= 2)).astype(float),
        "bb_1_2_tow0": ((bb >= 1) & (bb <= 2) & (tow == 0)).astype(float),
    }
    names = list(feats.keys())
    mat = np.column_stack([feats[k] for k in names]).astype(np.float64)
    return mat, names


def fit_offset_mlr_no_intercept(
    probs_base: np.ndarray,
    Z: np.ndarray,
    y_idx: np.ndarray,
    l2_total: float = 1500.0,
) -> np.ndarray:
    """Fit zero-intercept regularized log-odds adjustment: corrected_logits = log(p) + Z @ W."""
    logits = np.log(np.clip(probs_base, 1e-12, 1.0))
    N, K = logits.shape
    M = Z.shape[1]

    def obj(w_flat: np.ndarray) -> tuple[float, np.ndarray]:
        W = w_flat.reshape(M, K)
        L = logits + Z @ W
        L -= L.max(axis=1, keepdims=True)
        eL = np.exp(L)
        p = eL / eL.sum(axis=1, keepdims=True)
        nll = -float(np.log(np.clip(p[np.arange(N), y_idx], 1e-12, 1.0)).mean())
        reg = 0.5 * (l2_total / N) * float(np.sum(W ** 2))
        Y_oh = np.zeros_like(p)
        Y_oh[np.arange(N), y_idx] = 1.0
        g_L = (p - Y_oh) / float(N)
        g_W = Z.T @ g_L + (l2_total / N) * W
        return nll + reg, g_W.ravel()

    res = minimize(obj, np.zeros(M * K, dtype=np.float64), jac=True, method="L-BFGS-B")
    return res.x.reshape(M, K)


def apply_offset_mlr(probs_base: np.ndarray, Z: np.ndarray, W: np.ndarray) -> np.ndarray:
    L = np.log(np.clip(probs_base, 1e-12, 1.0)) + Z @ W
    L -= L.max(axis=1, keepdims=True)
    eL = np.exp(L)
    return norm_p(eL / eL.sum(axis=1, keepdims=True))


def build_regimes(raw_df: pd.DataFrame, X: pd.DataFrame, unseen_any: np.ndarray) -> dict[str, np.ndarray]:
    """Define binary context regime masks (0=baseline/other, 1=target context)."""
    is_inn2 = (raw_df["innings"].to_numpy() == 2)
    rrr = np.where(is_inn2, X["required_run_rate"].fillna(12.0).to_numpy(dtype=float), 12.0)
    bb = raw_df["batter_balls"].to_numpy(dtype=float)
    to_ex = X["this_over_extras"].to_numpy(dtype=float)
    tow = X["this_over_wickets"].to_numpy(dtype=float)
    bw = raw_df["bowler_wickets"].to_numpy(dtype=float)
    return {
        "bat_new_le2": (bb <= 2),
        "rrr_easy_le6": (is_inn2 & (rrr <= 6.0)),
        "unseen_any": unseen_any,
        "ex_or_wkt_pressure": ((to_ex >= 1) | (tow >= 1) | (bw >= 2)),
    }


def optimize_context_delta_global(
    probs: np.ndarray,
    y_idx: np.ndarray,
    regime_mask: np.ndarray,
    a_base: np.ndarray,
    b_base: np.ndarray,
    reg_delta: float = 0.015,
) -> np.ndarray:
    """Coordinate ascent on regime-specific log-multiplier shift d_c optimizing GLOBAL 7-class Macro-F1."""
    K = probs.shape[1]
    d = np.zeros(K, dtype=np.float64)
    base_scores = probs * a_base[None, :] - b_base[None, :]
    rm = regime_mask

    def eval_global_obj(dv: np.ndarray) -> float:
        scores = base_scores.copy()
        mult_r = np.exp(dv)
        scores[rm] = probs[rm] * (a_base * mult_r)[None, :] - b_base[None, :]
        f1 = macro_f1_idx(y_idx, np.argmax(scores, axis=1), K)
        return f1 - reg_delta * float(np.sum(dv ** 2))

    best = eval_global_obj(d)
    for step in [0.08, 0.04, 0.02]:
        for c in range(K):
            for sgn in (-1.0, 1.0):
                cand = d.copy()
                cand[c] = float(np.clip(d[c] + sgn * step, -0.25, 0.25))
                v = eval_global_obj(cand)
                if v > best + 1e-7:
                    best = v
                    d = cand
    return d


def apply_context_delta(
    probs: np.ndarray,
    regime_mask: np.ndarray,
    a_base: np.ndarray,
    b_base: np.ndarray,
    d: np.ndarray,
) -> np.ndarray:
    scores = probs * a_base[None, :] - b_base[None, :]
    mult_r = np.exp(d)
    scores[regime_mask] = probs[regime_mask] * (a_base * mult_r)[None, :] - b_base[None, :]
    return np.argmax(scores, axis=1)


def split_matches(match_ids: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    uniq = np.sort(np.unique(match_ids))
    perm = np.random.default_rng(seed).permutation(uniq)
    tset = set(perm[: len(perm) // 2])
    m = np.array([x in tset for x in match_ids], dtype=bool)
    return m, ~m


def main() -> None:
    t0 = time.perf_counter()
    EXP021_DIR.mkdir(parents=True, exist_ok=True)

    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    raw_test = pd.read_csv(DATA_DIR / "test.csv")
    players, venues = load_reference_tables(DATA_DIR)

    tr23 = raw_train[raw_train["season"] <= 2023].reset_index(drop=True)
    v24 = raw_train[raw_train["season"] == 2024].reset_index(drop=True)
    tr24 = raw_train[raw_train["season"] <= 2024].reset_index(drop=True)
    v25 = raw_train[raw_train["season"] == 2025].reset_index(drop=True)

    rule002 = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    rule011 = json.loads((EXP011_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    t1 = json.loads((FINAL_OPT_DIR / "task1_results.json").read_text(encoding="utf-8"))
    t2 = json.loads((FINAL_OPT_DIR / "task2_results.json").read_text(encoding="utf-8"))
    classes: list[str] = rule002["classes"]
    assert classes == list(OUTCOME_CLASSES)
    pcols = [f"prob_{c}" for c in classes]
    m002 = np.array([float(rule002["multipliers"][c]) for c in classes], dtype=np.float64)
    m011 = np.array([float(rule011["multipliers"][c]) for c in classes], dtype=np.float64)
    shr = next(r for r in t1 if r["name"] == "Shrunk50_EXP011_Affine")
    a_shr, b_shr = np.array(shr["a"], dtype=np.float64), np.array(shr["b"], dtype=np.float64)
    zeros = np.zeros(len(classes), dtype=np.float64)

    # Features for Phase A/B condition extraction (strictly past history)
    X24, _ = build_features(v24, players, venues, True, tr23, include_sequence_features=True)
    X25, _ = build_features(v25, players, venues, True, tr24, include_sequence_features=True)
    Z24, z_names = build_phase_a_matrix(v24, X24)
    Z25, _ = build_phase_a_matrix(v25, X25)

    # Inspect support and empirical vs SUB006 gaps on Phase A indicators first
    df24 = pd.read_csv(EXP010_DIR / "val24_probs.csv")
    p24_1 = norm_p(df24[[f"EXP001_prob_{c}" for c in classes]].to_numpy())
    p24_5 = norm_p(df24[[f"EXP005_prob_{c}" for c in classes]].to_numpy())
    p24_7 = norm_p(df24[[f"LR_Nonlinear_prob_{c}" for c in classes]].to_numpy())
    p24_8 = norm_p(df24[[f"EXP008_NN_prob_{c}" for c in classes]].to_numpy())
    p24_sub8 = norm_p(0.20 * p24_1 + 0.50 * p24_5 + 0.20 * p24_7 + 0.10 * p24_8)

    p25_1 = norm_p(pd.read_csv(EXP001_DIR / "val_probs.csv")[pcols].to_numpy())
    p25_3 = norm_p(pd.read_csv(EXP003_DIR / "val_probs.csv")[pcols].to_numpy())
    p25_5 = norm_p(pd.read_csv(EXP005_DIR / "val_probs.csv")[pcols].to_numpy())
    p25_b = norm_p(pd.read_csv(EXP018_DIR / "exp_b_oof_cond" / "val_probs.csv")[pcols].to_numpy())
    p25_7 = norm_p(pd.read_csv(EXP007_DIR / "val_probs_lr.csv")[[f"lr2_prob_{c}" for c in classes]].to_numpy())
    p25_8 = norm_p(pd.read_csv(EXP008_DIR / "val_probs_nn.csv")[pcols].to_numpy())
    p25_hnn = norm_p(pd.read_csv(EXP020_DIR / "val_probs.csv")[[f"hnn_prob_{c}" for c in classes]].to_numpy())

    u24_any = (~v24["batter_id"].isin(set(tr23["batter_id"])) | ~v24["bowler_id"].isin(set(tr23["bowler_id"])) | ~v24["non_striker_id"].isin(set(tr23["non_striker_id"]))).to_numpy()
    u25_any = (~v25["batter_id"].isin(set(tr24["batter_id"])) | ~v25["bowler_id"].isin(set(tr24["bowler_id"])) | ~v25["non_striker_id"].isin(set(tr24["non_striker_id"]))).to_numpy()

    ws = np.array(t2["mean_6m_seen"], dtype=np.float64); ws /= ws.sum()
    wu = np.array(t2["mean_6m_unseen"], dtype=np.float64); wu /= wu.sum()
    ml25 = [p25_1, p25_3, p25_5, p25_b, p25_7, p25_8]
    p25_sub6 = np.empty_like(p25_5)
    p25_sub6[~u25_any] = sum(w * p[~u25_any] for w, p in zip(ws, ml25))
    p25_sub6[u25_any] = sum(w * p[u25_any] for w, p in zip(wu, ml25))
    p25_sub6 = norm_p(p25_sub6)
    p25_c3 = norm_p(0.70 * (0.25 * (p25_1 + p25_3 + p25_5 + p25_b)) + 0.20 * p25_7 + 0.10 * p25_8)
    p25_sub7 = norm_p(0.90 * p25_sub6 + 0.10 * p25_hnn)
    p25_sub8 = norm_p(0.20 * p25_1 + 0.50 * p25_5 + 0.20 * p25_7 + 0.10 * p25_8)

    y24_str, y25_str = v24["label"].to_numpy(), v25["label"].to_numpy()
    cls_map = {c: i for i, c in enumerate(classes)}
    y24_idx = np.array([cls_map[y] for y in y24_str], dtype=np.int32)
    y25_idx = np.array([cls_map[y] for y in y25_str], dtype=np.int32)
    m24, m25 = v24["match_id"].to_numpy(), v25["match_id"].to_numpy()
    w25, _, _ = estimate_source_to_target_weights(v25, raw_test, players, venues)

    print("=== Phase A Signal Support & Residuals on SUB008 (2024) & SUB006 (2025) ===")
    for j, zname in enumerate(z_names):
        m4 = Z24[:, j] > 0
        m5 = Z25[:, j] > 0
        print(f"  {zname:18s}: N24={m4.sum():5d}, N25={m5.sum():5d}")

    # Phase A: Test L2 levels on cross-season SUB008 (2024 -> 2025 and reverse) and 5-fold match OOF inside 2025 for SUB006 / SUB007
    print("\n=== Phase A: Cross-Season (2024 <-> 2025 SUB008) & 5-Fold Match-OOF (2025 SUB006 / SUB007) ===")
    for l2_tot in [500.0, 1500.0, 3000.0]:
        W24 = fit_offset_mlr_no_intercept(p24_sub8, Z24, y24_idx, l2_total=l2_tot)
        p25_sub8_a = apply_offset_mlr(p25_sub8, Z25, W24)
        W25 = fit_offset_mlr_no_intercept(p25_sub8, Z25, y25_idx, l2_total=l2_tot)
        p24_sub8_a = apply_offset_mlr(p24_sub8, Z24, W25)
        f24_b = macro_f1_idx(y24_idx, np.argmax(p24_sub8 * m002[None, :], axis=1), 7)
        f24_a = macro_f1_idx(y24_idx, np.argmax(p24_sub8_a * m002[None, :], axis=1), 7)
        f25_b = macro_f1_idx(y25_idx, np.argmax(p25_sub8 * m002[None, :], axis=1), 7)
        f25_a = macro_f1_idx(y25_idx, np.argmax(p25_sub8_a * m002[None, :], axis=1), 7)
        print(f"  SUB008 cross (l2={l2_tot:6.0f}): 24->25 LL {log_loss(y25_str, p25_sub8, labels=classes):.6f}->{log_loss(y25_str, p25_sub8_a, labels=classes):.6f} F1 {f25_b:.6f}->{f25_a:.6f} | 25->24 LL {log_loss(y24_str, p24_sub8, labels=classes):.6f}->{log_loss(y24_str, p24_sub8_a, labels=classes):.6f} F1 {f24_b:.6f}->{f24_a:.6f}")

    # 5-fold match-grouped OOF Phase A inside 2025 on SUB006 and SUB007
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    p25_sub6_a_oof = np.empty_like(p25_sub6)
    p25_sub7_a_oof = np.empty_like(p25_sub7)
    for tr_i, va_i in sgkf.split(v25, y25_idx, m25):
        W6 = fit_offset_mlr_no_intercept(p25_sub6[tr_i], Z25[tr_i], y25_idx[tr_i], l2_total=1500.0)
        p25_sub6_a_oof[va_i] = apply_offset_mlr(p25_sub6[va_i], Z25[va_i], W6)
        W7 = fit_offset_mlr_no_intercept(p25_sub7[tr_i], Z25[tr_i], y25_idx[tr_i], l2_total=1500.0)
        p25_sub7_a_oof[va_i] = apply_offset_mlr(p25_sub7[va_i], Z25[va_i], W7)

    # Phase B: Context-dependent Macro-F1 optimization
    reg24 = build_regimes(v24, X24, u24_any)
    reg25 = build_regimes(v25, X25, u25_any)
    tune24, eval24 = split_matches(m24, seed=SEED)
    tune25, eval25 = split_matches(m25, seed=SEED)

    print("\n=== Phase B: Context-Dependent Macro-F1 Optimization ===")
    phase_b_oof_preds = {}
    for rname in ["bat_new_le2", "rrr_easy_le6", "unseen_any", "ex_or_wkt_pressure"]:
        # 1) Cross-season 2024 <-> 2025 on SUB008 (frozen EXP002 anchor)
        d24 = optimize_context_delta_global(p24_sub8[tune24], y24_idx[tune24], reg24[rname][tune24], m002, zeros, reg_delta=0.015)
        d25_s8 = optimize_context_delta_global(p25_sub8[tune25], y25_idx[tune25], reg25[rname][tune25], m002, zeros, reg_delta=0.015)
        pred25_from24 = apply_context_delta(p25_sub8, reg25[rname], m002, zeros, d24)
        pred24_from25 = apply_context_delta(p24_sub8, reg24[rname], m002, zeros, d25_s8)
        f25_base = macro_f1_idx(y25_idx, np.argmax(p25_sub8 * m002[None, :], axis=1), 7)
        f24_base = macro_f1_idx(y24_idx, np.argmax(p24_sub8 * m002[None, :], axis=1), 7)
        f25_tr = macro_f1_idx(y25_idx, pred25_from24, 7)
        f24_tr = macro_f1_idx(y24_idx, pred24_from25, 7)

        # 2) 5-fold match OOF on SUB007 (Shrunk50Affine anchor) inside 2025
        oof_pr_s7 = np.empty(len(v25), dtype=np.int32)
        for tr_i, va_i in sgkf.split(v25, y25_idx, m25):
            d_f = optimize_context_delta_global(p25_sub7[tr_i], y25_idx[tr_i], reg25[rname][tr_i], a_shr, b_shr, reg_delta=0.015)
            oof_pr_s7[va_i] = apply_context_delta(p25_sub7[va_i], reg25[rname][va_i], a_shr, b_shr, d_f)
        f25_s7_base = macro_f1_idx(y25_idx, np.argmax(p25_sub7 * a_shr[None, :] - b_shr[None, :], axis=1), 7)
        f25_s7_oof = macro_f1_idx(y25_idx, oof_pr_s7, 7)
        phase_b_oof_preds[rname] = oof_pr_s7
        print(
            f"  Regime {rname:18s}: SUB008 24->25 dF1={f25_tr-f25_base:+.6f} | 25->24 dF1={f24_tr-f24_base:+.6f} | "
            f"SUB007 25-OOF Shr50 dF1={f25_s7_oof-f25_s7_base:+.6f}"
        )

    # Also test Phase A + Phase B combined on SUB007 (25 OOF)
    oof_ab_s7 = np.empty(len(v25), dtype=np.int32)
    for tr_i, va_i in sgkf.split(v25, y25_idx, m25):
        d_f = optimize_context_delta_global(p25_sub7_a_oof[tr_i], y25_idx[tr_i], reg25["unseen_any"][tr_i], a_shr, b_shr, reg_delta=0.015)
        oof_ab_s7[va_i] = apply_context_delta(p25_sub7_a_oof[va_i], reg25["unseen_any"][va_i], a_shr, b_shr, d_f)

    # Phase C: Clean Comparison Table on 2025 Validation
    print("\n=== Phase C: Held-Out Comparison on 2025 Validation ===")
    sub6_pred = np.argmax(p25_sub6 * a_shr[None, :] - b_shr[None, :], axis=1)
    sub6_pred_str = np.array([classes[i] for i in sub6_pred])
    sub7_pred = np.argmax(p25_sub7 * a_shr[None, :] - b_shr[None, :], axis=1)
    sub7_pred_str = np.array([classes[i] for i in sub7_pred])

    cand_entries = [
        ("SUB008 (4M_Global+EXP002)", p25_sub8, np.argmax(p25_sub8 * m002[None, :], axis=1)),
        ("SUB006_C3 (C3+EXP011)", p25_c3, np.argmax(p25_c3 * m011[None, :], axis=1)),
        ("SUB006 (6M_Reg+Shr50)", p25_sub6, sub6_pred),
        ("SUB006 + PhaseA_OOF (Shr50)", p25_sub6_a_oof, np.argmax(p25_sub6_a_oof * a_shr[None, :] - b_shr[None, :], axis=1)),
        ("SUB007 (90_S6+10_HNN+Shr50)", p25_sub7, sub7_pred),
        ("SUB007 + PhaseA_OOF (Shr50)", p25_sub7_a_oof, np.argmax(p25_sub7_a_oof * a_shr[None, :] - b_shr[None, :], axis=1)),
        ("SUB007 + PhaseB_unseen_OOF", p25_sub7, phase_b_oof_preds["unseen_any"]),
        ("SUB007 + PhaseB_batnew_OOF", p25_sub7, phase_b_oof_preds["bat_new_le2"]),
        ("SUB007 + PhaseAB_OOF", p25_sub7_a_oof, oof_ab_s7),
    ]

    rows = []
    for cname, pr, pred_i in cand_entries:
        pred_s = np.array([classes[i] for i in pred_i])
        b6 = paired_match_bootstrap_ci(m25, y25_str, sub6_pred_str, pred_s, classes)
        b7 = paired_match_bootstrap_ci(m25, y25_str, sub7_pred_str, pred_s, classes)
        dis6 = float((pred_i != sub6_pred).mean() * 100.0)
        rows.append({
            "Candidate": cname,
            "LL": float(log_loss(y25_str, pr, labels=classes)),
            "testW_LL": float(log_loss(y25_str, pr, labels=classes, sample_weight=w25)),
            "Macro_F1": macro_f1_idx(y25_idx, pred_i, 7),
            "testW_F1": weighted_macro_f1(y25_str, pred_s, classes, w25),
            "d_vs_S6": b6["observed_delta"],
            "CI_vs_S6": f"[{b6['ci95_low']:+.5f}, {b6['ci95_high']:+.5f}]",
            "P>S6": b6["prob_positive"],
            "d_vs_S7": b7["observed_delta"],
            "P>S7": b7["prob_positive"],
            "Dis_S6%": dis6,
        })

    df_c = pd.DataFrame(rows)
    with pd.option_context("display.max_columns", 20, "display.width", 220):
        print(df_c.round(6).to_string(index=False))

    # Per-class F1 breakdown for Phase C
    print("\n=== Per-Class F1 Comparison (2025) ===")
    pc_rows = []
    for cname, _, pred_i in cand_entries:
        pred_s = np.array([classes[i] for i in pred_i])
        rep = classification_report(y25_str, pred_s, labels=classes, output_dict=True, zero_division=0)
        pc_rows.append({"Candidate": cname, **{c: round(rep[c]["f1-score"], 4) for c in classes}})
    with pd.option_context("display.max_columns", 12, "display.width", 200):
        print(pd.DataFrame(pc_rows).to_string(index=False))

    (EXP021_DIR / "results.json").write_text(
        json.dumps({"rows": rows, "per_class": pc_rows, "runtime_s": round(time.perf_counter() - t0, 2)}, indent=2),
        encoding="utf-8",
    )
    print(f"\nEXP021 completed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
