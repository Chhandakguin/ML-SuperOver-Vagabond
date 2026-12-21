"""Final class-pair discrimination analysis & mass-preserving pairwise redistribution check (no retraining)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, classification_report, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exp011_decision_rule import macro_f1_idx, paired_match_bootstrap_ci
from src.features import OUTCOME_CLASSES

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
EXP019_DIR = ROOT / "artifacts" / "exp019"
FINAL_OPT_DIR = ROOT / "artifacts" / "final_opt"

SEED = 42
PAIRS = [
    ("double", "single"),
    ("extra", "dot"),
    ("four", "single"),
    ("wicket", "dot"),
]


def norm_p(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64, copy=True), 1e-12, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def pair_metrics(p: np.ndarray, y_str: np.ndarray, c1: str, c2: str, classes: list[str]) -> dict[str, float]:
    i1, i2 = classes.index(c1), classes.index(c2)
    mask = (y_str == c1) | (y_str == c2)
    yb = (y_str[mask] == c1).astype(np.int32)
    denom = np.clip(p[mask, i1] + p[mask, i2], 1e-12, 2.0)
    r = np.clip(p[mask, i1] / denom, 1e-7, 1.0 - 1e-7)
    ll = -float(np.mean(yb * np.log(r) + (1 - yb) * np.log(1.0 - r)))
    return {
        "n": int(mask.sum()),
        "pos": int(yb.sum()),
        "roc_auc": float(roc_auc_score(yb, r)),
        "pr_auc": float(average_precision_score(yb, r)),
        "disc_pp": float((r[yb == 1].mean() - r[yb == 0].mean()) * 100.0),
        "cond_ll": ll,
    }


def logit(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 1e-7, 1.0 - 1e-7)
    return np.log(x / (1.0 - x))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def fit_pairwise_blend(
    r_base: np.ndarray,
    r_spec: np.ndarray,
    yb: np.ndarray,
    l2_alpha: float = 0.05,
    l2_delta: float = 0.05,
) -> tuple[float, float]:
    """Fit regularized logit blend (1-alpha)*logit(r_base) + alpha*logit(r_spec) + delta minimizing binary log-loss."""
    lb = logit(r_base)
    ls = logit(r_spec)

    def obj(params: np.ndarray) -> float:
        alpha, delta = params
        z = (1.0 - alpha) * lb + alpha * ls + delta
        pr = np.clip(sigmoid(z), 1e-12, 1.0 - 1e-12)
        nll = -float(np.mean(yb * np.log(pr) + (1 - yb) * np.log(1.0 - pr)))
        return nll + 0.5 * l2_alpha * (alpha ** 2) + 0.5 * l2_delta * (delta ** 2)

    res = minimize(obj, np.array([0.1, 0.0]), bounds=[(-0.3, 0.6), (-0.5, 0.5)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def apply_pairwise_redistribution(
    p_base: np.ndarray,
    p_spec: np.ndarray,
    c1: str,
    c2: str,
    classes: list[str],
    alpha: float,
    delta: float,
) -> np.ndarray:
    out = p_base.copy()
    i1, i2 = classes.index(c1), classes.index(c2)
    mass = np.clip(p_base[:, i1] + p_base[:, i2], 1e-12, 2.0)
    r_b = p_base[:, i1] / mass
    r_s = p_spec[:, i1] / np.clip(p_spec[:, i1] + p_spec[:, i2], 1e-12, 2.0)
    r_new = sigmoid((1.0 - alpha) * logit(r_b) + alpha * logit(r_s) + delta)
    out[:, i1] = mass * r_new
    out[:, i2] = mass * (1.0 - r_new)
    return norm_p(out)


def main() -> None:
    t0 = time.perf_counter()
    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    v24 = raw_train[raw_train["season"] == 2024].reset_index(drop=True)
    v25 = raw_train[raw_train["season"] == 2025].reset_index(drop=True)
    tr24 = raw_train[raw_train["season"] <= 2024]

    rule002 = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    rule011 = json.loads((EXP011_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    t1 = json.loads((FINAL_OPT_DIR / "task1_results.json").read_text(encoding="utf-8"))
    t2 = json.loads((FINAL_OPT_DIR / "task2_results.json").read_text(encoding="utf-8"))

    classes: list[str] = rule002["classes"]
    assert classes == list(OUTCOME_CLASSES)
    pcols = [f"prob_{c}" for c in classes]
    m002 = np.array([float(rule002["multipliers"][c]) for c in classes], dtype=np.float64)
    m011 = np.array([float(rule011["multipliers"][c]) for c in classes], dtype=np.float64)
    shr_rule = next(r for r in t1 if r["name"] == "Shrunk50_EXP011_Affine")
    a_shr = np.array(shr_rule["a"], dtype=np.float64)
    b_shr = np.array(shr_rule["b"], dtype=np.float64)
    zeros = np.zeros(len(classes), dtype=np.float64)

    # Load 2024 probabilities
    df24 = pd.read_csv(EXP010_DIR / "val24_probs.csv")
    p24 = {
        "EXP001": norm_p(df24[[f"EXP001_prob_{c}" for c in classes]].to_numpy()),
        "EXP005": norm_p(df24[[f"EXP005_prob_{c}" for c in classes]].to_numpy()),
        "EXP007_LR2": norm_p(df24[[f"LR_Nonlinear_prob_{c}" for c in classes]].to_numpy()),
        "EXP008_NN": norm_p(df24[[f"EXP008_NN_prob_{c}" for c in classes]].to_numpy()),
        "SUB002": norm_p(df24[[f"Blend_70_05_20_LR_10_NN_prob_{c}" for c in classes]].to_numpy()),
    }

    # Load 2025 probabilities
    p25_1 = norm_p(pd.read_csv(EXP001_DIR / "val_probs.csv")[pcols].to_numpy())
    p25_3 = norm_p(pd.read_csv(EXP003_DIR / "val_probs.csv")[pcols].to_numpy())
    p25_5 = norm_p(pd.read_csv(EXP005_DIR / "val_probs.csv")[pcols].to_numpy())
    p25_b = norm_p(pd.read_csv(EXP018_DIR / "exp_b_oof_cond" / "val_probs.csv")[pcols].to_numpy())
    p25_7 = norm_p(pd.read_csv(EXP007_DIR / "val_probs_lr.csv")[[f"lr2_prob_{c}" for c in classes]].to_numpy())
    p25_8 = norm_p(pd.read_csv(EXP008_DIR / "val_probs_nn.csv")[pcols].to_numpy())
    p25_19 = norm_p(pd.read_csv(EXP019_DIR / "val_probs.csv")[pcols].to_numpy())
    p25_sub2 = norm_p(0.70 * p25_5 + 0.20 * p25_7 + 0.10 * p25_8)

    u25_any = (
        ~v25["batter_id"].isin(set(tr24["batter_id"].unique()))
        | ~v25["bowler_id"].isin(set(tr24["bowler_id"].unique()))
        | ~v25["non_striker_id"].isin(set(tr24["non_striker_id"].unique()))
    ).to_numpy()
    ws = np.array(t2["mean_6m_seen"], dtype=np.float64); ws /= ws.sum()
    wu = np.array(t2["mean_6m_unseen"], dtype=np.float64); wu /= wu.sum()
    ml25 = [p25_1, p25_3, p25_5, p25_b, p25_7, p25_8]
    p25_sub6 = np.empty_like(p25_5)
    p25_sub6[~u25_any] = sum(w * p[~u25_any] for w, p in zip(ws, ml25))
    p25_sub6[u25_any] = sum(w * p[u25_any] for w, p in zip(wu, ml25))
    p25_sub6 = norm_p(p25_sub6)

    p25 = {
        "EXP001": p25_1,
        "EXP003": p25_3,
        "EXP005": p25_5,
        "EXP_B": p25_b,
        "EXP007_LR2": p25_7,
        "EXP008_NN": p25_8,
        "EXP019": p25_19,
        "SUB002": p25_sub2,
        "SUB006": p25_sub6,
    }

    y24 = v24["label"].to_numpy()
    y25 = v25["label"].to_numpy()
    m24 = v24["match_id"].to_numpy()
    m25 = v25["match_id"].to_numpy()
    cls_map = {c: i for i, c in enumerate(classes)}
    y24_idx = np.array([cls_map[y] for y in y24], dtype=np.int32)
    y25_idx = np.array([cls_map[y] for y in y25], dtype=np.int32)

    print("=== 1. 2025 Conditional Class-Pair Discrimination Across All Models ===")
    best_specs_25 = {}
    for c1, c2 in PAIRS:
        rows = []
        for mname, pr in p25.items():
            pm = pair_metrics(pr, y25, c1, c2, classes)
            rows.append({"Model": mname, **pm})
        df_p = pd.DataFrame(rows)
        sub6_auc = float(df_p.loc[df_p["Model"] == "SUB006", "roc_auc"].iloc[0])
        sub6_pr = float(df_p.loc[df_p["Model"] == "SUB006", "pr_auc"].iloc[0])
        base_only = df_p[~df_p["Model"].isin(["SUB002", "SUB006"])]
        best_base = base_only.sort_values("roc_auc", ascending=False).iloc[0]
        best_specs_25[(c1, c2)] = (str(best_base["Model"]), float(best_base["roc_auc"] - sub6_auc), float(best_base["pr_auc"] - sub6_pr))
        print(f"\n-- Pair: {c1} vs {c2} (N={rows[0]['n']}, pos={rows[0]['pos']}) | best_base={best_base['Model']} (dAUC={best_base['roc_auc']-sub6_auc:+.5f}, dPR={best_base['pr_auc']-sub6_pr:+.5f} vs SUB006) --")
        print(df_p.drop(columns=["n", "pos"]).round(5).to_string(index=False))

    print("\n=== 2. 2024 Conditional Class-Pair Discrimination (Available Models) ===")
    for c1, c2 in PAIRS:
        rows = []
        for mname, pr in p24.items():
            pm = pair_metrics(pr, y24, c1, c2, classes)
            rows.append({"Model": mname, **pm})
        df_p = pd.DataFrame(rows)
        print(f"\n-- 2024 Pair: {c1} vs {c2} --")
        print(df_p.drop(columns=["n", "pos"]).round(5).to_string(index=False))

    # 3. Check whether ANY base model shows meaningfully higher AUC/PR-AUC OR if regularized pairwise redistribution helps!
    # Even if gap is negative/small, run a clean OOF + 2024->2025 transfer verification of top-single-model pairwise redistribution to be 100% decisive.
    print("\n=== 3. Mass-Preserving Pairwise Redistribution Verification ===")
    # Cross-season 2024 -> 2025 on SUB002 with best 2024/shared base specialist per pair
    base25_002 = np.array([classes[i] for i in np.argmax(p25_sub2 * m002[None, :], axis=1)])
    base25_011 = np.array([classes[i] for i in np.argmax(p25_sub2 * m011[None, :], axis=1)])
    sub6_pred_shr = np.array([classes[i] for i in np.argmax(p25_sub6 * a_shr[None, :] - b_shr[None, :], axis=1)])
    sub6_pred_011 = np.array([classes[i] for i in np.argmax(p25_sub6 * m011[None, :], axis=1)])

    print(f"Baselines on 2025: SUB002(002) F1={macro_f1_idx(y25_idx, np.argmax(p25_sub2*m002[None,:],axis=1), 7):.6f} LL={log_loss(y25, p25_sub2, labels=classes):.6f} | SUB006(Shr50Aff) F1={macro_f1_idx(y25_idx, np.argmax(p25_sub6*a_shr[None,:]-b_shr[None,:],axis=1), 7):.6f} LL={log_loss(y25, p25_sub6, labels=classes):.6f}")

    # Test 5-fold match-grouped OOF pairwise redistribution on SUB006 toward best base model for each pair (and joint)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    p25_sub6_joint = p25_sub6.copy()
    for c1, c2 in PAIRS:
        spec_name, d_auc, d_pr = best_specs_25[(c1, c2)]
        p_spec = p25[spec_name]
        i1, i2 = classes.index(c1), classes.index(c2)
        p_oof = np.empty_like(p25_sub6)
        alphas, deltas = [], []
        for tr_i, va_i in sgkf.split(v25, y25_idx, m25):
            mask_tr = (y25[tr_i] == c1) | (y25[tr_i] == c2)
            idx_tr = tr_i[mask_tr]
            yb_tr = (y25[idx_tr] == c1).astype(np.float64)
            rb = p25_sub6[idx_tr, i1] / np.clip(p25_sub6[idx_tr, i1] + p25_sub6[idx_tr, i2], 1e-12, 2.0)
            rs = p_spec[idx_tr, i1] / np.clip(p_spec[idx_tr, i1] + p_spec[idx_tr, i2], 1e-12, 2.0)
            al, de = fit_pairwise_blend(rb, rs, yb_tr, l2_alpha=0.05, l2_delta=0.10)
            alphas.append(al); deltas.append(de)
            p_oof[va_i] = apply_pairwise_redistribution(p25_sub6[va_i], p_spec[va_i], c1, c2, classes, al, de)
            # Also apply sequentially to joint check on same fold
            p25_sub6_joint[va_i] = apply_pairwise_redistribution(p25_sub6_joint[va_i], p_spec[va_i], c1, c2, classes, al, de)

        pr_shr = np.array([classes[i] for i in np.argmax(p_oof * a_shr[None, :] - b_shr[None, :], axis=1)])
        pr_011 = np.array([classes[i] for i in np.argmax(p_oof * m011[None, :], axis=1)])
        f1_s = macro_f1_idx(y25_idx, np.argmax(p_oof * a_shr[None, :] - b_shr[None, :], axis=1), 7)
        f1_11 = macro_f1_idx(y25_idx, np.argmax(p_oof * m011[None, :], axis=1), 7)
        ll_o = float(log_loss(y25, p_oof, labels=classes))
        b_s = paired_match_bootstrap_ci(m25, y25, sub6_pred_shr, pr_shr, classes)
        print(f"  [SUB006 OOF {c1} vs {c2} -> {spec_name:10s}] mean_a={np.mean(alphas):+.3f} mean_d={np.mean(deltas):+.4f} | LL={ll_o:.6f} | Shr50_F1={f1_s:.6f} ({b_s['observed_delta']:+.6f}, P={b_s['prob_positive']:.3f}) | EXP011_F1={f1_11:.6f}")

    # Cross-season 2024 -> 2025 on SUB002 (only shared models EXP001, EXP005, EXP007_LR2, EXP008_NN)
    print("\n  [Cross-season 2024 -> 2025 on SUB002 (toward best 2024 specialist)]")
    for c1, c2 in PAIRS:
        # Pick best 2024 base model
        cand_names = ["EXP001", "EXP005", "EXP007_LR2", "EXP008_NN"]
        best24_m = max(cand_names, key=lambda mn: pair_metrics(p24[mn], y24, c1, c2, classes)["roc_auc"])
        i1, i2 = classes.index(c1), classes.index(c2)
        m24_mask = (y24 == c1) | (y24 == c2)
        yb24 = (y24[m24_mask] == c1).astype(np.float64)
        rb24 = p24["SUB002"][m24_mask, i1] / np.clip(p24["SUB002"][m24_mask, i1] + p24["SUB002"][m24_mask, i2], 1e-12, 2.0)
        rs24 = p24[best24_m][m24_mask, i1] / np.clip(p24[best24_m][m24_mask, i1] + p24[best24_m][m24_mask, i2], 1e-12, 2.0)
        al, de = fit_pairwise_blend(rb24, rs24, yb24, l2_alpha=0.05, l2_delta=0.10)
        p25_red = apply_pairwise_redistribution(p25_sub2, p25[best24_m], c1, c2, classes, al, de)
        f1_002 = macro_f1_idx(y25_idx, np.argmax(p25_red * m002[None, :], axis=1), 7)
        ll_25 = float(log_loss(y25, p25_red, labels=classes))
        print(f"    {c1:6s} vs {c2:6s} -> {best24_m:10s}: a={al:+.3f} d={de:+.4f} | 2025 LL={ll_25:.6f} (vs 1.303971) | 2025 EXP002_F1={f1_002:.6f} (vs 0.420019)")

    f1_j_s = macro_f1_idx(y25_idx, np.argmax(p25_sub6_joint * a_shr[None, :] - b_shr[None, :], axis=1), 7)
    ll_j = float(log_loss(y25, p25_sub6_joint, labels=classes))
    print(f"  [SUB006 Joint OOF all 4 pairs] LL={ll_j:.6f} | Shr50_F1={f1_j_s:.6f}")

    (FINAL_OPT_DIR / "pair_discrimination.json").write_text(json.dumps({"best_specs_25": {f"{k[0]}_vs_{k[1]}": v for k, v in best_specs_25.items()}, "runtime_s": round(time.perf_counter()-t0, 2)}, indent=2), encoding="utf-8")
    print(f"\nPairwise analysis completed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
