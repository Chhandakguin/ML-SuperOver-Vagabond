"""Task 2: Class-specific & seen/unseen-player-specific regularized conditional ensemble optimization."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exp011_decision_rule import macro_f1_idx, paired_match_bootstrap_ci
from src.exp014_distribution_shift import weighted_macro_f1
from src.exp014_phase3_prototype import estimate_source_to_target_weights
from src.features import OUTCOME_CLASSES, load_reference_tables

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
OUT_DIR = ROOT / "artifacts" / "final_opt"

SEED = 42


def normalize_probs(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def fit_simplex_weights_ll(
    models_probs: list[np.ndarray],
    y_idx: np.ndarray,
    anchor_w: np.ndarray,
    l2_anchor: float = 0.05,
) -> np.ndarray:
    """Fit convex model weights regularized toward anchor_w minimizing LogLoss."""
    M = len(models_probs)
    stack = np.stack(models_probs, axis=0)  # (M, N, K)
    N = stack.shape[1]

    def obj(u: np.ndarray) -> tuple[float, np.ndarray]:
        eu = np.exp(u - u.max())
        w = eu / eu.sum()
        blend = np.tensordot(w, stack, axes=(0, 0))  # (N, K)
        blend = np.clip(blend, 1e-15, 1.0)
        p_true = blend[np.arange(N), y_idx]
        nll = -float(np.log(p_true).mean())
        pen = 0.5 * l2_anchor * float(np.sum((w - anchor_w) ** 2))

        # Gradient dNLL / dw_m = -mean_i (stack[m, i, y_i] / blend[i, y_i])
        g_w = -(stack[:, np.arange(N), y_idx] / p_true[None, :]).mean(axis=1) + l2_anchor * (w - anchor_w)
        # Softmax Jacobian: dw_m / du_j = w_m * (1_{m==j} - w_j)
        g_u = w * (g_w - np.sum(w * g_w))
        return nll + pen, g_u

    u0 = np.log(np.maximum(anchor_w, 1e-4))
    res = minimize(obj, u0, jac=True, method="L-BFGS-B")
    eu = np.exp(res.x - res.x.max())
    return eu / eu.sum()


def fit_class_weight_matrix_ll(
    models_probs: list[np.ndarray],
    y_idx: np.ndarray,
    anchor_w: np.ndarray,
    l2_anchor: float = 0.05,
) -> np.ndarray:
    """Fit normalized class-specific weights W[m, c] >= 0 with row normalization across classes."""
    M, N, K = len(models_probs), models_probs[0].shape[0], models_probs[0].shape[1]
    stack = np.stack(models_probs, axis=0)  # (M, N, K)
    W_anchor = np.repeat(anchor_w[:, None], K, axis=1)  # (M, K)

    def obj(z_flat: np.ndarray) -> tuple[float, np.ndarray]:
        Z = z_flat.reshape(M, K)
        # Per-class softmax weights across models (sum_m W[m, c] = 1 for each c)
        eZ = np.exp(Z - Z.max(axis=0, keepdims=True))
        W = eZ / eZ.sum(axis=0, keepdims=True)  # (M, K)
        raw = np.einsum("mk,mnk->nk", W, stack)  # (N, K)
        row_s = np.maximum(raw.sum(axis=1, keepdims=True), 1e-15)
        probs = raw / row_s
        p_true = np.clip(probs[np.arange(N), y_idx], 1e-15, 1.0)
        nll = -float(np.log(p_true).mean())
        pen = 0.5 * l2_anchor * float(np.sum((W - W_anchor) ** 2))

        # Analytical gradient wrt raw: d(nll)/d(raw[n,k]) = (probs[n,k] - 1_{k==y_n}) / (N * row_s[n])
        Y_oh = np.zeros_like(probs)
        Y_oh[np.arange(N), y_idx] = 1.0
        g_raw = (probs - Y_oh) / (N * row_s)
        g_W = np.einsum("mnk,nk->mk", stack, g_raw) + l2_anchor * (W - W_anchor)
        g_Z = W * (g_W - np.sum(W * g_W, axis=0, keepdims=True))
        return nll + pen, g_Z.ravel()

    Z0 = np.log(np.maximum(W_anchor, 1e-4)).ravel()
    res = minimize(obj, Z0, jac=True, method="L-BFGS-B")
    Z = res.x.reshape(M, K)
    eZ = np.exp(Z - Z.max(axis=0, keepdims=True))
    return eZ / eZ.sum(axis=0, keepdims=True)


def apply_class_weight_matrix(models_probs: list[np.ndarray], W: np.ndarray) -> np.ndarray:
    stack = np.stack(models_probs, axis=0)
    raw = np.einsum("mk,mnk->nk", W, stack)
    return normalize_probs(raw)


def unseen_masks_for_season(train_prev: pd.DataFrame, val_df: pd.DataFrame) -> dict[str, np.ndarray]:
    sb = set(train_prev["batter_id"].unique())
    sw = set(train_prev["bowler_id"].unique())
    sns = set(train_prev["non_striker_id"].unique())
    ub = ~val_df["batter_id"].isin(sb).to_numpy()
    uw = ~val_df["bowler_id"].isin(sw).to_numpy()
    uns = ~val_df["non_striker_id"].isin(sns).to_numpy()
    u_any = ub | uw | uns
    return {
        "all_seen": ~u_any,
        "unseen_any": u_any,
        "unseen_bowler": uw,
        "unseen_batter": ub,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    raw_test = pd.read_csv(DATA_DIR / "test.csv")
    players, venues = load_reference_tables(DATA_DIR)

    tr23 = raw_train[raw_train["season"] <= 2023].reset_index(drop=True)
    v24 = raw_train[raw_train["season"] == 2024].reset_index(drop=True)
    tr24 = raw_train[raw_train["season"] <= 2024].reset_index(drop=True)
    v25 = raw_train[raw_train["season"] == 2025].reset_index(drop=True)

    rule002 = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    rule011 = json.loads((EXP011_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    classes: list[str] = rule002["classes"]
    assert classes == list(OUTCOME_CLASSES)
    m002 = np.array([float(rule002["multipliers"][c]) for c in classes], dtype=np.float64)
    m011 = np.array([float(rule011["multipliers"][c]) for c in classes], dtype=np.float64)

    # Load 2024 models (EXP001, EXP005, LR_NL, NN)
    df24 = pd.read_csv(EXP010_DIR / "val24_probs.csv")
    assert (df24["id"].to_numpy() == v24["id"].to_numpy()).all()
    p24_1 = normalize_probs(df24[[f"EXP001_prob_{c}" for c in classes]].to_numpy())
    p24_5 = normalize_probs(df24[[f"EXP005_prob_{c}" for c in classes]].to_numpy())
    p24_lr = normalize_probs(df24[[f"LR_Nonlinear_prob_{c}" for c in classes]].to_numpy())
    p24_nn = normalize_probs(df24[[f"EXP008_NN_prob_{c}" for c in classes]].to_numpy())
    p24_sub = normalize_probs(0.70 * p24_5 + 0.20 * p24_lr + 0.10 * p24_nn)

    # Load 2025 models (EXP001, EXP003, EXP005, EXP_B, LR_NL, NN)
    pcols = [f"prob_{c}" for c in classes]
    p25_1 = normalize_probs(pd.read_csv(EXP001_DIR / "val_probs.csv")[pcols].to_numpy())
    p25_3 = normalize_probs(pd.read_csv(EXP003_DIR / "val_probs.csv")[pcols].to_numpy())
    p25_5 = normalize_probs(pd.read_csv(EXP005_DIR / "val_probs.csv")[pcols].to_numpy())
    p25_b = normalize_probs(pd.read_csv(EXP018_DIR / "exp_b_oof_cond" / "val_probs.csv")[pcols].to_numpy())
    p25_lr = normalize_probs(pd.read_csv(EXP007_DIR / "val_probs_lr.csv")[[f"lr2_prob_{c}" for c in classes]].to_numpy())
    p25_nn = normalize_probs(pd.read_csv(EXP008_DIR / "val_probs_nn.csv")[pcols].to_numpy())
    p25_sub = normalize_probs(0.70 * p25_5 + 0.20 * p25_lr + 0.10 * p25_nn)
    p25_exp6 = normalize_probs(0.70 * ((p25_1 + p25_3 + p25_5) / 3.0) + 0.20 * p25_lr + 0.10 * p25_nn)
    p25_c3 = normalize_probs(0.70 * (0.25 * (p25_1 + p25_3 + p25_5 + p25_b)) + 0.20 * p25_lr + 0.10 * p25_nn)

    cls_map = {c: i for i, c in enumerate(classes)}
    y24_str, y25_str = v24["label"].to_numpy(), v25["label"].to_numpy()
    y24_idx = np.array([cls_map[y] for y in y24_str], dtype=np.int32)
    y25_idx = np.array([cls_map[y] for y in y25_str], dtype=np.int32)
    m24, m25 = v24["match_id"].to_numpy(), v25["match_id"].to_numpy()

    w24, _, _ = estimate_source_to_target_weights(v24, raw_test, players, venues)
    w25, _, _ = estimate_source_to_target_weights(v25, raw_test, players, venues)

    u24 = unseen_masks_for_season(tr23, v24)
    u25 = unseen_masks_for_season(tr24, v25)

    # Check unseen proportions in 2026 test too
    utest = unseen_masks_for_season(raw_train, raw_test)
    print("Seen/Unseen counts -> 2024 unseen_any:", u24["unseen_any"].sum(),
          "| 2025 unseen_any:", u25["unseen_any"].sum(),
          "| 2026_test unseen_any:", utest["unseen_any"].sum(),
          f"({100*utest['unseen_any'].mean():.2f}%)",
          "| unseen_bwl:", utest["unseen_bowler"].sum(), f"({100*utest['unseen_bowler'].mean():.2f}%)")

    # 1. Fit conditional regime weights (all_seen vs unseen_any) across 4 shared models [EXP001, EXP005, LR2, NN]
    anchor4 = np.array([0.20, 0.50, 0.20, 0.10], dtype=np.float64)
    m24_list = [p24_1, p24_5, p24_lr, p24_nn]
    m25_list = [p25_1, p25_5, p25_lr, p25_nn]

    w24_seen = fit_simplex_weights_ll([p[u24["all_seen"]] for p in m24_list], y24_idx[u24["all_seen"]], anchor4, l2_anchor=0.05)
    w24_uns = fit_simplex_weights_ll([p[u24["unseen_any"]] for p in m24_list], y24_idx[u24["unseen_any"]], anchor4, l2_anchor=0.05)
    w25_seen = fit_simplex_weights_ll([p[u25["all_seen"]] for p in m25_list], y25_idx[u25["all_seen"]], anchor4, l2_anchor=0.05)
    w25_uns = fit_simplex_weights_ll([p[u25["unseen_any"]] for p in m25_list], y25_idx[u25["unseen_any"]], anchor4, l2_anchor=0.05)

    print("\n4-Model [EXP001, EXP005, LR2, NN] Regime Weights:")
    print("  2024 seen  :", np.round(w24_seen, 4), "| 2024 unseen:", np.round(w24_uns, 4))
    print("  2025 seen  :", np.round(w25_seen, 4), "| 2025 unseen:", np.round(w25_uns, 4))

    def apply_regime4(mlist: list[np.ndarray], umask: np.ndarray, ws: np.ndarray, wu: np.ndarray) -> np.ndarray:
        out = np.empty_like(mlist[0])
        s = ~umask
        out[s] = sum(w * p[s] for w, p in zip(ws, mlist))
        out[umask] = sum(w * p[umask] for w, p in zip(wu, mlist))
        return normalize_probs(out)

    # 2. Class-specific weight matrix W[m, c] across 4 shared models (regularized toward [0.20, 0.50, 0.20, 0.10])
    W24_cls = fit_class_weight_matrix_ll(m24_list, y24_idx, anchor4, l2_anchor=0.10)
    W25_cls = fit_class_weight_matrix_ll(m25_list, y25_idx, anchor4, l2_anchor=0.10)
    print("\n4-Model Class Weight Matrix fit on 2024 (rows=EXP001,EXP005,LR2,NN):")
    print(pd.DataFrame(np.round(W24_cls, 3), index=["EXP001", "EXP005", "LR2", "NN"], columns=classes).to_string())

    # 3. Evaluate 4-model transfer (2024 -> 2025 and reverse 2025 -> 2024)
    p24_glob4 = normalize_probs(sum(w * p for w, p in zip(anchor4, m24_list)))
    p25_glob4 = normalize_probs(sum(w * p for w, p in zip(anchor4, m25_list)))
    p25_reg_from24 = apply_regime4(m25_list, u25["unseen_any"], w24_seen, w24_uns)
    p24_reg_from25 = apply_regime4(m24_list, u24["unseen_any"], w25_seen, w25_uns)
    p25_cls_from24 = apply_class_weight_matrix(m25_list, W24_cls)
    p24_cls_from25 = apply_class_weight_matrix(m24_list, W25_cls)

    # Symmetric 4-model averaged class weights & regime weights
    w_sym_seen = 0.5 * (w24_seen + w25_seen)
    w_sym_uns = 0.5 * (w24_uns + w25_uns)
    p25_reg_sym = apply_regime4(m25_list, u25["unseen_any"], w_sym_seen, w_sym_uns)
    p24_reg_sym = apply_regime4(m24_list, u24["unseen_any"], w_sym_seen, w_sym_uns)

    # 4. Also test 6-model [EXP001, EXP003, EXP005, EXP_B, LR2, NN] conditional blending on 2025 via 5-fold match-grouped OOF!
    # Anchor weights = C3_Blend: [0.175, 0.175, 0.175, 0.175, 0.20, 0.10]
    m25_6list = [p25_1, p25_3, p25_5, p25_b, p25_lr, p25_nn]
    anchor6 = np.array([0.175, 0.175, 0.175, 0.175, 0.20, 0.10], dtype=np.float64)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    p25_6reg_oof = np.empty_like(p25_c3)
    p25_6cls_oof = np.empty_like(p25_c3)
    fold_ws_seen, fold_ws_uns = [], []
    for tr_i, va_i in sgkf.split(v25, y25_idx, m25):
        s_tr = tr_i[~u25["unseen_any"][tr_i]]
        u_tr = tr_i[u25["unseen_any"][tr_i]]
        ws = fit_simplex_weights_ll([p[s_tr] for p in m25_6list], y25_idx[s_tr], anchor6, l2_anchor=0.05)
        wu = fit_simplex_weights_ll([p[u_tr] for p in m25_6list], y25_idx[u_tr], anchor6, l2_anchor=0.05)
        fold_ws_seen.append(ws); fold_ws_uns.append(wu)
        p25_6reg_oof[va_i] = apply_regime4([p[va_i] for p in m25_6list], u25["unseen_any"][va_i], ws, wu)

        W_f = fit_class_weight_matrix_ll([p[tr_i] for p in m25_6list], y25_idx[tr_i], anchor6, l2_anchor=0.10)
        p25_6cls_oof[va_i] = apply_class_weight_matrix([p[va_i] for p in m25_6list], W_f)

    mean_ws_seen = np.mean(fold_ws_seen, axis=0)
    mean_ws_uns = np.mean(fold_ws_uns, axis=0)
    print("\n6-Model [01, 03, 05, B, LR2, NN] Mean 5-Fold Match-OOF Regime Weights:")
    print("  seen  :", np.round(mean_ws_seen, 4))
    print("  unseen:", np.round(mean_ws_uns, 4))

    # Also test a simple pre-specified unseen protection blend on C3/EXP6:
    # seen: C3 [0.175,0.175,0.175,0.175,0.20,0.10]; unseen_any: drop EXP_B & shift to EXP001+LR2+NN -> [0.35, 0.15, 0.15, 0.00, 0.20, 0.15]
    p25_c3_uprot = apply_regime4(
        m25_6list,
        u25["unseen_any"],
        np.array([0.15, 0.15, 0.15, 0.25, 0.20, 0.10]),
        np.array([0.35, 0.10, 0.20, 0.00, 0.20, 0.15]),
    )

    def summarize(name: str, p24: np.ndarray | None, p25: np.ndarray) -> dict[str, object]:
        row: dict[str, object] = {"Model": name}
        if p24 is not None:
            p24n = normalize_probs(p24)
            pr24_002 = np.array([classes[i] for i in np.argmax(p24n * m002[None, :], axis=1)])
            pr24_011 = np.array([classes[i] for i in np.argmax(p24n * m011[None, :], axis=1)])
            row["24_LL"] = float(log_loss(y24_str, p24n, labels=classes))
            row["24_002"] = macro_f1_idx(y24_idx, np.argmax(p24n * m002[None, :], axis=1), len(classes))
            row["24_011"] = macro_f1_idx(y24_idx, np.argmax(p24n * m011[None, :], axis=1), len(classes))
            row["24_testW_011"] = weighted_macro_f1(y24_str, pr24_011, classes, w24)
        else:
            row["24_LL"] = row["24_002"] = row["24_011"] = row["24_testW_011"] = np.nan

        p25n = normalize_probs(p25)
        pr25_002 = np.array([classes[i] for i in np.argmax(p25n * m002[None, :], axis=1)])
        pr25_011 = np.array([classes[i] for i in np.argmax(p25n * m011[None, :], axis=1)])
        u25_m = u25["unseen_any"]
        row["25_LL"] = float(log_loss(y25_str, p25n, labels=classes))
        row["25_testW_LL"] = float(log_loss(y25_str, p25n, labels=classes, sample_weight=w25))
        row["25_002"] = macro_f1_idx(y25_idx, np.argmax(p25n * m002[None, :], axis=1), len(classes))
        row["25_011"] = macro_f1_idx(y25_idx, np.argmax(p25n * m011[None, :], axis=1), len(classes))
        row["25_testW_011"] = weighted_macro_f1(y25_str, pr25_011, classes, w25)
        row["25_uns_LL"] = float(log_loss(y25_str[u25_m], p25n[u25_m], labels=classes))
        row["25_uns_011"] = macro_f1_idx(y25_idx[u25_m], np.argmax(p25n[u25_m] * m011[None, :], axis=1), len(classes))
        return row

    rows = [
        summarize("SUB002 (70_05+20_LR+10_NN)", p24_sub, p25_sub),
        summarize("4M_Global (20_01+50_05+20_LR+10_NN)", p24_glob4, p25_glob4),
        summarize("4M_Regime_CrossTransfer (24->25 / 25->24)", p24_reg_from25, p25_reg_from24),
        summarize("4M_ClassMat_CrossTransfer (24->25 / 25->24)", p24_cls_from25, p25_cls_from24),
        summarize("4M_Regime_Sym", p24_reg_sym, p25_reg_sym),
        summarize("EXP6 (70_0135+20_LR+10_NN)", None, p25_exp6),
        summarize("C3 (70_0135B+20_LR+10_NN)", None, p25_c3),
        summarize("6M_Regime_5FoldOOF", None, p25_6reg_oof),
        summarize("6M_ClassMat_5FoldOOF", None, p25_6cls_oof),
        summarize("C3_UnseenProtect_Preset", None, p25_c3_uprot),
    ]

    df_res = pd.DataFrame(rows)
    with pd.option_context("display.max_columns", 20, "display.width", 220):
        print("\n=== Task 2: Conditional Ensemble Comparison ===")
        print(df_res.round(6).to_string(index=False))

    out_json = {
        "rows": rows,
        "w24_seen": w24_seen.tolist(),
        "w24_unseen": w24_uns.tolist(),
        "w25_seen": w25_seen.tolist(),
        "w25_unseen": w25_uns.tolist(),
        "W24_class_mat": W24_cls.tolist(),
        "W25_class_mat": W25_cls.tolist(),
        "mean_6m_seen": mean_ws_seen.tolist(),
        "mean_6m_unseen": mean_ws_uns.tolist(),
    }
    (OUT_DIR / "task2_results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nTask 2 completed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()

