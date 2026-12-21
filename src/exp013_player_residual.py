"""EXP013: Conditional player-skill residual modelling on 2024 log-prob offsets -> 2025 transfer."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import OUTCOME_CLASSES, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP005_DIR = ROOT / "artifacts" / "exp005"
EXP007_DIR = ROOT / "artifacts" / "exp007"
EXP008_DIR = ROOT / "artifacts" / "exp008"
EXP010_DIR = ROOT / "artifacts" / "exp010"
EXP011_DIR = ROOT / "artifacts" / "exp011"
EXP013_DIR = ROOT / "artifacts" / "exp013"

SEED = 42
BOOTSTRAP_REPS = 1000
L2_GRID = [25.0, 50.0, 100.0, 200.0, 400.0, 800.0, 1500.0, 3000.0]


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


def fit_offset_multinomial(
    X: sparse.csr_matrix,
    offset_logits: np.ndarray,
    y_oh: np.ndarray,
    l2_alpha: float,
) -> np.ndarray:
    """Fit W (P x K) minimizing sum CE(y, softmax(offset + X @ W)) + 0.5 * l2_alpha * ||W||_F^2."""
    n_feat = X.shape[1]
    n_cls = y_oh.shape[1]
    w0 = np.zeros(n_feat * n_cls, dtype=np.float64)

    def loss_and_grad(w_flat: np.ndarray) -> tuple[float, np.ndarray]:
        W = w_flat.reshape(n_feat, n_cls)
        logits = offset_logits + X @ W
        lse = logsumexp(logits, axis=1, keepdims=True)
        log_p = logits - lse
        p = np.exp(log_p)
        ce = -float(np.sum(y_oh * log_p))
        reg = 0.5 * l2_alpha * float(np.sum(W * W))
        diff = p - y_oh
        grad_W = X.T @ diff + l2_alpha * W
        return ce + reg, grad_W.ravel()

    res = minimize(
        loss_and_grad,
        w0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 200, "ftol": 1e-10, "gtol": 1e-6},
    )
    return res.x.reshape(n_feat, n_cls)


def verify_gradient() -> float:
    """Finite-difference check for offset multinomial objective and gradient."""
    rng = np.random.default_rng(SEED)
    X = sparse.csr_matrix(rng.integers(0, 2, size=(50, 12)).astype(np.float64))
    off = rng.normal(size=(50, 7))
    y_idx = rng.integers(0, 7, size=50)
    y_oh = np.eye(7)[y_idx]
    w = rng.normal(scale=0.1, size=12 * 7)
    l2 = 10.0

    def fn_g(wv: np.ndarray) -> tuple[float, np.ndarray]:
        W = wv.reshape(12, 7)
        logits = off + X @ W
        lse = logsumexp(logits, axis=1, keepdims=True)
        lp = logits - lse
        p = np.exp(lp)
        val = -float(np.sum(y_oh * lp)) + 0.5 * l2 * float(np.sum(W * W))
        g = (X.T @ (p - y_oh) + l2 * W).ravel()
        return val, g

    _, g_ana = fn_g(w)
    eps = 1e-6
    g_num = np.zeros_like(w)
    for i in range(len(w)):
        wp, wm = w.copy(), w.copy()
        wp[i] += eps
        wm[i] -= eps
        g_num[i] = (fn_g(wp)[0] - fn_g(wm)[0]) / (2.0 * eps)
    rel_err = float(np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num)))
    assert rel_err < 1e-8, f"Gradient check failed: rel_err={rel_err}"
    return rel_err


def build_design_matrix(
    df_fit: pd.DataFrame,
    df_eval: pd.DataFrame,
    include_context: bool,
    only_context: bool = False,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, OneHotEncoder | None, list[str], list[str]]:
    """Build sparse OHE design matrix strictly fit on 2024; unseen identities map to all zeros."""
    id_cols = ["batter_id", "bowler_id", "venue_id"] if not only_context else []
    cat_cols = list(id_cols)
    if include_context or only_context:
        cat_cols.append("bat_hand_x_bowl_style")

    parts_fit = []
    parts_eval = []
    ohe = None
    feat_names: list[str] = []

    if cat_cols:
        ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float64, sparse_output=True)
        X_fit_cat = ohe.fit_transform(df_fit[cat_cols].astype(str))
        X_eval_cat = ohe.transform(df_eval[cat_cols].astype(str))
        parts_fit.append(X_fit_cat)
        parts_eval.append(X_eval_cat)
        feat_names.extend(list(ohe.get_feature_names_out(cat_cols)))

    if include_context or only_context:
        r24 = sparse.csr_matrix(df_fit[["rrr_easy_le6"]].to_numpy(dtype=np.float64))
        r25 = sparse.csr_matrix(df_eval[["rrr_easy_le6"]].to_numpy(dtype=np.float64))
        parts_fit.append(r24)
        parts_eval.append(r25)
        feat_names.append("rrr_easy_le6")

    X_fit = sparse.hstack(parts_fit, format="csr")
    X_eval = sparse.hstack(parts_eval, format="csr")
    return X_fit, X_eval, ohe, feat_names, cat_cols


def evaluate_probs(
    probs: np.ndarray,
    y_true: np.ndarray,
    classes: list[str],
    mult_002: np.ndarray,
    mult_011: np.ndarray,
) -> dict[str, object]:
    p_norm = probs / probs.sum(axis=1, keepdims=True)
    assert np.isfinite(p_norm).all()
    assert np.allclose(p_norm.sum(axis=1), 1.0, atol=1e-12)

    pred_arg = np.array([classes[i] for i in np.argmax(p_norm, axis=1)])
    pred_002 = np.array([classes[i] for i in np.argmax(p_norm * mult_002[None, :], axis=1)])
    pred_011 = np.array([classes[i] for i in np.argmax(p_norm * mult_011[None, :], axis=1)])
    rep_011 = classification_report(y_true, pred_011, labels=classes, output_dict=True, zero_division=0)
    return {
        "logloss": float(log_loss(y_true, p_norm, labels=classes)),
        "argmax_f1": macro_f1(y_true, pred_arg, classes),
        "exp002_f1": macro_f1(y_true, pred_002, classes),
        "exp011_f1": macro_f1(y_true, pred_011, classes),
        "exp011_acc": float(accuracy_score(y_true, pred_011)),
        "per_class_f1_011": {c: float(rep_011[c]["f1-score"]) for c in classes},
        "pred_002": pred_002,
        "pred_011": pred_011,
        "probs": p_norm,
    }


def main() -> None:
    t0 = time.perf_counter()
    EXP013_DIR.mkdir(parents=True, exist_ok=True)
    rel_err = verify_gradient()
    print(f"Gradient check passed (rel_err={rel_err:.3e})")

    rule_002 = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    rule_011 = json.loads((EXP011_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    classes: list[str] = rule_002["classes"]
    assert rule_011["classes"] == classes
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    mult_002 = np.array([float(rule_002["multipliers"][c]) for c in classes], dtype=np.float64)
    mult_011 = np.array([float(rule_011["multipliers"][c]) for c in classes], dtype=np.float64)

    # 1. Load raw data & players for bat_hand_x_bowl_style & rrr_easy_le6
    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    players, _ = load_reference_tables(DATA_DIR)
    bat_hand_map = players.set_index("player_id")["bat_hand"].to_dict()
    bowl_style_map = players.set_index("player_id")["bowl_style"].to_dict()

    def prepare_season_df(season: int) -> pd.DataFrame:
        sub = raw_train[raw_train["season"] == season].reset_index(drop=True)
        bh = sub["batter_id"].map(bat_hand_map).fillna("__MISSING__").astype(str)
        bs = sub["bowler_id"].map(bowl_style_map).fillna("__MISSING__").astype(str)
        sub["bat_hand_x_bowl_style"] = bh + "_" + bs
        rrr = np.where(
            sub["innings"].to_numpy() == 2,
            (sub["target"].to_numpy(dtype=float) - sub["score"].to_numpy(dtype=float))
            * 6.0
            / sub["balls_remaining"].to_numpy(dtype=float),
            np.nan,
        )
        sub["rrr_easy_le6"] = ((~np.isnan(rrr)) & (rrr <= 6.0)).astype(np.float64)
        return sub

    df24_raw = prepare_season_df(2024)
    df25_raw = prepare_season_df(2025)
    tr22_23 = raw_train[raw_train["season"] <= 2023]
    tr22_24 = raw_train[raw_train["season"] <= 2024]

    # 2. Load exact SUB002 ensemble probabilities for 2024 (EXP010) and 2025 (EXP005+EXP007+EXP008)
    df24_p = pd.read_csv(EXP010_DIR / "val24_probs.csv")
    assert (df24_p["id"].to_numpy() == df24_raw["id"].to_numpy()).all()
    assert (df24_p["label"].to_numpy() == df24_raw["label"].to_numpy()).all()
    p24_base = df24_p[[f"Blend_70_05_20_LR_10_NN_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    p24_base = p24_base / p24_base.sum(axis=1, keepdims=True)
    off24 = np.log(np.clip(p24_base, 1e-12, 1.0))

    df25_5 = pd.read_csv(EXP005_DIR / "val_probs.csv")
    df25_7 = pd.read_csv(EXP007_DIR / "val_probs_lr.csv")
    df25_8 = pd.read_csv(EXP008_DIR / "val_probs_nn.csv")
    assert (df25_5["id"].to_numpy() == df25_raw["id"].to_numpy()).all()
    assert (df25_7["id"].to_numpy() == df25_raw["id"].to_numpy()).all()
    assert (df25_8["id"].to_numpy() == df25_raw["id"].to_numpy()).all()
    pcols = [f"prob_{c}" for c in classes]
    p25_5 = df25_5[pcols].to_numpy(dtype=np.float64)
    p25_7 = df25_7[[f"lr2_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    p25_7 = p25_7 / p25_7.sum(axis=1, keepdims=True)
    p25_8 = df25_8[pcols].to_numpy(dtype=np.float64)
    p25_base = 0.70 * p25_5 + 0.20 * p25_7 + 0.10 * p25_8
    p25_base = p25_base / p25_base.sum(axis=1, keepdims=True)
    off25 = np.log(np.clip(p25_base, 1e-12, 1.0))

    y24 = df24_raw["label"].to_numpy()
    y25 = df25_raw["label"].to_numpy()
    m25 = df25_raw["match_id"].to_numpy()
    y24_oh = np.eye(len(classes), dtype=np.float64)[[cls_to_idx[y] for y in y24]]

    # 3. 5-fold match-disjoint CV strictly inside 2024 to choose L2 regularization (no 2025 leakage)
    rng = np.random.default_rng(SEED)
    matches24 = rng.permutation(df24_raw["match_id"].unique())
    folds24 = np.array_split(matches24, 5)
    fold_masks = [df24_raw["match_id"].isin(set(f)).to_numpy() for f in folds24]

    specs = [
        ("Resid_IDs", False, False),
        ("Resid_IDs_Context", True, False),
        ("Resid_ContextOnly", True, True),
    ]

    chosen_configs = {}
    cv_curves = {}
    for sname, inc_ctx, only_ctx in specs:
        X24_full, X25_full, ohe, feat_names, cat_cols = build_design_matrix(
            df24_raw, df25_raw, include_context=inc_ctx, only_context=only_ctx
        )
        print(f"\n=== 5-Fold Match CV inside 2024: {sname} (dims={X24_full.shape[1]}) ===")
        curve = []
        best_l2 = None
        best_cv_ll = 1e9
        base_cv_ll = float(log_loss(y24, p24_base, labels=classes))

        for l2 in L2_GRID:
            oof_probs = np.zeros_like(p24_base)
            for k in range(5):
                va_m = fold_masks[k]
                tr_m = ~va_m
                # Re-encode per CV fold so unseen fold identities strictly get zero adjustment
                X_f_tr, X_f_va, _, _, _ = build_design_matrix(
                    df24_raw.loc[tr_m], df24_raw.loc[va_m], include_context=inc_ctx, only_context=only_ctx
                )
                W_k = fit_offset_multinomial(X_f_tr, off24[tr_m], y24_oh[tr_m], l2_alpha=l2)
                oof_probs[va_m] = softmax(off24[va_m] + X_f_va @ W_k, axis=1)
            cv_ll = float(log_loss(y24, oof_probs, labels=classes))
            cv_f1_011 = macro_f1(y24, np.array([classes[i] for i in np.argmax(oof_probs * mult_011[None, :], axis=1)]), classes)
            curve.append({"l2_alpha": l2, "oof24_logloss": cv_ll, "d_oof24_ll": cv_ll - base_cv_ll, "oof24_f1_011": cv_f1_011})
            if cv_ll < best_cv_ll:
                best_cv_ll = cv_ll
                best_l2 = l2
        cv_df = pd.DataFrame(curve)
        print(cv_df.round(6).to_string(index=False))
        print(f"  Base 2024 LogLoss={base_cv_ll:.6f} -> Selected L2={best_l2} (OOF LL={best_cv_ll:.6f}, dLL={best_cv_ll - base_cv_ll:+.6f})")
        cv_curves[sname] = curve
        chosen_configs[sname] = {
            "l2_alpha": best_l2,
            "inc_ctx": inc_ctx,
            "only_ctx": only_ctx,
            "X24": X24_full,
            "X25": X25_full,
            "ohe": ohe,
            "feat_names": feat_names,
            "cat_cols": cat_cols,
        }

    # 4. Fit on full 2024 -> Evaluate transfer to 2025
    base25_eval = evaluate_probs(p25_base, y25, classes, mult_002, mult_011)
    print(f"\n=== 2025 Transfer Evaluation (N={len(y25):,}, 1150 matches) ===")
    print(
        f"Base_SUB002 -> LogLoss={base25_eval['logloss']:.6f} | argmax_F1={base25_eval['argmax_f1']:.6f} | "
        f"EXP002_F1={base25_eval['exp002_f1']:.6f} | EXP011_F1={base25_eval['exp011_f1']:.6f}"
    )

    seen24_bat = set(df24_raw["batter_id"])
    seen24_bowl = set(df24_raw["bowler_id"])
    seen24_venue = set(df24_raw["venue_id"])
    seen22_24_bat = set(tr22_24["batter_id"])
    seen22_24_ns = set(tr22_24["non_striker_id"])
    seen22_24_bowl = set(tr22_24["bowler_id"])

    unseen25_vs_24_both = (~df25_raw["batter_id"].isin(seen24_bat)) & (~df25_raw["bowler_id"].isin(seen24_bowl))
    unseen25_vs_24_any = (~df25_raw["batter_id"].isin(seen24_bat)) | (~df25_raw["bowler_id"].isin(seen24_bowl))
    unseen25_vs_22_24_any = (
        (~df25_raw["batter_id"].isin(seen22_24_bat))
        | (~df25_raw["non_striker_id"].isin(seen22_24_ns))
        | (~df25_raw["bowler_id"].isin(seen22_24_bowl))
    ).to_numpy()

    results_25 = []
    boot_rows = []
    unseen_rows = []
    weight_diags = {}
    per_class_rows = {"Base_SUB002": base25_eval["per_class_f1_011"]}
    model_evals = {"Base_SUB002": base25_eval}

    # Also evaluate strong regularization reference levels alongside CV-selected L2
    eval_runs = []
    for sname in ["Resid_IDs", "Resid_IDs_Context", "Resid_ContextOnly"]:
        cv_l2 = chosen_configs[sname]["l2_alpha"]
        eval_runs.append((sname, cv_l2, sname))
        if sname != "Resid_ContextOnly":
            for reg_l2 in (200.0, 800.0, 1500.0, 3000.0):
                if reg_l2 != cv_l2:
                    eval_runs.append((f"{sname}_L2_{int(reg_l2)}", reg_l2, sname))

    for rname, l2_val, sname in eval_runs:
        cfg = chosen_configs[sname]
        W = fit_offset_multinomial(cfg["X24"], off24, y24_oh, l2_alpha=l2_val)
        adj25 = cfg["X25"] @ W

        # Verify unseen batter/bowler/venue identities get strictly 0 adjustment from ID columns
        if not cfg["only_ctx"] and cfg["ohe"] is not None:
            id_slice = sum(len(cats) for cats in cfg["ohe"].categories_[:3])
            no_seen_id_mask = (
                (~df25_raw["batter_id"].isin(seen24_bat))
                & (~df25_raw["bowler_id"].isin(seen24_bowl))
                & (~df25_raw["venue_id"].isin(seen24_venue))
            ).to_numpy()
            if no_seen_id_mask.any():
                assert np.allclose((cfg["X25"][:, :id_slice] @ W[:id_slice])[no_seen_id_mask], 0.0)
            # Check unseen batter-only rows get zero contribution from batter_id block
            n_bat_cols = len(cfg["ohe"].categories_[0])
            unseen_bat_m = (~df25_raw["batter_id"].isin(seen24_bat)).to_numpy()
            assert np.allclose((cfg["X25"][:, :n_bat_cols] @ W[:n_bat_cols])[unseen_bat_m], 0.0)

        p25_corr = softmax(off25 + adj25, axis=1)
        ev = evaluate_probs(p25_corr, y25, classes, mult_002, mult_011)
        model_evals[rname] = ev
        per_class_rows[rname] = ev["per_class_f1_011"]

        b_002 = paired_match_bootstrap_ci(m25, y25, base25_eval["pred_002"], ev["pred_002"], classes)
        b_011 = paired_match_bootstrap_ci(m25, y25, base25_eval["pred_011"], ev["pred_011"], classes)

        results_25.append(
            {
                "model": rname,
                "l2_alpha": l2_val,
                "logloss": ev["logloss"],
                "d_ll": ev["logloss"] - base25_eval["logloss"],
                "argmax_f1": ev["argmax_f1"],
                "exp002_f1": ev["exp002_f1"],
                "d_exp002_f1": ev["exp002_f1"] - base25_eval["exp002_f1"],
                "exp011_f1": ev["exp011_f1"],
                "d_exp011_f1": ev["exp011_f1"] - base25_eval["exp011_f1"],
                "exp011_acc": ev["exp011_acc"],
            }
        )
        boot_rows.append(
            {
                "model": rname,
                "rule": "EXP002",
                "delta": b_002["observed_delta"],
                "ci95_low": b_002["ci95_low"],
                "ci95_high": b_002["ci95_high"],
                "P(>0)": b_002["prob_positive"],
            }
        )
        boot_rows.append(
            {
                "model": rname,
                "rule": "EXP011",
                "delta": b_011["observed_delta"],
                "ci95_low": b_011["ci95_low"],
                "ci95_high": b_011["ci95_high"],
                "P(>0)": b_011["prob_positive"],
            }
        )

        # Unseen-player subsets (both vs 2024 residual fit set and vs 2022-2024 base set)
        for sub_name, mask in [
            ("vs24_all_id_seen", (~unseen25_vs_24_any).to_numpy()),
            ("vs24_unseen_bat_or_bowl", unseen25_vs_24_any.to_numpy()),
            ("vs24_unseen_both_bat_bowl", unseen25_vs_24_both.to_numpy()),
            ("vs22_24_all_seen", ~unseen25_vs_22_24_any),
            ("vs22_24_unseen_any", unseen25_vs_22_24_any),
        ]:
            unseen_rows.append(
                {
                    "model": rname,
                    "subset": sub_name,
                    "N": int(mask.sum()),
                    "base_ll": float(log_loss(y25[mask], p25_base[mask], labels=classes)),
                    "corr_ll": float(log_loss(y25[mask], ev["probs"][mask], labels=classes)),
                    "base_f1_011": macro_f1(y25[mask], base25_eval["pred_011"][mask], classes),
                    "corr_f1_011": macro_f1(y25[mask], ev["pred_011"][mask], classes),
                }
            )

        # Weight diagnostics
        fn = cfg["feat_names"]
        w_abs_max = np.max(np.abs(W), axis=1)
        top_idx = np.argsort(w_abs_max)[::-1][:10]
        weight_diags[rname] = {
            "adj25_mean_abs": float(np.mean(np.abs(adj25))),
            "adj25_max_abs": float(np.max(np.abs(adj25))),
            "pct_rows_nonzero_adj": float((np.max(np.abs(adj25), axis=1) > 0).mean() * 100.0),
            "W_frobenius_norm": float(np.linalg.norm(W)),
            "top_features": [
                {
                    "feature": fn[i],
                    "max_abs": float(w_abs_max[i]),
                    "weights": {c: round(float(W[i, j]), 4) for j, c in enumerate(classes)},
                }
                for i in top_idx
            ],
        }

    res_df = pd.DataFrame(results_25)
    print("\n=== 2025 Model Comparison Table ===")
    print(res_df.round(6).to_string(index=False))

    print("\n=== Paired Match-Bootstrap CIs vs Base_SUB002 (2025, B=1000) ===")
    print(pd.DataFrame(boot_rows).round(6).to_string(index=False))

    print("\n=== 2025 Per-Class F1 (EXP011 Rule) ===")
    print(pd.DataFrame(per_class_rows).T[classes].round(4).to_string())

    u_df = pd.DataFrame(unseen_rows)
    u_df["d_ll"] = u_df["corr_ll"] - u_df["base_ll"]
    u_df["d_f1_011"] = u_df["corr_f1_011"] - u_df["base_f1_011"]
    print("\n=== 2025 Seen vs Unseen-Player Subsets ===")
    print(u_df[u_df["model"].isin(["Resid_IDs", "Resid_IDs_Context", "Resid_ContextOnly"])].round(6).to_string(index=False))

    for k in ["Resid_IDs", "Resid_IDs_Context"]:
        print(f"\n=== Weight Diagnostics ({k}) ===")
        print(
            f"  adj25 mean|delta|={weight_diags[k]['adj25_mean_abs']:.5f}, max|delta|={weight_diags[k]['adj25_max_abs']:.5f}, "
            f"W_norm={weight_diags[k]['W_frobenius_norm']:.4f}"
        )
        for tf in weight_diags[k]["top_features"][:5]:
            print(f"    {tf['feature']:42s} max={tf['max_abs']:.4f} {tf['weights']}")

    # Success criterion check: +0.005 Macro-F1 on 2025 without worsening log loss
    best_model = max(results_25, key=lambda r: max(r["d_exp002_f1"], r["d_exp011_f1"]))
    criterion_met = bool(
        any(
            (r["d_ll"] <= 0.0) and (max(r["d_exp002_f1"], r["d_exp011_f1"]) >= 0.005)
            for r in results_25
        )
    )
    print(f"\nSuccess criterion (+0.005 Macro-F1 on 2025 without worsening LogLoss): {'MET' if criterion_met else 'NOT MET'}")

    # Save metrics & strongest candidate 2025 probabilities for inspection
    best_name = max(results_25, key=lambda r: r["exp011_f1"])["model"]
    out_probs = df25_raw[["id", "match_id", "season", "label"]].copy()
    for j, c in enumerate(classes):
        out_probs[f"prob_{c}"] = model_evals[best_name]["probs"][:, j]
    out_probs.to_csv(EXP013_DIR / "val25_corrected_probs.csv", index=False)

    payload = {
        "experiment": "EXP013",
        "seed": SEED,
        "grad_check_rel_err": rel_err,
        "base_2025": {
            "logloss": base25_eval["logloss"],
            "argmax_f1": base25_eval["argmax_f1"],
            "exp002_f1": base25_eval["exp002_f1"],
            "exp011_f1": base25_eval["exp011_f1"],
            "per_class_f1_011": base25_eval["per_class_f1_011"],
        },
        "cv_2024_curves": cv_curves,
        "results_2025": results_25,
        "bootstrap_2025": boot_rows,
        "per_class_f1_2025_011": per_class_rows,
        "unseen_subsets_2025": u_df.to_dict(orient="records"),
        "weight_diagnostics": weight_diags,
        "success_criterion_met": criterion_met,
        "best_model_by_exp011_f1": best_name,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (EXP013_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved EXP013 artifacts to {EXP013_DIR} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
