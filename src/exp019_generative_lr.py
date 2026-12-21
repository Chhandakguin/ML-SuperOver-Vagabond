"""EXP019: Structured generative-inspired sparse multinomial logistic regression with block-scaled interactions."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exp007_linear_feasibility import build_lr_nonlinear_matrices
from src.exp014_distribution_shift import weighted_macro_f1
from src.exp014_phase3_prototype import estimate_source_to_target_weights
from src.exp018_features import derive_pace_spin
from src.features import OUTCOME_CLASSES, TARGET_COL, build_features, load_reference_tables
from src.train_exp005 import paired_match_bootstrap_ci

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP001_DIR = ROOT / "artifacts" / "exp001"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP003_DIR = ROOT / "artifacts" / "exp003"
EXP005_DIR = ROOT / "artifacts" / "exp005"
EXP007_DIR = ROOT / "artifacts" / "exp007"
EXP008_DIR = ROOT / "artifacts" / "exp008"
EXP011_DIR = ROOT / "artifacts" / "exp011"
EXP018_DIR = ROOT / "artifacts" / "exp018"
EXP019_DIR = ROOT / "artifacts" / "exp019"
FINAL_OPT_DIR = ROOT / "artifacts" / "final_opt"

SEED = 42
TRAIN_SEASONS = (2022, 2023, 2024)
VAL_SEASON = 2025


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))


def build_discovered_cricket_signals(X: pd.DataFrame, raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build empirically discovered pre-delivery numeric indicators and interaction strings."""
    num = pd.DataFrame(index=X.index)

    is_inn2 = (X["innings"].to_numpy() == 2).astype(np.float32)
    rrr = np.where(is_inn2 == 1, np.clip(X["required_run_rate"].fillna(12.0).to_numpy(dtype=float), -10.0, 60.0), 12.0)
    num["rrr_easy_le6"] = ((is_inn2 == 1) & (rrr <= 6.0)).astype(np.float32)
    num["rrr_hinge_below6"] = np.where(is_inn2 == 1, np.maximum(0.0, 6.0 - rrr), 0.0).astype(np.float32)
    num["rrr_hinge_above6"] = np.where(is_inn2 == 1, np.maximum(0.0, rrr - 6.0), 0.0).astype(np.float32)
    num["rrr_very_high_ge18"] = ((is_inn2 == 1) & (rrr >= 18.0)).astype(np.float32)

    # Batter establishment thresholds
    bb = X["batter_balls"].to_numpy(dtype=float)
    tow = X["this_over_wickets"].to_numpy(dtype=float)
    bw = X["bowler_wickets"].to_numpy(dtype=float)
    num["bat_bb0"] = (bb == 0).astype(np.float32)
    num["bat_bb1_2"] = ((bb >= 1) & (bb <= 2)).astype(np.float32)
    num["bat_bb3_5"] = ((bb >= 3) & (bb <= 5)).astype(np.float32)
    num["bat_bb6_15"] = ((bb >= 6) & (bb <= 15)).astype(np.float32)
    num["bat_bb16p"] = (bb >= 16).astype(np.float32)

    # Non-monotonic within-over extra regimes
    to_ex = X["this_over_extras"].to_numpy(dtype=float)
    st = X["this_over_extra_streak"].to_numpy(dtype=float)
    dew = X["dew"].fillna(0).to_numpy(dtype=float)
    num["ex1_st0"] = ((to_ex == 1) & (st == 0)).astype(np.float32)
    num["ex1_st1"] = ((to_ex == 1) & (st > 0)).astype(np.float32)
    num["ex2_st0"] = ((to_ex == 2) & (st == 0)).astype(np.float32)
    num["ex2_st1"] = ((to_ex == 2) & (st > 0)).astype(np.float32)
    num["ex3p_st0"] = ((to_ex >= 3) & (st == 0)).astype(np.float32)
    num["ex3_st1"] = ((to_ex == 3) & (st > 0)).astype(np.float32)
    num["ex4p_st1"] = ((to_ex >= 4) & (st > 0)).astype(np.float32)
    num["ex1_st0_x_dew"] = (num["ex1_st0"] * dew).astype(np.float32)
    num["ex_gt0_x_dew"] = (((to_ex > 0) & (dew == 1))).astype(np.float32)

    # Multi-wicket over pressure & bowling acceleration
    bwl_b = X["bowler_balls"].to_numpy(dtype=float)
    bwl_r = X["bowler_runs"].to_numpy(dtype=float)
    to_legal = np.maximum(X["this_over_len"].to_numpy(dtype=float) - to_ex, 0.0)
    prior_bw = np.maximum(bw - tow, 0.0)
    prior_bb = np.maximum(bwl_b - to_legal, 0.0)

    num["tow_1"] = (tow == 1).astype(np.float32)
    num["tow_2p"] = (tow >= 2).astype(np.float32)
    num["bw_0"] = (bw == 0).astype(np.float32)
    num["bw_1"] = (bw == 1).astype(np.float32)
    num["bw_2"] = (bw == 2).astype(np.float32)
    num["bw_3p"] = (bw >= 3).astype(np.float32)
    num["prior_bw_2p"] = (prior_bw >= 2).astype(np.float32)
    num["bb_le2_x_tow2p_x_bw2p"] = ((bb <= 2) & (tow >= 2) & (bw >= 2)).astype(np.float32)
    num["bb_le2_x_tow2p"] = ((bb <= 2) & (tow >= 2)).astype(np.float32)
    num["bb_ge3_x_tow1_x_bw2p"] = ((bb >= 3) & (tow == 1) & (bw >= 2)).astype(np.float32)
    num["bb_1_2_x_tow0"] = ((bb >= 1) & (bb <= 2) & (tow == 0)).astype(np.float32)
    num["bwl_13_18_x_bw3p"] = ((bwl_b >= 13) & (bwl_b <= 18) & (bw >= 3)).astype(np.float32)
    num["bayes_bw_rate"] = ((bw + 12.0 * X["bowler_hist_prob_wicket"].to_numpy(dtype=float)) / (bwl_b + 12.0)).astype(np.float32)
    num["prior_wkt_rate"] = np.where(prior_bb > 0, prior_bw / np.maximum(prior_bb, 1.0), 0.0).astype(np.float32)

    econ = np.where(bwl_b > 0, bwl_r * 6.0 / np.maximum(bwl_b, 1.0), 8.5)
    num["bwl_bb0"] = (bwl_b == 0).astype(np.float32)
    num["bwl_econ_lt5"] = ((bwl_b > 0) & (econ < 5.0)).astype(np.float32)
    num["bwl_econ_5_7"] = ((bwl_b > 0) & (econ >= 5.0) & (econ < 7.0)).astype(np.float32)
    num["bwl_econ_10_13"] = ((bwl_b > 0) & (econ >= 10.0) & (econ < 13.0)).astype(np.float32)
    num["bwl_econ_ge13"] = ((bwl_b > 0) & (econ >= 13.0)).astype(np.float32)
    num["bwl_econ_clipped"] = np.clip(econ, 0.0, 24.0).astype(np.float32)

    # Structured categorical interaction strings (low/medium/high-cardinality)
    cat = pd.DataFrame(index=X.index)
    pace_spin = derive_pace_spin(X["bowler_bowl_style"], X["field_plan"]).astype(str)
    cat["bat_x_ps"] = X["batter_id"].astype(str) + "__" + pace_spin
    cat["bat_x_bs"] = X["batter_id"].astype(str) + "__" + X["bowler_bowl_style"].astype(str)
    cat["bat_x_fp"] = X["batter_id"].astype(str) + "__" + X["field_plan"].astype(str)
    cat["bwl_x_fp"] = X["bowler_id"].astype(str) + "__" + X["field_plan"].astype(str)
    cat["ven_x_pt"] = X["venue_id"].astype(str) + "__" + X["pitch"].astype(str)

    # Low-card regime interaction categoricals
    cat["fp_x_bw2p"] = X["field_plan"].astype(str) + "__" + np.where(bw >= 2, "bw2p", "bwlt2")
    cat["role_x_tow"] = X["batter_role"].astype(str) + "__" + np.clip(tow.astype(int), 0, 2).astype(str)
    cat["rrr_easy_x_wickets"] = num["rrr_easy_le6"].astype(int).astype(str) + "_" + np.clip(X["wickets"].to_numpy(dtype=int), 0, 7).astype(str)

    return num, cat


def main() -> None:
    t0 = time.perf_counter()
    EXP019_DIR.mkdir(parents=True, exist_ok=True)

    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    raw_test = pd.read_csv(DATA_DIR / "test.csv")
    players, venues = load_reference_tables(DATA_DIR)

    train_df = raw_train[raw_train["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    val_df = raw_train[raw_train["season"] == VAL_SEASON].reset_index(drop=True)
    y_train = train_df[TARGET_COL].to_numpy()
    y_val = val_df[TARGET_COL].to_numpy()
    m_val = val_df["match_id"].to_numpy()

    t_feat = time.perf_counter()
    X_tr_raw, cat_cols = build_features(
        train_df, players, venues, include_player_history=True, history_df=train_df, include_sequence_features=True
    )
    X_va_raw, _ = build_features(
        val_df, players, venues, include_player_history=True, history_df=train_df, include_sequence_features=True
    )

    # Base EXP007 nonlinear matrix (2804 sparse features)
    X_tr_base, X_va_base = build_lr_nonlinear_matrices(X_tr_raw, X_va_raw, train_df, val_df, cat_cols)

    # Discovered cricket signal indicators + low-card categoricals
    sig_num_tr, sig_cat_tr = build_discovered_cricket_signals(X_tr_raw, train_df)
    sig_num_va, sig_cat_va = build_discovered_cricket_signals(X_va_raw, val_df)

    scaler_sig = StandardScaler()
    X_tr_signum = sparse.csr_matrix(scaler_sig.fit_transform(sig_num_tr).astype(np.float32))
    X_va_signum = sparse.csr_matrix(scaler_sig.transform(sig_num_va).astype(np.float32))

    low_cols = ["fp_x_bw2p", "role_x_tow", "rrr_easy_x_wickets"]
    ohe_low = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
    X_tr_low = ohe_low.fit_transform(sig_cat_tr[low_cols])
    X_va_low = ohe_low.transform(sig_cat_va[low_cols])

    # High-card categorical interaction blocks with block-wise scaling (stronger L2 shrinkage than marginals!)
    # Scaling feature block by gamma multiplies its L2 penalty by 1 / gamma^2.
    block_specs = [
        ("bat_x_ps", 0.45, 5),     # ~4.9x stronger L2
        ("bat_x_fp", 0.35, 8),     # ~8.2x stronger L2
        ("bat_x_bs", 0.30, 8),     # ~11.1x stronger L2
        ("bwl_x_fp", 0.35, 8),     # ~8.2x stronger L2
        ("ven_x_pt", 0.60, 5),     # ~2.8x stronger L2
    ]
    tr_blocks = [X_tr_base, X_tr_signum, X_tr_low]
    va_blocks = [X_va_base, X_va_signum, X_va_low]
    block_info = {}
    for col, gamma, min_freq in block_specs:
        ohe_b = OneHotEncoder(handle_unknown="ignore", min_frequency=min_freq, dtype=np.float32)
        B_tr = ohe_b.fit_transform(sig_cat_tr[[col]]) * np.float32(gamma)
        B_va = ohe_b.transform(sig_cat_va[[col]]) * np.float32(gamma)
        tr_blocks.append(B_tr)
        va_blocks.append(B_va)
        block_info[col] = {"cols": int(B_tr.shape[1]), "gamma": gamma, "l2_mult": round(1.0 / (gamma ** 2), 2), "min_freq": min_freq}

    X_tr_all = sparse.hstack(tr_blocks, format="csr")
    X_va_all = sparse.hstack(va_blocks, format="csr")
    feat_time = time.perf_counter() - t_feat

    print(f"EXP019 Sparse Matrix: train={X_tr_all.shape}, val={X_va_all.shape}, feat_time={feat_time:.2f}s")
    print("Block dims & L2 multipliers:", block_info)

    # Fit joint multinomial logistic regression
    t_fit = time.perf_counter()
    clf = LogisticRegression(
        C=0.5,
        solver="lbfgs",
        max_iter=220,
        tol=1e-4,
        random_state=SEED,
    )
    clf.fit(X_tr_all, y_train)
    fit_time = time.perf_counter() - t_fit

    classes = list(clf.classes_)
    assert classes == list(OUTCOME_CLASSES)
    n_iter = int(clf.n_iter_[0]) if hasattr(clf.n_iter_, "__len__") else int(clf.n_iter_)
    probs = clf.predict_proba(X_va_all).astype(np.float64)
    probs = probs / probs.sum(axis=1, keepdims=True)
    assert np.isfinite(probs).all()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-10)
    print(f"EXP019 fit DONE in {fit_time:.1f}s (n_iter={n_iter}/{clf.max_iter})")

    # Load baselines: EXP002 rule, EXP011 rule, EXP007 LR2, EXP008 NN, SUB002, SUB006-components
    rule002 = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    rule011 = json.loads((EXP011_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    m002 = np.array([float(rule002["multipliers"][c]) for c in classes], dtype=np.float64)
    m011 = np.array([float(rule011["multipliers"][c]) for c in classes], dtype=np.float64)
    pcols = [f"prob_{c}" for c in classes]

    df1 = pd.read_csv(EXP001_DIR / "val_probs.csv")
    df3 = pd.read_csv(EXP003_DIR / "val_probs.csv")
    df5 = pd.read_csv(EXP005_DIR / "val_probs.csv")
    df7 = pd.read_csv(EXP007_DIR / "val_probs_lr.csv")
    df8 = pd.read_csv(EXP008_DIR / "val_probs_nn.csv")
    dfb = pd.read_csv(EXP018_DIR / "exp_b_oof_cond" / "val_probs.csv")

    p1 = df1[pcols].to_numpy(dtype=np.float64, copy=True); p1 = p1 / p1.sum(axis=1, keepdims=True)
    p3 = df3[pcols].to_numpy(dtype=np.float64, copy=True); p3 = p3 / p3.sum(axis=1, keepdims=True)
    p5 = df5[pcols].to_numpy(dtype=np.float64, copy=True); p5 = p5 / p5.sum(axis=1, keepdims=True)
    p7 = df7[[f"lr2_prob_{c}" for c in classes]].to_numpy(dtype=np.float64, copy=True); p7 = p7 / p7.sum(axis=1, keepdims=True)
    p8 = df8[pcols].to_numpy(dtype=np.float64, copy=True); p8 = p8 / p8.sum(axis=1, keepdims=True)
    pb = dfb[pcols].to_numpy(dtype=np.float64, copy=True); pb = pb / pb.sum(axis=1, keepdims=True)

    p_sub002 = 0.70 * p5 + 0.20 * p7 + 0.10 * p8
    p_sub002 /= p_sub002.sum(axis=1, keepdims=True)
    p_sub002_rep19 = 0.70 * p5 + 0.20 * probs + 0.10 * p8
    p_sub002_rep19 /= p_sub002_rep19.sum(axis=1, keepdims=True)
    p_sub002_avg19 = 0.70 * p5 + 0.10 * p7 + 0.10 * probs + 0.10 * p8
    p_sub002_avg19 /= p_sub002_avg19.sum(axis=1, keepdims=True)

    # Also test inside 6M_Regime (SUB006 family) replacing LR2 or splitting LR2 50/50 with EXP019
    t2 = json.loads((FINAL_OPT_DIR / "task2_results.json").read_text(encoding="utf-8"))
    tr24 = raw_train[raw_train["season"] <= 2024]
    u25_any = (
        ~val_df["batter_id"].isin(set(tr24["batter_id"].unique()))
        | ~val_df["bowler_id"].isin(set(tr24["bowler_id"].unique()))
        | ~val_df["non_striker_id"].isin(set(tr24["non_striker_id"].unique()))
    ).to_numpy()
    ws = np.array(t2["mean_6m_seen"], dtype=np.float64); ws /= ws.sum()
    wu = np.array(t2["mean_6m_unseen"], dtype=np.float64); wu /= wu.sum()

    def build_6m_reg(lr_probs: np.ndarray) -> np.ndarray:
        ml = [p1, p3, p5, pb, lr_probs, p8]
        out = np.empty_like(p5)
        sm = ~u25_any
        out[sm] = sum(w * p[sm] for w, p in zip(ws, ml))
        out[u25_any] = sum(w * p[u25_any] for w, p in zip(wu, ml))
        return out / out.sum(axis=1, keepdims=True)

    p_6reg_lr7 = build_6m_reg(p7)
    p_6reg_lr19 = build_6m_reg(probs)
    p_6reg_lr_mix = build_6m_reg(0.5 * p7 + 0.5 * probs)

    w25, _, _ = estimate_source_to_target_weights(val_df, raw_test, players, venues)

    models_to_eval = [
        ("EXP007_LR_Nonlinear", p7),
        ("EXP008_NN", p8),
        ("EXP019_StructMLR", probs),
        ("Blend_50_LR7_50_EXP19", 0.5 * p7 + 0.5 * probs),
        ("SUB002 (70_05+20_LR7+10_NN)", p_sub002),
        ("SUB002_rep_EXP19", p_sub002_rep19),
        ("SUB002_mix_LR7_EXP19", p_sub002_avg19),
        ("6M_Regime_LR7", p_6reg_lr7),
        ("6M_Regime_EXP19", p_6reg_lr19),
        ("6M_Regime_mix_LR7_EXP19", p_6reg_lr_mix),
    ]

    pred_lr7_002 = np.array([classes[i] for i in np.argmax(p7 * m002[None, :], axis=1)])
    pred_nn_002 = np.array([classes[i] for i in np.argmax(p8 * m002[None, :], axis=1)])
    pred_sub2_002 = np.array([classes[i] for i in np.argmax(p_sub002 * m002[None, :], axis=1)])

    rows = []
    for mname, pr in models_to_eval:
        pr002 = np.array([classes[i] for i in np.argmax(pr * m002[None, :], axis=1)])
        pr011 = np.array([classes[i] for i in np.argmax(pr * m011[None, :], axis=1)])
        prarg = np.array([classes[i] for i in np.argmax(pr, axis=1)])
        rows.append({
            "Model": mname,
            "LogLoss": float(log_loss(y_val, pr, labels=classes)),
            "testW_LL": float(log_loss(y_val, pr, labels=classes, sample_weight=w25)),
            "Argmax_F1": macro_f1(y_val, prarg, classes),
            "EXP002_F1": macro_f1(y_val, pr002, classes),
            "testW_002_F1": weighted_macro_f1(y_val, pr002, classes, w25),
            "EXP011_F1": macro_f1(y_val, pr011, classes),
            "testW_011_F1": weighted_macro_f1(y_val, pr011, classes, w25),
        })

    print("\n=== EXP019 Evaluation on 2025 Validation ===")
    print(pd.DataFrame(rows).round(6).to_string(index=False))

    # Per-class F1 (EXP002) EXP019 vs EXP007 & EXP008
    pred_19_002 = np.array([classes[i] for i in np.argmax(probs * m002[None, :], axis=1)])
    rep7 = classification_report(y_val, pred_lr7_002, labels=classes, output_dict=True, zero_division=0)
    rep8 = classification_report(y_val, pred_nn_002, labels=classes, output_dict=True, zero_division=0)
    rep19 = classification_report(y_val, pred_19_002, labels=classes, output_dict=True, zero_division=0)
    print("\n=== Per-Class F1 (EXP002 Rule): EXP019 vs EXP007 LR_NL and EXP008_NN ===")
    pc_rows = []
    for c in classes:
        pc_rows.append({
            "class": c,
            "EXP007_F1": rep7[c]["f1-score"],
            "EXP008_NN_F1": rep8[c]["f1-score"],
            "EXP019_F1": rep19[c]["f1-score"],
            "d_vs_EXP007": rep19[c]["f1-score"] - rep7[c]["f1-score"],
            "d_vs_EXP008": rep19[c]["f1-score"] - rep8[c]["f1-score"],
        })
    print(pd.DataFrame(pc_rows).round(4).to_string(index=False))

    # Bootstraps vs EXP007 and EXP008
    b_vs_7 = paired_match_bootstrap_ci(m_val, y_val, pred_lr7_002, pred_19_002, classes)
    b_vs_8 = paired_match_bootstrap_ci(m_val, y_val, pred_nn_002, pred_19_002, classes)
    print(f"\nBootstrap EXP019 - EXP007 (EXP002): delta={b_vs_7['observed_delta']:+.6f} CI=[{b_vs_7['ci95_low']:+.6f}, {b_vs_7['ci95_high']:+.6f}] P={b_vs_7['prob_positive']:.3f}")
    print(f"Bootstrap EXP019 - EXP008_NN (EXP002): delta={b_vs_8['observed_delta']:+.6f} CI=[{b_vs_8['ci95_low']:+.6f}, {b_vs_8['ci95_high']:+.6f}] P={b_vs_8['prob_positive']:.3f}")

    # Save probs & metrics
    prob_df = pd.DataFrame(probs, columns=pcols)
    prob_df.insert(0, "id", val_df["id"].values)
    prob_df.insert(1, "label", val_df["label"].values)
    prob_df.to_csv(EXP019_DIR / "val_probs.csv", index=False)

    metrics = {
        "experiment": "EXP019",
        "shape_train": list(X_tr_all.shape),
        "n_iter": n_iter,
        "max_iter": int(clf.max_iter),
        "block_info": block_info,
        "runtime_seconds": {"feat": round(feat_time, 2), "fit": round(fit_time, 2), "total": round(time.perf_counter() - t0, 2)},
        "comparison": rows,
        "per_class": pc_rows,
        "boot_vs_exp007": b_vs_7,
        "boot_vs_exp008": b_vs_8,
    }
    (EXP019_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nEXP019 completed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
