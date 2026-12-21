"""EXP007: Alternative modelling feasibility study — multinomial logistic prototypes."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import OUTCOME_CLASSES, TARGET_COL, build_features, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP006_DIR = ROOT / "artifacts" / "exp006"
EXP007_DIR = ROOT / "artifacts" / "exp007"

SEED = 42
TRAIN_SEASONS = (2022, 2023, 2024)
VAL_SEASON = 2025


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))


def build_lr_base_matrices(
    X_tr: pd.DataFrame, X_va: pd.DataFrame, cat_cols: list[str]
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Leakage-safe preprocessing for Prototype 1: imputed/scaled numerics + OHE categoricals."""
    num_cols = [c for c in X_tr.columns if c not in cat_cols]
    imp = SimpleImputer(strategy="median", add_indicator=True)
    scaler = StandardScaler()
    ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)

    X_tr_num = scaler.fit_transform(imp.fit_transform(X_tr[num_cols])).astype(np.float32)
    X_va_num = scaler.transform(imp.transform(X_va[num_cols])).astype(np.float32)

    X_tr_cat = ohe.fit_transform(X_tr[cat_cols])
    X_va_cat = ohe.transform(X_va[cat_cols])

    return (
        sparse.hstack([sparse.csr_matrix(X_tr_num), X_tr_cat], format="csr"),
        sparse.hstack([sparse.csr_matrix(X_va_num), X_va_cat], format="csr"),
    )


def _engineer_nonlinear_frames(
    X: pd.DataFrame, raw_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create strictly pre-delivery nonlinear numeric and interaction categorical columns."""
    nl_num = pd.DataFrame(index=X.index)

    is_inn2 = (X["innings"].to_numpy() == 2).astype(np.float32)
    rrr_raw = np.where(is_inn2 == 1, X["required_run_rate"].to_numpy(dtype=float), 0.0)
    rrr_clip = np.clip(rrr_raw, -10.0, 60.0)
    runs_req_raw = np.where(is_inn2 == 1, X["runs_required"].to_numpy(dtype=float), 0.0)

    nl_num["is_inn2"] = is_inn2
    nl_num["rrr_clip"] = rrr_clip
    nl_num["rrr_log1p"] = np.log1p(np.clip(rrr_raw, 0.0, 100.0))
    nl_num["runs_req_log1p"] = np.log1p(np.clip(runs_req_raw, 0.0, 350.0))
    nl_num["rrr_x_wickets"] = rrr_clip * X["wickets"].to_numpy(dtype=float)
    nl_num["rrr_x_balls_rem"] = rrr_clip * X["balls_remaining"].to_numpy(dtype=float)

    bb = X["batter_balls"].to_numpy(dtype=float)
    nl_num["is_batter_balls_0"] = (bb == 0).astype(np.float32)
    nl_num["batter_balls_log1p"] = np.log1p(bb)
    nl_num["bowler_balls_log1p"] = np.log1p(X["bowler_balls"].to_numpy(dtype=float))
    nl_num["batter_innings_sr_filled"] = np.where(
        bb > 0, np.clip(X["batter_innings_sr"].fillna(0.0).to_numpy(dtype=float), 0.0, 400.0), 0.0
    )

    # Log-probabilities of historical outcome profiles (exact log-linear scale for logistic regression)
    for prefix in ("batter", "bowler"):
        nl_num[f"{prefix}_hist_n_log1p"] = np.log1p(X[f"{prefix}_hist_n"].to_numpy(dtype=float))
        for c in OUTCOME_CLASSES:
            p = np.clip(X[f"{prefix}_hist_prob_{c}"].to_numpy(dtype=float), 1e-4, 1.0)
            nl_num[f"{prefix}_log_hist_{c}"] = np.log(p)

    # Batter x bowler strength & probability products
    bat_sr = X["batter_career_strike_rate"].fillna(130.0).to_numpy(dtype=float)
    bowl_econ = X["bowler_career_economy"].fillna(8.5).to_numpy(dtype=float)
    nl_num["bat_sr_x_bowl_econ"] = bat_sr * bowl_econ
    nl_num["bat_sr_minus_bowl_econ10"] = bat_sr - 10.0 * bowl_econ
    for c in ("dot", "four", "six", "wicket", "extra"):
        nl_num[f"bat_x_bowl_hist_{c}"] = (
            X[f"batter_hist_prob_{c}"].to_numpy(dtype=float)
            * X[f"bowler_hist_prob_{c}"].to_numpy(dtype=float)
        )

    # Evidence-backed categorical interactions
    nl_cat = pd.DataFrame(index=X.index)
    in_over = np.where(raw_df["delivery"].to_numpy() > 1, "in", "new")
    nl_cat["in_over_x_prev"] = pd.Series(in_over, index=X.index) + "_" + X["prev_ball"]
    nl_cat["t1_x_t2"] = X["this_over_last"] + "_" + X["this_over_prev2"]
    slen_clip = np.clip(X["this_over_streak_len"].to_numpy(dtype=int), 0, 4).astype(str)
    nl_cat["streak_tok_x_len"] = X["this_over_last"] + "_" + pd.Series(slen_clip, index=X.index)
    nl_cat["pitch_x_field_plan"] = X["pitch"] + "_" + X["field_plan"]
    nl_cat["pitch_x_bowl_style"] = X["pitch"] + "_" + X["bowler_bowl_style"]
    nl_cat["field_plan_x_role"] = X["field_plan"] + "_" + X["batter_role"]
    w_bin = np.where(X["wickets"].to_numpy() <= 2, "low", np.where(X["wickets"].to_numpy() <= 5, "mid", "tail"))
    nl_cat["wickets_bin_x_role"] = pd.Series(w_bin, index=X.index) + "_" + X["batter_role"]
    nl_cat["innings_x_over"] = X["innings"].astype(str) + "_" + X["over"].astype(str)
    is_wd_prev = np.where(X["prev_ball"].to_numpy() == "wd", "wd1", "wd0")
    nl_cat["dew_style_x_wdprev"] = X["dew_x_bowl_style"] + "_" + pd.Series(is_wd_prev, index=X.index)

    return nl_num, nl_cat


def build_lr_nonlinear_matrices(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    raw_tr: pd.DataFrame,
    raw_va: pd.DataFrame,
    cat_cols: list[str],
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Leakage-safe preprocessing for Prototype 2: splines + nonlinear terms + interactions."""
    num_cols = [c for c in X_tr.columns if c not in cat_cols]
    nl_tr_num, nl_tr_cat = _engineer_nonlinear_frames(X_tr, raw_tr)
    nl_va_num, nl_va_cat = _engineer_nonlinear_frames(X_va, raw_va)

    all_tr_num = pd.concat([X_tr[num_cols], nl_tr_num], axis=1)
    all_va_num = pd.concat([X_va[num_cols], nl_va_num], axis=1)

    spline_cols = [
        "rrr_clip",
        "batter_balls",
        "batter_career_strike_rate",
        "batter_career_bat_avg",
        "batter_innings_sr_filled",
        "bowler_career_economy",
        "bowler_career_bowl_sr",
        "wickets",
        "score",
        "balls_remaining",
        "boundary_m",
    ]
    sp_imp = SimpleImputer(strategy="median")
    spline = SplineTransformer(n_knots=5, degree=3, include_bias=False)
    X_tr_sp = spline.fit_transform(sp_imp.fit_transform(all_tr_num[spline_cols])).astype(np.float32)
    X_va_sp = spline.transform(sp_imp.transform(all_va_num[spline_cols])).astype(np.float32)

    imp = SimpleImputer(strategy="median", add_indicator=True)
    scaler = StandardScaler()
    X_tr_num = scaler.fit_transform(imp.fit_transform(all_tr_num)).astype(np.float32)
    X_va_num = scaler.transform(imp.transform(all_va_num)).astype(np.float32)

    sp_scaler = StandardScaler()
    X_tr_sp = sp_scaler.fit_transform(X_tr_sp).astype(np.float32)
    X_va_sp = sp_scaler.transform(X_va_sp).astype(np.float32)

    all_tr_cat = pd.concat([X_tr[cat_cols], nl_tr_cat], axis=1)
    all_va_cat = pd.concat([X_va[cat_cols], nl_va_cat], axis=1)
    ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
    X_tr_cat = ohe.fit_transform(all_tr_cat)
    X_va_cat = ohe.transform(all_va_cat)

    return (
        sparse.hstack(
            [sparse.csr_matrix(X_tr_num), sparse.csr_matrix(X_tr_sp), X_tr_cat], format="csr"
        ),
        sparse.hstack(
            [sparse.csr_matrix(X_va_num), sparse.csr_matrix(X_va_sp), X_va_cat], format="csr"
        ),
    )


def evaluate_probs(
    name: str,
    probs: np.ndarray,
    y_val: np.ndarray,
    classes: list[str],
    multipliers: np.ndarray,
    eval_mask: np.ndarray,
) -> tuple[dict[str, object], np.ndarray]:
    pred_arg = np.array([classes[i] for i in np.argmax(probs, axis=1)])
    pred_adj = np.array([classes[i] for i in np.argmax(probs * multipliers[None, :], axis=1)])
    res = {
        "model": name,
        "argmax_f1": macro_f1(y_val, pred_arg, classes),
        "exp002_f1": macro_f1(y_val, pred_adj, classes),
        "dev_eval_f1": macro_f1(y_val[eval_mask], pred_adj[eval_mask], classes),
        "exp002_acc": float(accuracy_score(y_val, pred_adj)),
        "full_logloss": float(log_loss(y_val, probs, labels=classes)),
        "eval_logloss": float(log_loss(y_val[eval_mask], probs[eval_mask], labels=classes)),
    }
    return res, pred_adj


def main() -> None:
    t0 = time.perf_counter()
    EXP007_DIR.mkdir(parents=True, exist_ok=True)

    full_train = pd.read_csv(DATA_DIR / "train.csv")
    players, venues = load_reference_tables(DATA_DIR)

    train_df = full_train[full_train["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    val_df = full_train[full_train["season"] == VAL_SEASON].reset_index(drop=True)

    t_feat = time.perf_counter()
    X_train, cat_cols = build_features(
        train_df,
        players,
        venues,
        include_player_history=True,
        history_df=train_df,
        include_sequence_features=True,
    )
    X_val, _ = build_features(
        val_df,
        players,
        venues,
        include_player_history=True,
        history_df=train_df,
        include_sequence_features=True,
    )
    y_train = train_df[TARGET_COL].to_numpy()
    y_val = val_df[TARGET_COL].to_numpy()
    feat_time = time.perf_counter() - t_feat

    # Load frozen EXP002 rule & EXP006 ensemble probs
    rule = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    classes: list[str] = rule["classes"]
    prob_cols = [f"prob_{c}" for c in classes]
    multipliers = np.array([float(rule["multipliers"][c]) for c in classes], dtype=float)

    df2 = pd.read_csv(EXP002_DIR / "val_adjusted_preds.csv")
    df6 = pd.read_csv(EXP006_DIR / "val_probs_ens_01_03_05.csv")
    assert (df2["id"].to_numpy() == val_df["id"].to_numpy()).all()
    assert (df6["id"].to_numpy() == val_df["id"].to_numpy()).all()
    eval_mask = (df2["split"] == "eval").to_numpy()
    p_exp6 = df6[prob_cols].to_numpy(dtype=float)

    # Prototype 1: LR_Base
    t_p1 = time.perf_counter()
    X1_tr, X1_va = build_lr_base_matrices(X_train, X_val, cat_cols)
    lr1 = LogisticRegression(C=1.0, max_iter=250, solver="lbfgs", random_state=SEED)
    lr1.fit(X1_tr, y_train)
    assert list(lr1.classes_) == classes
    p_lr1 = lr1.predict_proba(X1_va)
    p1_time = time.perf_counter() - t_p1
    print(f"Prototype 1 (LR_Base): shape={X1_tr.shape}, n_iter={lr1.n_iter_[0]}, time={p1_time:.2f}s")

    # Prototype 2: LR_Nonlinear
    t_p2 = time.perf_counter()
    X2_tr, X2_va = build_lr_nonlinear_matrices(X_train, X_val, train_df, val_df, cat_cols)
    lr2 = LogisticRegression(C=0.5, max_iter=250, solver="lbfgs", random_state=SEED)
    lr2.fit(X2_tr, y_train)
    assert list(lr2.classes_) == classes
    p_lr2 = lr2.predict_proba(X2_va)
    p2_time = time.perf_counter() - t_p2
    print(f"Prototype 2 (LR_Nonlinear): shape={X2_tr.shape}, n_iter={lr2.n_iter_[0]}, time={p2_time:.2f}s")

    # Evaluate individual models and blends with EXP006
    candidates = {
        "LR_Base": p_lr1,
        "LR_Nonlinear": p_lr2,
        "EXP006_ENS3": p_exp6,
        "Blend_90_EXP6_10_LR_NL": 0.90 * p_exp6 + 0.10 * p_lr2,
        "Blend_80_EXP6_20_LR_NL": 0.80 * p_exp6 + 0.20 * p_lr2,
        "Blend_50_EXP6_50_LR_NL": 0.50 * p_exp6 + 0.50 * p_lr2,
        "Blend_90_EXP6_10_LR_Base": 0.90 * p_exp6 + 0.10 * p_lr1,
    }

    summary_rows = []
    preds_adj = {}
    per_class_f1 = {}
    for cname, p in candidates.items():
        res, pred = evaluate_probs(cname, p, y_val, classes, multipliers, eval_mask)
        summary_rows.append(res)
        preds_adj[cname] = pred
        rep = classification_report(y_val, pred, labels=classes, output_dict=True, zero_division=0)
        per_class_f1[cname] = {c: rep[c]["f1-score"] for c in classes}

    print("\n=== 1. Model & Blend Comparison (2025 Development Validation) ===")
    print(pd.DataFrame(summary_rows).round(6).to_string(index=False))

    print("\n=== 2. Per-Class F1 Comparison (Frozen EXP002 Rule) ===")
    print(pd.DataFrame(per_class_f1).T[classes].round(4).to_string())

    # Probability divergence vs EXP006
    print("\n=== 3. Complementarity vs EXP006 (Frozen EXP002 Rule) ===")
    for cname, p in [("LR_Base", p_lr1), ("LR_Nonlinear", p_lr2)]:
        disagree = float((preds_adj[cname] != preds_adj["EXP006_ENS3"]).mean() * 100.0)
        l1 = float(np.abs(p - p_exp6).sum(axis=1).mean())
        lr_ok = preds_adj[cname] == y_val
        e6_ok = preds_adj["EXP006_ENS3"] == y_val
        only_lr = float((lr_ok & (~e6_ok)).mean() * 100.0)
        only_e6 = float(((~lr_ok) & e6_ok).mean() * 100.0)
        print(
            f"  {cname:13s} vs EXP006: disagree={disagree:.2f}%, mean_L1={l1:.4f}, "
            f"only_LR_right={only_lr:.2f}%, only_EXP6_right={only_e6:.2f}%"
        )

    # Unseen-player subsets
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
    ]:
        row = {"subset": sname, "N": int(smask.sum())}
        for cname in ["LR_Base", "LR_Nonlinear", "EXP006_ENS3", "Blend_90_EXP6_10_LR_NL"]:
            row[f"{cname}_f1"] = macro_f1(y_val[smask], preds_adj[cname][smask], classes)
            row[f"{cname}_ll"] = float(log_loss(y_val[smask], candidates[cname][smask], labels=classes))
        unseen_rows.append(row)
    print("\n=== 4. Unseen-Player Subsets ===")
    print(pd.DataFrame(unseen_rows).round(6).to_string(index=False))

    # Save artifacts
    out_df = val_df[["id", "match_id", "season", "label"]].copy()
    for i, c in enumerate(classes):
        out_df[f"lr1_prob_{c}"] = p_lr1[:, i]
        out_df[f"lr2_prob_{c}"] = p_lr2[:, i]
    out_df.to_csv(EXP007_DIR / "val_probs_lr.csv", index=False)

    total_time = time.perf_counter() - t0
    payload = {
        "experiment": "EXP007",
        "seed": SEED,
        "classes": classes,
        "prototypes": {
            "LR_Base": {"shape": list(X1_tr.shape), "n_iter": int(lr1.n_iter_[0]), "time_s": round(p1_time, 2)},
            "LR_Nonlinear": {"shape": list(X2_tr.shape), "n_iter": int(lr2.n_iter_[0]), "time_s": round(p2_time, 2)},
        },
        "summary_comparison": summary_rows,
        "per_class_f1": per_class_f1,
        "unseen_player_subsets": unseen_rows,
        "runtime_seconds": {"feature_base": round(feat_time, 2), "total": round(total_time, 2)},
    }
    (EXP007_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nTotal runtime: {total_time:.2f}s | Saved EXP007 artifacts to {EXP007_DIR}")


if __name__ == "__main__":
    main()
