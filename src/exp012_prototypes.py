"""EXP012 Phase 2: Lightweight controlled prototypes (LightGBM ablations + SUB002 residual tests)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import OUTCOME_CLASSES, build_features, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP005_DIR = ROOT / "artifacts" / "exp005"
EXP007_DIR = ROOT / "artifacts" / "exp007"
EXP008_DIR = ROOT / "artifacts" / "exp008"
EXP010_DIR = ROOT / "artifacts" / "exp010"
EXP011_DIR = ROOT / "artifacts" / "exp011"
EXP012_DIR = ROOT / "artifacts" / "exp012"

SEED = 42
HARD_BUDGET_S = 480.0


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))


def compute_matchup_features(
    df: pd.DataFrame,
    history_df: pd.DataFrame,
    base_probs_df: pd.DataFrame,
    m_matchup: float = 15.0,
) -> pd.DataFrame:
    """Compute strictly earlier-season (season < row_season) smoothed batter-bowler matchup features."""
    classes = list(OUTCOME_CLASSES)
    parts = []
    cols_out = ["matchup_hist_n", *(f"matchup_hist_prob_{c}" for c in classes)]

    for season_val, s_df in df.groupby("season", sort=False):
        past = history_df[history_df["season"] < season_val]
        # Additive baseline prior from batter_hist_prob and bowler_hist_prob already in base_probs_df
        bat_p = base_probs_df.loc[s_df.index, [f"batter_hist_prob_{c}" for c in classes]].to_numpy(dtype=float)
        bowl_p = base_probs_df.loc[s_df.index, [f"bowler_hist_prob_{c}" for c in classes]].to_numpy(dtype=float)
        prior_mat = 0.5 * (bat_p + bowl_p)

        if len(past) == 0:
            part = pd.DataFrame(index=s_df.index)
            part["matchup_hist_n"] = 0.0
            for j, c in enumerate(classes):
                part[f"matchup_hist_prob_{c}"] = prior_mat[:, j]
            parts.append(part)
            continue

        ct = pd.crosstab([past["batter_id"], past["bowler_id"]], past["label"]).reindex(
            columns=classes, fill_value=0
        )
        ct_df = ct.reset_index()
        ct_df["matchup_hist_n"] = ct.sum(axis=1).to_numpy(dtype=float)
        for c in classes:
            ct_df = ct_df.rename(columns={c: f"_mc_{c}"})

        tmp = s_df[["batter_id", "bowler_id"]].copy()
        tmp["_orig_idx"] = s_df.index
        tmp = tmp.merge(ct_df, on=["batter_id", "bowler_id"], how="left", sort=False)

        n_arr = tmp["matchup_hist_n"].fillna(0.0).to_numpy(dtype=float)
        cnts = np.column_stack([tmp[f"_mc_{c}"].fillna(0.0).to_numpy(dtype=float) for c in classes])
        post = (cnts + m_matchup * prior_mat) / (n_arr[:, None] + m_matchup)

        part = pd.DataFrame(index=tmp["_orig_idx"])
        part["matchup_hist_n"] = n_arr
        for j, c in enumerate(classes):
            part[f"matchup_hist_prob_{c}"] = post[:, j]
        parts.append(part)

    return pd.concat(parts, axis=0).reindex(df.index)[cols_out]


def add_candidate_columns(
    raw_df: pd.DataFrame,
    X_base: pd.DataFrame,
    history_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute all candidate EXP012 columns cleanly without modifying src/features.py."""
    extra = pd.DataFrame(index=X_base.index)

    # G1: Smoothed batter-bowler matchup history
    mu = compute_matchup_features(raw_df, history_df, X_base, m_matchup=15.0)
    for c in mu.columns:
        extra[c] = mu[c]

    # G2: Current bowler economy, wicket rate & workload
    bb = X_base["bowler_balls"].to_numpy(dtype=float)
    br = X_base["bowler_runs"].to_numpy(dtype=float)
    bw = X_base["bowler_wickets"].to_numpy(dtype=float)
    ce = X_base["bowler_career_economy"].to_numpy(dtype=float)

    in_econ = np.full(len(bb), np.nan, dtype=float)
    np.divide(br * 6.0, bb, out=in_econ, where=bb > 0)
    in_wkt_rate = np.full(len(bb), np.nan, dtype=float)
    np.divide(bw * 6.0, bb, out=in_wkt_rate, where=bb > 0)

    extra["bowler_innings_econ"] = in_econ
    extra["bowler_econ_diff"] = in_econ - ce
    extra["bowler_innings_wkt_rate"] = in_wkt_rate
    extra["bowler_is_over_quota"] = (bb > 24).astype(np.float32)
    extra["bowler_balls_mod6_zero"] = ((bb % 6) == 0).astype(np.float32)

    # G3: Batter vs non-striker strength differences
    b_sr = X_base["batter_career_strike_rate"].to_numpy(dtype=float)
    ns_sr = X_base["non_striker_career_strike_rate"].to_numpy(dtype=float)
    b_avg = X_base["batter_career_bat_avg"].to_numpy(dtype=float)
    ns_avg = X_base["non_striker_career_bat_avg"].to_numpy(dtype=float)
    ns_bb = X_base["non_striker_balls"].to_numpy(dtype=float)
    ns_br = X_base["non_striker_runs"].to_numpy(dtype=float)
    ns_isr = np.full(len(ns_bb), np.nan, dtype=float)
    np.divide(ns_br * 100.0, ns_bb, out=ns_isr, where=ns_bb > 0)

    extra["bat_vs_ns_sr_diff"] = b_sr - ns_sr
    extra["bat_vs_ns_avg_diff"] = b_avg - ns_avg
    extra["non_striker_innings_sr"] = ns_isr
    extra["bat_vs_ns_isr_diff"] = X_base["batter_innings_sr"].to_numpy(dtype=float) - ns_isr

    # G4: Numerical threshold / regime indicators
    bat_b = X_base["batter_balls"].to_numpy(dtype=float)
    rrr = X_base["required_run_rate"].to_numpy(dtype=float)
    runs_req = X_base["runs_required"].to_numpy(dtype=float)
    extra["batter_unsettled_lt3"] = (bat_b < 3).astype(np.float32)
    extra["rrr_easy_le6"] = ((~np.isnan(rrr)) & (rrr <= 6.0)).astype(np.float32)
    extra["rrr_extreme_gt24"] = ((~np.isnan(rrr)) & (rrr >= 24.0)).astype(np.float32)
    extra["chase_runs_le0"] = ((~np.isnan(runs_req)) & (runs_req <= 0.0)).astype(np.float32)

    # G5: Low-importance class-specific interactions
    extra["bat_hand_x_bowl_style"] = (
        X_base["batter_bat_hand"].astype(str) + "_" + X_base["bowler_bowl_style"].astype(str)
    )
    extra["innings_x_over"] = (
        X_base["innings"].astype(str) + "_" + X_base["over"].astype(str)
    )
    extra["ns_role_x_bat_role"] = (
        X_base["non_striker_role"].astype(str) + "_" + X_base["batter_role"].astype(str)
    )
    extra["dew_x_dew_prone"] = (
        X_base["dew"].astype(str) + "_" + X_base["dew_prone"].astype(str)
    )
    return extra


def run_lgb_eval(
    X_tr: pd.DataFrame,
    y_tr_idx: np.ndarray,
    X_va: pd.DataFrame,
    y_va_str: np.ndarray,
    cat_cols: list[str],
    classes: list[str],
    mult_002: np.ndarray,
    mult_011: np.ndarray,
) -> dict[str, float]:
    X_tr_lgb = X_tr.copy()
    X_va_lgb = X_va.copy()
    cat_set = set(cat_cols)
    for c in X_tr_lgb.columns:
        if c in cat_set:
            cats = pd.Index(sorted(set(X_tr_lgb[c].astype(str)) | set(X_va_lgb[c].astype(str))))
            X_tr_lgb[c] = pd.Categorical(X_tr_lgb[c].astype(str), categories=cats)
            X_va_lgb[c] = pd.Categorical(X_va_lgb[c].astype(str), categories=cats)
        else:
            X_tr_lgb[c] = X_tr_lgb[c].astype(np.float64)
            X_va_lgb[c] = X_va_lgb[c].astype(np.float64)

    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(classes),
        n_estimators=220,
        learning_rate=0.07,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(X_tr_lgb, y_tr_idx)
    probs = clf.predict_proba(X_va_lgb)
    probs = probs / probs.sum(axis=1, keepdims=True)
    ll = float(log_loss(y_va_str, probs, labels=classes))
    f1_arg = macro_f1(y_va_str, np.array([classes[i] for i in np.argmax(probs, axis=1)]), classes)
    f1_002 = macro_f1(y_va_str, np.array([classes[i] for i in np.argmax(probs * mult_002[None, :], axis=1)]), classes)
    f1_011 = macro_f1(y_va_str, np.array([classes[i] for i in np.argmax(probs * mult_011[None, :], axis=1)]), classes)
    return {"logloss": ll, "f1_argmax": f1_arg, "f1_exp002": f1_002, "f1_exp011": f1_011}


def run_residual_probe_sub002(
    feat_df_24: pd.DataFrame,
    feat_df_25: pd.DataFrame,
    cols: list[str],
    cat_set: set[str],
    p24_sub002: np.ndarray,
    y24_str: np.ndarray,
    p25_sub002: np.ndarray,
    y25_str: np.ndarray,
    classes: list[str],
    mult_002: np.ndarray,
    mult_011: np.ndarray,
) -> dict[str, float]:
    """Fit small shallow LGBM residual corrector on 2024 SUB002 log-probs and evaluate on 2025 SUB002."""
    X24 = feat_df_24[cols].copy()
    X25 = feat_df_25[cols].copy()
    for c in cols:
        if c in cat_set:
            cats = pd.Index(sorted(set(X24[c].astype(str)) | set(X25[c].astype(str))))
            X24[c] = pd.Categorical(X24[c].astype(str), categories=cats)
            X25[c] = pd.Categorical(X25[c].astype(str), categories=cats)
        else:
            X24[c] = X24[c].astype(np.float64)
            X25[c] = X25[c].astype(np.float64)

    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y24_idx = np.array([cls_to_idx[y] for y in y24_str], dtype=np.int32)
    init24 = np.log(np.clip(p24_sub002, 1e-7, 1.0))
    init25 = np.log(np.clip(p25_sub002, 1e-7, 1.0))

    dtrain = lgb.Dataset(X24, label=y24_idx, init_score=init24.ravel(order="F"), free_raw_data=False)
    params = {
        "objective": "multiclass",
        "num_class": len(classes),
        "learning_rate": 0.05,
        "max_depth": 3,
        "num_leaves": 7,
        "min_data_in_leaf": 200,
        "lambda_l2": 20.0,
        "feature_fraction": 0.9,
        "seed": SEED,
        "n_jobs": -1,
        "verbose": -1,
    }
    booster = lgb.train(params, dtrain, num_boost_round=40)
    raw25 = booster.predict(X25, raw_score=True) + init25
    probs25 = softmax(raw25, axis=1)
    ll = float(log_loss(y25_str, probs25, labels=classes))
    f1_002 = macro_f1(y25_str, np.array([classes[i] for i in np.argmax(probs25 * mult_002[None, :], axis=1)]), classes)
    f1_011 = macro_f1(y25_str, np.array([classes[i] for i in np.argmax(probs25 * mult_011[None, :], axis=1)]), classes)
    return {"resid_logloss_25": ll, "resid_f1_002": f1_002, "resid_f1_011": f1_011}


def main() -> None:
    t0 = time.perf_counter()
    EXP012_DIR.mkdir(parents=True, exist_ok=True)
    classes = list(OUTCOME_CLASSES)
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    mult_002 = np.array([float(json.loads((EXP002_DIR / "decision_rule.json").read_text())["multipliers"][c]) for c in classes])
    mult_011 = np.array([float(json.loads((EXP011_DIR / "decision_rule.json").read_text())["multipliers"][c]) for c in classes])

    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    players, venues = load_reference_tables(DATA_DIR)

    tr22_24 = raw_train[raw_train["season"] <= 2024].reset_index(drop=True)
    tr22_23 = raw_train[raw_train["season"] <= 2023].reset_index(drop=True)
    val24 = raw_train[raw_train["season"] == 2024].reset_index(drop=True)
    val25 = raw_train[raw_train["season"] == 2025].reset_index(drop=True)

    y22_24_idx = np.array([cls_to_idx[y] for y in tr22_24["label"]], dtype=np.int32)
    y22_23_idx = np.array([cls_to_idx[y] for y in tr22_23["label"]], dtype=np.int32)
    y24_str = val24["label"].to_numpy()
    y25_str = val25["label"].to_numpy()

    # Load SUB002 probs for residual corrector tests
    df24 = pd.read_csv(EXP010_DIR / "val24_probs.csv")
    p24_sub = df24[[f"Blend_70_05_20_LR_10_NN_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    p24_sub = p24_sub / p24_sub.sum(axis=1, keepdims=True)

    df25_5 = pd.read_csv(EXP005_DIR / "val_probs.csv")
    df25_7 = pd.read_csv(EXP007_DIR / "val_probs_lr.csv")
    df25_8 = pd.read_csv(EXP008_DIR / "val_probs_nn.csv")
    pcols = [f"prob_{c}" for c in classes]
    p25_7 = df25_7[[f"lr2_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    p25_7 = p25_7 / p25_7.sum(axis=1, keepdims=True)
    p25_sub = 0.70 * df25_5[pcols].to_numpy(dtype=np.float64) + 0.20 * p25_7 + 0.10 * df25_8[pcols].to_numpy(dtype=np.float64)
    p25_sub = p25_sub / p25_sub.sum(axis=1, keepdims=True)

    # Base 95 features
    X22_24_base, cat95 = build_features(tr22_24, players, venues, include_player_history=True, history_df=tr22_24, include_sequence_features=True)
    X25_base, _ = build_features(val25, players, venues, include_player_history=True, history_df=tr22_24, include_sequence_features=True)

    X22_23_base, _ = build_features(tr22_23, players, venues, include_player_history=True, history_df=tr22_23, include_sequence_features=True)
    X24_base, _ = build_features(val24, players, venues, include_player_history=True, history_df=tr22_23, include_sequence_features=True)

    # Candidate feature additions
    E22_24 = add_candidate_columns(tr22_24, X22_24_base, tr22_24)
    E25 = add_candidate_columns(val25, X25_base, tr22_24)
    E22_23 = add_candidate_columns(tr22_23, X22_23_base, tr22_23)
    E24 = add_candidate_columns(val24, X24_base, tr22_23)

    X22_24_all = pd.concat([X22_24_base, E22_24], axis=1)
    X25_all = pd.concat([X25_base, E25], axis=1)
    X22_23_all = pd.concat([X22_23_base, E22_23], axis=1)
    X24_all = pd.concat([X24_base, E24], axis=1)

    cand_cats = {"bat_hand_x_bowl_style", "innings_x_over", "ns_role_x_bat_role", "dew_x_dew_prone"}
    # Note: LightGBM requires exact same col types; ensure float/cat consistency
    groups = {
        "BASE_95": [],
        "G1_matchup_all": ["matchup_hist_n", *(f"matchup_hist_prob_{c}" for c in classes)],
        "G2_bowler_form": ["bowler_innings_econ", "bowler_econ_diff", "bowler_innings_wkt_rate", "bowler_is_over_quota", "bowler_balls_mod6_zero"],
        "C2a_bowler_econ": ["bowler_innings_econ", "bowler_econ_diff"],
        "G3_ns_diff": ["bat_vs_ns_sr_diff", "bat_vs_ns_avg_diff", "non_striker_innings_sr", "bat_vs_ns_isr_diff"],
        "G4_thresholds": ["batter_unsettled_lt3", "rrr_easy_le6", "rrr_extreme_gt24", "chase_runs_le0"],
        "C5_hand_x_style": ["bat_hand_x_bowl_style"],
        "G5_interactions": ["bat_hand_x_bowl_style", "innings_x_over", "ns_role_x_bat_role", "dew_x_dew_prone"],
    }

    print("=== 1. SUB002 Baseline 2025 Metrics ===")
    sub_ll25 = float(log_loss(y25_str, p25_sub, labels=classes))
    sub_f1_002 = macro_f1(y25_str, np.array([classes[i] for i in np.argmax(p25_sub * mult_002[None, :], axis=1)]), classes)
    sub_f1_011 = macro_f1(y25_str, np.array([classes[i] for i in np.argmax(p25_sub * mult_011[None, :], axis=1)]), classes)
    print(f"SUB002 2025 -> LogLoss={sub_ll25:.6f} | EXP002_F1={sub_f1_002:.6f} | EXP011_F1={sub_f1_011:.6f}")

    # Probe 1: Controlled LightGBM ablations (2022-2024 -> 2025)
    print("\n=== 2. Controlled LightGBM Prototypes (2022-2024 -> 2025) ===")
    lgb_rows = []
    base_res = None
    for gname, add_cols in groups.items():
        if time.perf_counter() - t0 > HARD_BUDGET_S - 90:
            print(f"Budget guard reached before {gname}")
            break
        t_g = time.perf_counter()
        use_cols = list(X22_24_base.columns) + add_cols
        use_cats = list(cat95) + [c for c in add_cols if c in cand_cats]
        res = run_lgb_eval(
            X22_24_all[use_cols], y22_24_idx, X25_all[use_cols], y25_str, use_cats, classes, mult_002, mult_011
        )
        if base_res is None:
            base_res = res
        row = {
            "variant": gname,
            "n_add": len(add_cols),
            "logloss": res["logloss"],
            "d_ll": res["logloss"] - base_res["logloss"],
            "f1_arg": res["f1_argmax"],
            "f1_002": res["f1_exp002"],
            "f1_011": res["f1_exp011"],
            "d_f1_011": res["f1_exp011"] - base_res["f1_exp011"],
            "time_s": round(time.perf_counter() - t_g, 1),
        }
        lgb_rows.append(row)
        print(
            f"  {gname:18s} (+{len(add_cols):2d}): LL={row['logloss']:.6f} ({row['d_ll']:+.6f}) | "
            f"F1_011={row['f1_011']:.6f} ({row['d_f1_011']:+.6f}) | F1_002={row['f1_002']:.6f} [{row['time_s']}s]"
        )

    # Probe 2: Residual corrector on SUB002 (fit 2024 SUB002 residuals -> eval 2025 SUB002)
    # Compare each candidate group + BASE_0 vs ZERO-feature intercept-only calibration vs single-group
    print("\n=== 3. SUB002 Residual Corrector Probes (Fit 2024 Resid -> Eval 2025 SUB002) ===")
    resid_rows = []
    # Check adding candidate group to compact context subset vs single-group alone
    base_context = ["over", "ball", "wickets", "required_run_rate", "batter_balls", "bowler_balls", "dew", "bowler_bowl_style", "batter_bat_hand"]
    r_ctrl = run_residual_probe_sub002(
        X24_all, X25_all, base_context, set(cat95) | cand_cats, p24_sub, y24_str, p25_sub, y25_str, classes, mult_002, mult_011
    )
    print(f"  {'CTRL_context':20s}: LL={r_ctrl['resid_logloss_25']:.6f} | F1_011={r_ctrl['resid_f1_011']:.6f} | F1_002={r_ctrl['resid_f1_002']:.6f}")

    for gname, add_cols in groups.items():
        if not add_cols:
            continue
        # Test candidate ALONE as residual corrector on SUB002, and WITH base_context
        r_alone = run_residual_probe_sub002(
            E24, E25, add_cols, cand_cats, p24_sub, y24_str, p25_sub, y25_str, classes, mult_002, mult_011
        )
        r_with = run_residual_probe_sub002(
            X24_all, X25_all, base_context + add_cols, set(cat95) | cand_cats, p24_sub, y24_str, p25_sub, y25_str, classes, mult_002, mult_011
        )
        resid_rows.append(
            {
                "candidate": gname,
                "alone_ll": r_alone["resid_logloss_25"],
                "alone_d_ll_vs_sub002": r_alone["resid_logloss_25"] - sub_ll25,
                "alone_f1_011": r_alone["resid_f1_011"],
                "alone_d_f1_vs_sub002": r_alone["resid_f1_011"] - sub_f1_011,
                "with_ctx_ll": r_with["resid_logloss_25"],
                "with_ctx_d_ll_vs_ctrl": r_with["resid_logloss_25"] - r_ctrl["resid_logloss_25"],
                "with_ctx_f1_011": r_with["resid_f1_011"],
                "with_ctx_d_f1_vs_ctrl": r_with["resid_f1_011"] - r_ctrl["resid_f1_011"],
            }
        )
    print(pd.DataFrame(resid_rows).round(6).to_string(index=False))

    # Seasonal consistency check (2022-2023 -> 2024) on top-performing individual groups
    print("\n=== 4. Seasonal Consistency Check (LightGBM 2022-2023 -> 2024) ===")
    lgb_24_rows = []
    base_24 = None
    for gname in ["BASE_95", "C5_hand_x_style", "C2a_bowler_econ", "G2_bowler_form", "G1_matchup_all", "G4_thresholds", "G3_ns_diff"]:
        if time.perf_counter() - t0 > HARD_BUDGET_S - 30:
            break
        add_cols = groups[gname]
        use_cols = list(X22_23_base.columns) + add_cols
        use_cats = list(cat95) + [c for c in add_cols if c in cand_cats]
        res24 = run_lgb_eval(
            X22_23_all[use_cols], y22_23_idx, X24_all[use_cols], y24_str, use_cats, classes, mult_002, mult_011
        )
        if base_24 is None:
            base_24 = res24
        row = {
            "variant": gname,
            "ll_24": res24["logloss"],
            "d_ll_24": res24["logloss"] - base_24["logloss"],
            "f1_011_24": res24["f1_exp011"],
            "d_f1_011_24": res24["f1_exp011"] - base_24["f1_exp011"],
        }
        lgb_24_rows.append(row)
        print(f"  {gname:18s}: 2024 LL={row['ll_24']:.6f} ({row['d_ll_24']:+.6f}) | F1_011={row['f1_011_24']:.6f} ({row['d_f1_011_24']:+.6f})")

    # Test combined top candidates (pick top 3 non-redundant signals)
    top3_cols = ["bat_hand_x_bowl_style", "bowler_innings_econ", "bowler_econ_diff"]
    # Also test matchup_hist_prob + bowler_innings_econ + bat_hand_x_bowl_style
    combos = {
        "TOP_hand_econ": ["bat_hand_x_bowl_style", "bowler_innings_econ", "bowler_econ_diff"],
        "TOP_hand_econ_thr": ["bat_hand_x_bowl_style", "bowler_innings_econ", "rrr_easy_le6", "batter_unsettled_lt3"],
        "TOP_hand_econ_mu": ["bat_hand_x_bowl_style", "bowler_innings_econ", "matchup_hist_n", *(f"matchup_hist_prob_{c}" for c in classes)],
    }
    print("\n=== 5. Combined Top-Candidate LightGBM Checks (2025 & 2024) ===")
    combo_rows = []
    for cname, add_cols in combos.items():
        if time.perf_counter() - t0 > HARD_BUDGET_S - 20:
            break
        use_cols = list(X22_24_base.columns) + add_cols
        use_cats = list(cat95) + [c for c in add_cols if c in cand_cats]
        r25 = run_lgb_eval(X22_24_all[use_cols], y22_24_idx, X25_all[use_cols], y25_str, use_cats, classes, mult_002, mult_011)
        r24 = run_lgb_eval(X22_23_all[use_cols], y22_23_idx, X24_all[use_cols], y24_str, use_cats, classes, mult_002, mult_011)
        row = {
            "combo": cname,
            "d_ll_25": r25["logloss"] - base_res["logloss"],
            "d_f1_011_25": r25["f1_exp011"] - base_res["f1_exp011"],
            "d_ll_24": r24["logloss"] - base_24["logloss"],
            "d_f1_011_24": r24["f1_exp011"] - base_24["f1_exp011"],
        }
        combo_rows.append(row)
        print(
            f"  {cname:20s}: 2025 dLL={row['d_ll_25']:+.6f} dF1_011={row['d_f1_011_25']:+.6f} | "
            f"2024 dLL={row['d_ll_24']:+.6f} dF1_011={row['d_f1_011_24']:+.6f}"
        )

    payload = {
        "experiment": "EXP012",
        "sub002_2025_baseline": {"logloss": sub_ll25, "f1_exp002": sub_f1_002, "f1_exp011": sub_f1_011},
        "lgb_2025_ablations": lgb_rows,
        "sub002_residual_probes": resid_rows,
        "sub002_resid_ctrl_context": r_ctrl,
        "lgb_2024_seasonal_consistency": lgb_24_rows,
        "lgb_combos": combo_rows,
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (EXP012_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved EXP012 prototype metrics to {EXP012_DIR} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
