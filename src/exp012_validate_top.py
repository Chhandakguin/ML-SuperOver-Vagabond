"""EXP012 Phase 3: Cross-season (2024 & 2025) individual feature validation & seasonal consistency."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exp012_prototypes import add_candidate_columns
from src.features import OUTCOME_CLASSES, build_features, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP011_DIR = ROOT / "artifacts" / "exp011"
EXP012_DIR = ROOT / "artifacts" / "exp012"
SEED = 42


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))


def eval_lgb_reg(
    X_tr: pd.DataFrame,
    y_tr_idx: np.ndarray,
    X_va: pd.DataFrame,
    y_va_str: np.ndarray,
    cat_cols: list[str],
    classes: list[str],
    mult_002: np.ndarray,
    mult_011: np.ndarray,
) -> dict[str, float]:
    """Regularized LightGBM (high cat_smooth prevents ID overfitting and runs fast)."""
    X_tr_lgb = X_tr.copy()
    X_va_lgb = X_va.copy()
    cat_set = set(cat_cols)
    for c in X_tr_lgb.columns:
        if c in cat_set:
            cats = pd.Index(sorted(set(X_tr_lgb[c].astype(str)) | set(X_va_lgb[c].astype(str))))
            X_tr_lgb[c] = pd.Categorical(X_tr_lgb[c].astype(str), categories=cats)
            X_va_lgb[c] = pd.Categorical(X_va_lgb[c].astype(str), categories=cats)
        else:
            X_tr_lgb[c] = X_tr_lgb[c].astype(np.float32)
            X_va_lgb[c] = X_va_lgb[c].astype(np.float32)

    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(classes),
        n_estimators=180,
        learning_rate=0.07,
        num_leaves=31,
        min_child_samples=80,
        cat_smooth=50.0,
        cat_l2=50.0,
        max_cat_to_onehot=16,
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
    return {
        "logloss": float(log_loss(y_va_str, probs, labels=classes)),
        "f1_argmax": macro_f1(y_va_str, np.array([classes[i] for i in np.argmax(probs, axis=1)]), classes),
        "f1_002": macro_f1(y_va_str, np.array([classes[i] for i in np.argmax(probs * mult_002[None, :], axis=1)]), classes),
        "f1_011": macro_f1(y_va_str, np.array([classes[i] for i in np.argmax(probs * mult_011[None, :], axis=1)]), classes),
    }


def main() -> None:
    t0 = time.perf_counter()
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

    X22_24_b, cat95 = build_features(tr22_24, players, venues, include_player_history=True, history_df=tr22_24, include_sequence_features=True)
    X25_b, _ = build_features(val25, players, venues, include_player_history=True, history_df=tr22_24, include_sequence_features=True)
    X22_23_b, _ = build_features(tr22_23, players, venues, include_player_history=True, history_df=tr22_23, include_sequence_features=True)
    X24_b, _ = build_features(val24, players, venues, include_player_history=True, history_df=tr22_23, include_sequence_features=True)

    E22_24 = add_candidate_columns(tr22_24, X22_24_b, tr22_24)
    E25 = add_candidate_columns(val25, X25_b, tr22_24)
    E22_23 = add_candidate_columns(tr22_23, X22_23_b, tr22_23)
    E24 = add_candidate_columns(val24, X24_b, tr22_23)

    X22_24_all = pd.concat([X22_24_b, E22_24], axis=1)
    X25_all = pd.concat([X25_b, E25], axis=1)
    X22_23_all = pd.concat([X22_23_b, E22_23], axis=1)
    X24_all = pd.concat([X24_b, E24], axis=1)

    cand_cats = {"bat_hand_x_bowl_style", "innings_x_over", "ns_role_x_bat_role", "dew_x_dew_prone"}
    variants = {
        "BASE_95": [],
        "F_bowler_econ": ["bowler_innings_econ", "bowler_econ_diff"],
        "F_bat_hand_bowl_style": ["bat_hand_x_bowl_style"],
        "F_innings_x_over": ["innings_x_over"],
        "F_ns_role_x_bat_role": ["ns_role_x_bat_role"],
        "F_dew_x_dew_prone": ["dew_x_dew_prone"],
        "F_batter_lt3": ["batter_unsettled_lt3"],
        "F_rrr_le6": ["rrr_easy_le6"],
        "F_ns_sr_diff": ["bat_vs_ns_sr_diff"],
        "F_matchup_wkt_four": ["matchup_hist_n", "matchup_hist_prob_wicket", "matchup_hist_prob_four"],
        "TOP3_econ_hand_innings_over": ["bowler_innings_econ", "bat_hand_x_bowl_style", "innings_x_over"],
        "TOP3_econ_hand_rrr6": ["bowler_innings_econ", "bat_hand_x_bowl_style", "rrr_easy_le6"],
        "TOP3_econ_hand_batlt3": ["bowler_innings_econ", "bat_hand_x_bowl_style", "batter_unsettled_lt3"],
    }

    rows = []
    base24 = base25 = None
    for vname, add_cols in variants.items():
        if time.perf_counter() - t0 > 240.0:
            print(f"Stopped at {vname} due to time guard")
            break
        use_cols = list(X22_24_b.columns) + add_cols
        use_cats = list(cat95) + [c for c in add_cols if c in cand_cats]
        r25 = eval_lgb_reg(X22_24_all[use_cols], y22_24_idx, X25_all[use_cols], y25_str, use_cats, classes, mult_002, mult_011)
        r24 = eval_lgb_reg(X22_23_all[use_cols], y22_23_idx, X24_all[use_cols], y24_str, use_cats, classes, mult_002, mult_011)
        if base25 is None:
            base25, base24 = r25, r24
        row = {
            "variant": vname,
            "ll_24": r24["logloss"],
            "d_ll_24": r24["logloss"] - base24["logloss"],
            "f1_011_24": r24["f1_011"],
            "d_f1_24": r24["f1_011"] - base24["f1_011"],
            "ll_25": r25["logloss"],
            "d_ll_25": r25["logloss"] - base25["logloss"],
            "f1_011_25": r25["f1_011"],
            "d_f1_25": r25["f1_011"] - base25["f1_011"],
        }
        rows.append(row)
        print(
            f"  {vname:27s} | 2024: dLL={row['d_ll_24']:+.6f} dF1={row['d_f1_24']:+.6f} (LL={row['ll_24']:.5f}) | "
            f"2025: dLL={row['d_ll_25']:+.6f} dF1={row['d_f1_25']:+.6f} (LL={row['ll_25']:.5f})"
        )

    # Seasonal consistency (2022, 2023, 2024, 2025) effect sizes & support for top candidates
    full_all = pd.concat([X22_24_all, X25_all], axis=0).reset_index(drop=True)
    full_raw = pd.concat([tr22_24, val25], axis=0).reset_index(drop=True)
    season_stats = {}
    for s in [2022, 2023, 2024, 2025]:
        ms = (full_raw["season"] == s).to_numpy()
        d_s = full_raw.loc[ms]
        x_s = full_all.loc[ms]
        # 1) bowler_innings_econ valid count & corr with dot/six/four
        econ_v = ~np.isnan(x_s["bowler_innings_econ"].to_numpy())
        # 2) bat_hand_x_bowl_style: L_off_spin six% vs R_off_spin six%, and R_leg_spin wkt%
        m_los = (x_s["bat_hand_x_bowl_style"] == "L_off_spin").to_numpy()
        m_ros = (x_s["bat_hand_x_bowl_style"] == "R_off_spin").to_numpy()
        # 3) rrr_easy_le6 single% vs 6<rrr<=12
        rrr_arr = x_s["required_run_rate"].to_numpy()
        m_le6 = (rrr_arr <= 6.0)
        m_6_12 = (rrr_arr > 6.0) & (rrr_arr <= 12.0)
        # 4) batter_balls < 3 dot% & wkt% vs >= 3
        bb_arr = d_s["batter_balls"].to_numpy()
        m_lt3 = bb_arr < 3
        season_stats[str(s)] = {
            "n_rows": int(ms.sum()),
            "econ_valid_pct": round(float(econ_v.mean() * 100), 2),
            "L_off_spin_n": int(m_los.sum()),
            "L_off_spin_six_pct": round(float((d_s.loc[m_los, "label"] == "six").mean() * 100), 2),
            "R_off_spin_six_pct": round(float((d_s.loc[m_ros, "label"] == "six").mean() * 100), 2),
            "rrr_le6_n": int(m_le6.sum()),
            "rrr_le6_single_pct": round(float((d_s.loc[m_le6, "label"] == "single").mean() * 100), 2),
            "rrr_6_12_single_pct": round(float((d_s.loc[m_6_12, "label"] == "single").mean() * 100), 2),
            "bat_lt3_n": int(m_lt3.sum()),
            "bat_lt3_dot_pct": round(float((d_s.loc[m_lt3, "label"] == "dot").mean() * 100), 2),
            "bat_ge3_dot_pct": round(float((d_s.loc[~m_lt3, "label"] == "dot").mean() * 100), 2),
        }
    print("\n=== Seasonal Consistency Across 2022-2025 ===")
    print(pd.DataFrame(season_stats).T.to_string())

    metrics_path = EXP012_DIR / "metrics.json"
    existing = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    existing["reg_lgb_cross_season"] = rows
    existing["seasonal_consistency_2022_2025"] = season_stats
    existing["phase3_runtime_seconds"] = round(time.perf_counter() - t0, 2)
    metrics_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"\nUpdated {metrics_path} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
