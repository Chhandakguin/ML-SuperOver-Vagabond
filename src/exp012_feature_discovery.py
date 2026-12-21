"""EXP012 Phase 1: Targeted feature discovery (2022-2024) & SUB002 residual error scan."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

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


def eta_squared(y_resid: np.ndarray, groups: np.ndarray, min_count: int = 100) -> tuple[float, int, float]:
    """Compute variance explained (R^2) of binary/residual target by categorical groups and max absolute cell mean."""
    s = pd.DataFrame({"g": groups, "r": y_resid})
    grp = s.groupby("g")["r"].agg(["count", "mean"])
    valid = grp[grp["count"] >= min_count]
    tot_var = float(np.var(y_resid))
    if tot_var <= 1e-12 or len(valid) == 0:
        return 0.0, 0, 0.0
    # Weighted between-group variance over all groups with count >= 10
    grp10 = grp[grp["count"] >= 10]
    grand = float(np.mean(y_resid))
    between = float(np.sum(grp10["count"] * (grp10["mean"] - grand) ** 2) / len(y_resid))
    r2 = between / tot_var
    max_abs = float(valid["mean"].abs().max())
    return r2, len(valid), max_abs


def compute_matchup_probs(
    target_df: pd.DataFrame,
    past_df: pd.DataFrame,
    players: pd.DataFrame,
    prior_prob_matrix: np.ndarray,
    m_matchup: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly past-season smoothed batter x bowler matchup probabilities toward additive/prior baseline."""
    classes = list(OUTCOME_CLASSES)
    n_classes = len(classes)
    if len(past_df) == 0:
        return np.zeros(len(target_df), dtype=float), prior_prob_matrix.copy()

    ct = pd.crosstab([past_df["batter_id"], past_df["bowler_id"]], past_df["label"]).reindex(
        columns=classes, fill_value=0
    )
    pair_n = ct.sum(axis=1).to_numpy(dtype=float)
    ct_df = ct.reset_index()
    ct_df["matchup_hist_n"] = pair_n
    for c in classes:
        ct_df = ct_df.rename(columns={c: f"_cnt_{c}"})

    merged = target_df[["batter_id", "bowler_id"]].merge(
        ct_df, on=["batter_id", "bowler_id"], how="left", sort=False
    )
    n_arr = merged["matchup_hist_n"].fillna(0.0).to_numpy(dtype=float)
    cnts = np.column_stack(
        [merged[f"_cnt_{c}"].fillna(0.0).to_numpy(dtype=float) for c in classes]
    )
    post = (cnts + m_matchup * prior_prob_matrix) / (n_arr[:, None] + m_matchup)
    return n_arr, post


def main() -> None:
    t0 = time.perf_counter()
    classes = list(OUTCOME_CLASSES)
    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    raw_test = pd.read_csv(DATA_DIR / "test.csv")
    players, venues = load_reference_tables(DATA_DIR)

    tr22_24 = raw_train[raw_train["season"] <= 2024].reset_index(drop=True)
    val24 = raw_train[raw_train["season"] == 2024].reset_index(drop=True)
    val25 = raw_train[raw_train["season"] == 2025].reset_index(drop=True)

    # Load SUB002 validation probabilities for 2024 (EXP010, trained on 2022-2023) and 2025 (trained on 2022-2024)
    df24 = pd.read_csv(EXP010_DIR / "val24_probs.csv")
    p24 = df24[[f"Blend_70_05_20_LR_10_NN_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    p24 = p24 / p24.sum(axis=1, keepdims=True)
    assert (val24["id"].to_numpy() == df24["id"].to_numpy()).all()

    df25_5 = pd.read_csv(EXP005_DIR / "val_probs.csv")
    df25_7 = pd.read_csv(EXP007_DIR / "val_probs_lr.csv")
    df25_8 = pd.read_csv(EXP008_DIR / "val_probs_nn.csv")
    pcols = [f"prob_{c}" for c in classes]
    p25_7 = df25_7[[f"lr2_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    p25_7 = p25_7 / p25_7.sum(axis=1, keepdims=True)
    p25 = 0.70 * df25_5[pcols].to_numpy(dtype=np.float64) + 0.20 * p25_7 + 0.10 * df25_8[pcols].to_numpy(dtype=np.float64)
    p25 = p25 / p25.sum(axis=1, keepdims=True)
    assert (val25["id"].to_numpy() == df25_5["id"].to_numpy()).all()

    # Build 95-feature matrices (EXP005)
    X22_24, _ = build_features(tr22_24, players, venues, include_player_history=True, history_df=tr22_24, include_sequence_features=True)
    X24, _ = build_features(val24, players, venues, include_player_history=True, history_df=tr22_24[tr22_24["season"] <= 2023], include_sequence_features=True)
    X25, _ = build_features(val25, players, venues, include_player_history=True, history_df=tr22_24, include_sequence_features=True)

    # One-hot targets and SUB002 residuals (actual - predicted)
    y24 = val24["label"].to_numpy()
    y25 = val25["label"].to_numpy()
    Y24_oh = np.column_stack([(y24 == c).astype(float) for c in classes])
    Y25_oh = np.column_stack([(y25 == c).astype(float) for c in classes])
    R24 = Y24_oh - p24  # discovery residuals (2024 out-of-sample from 2022-2023)
    R25 = Y25_oh - p25  # dev-val residuals (2025 out-of-sample from 2022-2024)

    # =========================================================================
    # 1. Smoothed Historical Batter-Bowler Matchup Tendencies & Support
    # =========================================================================
    print("=== 1. Smoothed Batter-Bowler Matchup History & Sample Support ===")
    tr22_23 = raw_train[raw_train["season"] <= 2023]
    for tag, tgt, past, p_sub, R_sub in [
        ("2024 vs 2022-2023", val24, tr22_23, p24, R24),
        ("2025 vs 2022-2024", val25, tr22_24, p25, R25),
    ]:
        # Naive / additive baseline from SUB002 probabilities for smoothing target
        n_mu, post_mu = compute_matchup_probs(tgt, past, players, p_sub, m_matchup=15.0)
        delta_mu = post_mu - p_sub
        bins = pd.cut(n_mu, bins=[-0.1, 0.5, 5.5, 10.5, 20.5, 1000.0], labels=["0", "1-5", "6-10", "11-20", "21+"])
        vc = pd.Series(bins).value_counts().sort_index()
        pct = (vc / len(n_mu) * 100.0).round(2)
        print(f"\n[{tag}] Matchup support: N>0={(n_mu > 0).sum():,} ({(n_mu > 0).mean()*100:.2f}%), N>=6={(n_mu >= 6).sum():,} ({(n_mu >= 6).mean()*100:.2f}%), N>=11={(n_mu >= 11).sum():,} ({(n_mu >= 11).mean()*100:.2f}%)")
        print("  Support buckets:", {str(k): f"{int(vc[k])} ({pct[k]}%)" for k in vc.index})
        # Check residual correlation on N >= 6 and overall
        mask6 = n_mu >= 6
        corrs = {}
        for j, c in enumerate(classes):
            r_all = np.corrcoef(delta_mu[:, j], R_sub[:, j])[0, 1]
            r_6 = np.corrcoef(delta_mu[mask6, j], R_sub[mask6, j])[0, 1] if mask6.sum() > 20 else 0.0
            corrs[c] = (round(float(r_all), 4), round(float(r_6), 4))
        print(f"  Corr(matchup_shift, SUB002_resid) (all / N>=6): {corrs}")

    # Test set support (2026 vs 2022-2025)
    n_mu_test, _ = compute_matchup_probs(raw_test, raw_train, players, np.full((len(raw_test), 7), 1 / 7), m_matchup=15.0)
    print(f"\n[2026 test vs 2022-2025] Matchup support: N>0={(n_mu_test > 0).sum():,} ({(n_mu_test > 0).mean()*100:.2f}%), N>=6={(n_mu_test >= 6).sum():,} ({(n_mu_test >= 6).mean()*100:.2f}%), N>=11={(n_mu_test >= 11).sum():,} ({(n_mu_test >= 11).mean()*100:.2f}%)")

    # =========================================================================
    # 2. Current Bowler Economy, Wicket Rate & Workload (2022-2024 + Residuals)
    # =========================================================================
    print("\n=== 2. Current Bowler Economy, Wicket Rate & Workload ===")
    for name, df_s, X_s, R_s in [("2022-2024_raw", tr22_24, X22_24, None), ("2024_resid", val24, X24, R24), ("2025_resid", val25, X25, R25)]:
        bb = df_s["bowler_balls"].to_numpy(dtype=float)
        br = df_s["bowler_runs"].to_numpy(dtype=float)
        bw = df_s["bowler_wickets"].to_numpy(dtype=float)
        ce = X_s["bowler_career_economy"].to_numpy(dtype=float)
        in_econ = np.where(bb > 0, br * 6.0 / bb, np.nan)
        in_wkt_rate = np.where(bb > 0, bw * 6.0 / bb, np.nan)
        econ_diff = in_econ - ce
        # Check buckets of workload bb
        wbins = pd.cut(bb, bins=[-0.1, 0.5, 6.5, 12.5, 18.5, 24.5, 100.0], labels=["0", "1-6", "7-12", "13-18", "19-24", "25+"])
        if R_s is None:
            tmp = pd.DataFrame({"wbin": wbins, "y": df_s["label"], "econ_q": pd.qcut(in_econ, 4, duplicates="drop"), "wk_r": pd.cut(in_wkt_rate, [-0.1, 0.01, 0.5, 1.5, 10.0])})
            print(f"[{name}] Outcome % by bowler_balls bucket:")
            ct_w = pd.crosstab(tmp["wbin"], tmp["y"], normalize="index")[classes] * 100.0
            ct_w["N"] = tmp["wbin"].value_counts()
            print(ct_w.round(2).to_string())
            print(f"[{name}] Outcome % by bowler_innings_econ quartile:")
            ct_e = pd.crosstab(tmp["econ_q"], tmp["y"], normalize="index")[classes] * 100.0
            ct_e["N"] = tmp["econ_q"].value_counts()
            print(ct_e.round(2).to_string())
        else:
            # Residual correlations
            valid = ~np.isnan(in_econ) & ~np.isnan(econ_diff)
            c_econ = {c: round(float(np.corrcoef(in_econ[valid], R_s[valid, j])[0, 1]), 4) for j, c in enumerate(classes)}
            c_ediff = {c: round(float(np.corrcoef(econ_diff[valid], R_s[valid, j])[0, 1]), 4) for j, c in enumerate(classes)}
            c_wr = {c: round(float(np.corrcoef(in_wkt_rate[valid], R_s[valid, j])[0, 1]), 4) for j, c in enumerate(classes)}
            c_bb = {c: round(float(np.corrcoef(bb, R_s[:, j])[0, 1]), 4) for j, c in enumerate(classes)}
            print(f"[{name}] Resid Corr: in_econ={c_econ}")
            print(f"[{name}] Resid Corr: econ_diff={c_ediff}")
            print(f"[{name}] Resid Corr: wkt_rate={c_wr}")
            print(f"[{name}] Resid Corr: bowler_balls={c_bb}")
            # Check bb > 24 vs <= 24 residual
            over24 = bb > 24
            print(f"[{name}] Resid mean (bb>24, N={over24.sum()}): { {c: round(float(R_s[over24, j].mean()*100), 3) for j, c in enumerate(classes)} }")

    # =========================================================================
    # 3. Batter vs Non-Striker Strength Differences
    # =========================================================================
    print("\n=== 3. Batter vs Non-Striker Strength Differences ===")
    for name, df_s, X_s, R_s in [("2022-2024_raw", tr22_24, X22_24, None), ("2024_resid", val24, X24, R24), ("2025_resid", val25, X25, R25)]:
        b_sr = X_s["batter_career_strike_rate"].to_numpy(dtype=float)
        ns_sr = X_s["non_striker_career_strike_rate"].to_numpy(dtype=float)
        b_avg = X_s["batter_career_bat_avg"].to_numpy(dtype=float)
        ns_avg = X_s["non_striker_career_bat_avg"].to_numpy(dtype=float)
        ns_bb = df_s["non_striker_balls"].to_numpy(dtype=float)
        ns_br = df_s["non_striker_runs"].to_numpy(dtype=float)
        ns_isr = np.where(ns_bb > 0, ns_br * 100.0 / ns_bb, np.nan)
        b_isr = X_s["batter_innings_sr"].to_numpy(dtype=float)

        sr_diff = b_sr - ns_sr
        avg_diff = b_avg - ns_avg
        isr_diff = b_isr - ns_isr
        if R_s is None:
            q = pd.qcut(sr_diff, 5, duplicates="drop")
            ct_ns = pd.crosstab(q, df_s["label"], normalize="index")[classes] * 100.0
            ct_ns["N"] = q.value_counts()
            print(f"[{name}] Outcome % by (batter_career_sr - non_striker_career_sr) quintile:")
            print(ct_ns.round(2).to_string())
            # Also non_striker_career_strike_rate controlling for batter_sr bin
            tmp = pd.DataFrame({
                "b_bin": pd.qcut(b_sr, 3, labels=["B_low", "B_mid", "B_high"]),
                "ns_bin": pd.qcut(ns_sr, 3, labels=["NS_low", "NS_mid", "NS_high"]),
                "y": df_s["label"],
            })
            print(f"[{name}] Single / Six / Dot % across NS strength within B_mid (N={(tmp['b_bin']=='B_mid').sum()}):")
            sub = tmp[tmp["b_bin"] == "B_mid"]
            print((pd.crosstab(sub["ns_bin"], sub["y"], normalize="index")[classes] * 100.0).round(2).to_string())
        else:
            valid = ~np.isnan(sr_diff)
            c_srd = {c: round(float(np.corrcoef(sr_diff[valid], R_s[valid, j])[0, 1]), 4) for j, c in enumerate(classes)}
            c_ns = {c: round(float(np.corrcoef(ns_sr[valid], R_s[valid, j])[0, 1]), 4) for j, c in enumerate(classes)}
            c_avd = {c: round(float(np.corrcoef(avg_diff[valid], R_s[valid, j])[0, 1]), 4) for j, c in enumerate(classes)}
            v_isr = ~np.isnan(isr_diff)
            c_isrd = {c: round(float(np.corrcoef(isr_diff[v_isr], R_s[v_isr, j])[0, 1]), 4) for j, c in enumerate(classes)}
            print(f"[{name}] Resid Corr: sr_diff={c_srd}")
            print(f"[{name}] Resid Corr: ns_sr={c_ns}")
            print(f"[{name}] Resid Corr: avg_diff={c_avd}")
            print(f"[{name}] Resid Corr: isr_diff={c_isrd}")

    # =========================================================================
    # 4. Abrupt Outcome Changes at Numerical Thresholds (2022-2024 + Residuals)
    # =========================================================================
    print("\n=== 4. Abrupt Probability Jumps at Numerical Thresholds (2022-2024) ===")
    discrete_scans = [
        ("over", tr22_24["over"]),
        ("ball", tr22_24["ball"]),
        ("wickets", tr22_24["wickets"]),
        ("fielders_out", tr22_24["fielders_out"]),
        ("batter_balls_0_35", tr22_24["batter_balls"].clip(upper=35)),
        ("bowler_balls_0_30", tr22_24["bowler_balls"].clip(upper=30)),
        ("balls_remaining", tr22_24["balls_remaining"]),
    ]
    for col_name, ser in discrete_scans:
        ct = pd.crosstab(ser, tr22_24["label"], normalize="index").reindex(columns=classes, fill_value=0.0) * 100.0
        cnts = ser.value_counts()
        valid_idx = ct.index[cnts.reindex(ct.index, fill_value=0) >= 200]
        ct_v = ct.loc[valid_idx]
        diffs = ct_v.diff().abs()
        max_jumps = {}
        for c in classes:
            if len(diffs) > 1:
                idx_max = diffs[c].idxmax()
                max_jumps[c] = (str(idx_max), round(float(diffs.loc[idx_max, c]), 2))
        print(f"  {col_name:20s} max step |delta pp| (N>=200): {max_jumps}")

    # Check continuous numericals binned into deciles / fine cutoffs + specific checks (score<0, runs_req<=0, RRR cutoffs)
    print("\nSpecial threshold checks (2022-2024 raw & 2024/2025 SUB002 residuals):")
    # batter_balls == 0 vs 1-5 vs 6-15 vs 16-30 vs 31+ (especially 0 vs 1)
    for cname, mask_fn in [
        ("batter_balls==0 vs ==1", lambda d, x: (d["batter_balls"] == 0, d["batter_balls"] == 1)),
        ("batter_balls<=5 vs 6-10", lambda d, x: (d["batter_balls"] <= 5, (d["batter_balls"] >= 6) & (d["batter_balls"] <= 10))),
        ("batter_balls 15 vs 16-20", lambda d, x: ((d["batter_balls"] >= 11) & (d["batter_balls"] <= 15), (d["batter_balls"] >= 16) & (d["batter_balls"] <= 20))),
        ("wickets>=7 vs wickets==5-6", lambda d, x: (d["wickets"] >= 7, (d["wickets"] >= 5) & (d["wickets"] <= 6))),
        ("score<0 vs 0<=score<=20", lambda d, x: (d["score"] < 0, (d["score"] >= 0) & (d["score"] <= 20))),
        ("rrr>=15 vs 12<=rrr<15", lambda d, x: (x["required_run_rate"] >= 15, (x["required_run_rate"] >= 12) & (x["required_run_rate"] < 15))),
        ("rrr>=24 vs 18<=rrr<24", lambda d, x: (x["required_run_rate"] >= 24, (x["required_run_rate"] >= 18) & (x["required_run_rate"] < 24))),
        ("boundary_m>=70 vs <65", lambda d, x: (x["boundary_m"] >= 70, x["boundary_m"] < 65)),
        ("dew_prone==1 vs 0 (when dew=0)", lambda d, x: ((x["dew_prone"] == 1) & (d["dew"] == 0), (x["dew_prone"] == 0) & (d["dew"] == 0))),
    ]:
        mA, mB = mask_fn(tr22_24, X22_24)
        pA = np.array([(tr22_24.loc[mA, "label"] == c).mean() * 100 for c in classes])
        pB = np.array([(tr22_24.loc[mB, "label"] == c).mean() * 100 for c in classes])
        mA24, _ = mask_fn(val24, X24)
        mA25, _ = mask_fn(val25, X25)
        rA24 = {c: round(float(R24[mA24, j].mean() * 100), 2) for j, c in enumerate(classes)} if mA24.sum() > 0 else {}
        rA25 = {c: round(float(R25[mA25, j].mean() * 100), 2) for j, c in enumerate(classes)} if mA25.sum() > 0 else {}
        print(f"  {cname:30s} (N_A={mA.sum():5d}, N_B={mB.sum():5d}): d%_22_24={ {c: round(float(pA[j]-pB[j]), 2) for j, c in enumerate(classes)} }")
        print(f"     Resid(A) 2024(N={mA24.sum():4d})={rA24} | 2025(N={mA25.sum():4d})={rA25}")

    # Fine threshold scan on SUB002 residuals (2024 & 2025) for numerical cliffs
    print("\nSUB002 Residual cliff scan across numerical bins (2024 & 2025):")
    for col in ["over", "ball", "wickets", "balls_remaining", "batter_balls", "bowler_balls", "fielders_out", "required_run_rate", "boundary_m", "altitude_m", "temperature_c", "humidity"]:
        s24 = X24[col].to_numpy(dtype=float) if col in X24.columns else val24[col].to_numpy(dtype=float)
        s25 = X25[col].to_numpy(dtype=float) if col in X25.columns else val25[col].to_numpy(dtype=float)
        if col in ("over", "ball", "wickets", "fielders_out"):
            g24, g25 = s24, s25
        elif col in ("batter_balls", "bowler_balls", "balls_remaining"):
            bins = [-10, 0.5, 5.5, 6.5, 12.5, 15.5, 18.5, 24.5, 30.5, 1000]
            g24 = pd.cut(s24, bins).astype(str)
            g25 = pd.cut(s25, bins).astype(str)
        else:
            # Quantile bins computed from 2022-2024
            s22 = X22_24[col].to_numpy(dtype=float)
            edges = np.unique(np.nanpercentile(s22, np.linspace(0, 100, 11)))
            if len(edges) < 3:
                continue
            edges[0] -= 1e-6
            edges[-1] += 1e-6
            g24 = pd.cut(s24, edges).astype(str)
            g25 = pd.cut(s25, edges).astype(str)
        best_c24 = max(((c, *eta_squared(R24[:, j], g24)) for j, c in enumerate(classes)), key=lambda t: t[1])
        best_c25 = max(((c, *eta_squared(R25[:, j], g25)) for j, c in enumerate(classes)), key=lambda t: t[1])
        print(f"  {col:18s} | max_resid_R2 2024: {best_c24[0]:6s} R2={best_c24[1]:.5f} max|m|={best_c24[3]*100:.2f}pp | 2025: {best_c25[0]:6s} R2={best_c25[1]:.5f} max|m|={best_c25[3]*100:.2f}pp")

    # =========================================================================
    # 5. Low-Importance Features & Class-Specific Interactions (2024 & 2025 Resid)
    # =========================================================================
    print("\n=== 5. Low-Importance Features & Class-Specific Residual Interactions ===")
    interactions = [
        ("bat_hand_x_bowl_style", lambda X: X["batter_bat_hand"] + "_" + X["bowler_bowl_style"]),
        ("bat_hand_x_pitch", lambda X: X["batter_bat_hand"] + "_" + X["pitch"]),
        ("ns_role_x_bat_role", lambda X: X["non_striker_role"] + "_" + X["batter_role"]),
        ("dew_x_dew_prone", lambda X: X["dew"].astype(str) + "_" + X["dew_prone"].astype(str)),
        ("dew_x_humidity_hi", lambda X: X["dew"].astype(str) + "_" + (X["humidity"] >= 70).astype(str)),
        ("alt_hi_x_boundary_cat", lambda X: (X["altitude_m"] >= 500).astype(str) + "_" + (X["boundary_m"] >= 70).astype(str)),
        ("fielders_out_x_over", lambda X: X["fielders_out"].astype(str) + "_" + X["over"].astype(str)),
        ("innings_x_over", lambda X: X["innings"].astype(str) + "_" + X["over"].astype(str)),
        ("wickets_hi_x_over", lambda X: (X["wickets"] >= 6).astype(str) + "_" + X["over"].astype(str)),
        ("bb24_x_bowl_style", lambda X: (X["bowler_balls"] > 24).astype(str) + "_" + X["bowler_bowl_style"]),
        ("bat_ball0_x_bowl_style", lambda X: (X["batter_balls"] == 0).astype(str) + "_" + X["bowler_bowl_style"]),
        ("this_over_twos_gt0_x_pitch", lambda X: (X["this_over_twos"] > 0).astype(str) + "_" + X["pitch"]),
        ("this_over_wkts_gt0_x_wkts", lambda X: (X["this_over_wickets"] > 0).astype(str) + "_" + (X["wickets"] >= 6).astype(str)),
        ("league_x_dew", lambda X: X["league"] + "_" + X["dew"].astype(str)),
        ("same_bat_bowl_id", lambda X: (X["batter_id"] == X["bowler_id"]).astype(str)),
    ]
    for iname, fn in interactions:
        g24 = fn(X24).to_numpy()
        g25 = fn(X25).to_numpy()
        best24 = max(((c, *eta_squared(R24[:, j], g24)) for j, c in enumerate(classes)), key=lambda t: t[1])
        best25 = max(((c, *eta_squared(R25[:, j], g25)) for j, c in enumerate(classes)), key=lambda t: t[1])
        # Correlation of group residual means between 2024 and 2025 for the top class
        c_idx = classes.index(best24[0])
        m24 = pd.DataFrame({"g": g24, "r": R24[:, c_idx]}).groupby("g")["r"].agg(["count", "mean"])
        m25 = pd.DataFrame({"g": g25, "r": R25[:, c_idx]}).groupby("g")["r"].agg(["count", "mean"])
        both = m24.join(m25, lsuffix="_24", rsuffix="_25").dropna()
        both = both[(both["count_24"] >= 100) & (both["count_25"] >= 100)]
        gcorr = float(both["mean_24"].corr(both["mean_25"])) if len(both) >= 3 else np.nan
        print(f"  {iname:28s} | 2024 top: {best24[0]:6s} R2={best24[1]:.5f} max|m|={best24[3]*100:.2f}pp | 2025 top: {best25[0]:6s} R2={best25[1]:.5f} max|m|={best25[3]*100:.2f}pp | g_corr={gcorr:+.3f} (k={len(both)})")

    print(f"\nDiscovery scan completed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
