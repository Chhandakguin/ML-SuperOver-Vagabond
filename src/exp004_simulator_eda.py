"""EXP004: Targeted simulator behaviour & residual gap analysis (read-only)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "ml-super-over-dataset"
EXP003_DIR = ROOT / "artifacts" / "exp003"

CLASSES = ["dot", "double", "extra", "four", "single", "six", "wicket"]
TOK_TO_LABEL = {
    ".": "dot",
    "1": "single",
    "2": "double",
    "3": "double",
    "4": "four",
    "6": "six",
    "W": "wicket",
    "wd": "extra",
}


def parse_over_history(df: pd.DataFrame) -> pd.DataFrame:
    """Extract t-1, t-2, t-3 tokens and trailing consecutive streak length from this_over."""
    n = len(df)
    t1 = np.full(n, "NONE", dtype=object)
    t2 = np.full(n, "NONE", dtype=object)
    t3 = np.full(n, "NONE", dtype=object)
    streak_tok = np.full(n, "NONE", dtype=object)
    streak_len = np.zeros(n, dtype=np.int32)
    extra_streak = np.zeros(n, dtype=np.int32)

    raw = df["this_over"].fillna("").astype(str).to_numpy()
    present = df["this_over"].notna().to_numpy()

    for i, (ok, s) in enumerate(zip(present, raw)):
        if not ok or not s:
            continue
        toks = s.split(" ")
        L = len(toks)
        last = toks[-1]
        t1[i] = last
        if L >= 2:
            t2[i] = toks[-2]
        if L >= 3:
            t3[i] = toks[-3]

        st_l = 1
        for k in range(L - 2, -1, -1):
            if toks[k] == last:
                st_l += 1
            else:
                break
        streak_tok[i] = last
        streak_len[i] = st_l
        if last == "wd":
            extra_streak[i] = st_l

    return pd.DataFrame(
        {
            "t1": t1,
            "t2": t2,
            "t3": t3,
            "streak_tok": streak_tok,
            "streak_len": streak_len,
            "extra_streak": extra_streak,
        },
        index=df.index,
    )


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    players = pd.read_csv(DATA_DIR / "players.csv")
    df = train.merge(
        players[["player_id", "role", "career_strike_rate", "career_bat_avg"]].rename(
            columns={"player_id": "batter_id"}
        ),
        on="batter_id",
        how="left",
    ).merge(
        players[["player_id", "bowl_style", "career_economy", "career_bowl_sr"]].rename(
            columns={"player_id": "bowler_id"}
        ),
        on="bowler_id",
        how="left",
    )

    oh = parse_over_history(df)
    df = pd.concat([df, oh], axis=1)
    df["rrr"] = np.where(
        df["innings"] == 2,
        (df["target"] - df["score"]) * 6.0 / df["balls_remaining"],
        np.nan,
    )

    print("=== 1. LAST-1 TRANSITIONS WITHIN OVER (delivery > 1, N={}) ===".format((df["delivery"] > 1).sum()))
    d_in = df[df["delivery"] > 1]
    t1_pct = (pd.crosstab(d_in["t1"], d_in["label"], normalize="index")[CLASSES] * 100).round(2)
    t1_pct["N"] = d_in["t1"].value_counts()
    print(t1_pct[["N"] + CLASSES].to_string())

    print("\n=== 2. LAST-2 TRANSITIONS (delivery > 2, selected informative pairs) ===")
    d2 = df[df["delivery"] > 2].copy()
    d2["pair"] = d2["t2"] + " -> " + d2["t1"]
    pairs_to_show = [
        ". -> .", "6 -> .", "W -> .",
        "1 -> 1", ". -> 1", "6 -> 1",
        "4 -> 4", ". -> 4", "6 -> 4",
        "6 -> 6", ". -> 6", "4 -> 6", "1 -> 6",
        "W -> W", ". -> W",
        "wd -> wd", ". -> wd", "4 -> wd", "6 -> wd",
    ]
    p2 = d2[d2["pair"].isin(pairs_to_show)]
    t2_pct = (pd.crosstab(p2["pair"], p2["label"], normalize="index")[CLASSES] * 100).round(2)
    t2_pct["N"] = p2["pair"].value_counts()
    print(t2_pct.loc[[p for p in pairs_to_show if p in t2_pct.index], ["N"] + CLASSES].to_string())

    # Conditional test: does t2 add lift beyond t1? Compare P(label==same_as_t1 | t2==t1) vs P(label==same_as_t1 | t2!=t1)
    print("\n--- Does t2 matter given t1? (delivery > 2) ---")
    for tok, lbl in [(".", "dot"), ("1", "single"), ("2", "double"), ("4", "four"), ("6", "six"), ("W", "wicket"), ("wd", "extra")]:
        sub = d2[d2["t1"] == tok]
        same = sub[sub["t2"] == tok]
        diff = sub[sub["t2"] != tok]
        p_same = (same["label"] == lbl).mean() * 100
        p_diff = (diff["label"] == lbl).mean() * 100
        print(f"  t1={tok:2s} -> P({lbl:6s}): t2==t1: {p_same:5.2f}% (N={len(same):5d}) vs t2!=t1: {p_diff:5.2f}% (N={len(diff):5d}) | diff={p_same - p_diff:+5.2f} pp")

    print("\n=== 3. LAST-3 TRANSITIONS: Does t3 matter given (t2==t1)? (delivery > 3) ===")
    d3 = df[df["delivery"] > 3].copy()
    for tok, lbl in [(".", "dot"), ("1", "single"), ("4", "four"), ("6", "six"), ("W", "wicket"), ("wd", "extra")]:
        sub = d3[(d3["t1"] == tok) & (d3["t2"] == tok)]
        same3 = sub[sub["t3"] == tok]
        diff3 = sub[sub["t3"] != tok]
        p_s3 = (same3["label"] == lbl).mean() * 100 if len(same3) else np.nan
        p_d3 = (diff3["label"] == lbl).mean() * 100 if len(diff3) else np.nan
        print(f"  t2=t1={tok:2s} -> P({lbl:6s}): t3==t1: {p_s3:5.2f}% (N={len(same3):4d}) vs t3!=t1: {p_d3:5.2f}% (N={len(diff3):5d}) | diff={p_s3 - p_d3:+5.2f} pp")

    print("\n=== 4. STREAK LENGTHS WITHIN OVER (delivery > 1): P(repeat | streak_tok, streak_len) ===")
    for tok, lbl in [(".", "dot"), ("1", "single"), ("2", "double"), ("4", "four"), ("6", "six"), ("W", "wicket"), ("wd", "extra")]:
        sub = d_in[d_in["streak_tok"] == tok].copy()
        sub["slen_bin"] = np.where(sub["streak_len"] >= 4, "4+", sub["streak_len"].astype(str))
        res = []
        for b in ["1", "2", "3", "4+"]:
            sb = sub[sub["slen_bin"] == b]
            if len(sb) >= 10:
                res.append(f"len={b}: {(sb['label']==lbl).mean()*100:5.2f}% (N={len(sb)})")
        print(f"  {tok:2s}->{lbl:6s}: " + " | ".join(res))

    print("\n=== 5. DEW x BOWL_STYLE x EXTRA STREAKS ===")
    df["is_pace"] = df["bowl_style"].isin(["left_fast", "right_fast", "right_medium"])
    df["style_group"] = np.where(df["is_pace"], "pace", np.where(df["bowl_style"] == "unknown", "unknown", "spin"))
    print("--- Overall extra% by dew x style_group ---")
    g_ds = df.groupby(["style_group", "dew"]).agg(
        N=("label", "count"),
        extra_pct=("label", lambda s: (s == "extra").mean() * 100),
    ).round(2)
    print(g_ds.to_string())

    print("\n--- extra% by dew x bowl_style ---")
    g_dbs = df.groupby(["bowl_style", "dew"]).agg(
        N=("label", "count"),
        extra_pct=("label", lambda s: (s == "extra").mean() * 100),
    ).round(2).unstack()
    print(g_dbs.to_string())

    print("\n--- extra% by dew x style_group x extra_streak (0, 1, 2+) ---")
    df["estk_bin"] = np.where(df["extra_streak"] >= 2, "2+", df["extra_streak"].astype(str))
    g_dse = df[df["style_group"] != "unknown"].groupby(["style_group", "dew", "estk_bin"]).agg(
        N=("label", "count"),
        extra_pct=("label", lambda s: (s == "extra").mean() * 100),
    ).round(2)
    print(g_dse.to_string())

    print("\n=== 6. SEASON CONSISTENCY (2022, 2023, 2024, 2025) ===")
    for s in sorted(df["season"].unique()):
        ds = df[df["season"] == s]
        ds_in = ds[ds["delivery"] > 1]
        p6_1 = (ds_in[ds_in["streak_tok"] == "6"]["label"] == "six").mean() * 100
        p6_s2 = (ds_in[(ds_in["streak_tok"] == "6") & (ds_in["streak_len"] >= 2)]["label"] == "six").mean() * 100
        pwd_1 = (ds_in[ds_in["streak_tok"] == "wd"]["label"] == "extra").mean() * 100
        pwd_s2 = (ds_in[(ds_in["streak_tok"] == "wd") & (ds_in["streak_len"] >= 2)]["label"] == "extra").mean() * 100
        pW_1 = (ds_in[ds_in["streak_tok"] == "W"]["label"] == "wicket").mean() * 100
        dew_pace_0 = (ds[(ds["style_group"] == "pace") & (ds["dew"] == 0)]["label"] == "extra").mean() * 100
        dew_pace_1 = (ds[(ds["style_group"] == "pace") & (ds["dew"] == 1)]["label"] == "extra").mean() * 100
        dew_spin_0 = (ds[(ds["style_group"] == "spin") & (ds["dew"] == 0)]["label"] == "extra").mean() * 100
        dew_spin_1 = (ds[(ds["style_group"] == "spin") & (ds["dew"] == 1)]["label"] == "extra").mean() * 100
        print(
            f"Season {s}: 6->six={p6_1:.2f}% (len>=2: {p6_s2:.2f}%) | "
            f"wd->ext={pwd_1:.2f}% (len>=2: {pwd_s2:.2f}%) | W->W={pW_1:.2f}% | "
            f"pace_ext(d0/d1)={dew_pace_0:.2f}%/{dew_pace_1:.2f}% | "
            f"spin_ext(d0/d1)={dew_spin_0:.2f}%/{dew_spin_1:.2f}%"
        )

    print("\n=== 7. CONTROLLED STRATIFICATION CHECK (within fixed bowler/batter/field/RRR strata) ===")
    d_in = df[df["delivery"] > 1]
    # Check transition effect inside a tight homogeneous slice:
    # pace bowler, bat role, yorker_field, innings==1, career_sr 130-150, career_econ 7.5-9.0
    tight = d_in[
        (d_in["style_group"] == "pace")
        & (d_in["role"] == "bat")
        & (d_in["field_plan"] == "yorker_field")
        & (d_in["innings"] == 1)
        & (d_in["career_strike_rate"].between(130, 150))
        & (d_in["career_economy"].between(7.5, 9.0))
    ]
    print(f"Tight homogeneous stratum N={len(tight)}:")
    for tok, lbl in [(".", "dot"), ("1", "single"), ("4", "four"), ("6", "six"), ("W", "wicket"), ("wd", "extra")]:
        s_tok = tight[tight["t1"] == tok]
        s_not = tight[tight["t1"] != tok]
        p_t = (s_tok["label"] == lbl).mean() * 100
        p_n = (s_not["label"] == lbl).mean() * 100
        print(f"  P({lbl:6s} | t1={tok:2s}) = {p_t:5.2f}% (N={len(s_tok):4d}) vs != {tok:2s}: {p_n:5.2f}% (N={len(s_not):5d}) | lift={p_t - p_n:+5.2f} pp")

    print("\n=== 8. EXP003 (90-FEATURE) RESIDUAL GAP CHECK ON 2025 VALIDATION ===")
    exp3 = pd.read_csv(EXP003_DIR / "val_probs.csv")
    v25 = df[df["season"] == 2025].reset_index(drop=True)
    assert (exp3["id"].to_numpy() == v25["id"].to_numpy()).all()
    pcols = [f"prob_{c}" for c in CLASSES]
    for c in CLASSES:
        v25[f"pred_p_{c}"] = exp3[f"prob_{c}"].to_numpy()
        v25[f"is_{c}"] = (v25["label"] == c).astype(float)

    print("--- EXP003 Calibration Gap (Actual% - MeanPredProb%) by Streak Length >= 2 ---")
    v25_in = v25[v25["delivery"] > 1]
    for tok, lbl in [(".", "dot"), ("1", "single"), ("4", "four"), ("6", "six"), ("W", "wicket"), ("wd", "extra")]:
        for b_name, cond in [("len==1", (v25_in["streak_tok"] == tok) & (v25_in["streak_len"] == 1)),
                             ("len>=2", (v25_in["streak_tok"] == tok) & (v25_in["streak_len"] >= 2)),
                             ("len>=3", (v25_in["streak_tok"] == tok) & (v25_in["streak_len"] >= 3))]:
            s = v25_in[cond]
            if len(s) >= 25:
                act = s[f"is_{lbl}"].mean() * 100
                pred = s[f"pred_p_{lbl}"].mean() * 100
                print(f"  {tok:2s} ({b_name}, N={len(s):5d}) -> {lbl:6s}: actual={act:5.2f}%, exp3_pred={pred:5.2f}%, gap={act - pred:+5.2f} pp")

    print("\n--- EXP003 Calibration Gap (Actual% - MeanPredProb%) on dew x style_group -> extra ---")
    for sg in ["pace", "spin"]:
        for dw in [0, 1]:
            s = v25[(v25["style_group"] == sg) & (v25["dew"] == dw)]
            act = s["is_extra"].mean() * 100
            pred = s["pred_p_extra"].mean() * 100
            print(f"  {sg:4s}, dew={dw} (N={len(s):5d}) -> extra: actual={act:5.2f}%, exp3_pred={pred:5.2f}%, gap={act - pred:+5.2f} pp")

    print("\n=== 9. FAST PROTOTYPE TEST (HistGradientBoosting on 2022-2024 -> 2025) ===")
    # Compact numeric/categorical prototype testing incremental value of (t2, t3, streak_len, dew*pace)
    # after controlling for batter/bowler strength, field_plan, RRR, and t1
    base_cols = [
        "innings", "over", "ball", "delivery", "score", "wickets", "balls_remaining",
        "batter_balls", "batter_runs", "bowler_balls", "bowler_runs", "bowler_wickets",
        "dew", "rrr", "career_strike_rate", "career_bat_avg", "career_economy", "career_bowl_sr",
        "fielders_out",
    ]
    cat_base = ["pitch", "field_plan", "role", "bowl_style", "t1"]
    extra_cols = ["streak_len", "extra_streak"]
    cat_extra = ["t2", "t3"]

    proto_df = df[base_cols + cat_base + extra_cols + cat_extra].copy()
    for c in cat_base + cat_extra:
        proto_df[c] = proto_df[c].astype("category").cat.codes

    tr_m = (df["season"] <= 2024).to_numpy()
    va_m = (df["season"] == 2025).to_numpy()
    y_all = df["label"].to_numpy()

    for desc, cols in [
        ("A: Controls only (no prev_ball)", base_cols + [c for c in cat_base if c != "t1"]),
        ("B: Controls + t1 (prev_ball)", base_cols + cat_base),
        ("C: Controls + t1 + t2 + t3 + streak_len", base_cols + cat_base + extra_cols + cat_extra),
    ]:
        clf = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, max_depth=6, random_state=42
        )
        clf.fit(proto_df.loc[tr_m, cols], y_all[tr_m])
        p_va = clf.predict_proba(proto_df.loc[va_m, cols])
        ll = log_loss(y_all[va_m], p_va, labels=list(clf.classes_))
        print(f"  {desc:45s} -> 2025 LogLoss: {ll:.6f}")


if __name__ == "__main__":
    main()
