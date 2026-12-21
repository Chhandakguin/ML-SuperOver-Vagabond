"""Authoritative feature engineering pipeline for ML Super Over."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

TARGET_COL = "label"
EXCLUDE_COLS = ("id", "match_id", "season", "label")
OUTCOME_CLASSES = ("dot", "double", "extra", "four", "single", "six", "wicket")
DEFAULT_HIST_SMOOTHING = 30.0
DEFAULT_GROUP_SMOOTHING = 10.0

RAW_CATEGORICAL_COLS = [
    "league",
    "venue_id",
    "pitch",
    "batting_team",
    "bowling_team",
    "batter_id",
    "non_striker_id",
    "bowler_id",
    "field_plan",
    "prev_ball",
]

PLAYER_ATTR_COLS = [
    "role",
    "bat_hand",
    "bowl_style",
    "born",
    "debut_season",
    "career_strike_rate",
    "career_bat_avg",
    "career_economy",
    "career_bowl_sr",
]

PLAYER_CAT_ATTRS = ["role", "bat_hand", "bowl_style"]
VENUE_ATTR_COLS = ["boundary_m", "altitude_m", "dew_prone"]

THIS_OVER_TOKENS = (
    (".", "dots"),
    ("1", "ones"),
    ("2", "twos"),
    ("3", "threes"),
    ("4", "fours"),
    ("6", "sixes"),
    ("W", "wickets"),
    ("wd", "extras"),
)


def load_reference_tables(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load players and venues reference tables."""
    data_path = Path(data_dir)
    players = pd.read_csv(data_path / "players.csv")
    venues = pd.read_csv(data_path / "venues.csv")
    return players, venues


def _join_player_attributes(
    df: pd.DataFrame, players: pd.DataFrame, id_col: str, prefix: str
) -> pd.DataFrame:
    """Join player attributes for a given player role column without altering row order."""
    lookup = players[["player_id", *PLAYER_ATTR_COLS]].rename(
        columns={
            "player_id": id_col,
            **{col: f"{prefix}_{col}" for col in PLAYER_ATTR_COLS},
        }
    )
    return df.merge(lookup, on=id_col, how="left", sort=False)


def _extract_this_over_features(
    this_over: pd.Series, include_sequence_features: bool = False
) -> pd.DataFrame:
    """Parse strictly pre-delivery token summaries from the this_over string."""
    n = len(this_over)
    is_present = this_over.notna().to_numpy()
    raw_vals = this_over.fillna("").astype(str).to_numpy()

    counts = {name: np.zeros(n, dtype=np.int32) for _, name in THIS_OVER_TOKENS}
    total_len = np.zeros(n, dtype=np.int32)
    last_tok = np.full(n, "NONE", dtype=object)
    if include_sequence_features:
        prev2_tok = np.full(n, "NONE", dtype=object)
        prev3_tok = np.full(n, "NONE", dtype=object)
        streak_len = np.zeros(n, dtype=np.int32)
        extra_streak = np.zeros(n, dtype=np.int32)

    tok_map = {tok: counts[name] for tok, name in THIS_OVER_TOKENS}
    for i, (present, s) in enumerate(zip(is_present, raw_vals)):
        if not present or not s:
            continue
        tokens = s.split(" ")
        L = len(tokens)
        total_len[i] = L
        last = tokens[-1]
        last_tok[i] = last
        for tok in tokens:
            arr = tok_map.get(tok)
            if arr is not None:
                arr[i] += 1
        if include_sequence_features:
            if L >= 2:
                prev2_tok[i] = tokens[-2]
            if L >= 3:
                prev3_tok[i] = tokens[-3]
            st = 1
            for k in range(L - 2, -1, -1):
                if tokens[k] == last:
                    st += 1
                else:
                    break
            streak_len[i] = st
            if last == "wd":
                extra_streak[i] = st

    data_dict: dict[str, object] = {
        "this_over_len": total_len,
        "this_over_dots": counts["dots"],
        "this_over_ones": counts["ones"],
        "this_over_twos": counts["twos"],
        "this_over_threes": counts["threes"],
        "this_over_fours": counts["fours"],
        "this_over_sixes": counts["sixes"],
        "this_over_wickets": counts["wickets"],
        "this_over_extras": counts["extras"],
        "this_over_runs": (
            counts["ones"]
            + 2 * counts["twos"]
            + 3 * counts["threes"]
            + 4 * counts["fours"]
            + 6 * counts["sixes"]
            + counts["extras"]
        ),
        "this_over_boundaries": counts["fours"] + counts["sixes"],
        "this_over_last": pd.Series(last_tok, index=this_over.index, dtype=object),
    }
    if include_sequence_features:
        data_dict["this_over_prev2"] = pd.Series(prev2_tok, index=this_over.index, dtype=object)
        data_dict["this_over_prev3"] = pd.Series(prev3_tok, index=this_over.index, dtype=object)
        data_dict["this_over_streak_len"] = streak_len
        data_dict["this_over_extra_streak"] = extra_streak

    return pd.DataFrame(data_dict, index=this_over.index)


def _compute_role_style_profile_table(
    past_df: pd.DataFrame,
    players: pd.DataFrame,
    id_col: str,
    group_col: str,
    prefix: str,
    smoothing_m: float,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Compute strictly past-season smoothed outcome profiles by player and group prior."""
    n_classes = len(OUTCOME_CLASSES)
    if len(past_df) == 0:
        uniform = np.full(n_classes, 1.0 / n_classes, dtype=float)
        empty_player = pd.DataFrame(
            columns=[id_col, f"{prefix}_hist_n", *(f"{prefix}_hist_prob_{c}" for c in OUTCOME_CLASSES)]
        )
        empty_group = pd.DataFrame(
            columns=[group_col, *(f"{prefix}_prior_prob_{c}" for c in OUTCOME_CLASSES)]
        )
        return empty_player, empty_group, uniform

    labels = past_df["label"]
    overall_prior = np.array([(labels == c).mean() for c in OUTCOME_CLASSES], dtype=float)

    # Group-level (role or bowl_style) priors smoothed toward overall past prior
    past_with_group = past_df[[id_col, "label"]].merge(
        players[["player_id", group_col]].rename(columns={"player_id": id_col}),
        on=id_col,
        how="left",
        sort=False,
    )
    past_with_group[group_col] = past_with_group[group_col].fillna("__MISSING__")

    grp_counts = (
        pd.crosstab(past_with_group[group_col], past_with_group["label"])
        .reindex(columns=OUTCOME_CLASSES, fill_value=0)
    )
    grp_n = grp_counts.sum(axis=1).to_numpy(dtype=float)[:, None]
    grp_probs = (
        grp_counts.to_numpy(dtype=float) + DEFAULT_GROUP_SMOOTHING * overall_prior[None, :]
    ) / (grp_n + DEFAULT_GROUP_SMOOTHING)

    group_prior_df = pd.DataFrame(
        grp_probs,
        index=grp_counts.index,
        columns=[f"{prefix}_prior_prob_{c}" for c in OUTCOME_CLASSES],
    ).reset_index()

    # Player-level counts smoothed toward the player's group (role or bowl_style) prior
    ply_counts = (
        pd.crosstab(past_with_group[id_col], past_with_group["label"])
        .reindex(columns=OUTCOME_CLASSES, fill_value=0)
    )
    ply_n = ply_counts.sum(axis=1).to_numpy(dtype=float)

    ply_groups = (
        players[["player_id", group_col]]
        .rename(columns={"player_id": id_col})
        .drop_duplicates(subset=[id_col])
    )
    ply_df = pd.DataFrame({id_col: ply_counts.index, f"{prefix}_hist_n": ply_n})
    ply_df = ply_df.merge(ply_groups, on=id_col, how="left", sort=False)
    ply_df = ply_df.merge(group_prior_df, on=group_col, how="left", sort=False)

    prior_cols = [f"{prefix}_prior_prob_{c}" for c in OUTCOME_CLASSES]
    priors_mat = ply_df[prior_cols].to_numpy(dtype=float)
    nan_rows = np.isnan(priors_mat).any(axis=1)
    if nan_rows.any():
        priors_mat[nan_rows] = overall_prior[None, :]

    counts_mat = ply_counts.to_numpy(dtype=float)
    post_mat = (counts_mat + smoothing_m * priors_mat) / (ply_n[:, None] + smoothing_m)

    player_out = pd.DataFrame({id_col: ply_counts.index, f"{prefix}_hist_n": ply_n})
    for idx, c in enumerate(OUTCOME_CLASSES):
        player_out[f"{prefix}_hist_prob_{c}"] = post_mat[:, idx]

    return player_out, group_prior_df, overall_prior


def _build_historical_player_features(
    df: pd.DataFrame,
    players: pd.DataFrame,
    history_df: pd.DataFrame,
    smoothing_m: float,
) -> pd.DataFrame:
    """Attach strictly earlier-season (season < target_season) batter and bowler profiles."""
    if "season" not in df.columns:
        raise ValueError("Input dataframe must contain 'season' to compute leakage-safe history.")
    if "season" not in history_df.columns or "label" not in history_df.columns:
        raise ValueError("history_df must contain 'season' and 'label'.")

    out_parts: list[pd.DataFrame] = []
    hist_cols = [
        f"{prefix}_{suffix}"
        for prefix in ("batter", "bowler")
        for suffix in ("hist_n", *(f"hist_prob_{c}" for c in OUTCOME_CLASSES))
    ]

    for season_val, season_df in df.groupby("season", sort=False):
        past = history_df[history_df["season"] < season_val]
        bat_ply, bat_grp, bat_fallback = _compute_role_style_profile_table(
            past, players, "batter_id", "role", "batter", smoothing_m
        )
        bowl_ply, bowl_grp, bowl_fallback = _compute_role_style_profile_table(
            past, players, "bowler_id", "bowl_style", "bowler", smoothing_m
        )

        # Merge player-level posteriors and role/style priors cleanly preserving index
        tmp = season_df[["batter_id", "bowler_id"]].copy()
        tmp["_orig_idx"] = season_df.index

        tmp = tmp.merge(
            players[["player_id", "role"]].rename(columns={"player_id": "batter_id"}),
            on="batter_id",
            how="left",
            sort=False,
        )
        tmp = tmp.merge(
            players[["player_id", "bowl_style"]].rename(columns={"player_id": "bowler_id"}),
            on="bowler_id",
            how="left",
            sort=False,
        )
        tmp = tmp.merge(bat_ply, on="batter_id", how="left", sort=False)
        tmp = tmp.merge(bat_grp, on="role", how="left", sort=False)
        tmp = tmp.merge(bowl_ply, on="bowler_id", how="left", sort=False)
        tmp = tmp.merge(bowl_grp, on="bowl_style", how="left", sort=False)

        tmp["batter_hist_n"] = tmp["batter_hist_n"].fillna(0.0)
        tmp["bowler_hist_n"] = tmp["bowler_hist_n"].fillna(0.0)

        for idx, c in enumerate(OUTCOME_CLASSES):
            bat_p_col = f"batter_hist_prob_{c}"
            bat_g_col = f"batter_prior_prob_{c}"
            tmp[bat_p_col] = tmp[bat_p_col].fillna(tmp[bat_g_col]).fillna(bat_fallback[idx])

            bowl_p_col = f"bowler_hist_prob_{c}"
            bowl_g_col = f"bowler_prior_prob_{c}"
            tmp[bowl_p_col] = tmp[bowl_p_col].fillna(tmp[bowl_g_col]).fillna(bowl_fallback[idx])

        part = tmp.set_index("_orig_idx")[hist_cols]
        out_parts.append(part)

    combined = pd.concat(out_parts, axis=0).reindex(df.index)
    return combined


def build_features(
    df: pd.DataFrame,
    players: pd.DataFrame,
    venues: pd.DataFrame,
    include_player_history: bool = False,
    history_df: pd.DataFrame | None = None,
    hist_smoothing_m: float = DEFAULT_HIST_SMOOTHING,
    include_sequence_features: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Build single-row pre-delivery feature matrix and return (X, categorical_cols).

    Preserves numeric anomalies (e.g., negative score, bowler_balls > 24) and leaves
    missing numeric values as NaN for native tree handling.

    When include_player_history=True, adds strictly earlier-season (season < row_season)
    smoothed historical outcome profiles for batter_id and bowler_id.
    When include_sequence_features=True, adds the five EXP004 sequence/dew interaction
    features (this_over_prev2, this_over_prev3, this_over_streak_len,
    this_over_extra_streak, dew_x_bowl_style).
    """
    work = df.copy()
    work = _join_player_attributes(work, players, "batter_id", "batter")
    work = _join_player_attributes(work, players, "non_striker_id", "non_striker")
    work = _join_player_attributes(work, players, "bowler_id", "bowler")

    venue_lookup = venues[["venue_id", *VENUE_ATTR_COLS]]
    work = work.merge(venue_lookup, on="venue_id", how="left", sort=False)

    # Basic derived pre-delivery features (preserving NaNs and numeric anomalies)
    runs_required = np.where(
        work["innings"].to_numpy() == 2,
        work["target"].to_numpy(dtype=float) - work["score"].to_numpy(dtype=float),
        np.nan,
    )
    required_run_rate = np.where(
        work["innings"].to_numpy() == 2,
        runs_required * 6.0 / work["balls_remaining"].to_numpy(dtype=float),
        np.nan,
    )
    batter_balls = work["batter_balls"].to_numpy(dtype=float)
    batter_runs = work["batter_runs"].to_numpy(dtype=float)
    batter_innings_sr = np.full(len(work), np.nan, dtype=float)
    np.divide(batter_runs * 100.0, batter_balls, out=batter_innings_sr, where=batter_balls > 0)

    work["runs_required"] = runs_required
    work["required_run_rate"] = required_run_rate
    work["batter_innings_sr"] = batter_innings_sr

    over_feats = _extract_this_over_features(
        work["this_over"], include_sequence_features=include_sequence_features
    )
    work = pd.concat([work, over_feats], axis=1)

    if include_player_history:
        if history_df is None:
            raise ValueError("history_df must be provided when include_player_history=True.")
        hist_feats = _build_historical_player_features(
            work, players, history_df, hist_smoothing_m
        )
        work = pd.concat([work, hist_feats], axis=1)

    if include_sequence_features:
        work["dew_x_bowl_style"] = (
            work["dew"].fillna(-1).astype(int).astype(str)
            + "_"
            + work["bowler_bowl_style"].fillna("__MISSING__").astype(str)
        )

    drop_cols = [c for c in (*EXCLUDE_COLS, "this_over") if c in work.columns]
    X = work.drop(columns=drop_cols)

    cat_cols = [
        *RAW_CATEGORICAL_COLS,
        "this_over_last",
        *(
            f"{prefix}_{attr}"
            for prefix in ("batter", "non_striker", "bowler")
            for attr in PLAYER_CAT_ATTRS
        ),
    ]
    if include_sequence_features:
        cat_cols.extend(["this_over_prev2", "this_over_prev3", "dew_x_bowl_style"])
    for col in cat_cols:
        X[col] = X[col].fillna("__MISSING__").astype(str)

    # Leakage guard: excluded columns must never appear in model features
    forbidden = set(EXCLUDE_COLS) & set(X.columns)
    if forbidden:
        raise ValueError(f"Forbidden columns present in features: {sorted(forbidden)}")

    return X, cat_cols
