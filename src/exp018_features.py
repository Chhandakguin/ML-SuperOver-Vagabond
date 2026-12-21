"""EXP018 feature extension: match-grouped OOF marginal player profiles & conditional interaction profiles."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.features import (
    DEFAULT_GROUP_SMOOTHING,
    DEFAULT_HIST_SMOOTHING,
    OUTCOME_CLASSES,
    TARGET_COL,
    build_features,
)

CONDITIONAL_SPECS = (
    ("bat_ps", "batter_id", "pace_spin", "batter", "pace_spin", 20.0),
    ("bat_fp", "batter_id", "field_plan", "batter", "field_plan", 15.0),
    ("bat_bs", "batter_id", "bowler_bowl_style", "batter", "bowl_style", 15.0),
    ("bwl_fp", "bowler_id", "field_plan", "bowler", "field_plan", 15.0),
    ("ven_pt", "venue_id", "pitch", "venue", "pitch", 30.0),
)

PACE_STYLES = {"right_medium", "left_fast", "right_fast"}
SPIN_STYLES = {"off_spin", "left_arm_spin", "leg_spin"}
SPIN_PLANS = {"spin_deep", "spin_ring"}
PACE_PLANS = {"yorker_field", "short_ball_field", "wide_line_field"}


def derive_pace_spin(bowl_style: pd.Series, field_plan: pd.Series) -> pd.Series:
    """Map bowler_bowl_style to {'pace', 'spin'} with field_plan fallback for rare none/unknown."""
    bs = bowl_style.fillna("unknown").astype(str)
    fp = field_plan.fillna("unknown").astype(str)
    out = np.where(
        bs.isin(PACE_STYLES),
        "pace",
        np.where(
            bs.isin(SPIN_STYLES),
            "spin",
            np.where(fp.isin(SPIN_PLANS), "spin", np.where(fp.isin(PACE_PLANS), "pace", "unknown")),
        ),
    )
    return pd.Series(out, index=bowl_style.index, dtype=object)


def _smoothed_table(
    fit_df: pd.DataFrame,
    key_col: str,
    prior_vec: np.ndarray,
    smoothing_m: float,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute smoothed P(class | key_col) table shrinking toward prior_vec."""
    counts = pd.crosstab(fit_df[key_col], fit_df[TARGET_COL]).reindex(columns=OUTCOME_CLASSES, fill_value=0)
    n_vec = counts.sum(axis=1).to_numpy(dtype=np.float64)
    probs = (counts.to_numpy(dtype=np.float64) + smoothing_m * prior_vec[None, :]) / (
        n_vec[:, None] + smoothing_m
    )
    tbl = pd.DataFrame(probs, index=counts.index, columns=[f"p_{c}" for c in OUTCOME_CLASSES])
    tbl["__n"] = n_vec
    return tbl, prior_vec


def _player_marginal_table(
    fit_df: pd.DataFrame,
    players: pd.DataFrame,
    id_col: str,
    group_col: str,
    global_prior: np.ndarray,
    smoothing_m: float = DEFAULT_HIST_SMOOTHING,
    group_smoothing: float = DEFAULT_GROUP_SMOOTHING,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Bayesian hierarchical marginal P(class | player_id) shrunk toward P(class | group)."""
    grp_lookup = (
        players[["player_id", group_col]]
        .rename(columns={"player_id": id_col})
        .drop_duplicates(subset=[id_col])
    )
    work = fit_df[[id_col, TARGET_COL]].merge(grp_lookup, on=id_col, how="left", sort=False)
    work[group_col] = work[group_col].fillna("__MISSING__").astype(str)

    grp_tbl, _ = _smoothed_table(work, group_col, global_prior, group_smoothing)
    grp_prob_cols = [f"p_{c}" for c in OUTCOME_CLASSES]

    ply_counts = pd.crosstab(work[id_col], work[TARGET_COL]).reindex(columns=OUTCOME_CLASSES, fill_value=0)
    ply_n = ply_counts.sum(axis=1).to_numpy(dtype=np.float64)

    ply_meta = pd.DataFrame({id_col: ply_counts.index}).merge(grp_lookup, on=id_col, how="left", sort=False)
    ply_meta[group_col] = ply_meta[group_col].fillna("__MISSING__").astype(str)
    ply_priors = ply_meta.merge(grp_tbl[grp_prob_cols], left_on=group_col, right_index=True, how="left", sort=False)
    prior_mat = ply_priors[grp_prob_cols].to_numpy(dtype=np.float64, copy=True)
    nan_mask = np.isnan(prior_mat).any(axis=1)
    if nan_mask.any():
        prior_mat[nan_mask] = global_prior[None, :]

    post_mat = (ply_counts.to_numpy(dtype=np.float64) + smoothing_m * prior_mat) / (
        ply_n[:, None] + smoothing_m
    )
    ply_tbl = pd.DataFrame(post_mat, index=ply_counts.index, columns=grp_prob_cols)
    ply_tbl["__n"] = ply_n
    return ply_tbl, grp_tbl[grp_prob_cols]


def _fit_fold_tables(fit_df: pd.DataFrame, players: pd.DataFrame) -> dict[str, object]:
    """Fit all marginal and conditional probability tables strictly from fit_df."""
    global_prior = np.array([(fit_df[TARGET_COL] == c).mean() for c in OUTCOME_CLASSES], dtype=np.float64)
    global_prior = np.clip(global_prior, 1e-8, 1.0)
    global_prior /= global_prior.sum()

    # Marginal entity tables
    bat_tbl, bat_grp_tbl = _player_marginal_table(fit_df, players, "batter_id", "role", global_prior)
    bwl_tbl, bwl_grp_tbl = _player_marginal_table(fit_df, players, "bowler_id", "bowl_style", global_prior)
    ven_tbl, _ = _smoothed_table(fit_df, "venue_id", global_prior, 25.0)

    # Marginal context tables
    ctx_tables = {
        "pace_spin": _smoothed_table(fit_df, "pace_spin", global_prior, 10.0)[0],
        "field_plan": _smoothed_table(fit_df, "field_plan", global_prior, 10.0)[0],
        "bowl_style": _smoothed_table(fit_df, "bowler_bowl_style", global_prior, 10.0)[0],
        "pitch": _smoothed_table(fit_df, "pitch", global_prior, 10.0)[0],
    }

    entity_tables = {
        "batter": (bat_tbl, bat_grp_tbl, "role"),
        "bowler": (bwl_tbl, bwl_grp_tbl, "bowl_style"),
        "venue": (ven_tbl, None, None),
    }

    prob_cols = [f"p_{c}" for c in OUTCOME_CLASSES]
    cond_tables: dict[str, pd.DataFrame] = {}

    for cond_name, col_a, col_b, ent_name, ctx_name, smooth_m in CONDITIONAL_SPECS:
        grouped = (
            fit_df.groupby([col_a, col_b, TARGET_COL], observed=False)
            .size()
            .unstack(fill_value=0)
            .reindex(columns=OUTCOME_CLASSES, fill_value=0)
        )
        cnt_mat = grouped.to_numpy(dtype=np.float64)
        n_vec = cnt_mat.sum(axis=1)

        idx_a = grouped.index.get_level_values(0)
        idx_b = grouped.index.get_level_values(1)

        ent_tbl, ent_grp_tbl, grp_col = entity_tables[ent_name]
        # Lookup marginal P(c | A)
        pa = ent_tbl[prob_cols].reindex(idx_a).to_numpy(dtype=np.float64, copy=True)
        missing_a = np.isnan(pa).any(axis=1)
        if missing_a.any():
            pa[missing_a] = global_prior[None, :]

        # Lookup marginal P(c | B)
        ctx_tbl = ctx_tables[ctx_name]
        pb = ctx_tbl[prob_cols].reindex(idx_b).to_numpy(dtype=np.float64, copy=True)
        missing_b = np.isnan(pb).any(axis=1)
        if missing_b.any():
            pb[missing_b] = global_prior[None, :]

        # Independence prior P(c | A) * P(c | B) / pi_c, normalized
        indep = (pa * pb) / global_prior[None, :]
        indep /= indep.sum(axis=1, keepdims=True)

        post = (cnt_mat + smooth_m * indep) / (n_vec[:, None] + smooth_m)
        ctbl = pd.DataFrame(post, index=grouped.index, columns=prob_cols)
        ctbl["__n"] = n_vec
        cond_tables[cond_name] = ctbl

    return {
        "global_prior": global_prior,
        "entity_tables": entity_tables,
        "ctx_tables": ctx_tables,
        "cond_tables": cond_tables,
        "n_fit_rows": len(fit_df),
    }


def _apply_fold_tables(
    target_df: pd.DataFrame,
    players: pd.DataFrame,
    tables: dict[str, object],
    ref_scale_rows: int,
) -> pd.DataFrame:
    """Evaluate marginal OOF and 5 conditional probability features on target_df without using its labels."""
    global_prior: np.ndarray = tables["global_prior"]  # type: ignore[assignment]
    entity_tables: dict = tables["entity_tables"]  # type: ignore[assignment]
    ctx_tables: dict = tables["ctx_tables"]  # type: ignore[assignment]
    cond_tables: dict = tables["cond_tables"]  # type: ignore[assignment]
    n_fit_rows: int = int(tables["n_fit_rows"])  # type: ignore[arg-type]
    count_scale = float(ref_scale_rows) / max(float(n_fit_rows), 1.0)

    prob_cols = [f"p_{c}" for c in OUTCOME_CLASSES]
    out = pd.DataFrame(index=target_df.index)

    # 1. Marginal player OOF profiles replacing batter_hist_* and bowler_hist_*
    bat_tbl, bat_grp_tbl, _ = entity_tables["batter"]
    bwl_tbl, bwl_grp_tbl, _ = entity_tables["bowler"]
    ven_tbl, _, _ = entity_tables["venue"]

    bat_roles = (
        target_df[["batter_id"]]
        .merge(players[["player_id", "role"]].rename(columns={"player_id": "batter_id"}), on="batter_id", how="left", sort=False)["role"]
        .fillna("__MISSING__")
        .astype(str)
    )
    bwl_styles = target_df["bowler_bowl_style"].fillna("__MISSING__").astype(str)

    bat_mat = bat_tbl[prob_cols].reindex(target_df["batter_id"]).to_numpy(dtype=np.float64, copy=True)
    bat_n = bat_tbl["__n"].reindex(target_df["batter_id"]).fillna(0.0).to_numpy(dtype=np.float64) * count_scale
    miss_bat = np.isnan(bat_mat).any(axis=1)
    if miss_bat.any():
        grp_p = bat_grp_tbl[prob_cols].reindex(bat_roles[miss_bat]).to_numpy(dtype=np.float64, copy=True)
        still_miss = np.isnan(grp_p).any(axis=1)
        if still_miss.any():
            grp_p[still_miss] = global_prior[None, :]
        bat_mat[miss_bat] = grp_p

    bwl_mat = bwl_tbl[prob_cols].reindex(target_df["bowler_id"]).to_numpy(dtype=np.float64, copy=True)
    bwl_n = bwl_tbl["__n"].reindex(target_df["bowler_id"]).fillna(0.0).to_numpy(dtype=np.float64) * count_scale
    miss_bwl = np.isnan(bwl_mat).any(axis=1)
    if miss_bwl.any():
        grp_p = bwl_grp_tbl[prob_cols].reindex(bwl_styles[miss_bwl]).to_numpy(dtype=np.float64, copy=True)
        still_miss = np.isnan(grp_p).any(axis=1)
        if still_miss.any():
            grp_p[still_miss] = global_prior[None, :]
        bwl_mat[miss_bwl] = grp_p

    ven_mat = ven_tbl[prob_cols].reindex(target_df["venue_id"]).to_numpy(dtype=np.float64, copy=True)
    miss_ven = np.isnan(ven_mat).any(axis=1)
    if miss_ven.any():
        ven_mat[miss_ven] = global_prior[None, :]

    out["batter_hist_n"] = bat_n
    for j, c in enumerate(OUTCOME_CLASSES):
        out[f"batter_hist_prob_{c}"] = bat_mat[:, j]
    out["bowler_hist_n"] = bwl_n
    for j, c in enumerate(OUTCOME_CLASSES):
        out[f"bowler_hist_prob_{c}"] = bwl_mat[:, j]

    ent_mat_map = {
        "batter": bat_mat,
        "bowler": bwl_mat,
        "venue": ven_mat,
    }

    # 2. Five smoothed conditional interaction profiles
    for cond_name, col_a, col_b, ent_name, ctx_name, _ in CONDITIONAL_SPECS:
        ctbl = cond_tables[cond_name]
        mi = pd.MultiIndex.from_arrays([target_df[col_a].to_numpy(), target_df[col_b].to_numpy()])
        sub = ctbl.reindex(mi)
        cmat = sub[prob_cols].to_numpy(dtype=np.float64, copy=True)
        cn = sub["__n"].fillna(0.0).to_numpy(dtype=np.float64) * count_scale

        miss = np.isnan(cmat).any(axis=1)
        if miss.any():
            pa = ent_mat_map[ent_name][miss]
            ctx_tbl = ctx_tables[ctx_name]
            pb = ctx_tbl[prob_cols].reindex(target_df[col_b].iloc[miss]).to_numpy(dtype=np.float64, copy=True)
            miss_b = np.isnan(pb).any(axis=1)
            if miss_b.any():
                pb[miss_b] = global_prior[None, :]
            indep = (pa * pb) / global_prior[None, :]
            indep /= indep.sum(axis=1, keepdims=True)
            cmat[miss] = indep

        out[f"cond_{cond_name}_n"] = cn
        for j, c in enumerate(OUTCOME_CLASSES):
            out[f"cond_{cond_name}_prob_{c}"] = cmat[:, j]

    return out


def build_exp018_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    players: pd.DataFrame,
    venues: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame | None, list[str], dict[str, object]]:
    """Build EXP005 95-feature matrices with OOF marginal & 5 conditional profile features.

    Strictly guarantees:
    - Each training fold's marginal/conditional statistics exclude that fold's match_ids.
    - val_df (if provided) uses only train_df labels (zero outer val label contribution).
    - No target_df rows ever enter fit_df for their own encodings.
    """
    # Step 1: Build base EXP005 features cleanly (setting past_df empty for history placeholder)
    # Wait: pass train_df so column names/order match EXP005 exactly, then replace the 16 hist columns!
    X_tr, cat_cols = build_features(
        train_df,
        players,
        venues,
        include_player_history=True,
        history_df=train_df,
        include_sequence_features=True,
    )
    if val_df is not None:
        X_va, _ = build_features(
            val_df,
            players,
            venues,
            include_player_history=True,
            history_df=train_df,
            include_sequence_features=True,
        )
    else:
        X_va = None

    # Helper df with required keys + label for OOF encoding
    tr_work = pd.DataFrame(
        {
            "match_id": train_df["match_id"].values,
            "batter_id": train_df["batter_id"].values,
            "bowler_id": train_df["bowler_id"].values,
            "venue_id": train_df["venue_id"].values,
            "pitch": train_df["pitch"].values,
            "field_plan": train_df["field_plan"].values,
            "bowler_bowl_style": X_tr["bowler_bowl_style"].values,
            TARGET_COL: train_df[TARGET_COL].values,
        },
        index=train_df.index,
    )
    tr_work["pace_spin"] = derive_pace_spin(tr_work["bowler_bowl_style"], tr_work["field_plan"])

    # Match-grouped StratifiedGroupKFold for training OOF
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof_parts: list[pd.DataFrame] = []
    fold_stats: list[dict[str, int]] = []
    ref_scale_rows = len(tr_work)

    for fold_idx, (fit_idx, oof_idx) in enumerate(sgkf.split(tr_work, tr_work[TARGET_COL], tr_work["match_id"])):
        fit_matches = set(tr_work["match_id"].iloc[fit_idx])
        oof_matches = set(tr_work["match_id"].iloc[oof_idx])
        assert not (fit_matches & oof_matches), f"Match leakage in fold {fold_idx}!"

        tables = _fit_fold_tables(tr_work.iloc[fit_idx], players)
        part = _apply_fold_tables(tr_work.iloc[oof_idx], players, tables, ref_scale_rows=ref_scale_rows)
        oof_parts.append(part)
        fold_stats.append(
            {
                "fold": fold_idx,
                "n_fit_rows": int(len(fit_idx)),
                "n_oof_rows": int(len(oof_idx)),
                "n_fit_matches": int(len(fit_matches)),
                "n_oof_matches": int(len(oof_matches)),
            }
        )

    tr_profiles = pd.concat(oof_parts, axis=0).reindex(tr_work.index)
    assert len(tr_profiles) == len(X_tr)
    assert not tr_profiles.isna().any().any(), "NaNs found in OOF train profiles!"

    # Replace the 16 marginal hist columns in-place & append 40 conditional columns
    hist_cols = [
        f"{prefix}_{suffix}"
        for prefix in ("batter", "bowler")
        for suffix in ("hist_n", *(f"hist_prob_{c}" for c in OUTCOME_CLASSES))
    ]
    cond_cols = [c for c in tr_profiles.columns if c not in hist_cols]
    for col in hist_cols:
        X_tr[col] = tr_profiles[col].to_numpy(dtype=np.float64)
    X_tr = pd.concat([X_tr, tr_profiles[cond_cols]], axis=1)

    if val_df is not None and X_va is not None:
        va_work = pd.DataFrame(
            {
                "batter_id": val_df["batter_id"].values,
                "bowler_id": val_df["bowler_id"].values,
                "venue_id": val_df["venue_id"].values,
                "pitch": val_df["pitch"].values,
                "field_plan": val_df["field_plan"].values,
                "bowler_bowl_style": X_va["bowler_bowl_style"].values,
            },
            index=val_df.index,
        )
        va_work["pace_spin"] = derive_pace_spin(va_work["bowler_bowl_style"], va_work["field_plan"])
        full_tables = _fit_fold_tables(tr_work, players)
        va_profiles = _apply_fold_tables(va_work, players, full_tables, ref_scale_rows=ref_scale_rows)
        assert not va_profiles.isna().any().any(), "NaNs found in validation profiles!"
        for col in hist_cols:
            X_va[col] = va_profiles[col].to_numpy(dtype=np.float64)
        X_va = pd.concat([X_va, va_profiles[cond_cols]], axis=1)
        assert list(X_tr.columns) == list(X_va.columns)

    audit = {
        "n_folds": n_folds,
        "fold_stats": fold_stats,
        "replaced_marginal_cols": hist_cols,
        "added_conditional_cols": cond_cols,
        "total_features": int(X_tr.shape[1]),
        "n_cat_cols": int(len(cat_cols)),
    }
    return X_tr, X_va, cat_cols, audit
