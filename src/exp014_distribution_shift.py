"""EXP014 Phase 1 & 2: Test sampling and distribution-shift diagnosis + importance-weighted validation."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import OUTCOME_CLASSES, build_features, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP001_DIR = ROOT / "artifacts" / "exp001"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP005_DIR = ROOT / "artifacts" / "exp005"
EXP007_DIR = ROOT / "artifacts" / "exp007"
EXP008_DIR = ROOT / "artifacts" / "exp008"
EXP011_DIR = ROOT / "artifacts" / "exp011"
EXP014_DIR = ROOT / "artifacts" / "exp014"

SEED = 42

EXCLUDE_IDS_AND_PROXIES = {
    "batter_id",
    "non_striker_id",
    "bowler_id",
    "venue_id",
    "batting_team",
    "bowling_team",
    "batter_debut_season",
    "non_striker_debut_season",
    "bowler_debut_season",
    "batter_born",
    "non_striker_born",
    "bowler_born",
}

PLAYER_ATTR_FEATS = {
    *(
        f"{p}_{attr}"
        for p in ("batter", "non_striker", "bowler")
        for attr in (
            "role",
            "bat_hand",
            "bowl_style",
            "career_strike_rate",
            "career_bat_avg",
            "career_economy",
            "career_bowl_sr",
        )
    ),
    "dew_x_bowl_style",
}


def weighted_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    sample_weight: np.ndarray | None = None,
) -> float:
    return float(
        f1_score(
            y_true,
            y_pred,
            labels=classes,
            average="macro",
            sample_weight=sample_weight,
            zero_division=0,
        )
    )


def run_adversarial_lgb(
    X_adv: pd.DataFrame,
    y_adv: np.ndarray,
    groups: np.ndarray,
    cat_cols: list[str],
    n_splits: int = 5,
) -> tuple[np.ndarray, float, list[float], pd.DataFrame]:
    """Match-grouped 5-fold CV adversarial LGBM classifier returning OOF P(test|x), AUC, and importances."""
    X_df = X_adv.copy()
    cat_set = set(cat_cols)
    for c in X_df.columns:
        if c in cat_set:
            X_df[c] = pd.Categorical(X_df[c].astype(str))
        else:
            X_df[c] = X_df[c].astype(np.float32)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof_p = np.zeros(len(X_df), dtype=np.float64)
    fold_aucs = []
    imp_sum = np.zeros(X_df.shape[1], dtype=np.float64)

    for tr_idx, va_idx in sgkf.split(X_df, y_adv, groups):
        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=15,
            max_depth=4,
            min_child_samples=150,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(X_df.iloc[tr_idx], y_adv[tr_idx])
        p_va = clf.predict_proba(X_df.iloc[va_idx])[:, 1]
        oof_p[va_idx] = p_va
        fold_aucs.append(float(roc_auc_score(y_adv[va_idx], p_va)))
        imp_sum += clf.booster_.feature_importance(importance_type="gain")

    overall_auc = float(roc_auc_score(y_adv, oof_p))
    imp_df = (
        pd.DataFrame({"feature": list(X_df.columns), "gain": imp_sum / n_splits})
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )
    return oof_p, overall_auc, fold_aucs, imp_df


def run_adversarial_lr(
    X_adv: pd.DataFrame,
    y_adv: np.ndarray,
    groups: np.ndarray,
    cat_cols: list[str],
    n_splits: int = 5,
) -> tuple[np.ndarray, float, list[float]]:
    """Linear adversarial baseline (match-grouped 5-fold CV) for calibration/AUC sanity check."""
    num_cols = [c for c in X_adv.columns if c not in set(cat_cols)]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof_p = np.zeros(len(X_adv), dtype=np.float64)
    fold_aucs = []
    for tr_idx, va_idx in sgkf.split(X_adv, y_adv, groups):
        pre = ColumnTransformer(
            [
                (
                    "num",
                    Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]),
                    num_cols,
                ),
                ("cat", OneHotEncoder(handle_unknown="ignore", dtype=np.float64), cat_cols),
            ]
        )
        X_tr = pre.fit_transform(X_adv.iloc[tr_idx])
        X_va = pre.transform(X_adv.iloc[va_idx])
        lr = LogisticRegression(C=0.2, max_iter=300, solver="lbfgs", random_state=SEED)
        lr.fit(X_tr, y_adv[tr_idx])
        p_va = lr.predict_proba(X_va)[:, 1]
        oof_p[va_idx] = p_va
        fold_aucs.append(float(roc_auc_score(y_adv[va_idx], p_va)))
    return oof_p, float(roc_auc_score(y_adv, oof_p)), fold_aucs


def weight_diagnostics(w: np.ndarray, y_true: np.ndarray, classes: list[str]) -> dict[str, object]:
    """Normalize weights to mean 1.0 (sum N) and compute ESS and weighted class support."""
    w_norm = w / np.mean(w)
    n = len(w_norm)
    ess = float((np.sum(w_norm) ** 2) / np.sum(w_norm ** 2))
    class_support = {}
    for c in classes:
        m = y_true == c
        raw_n = int(m.sum())
        w_n = float(w_norm[m].sum())
        class_support[c] = {
            "raw_n": raw_n,
            "raw_pct": round(raw_n / n * 100.0, 3),
            "weighted_n": round(w_n, 1),
            "weighted_pct": round(w_n / n * 100.0, 3),
        }
    return {
        "n": n,
        "ess": round(ess, 1),
        "ess_pct": round(ess / n * 100.0, 2),
        "min": round(float(w_norm.min()), 4),
        "p05": round(float(np.percentile(w_norm, 5)), 4),
        "median": round(float(np.median(w_norm)), 4),
        "p95": round(float(np.percentile(w_norm, 95)), 4),
        "p99": round(float(np.percentile(w_norm, 99)), 4),
        "max": round(float(w_norm.max()), 4),
        "class_support": class_support,
        "w_norm": w_norm,
    }


def main() -> None:
    t0 = time.perf_counter()
    EXP014_DIR.mkdir(parents=True, exist_ok=True)
    classes = list(OUTCOME_CLASSES)

    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    raw_test = pd.read_csv(DATA_DIR / "test.csv")
    val25 = raw_train[raw_train["season"] == 2025].reset_index(drop=True)
    players, venues = load_reference_tables(DATA_DIR)

    # Build base features WITHOUT historical stats (hist_n leaks season count)
    X25_full, cat25 = build_features(val25, players, venues, include_player_history=False, include_sequence_features=True)
    Xte_full, _ = build_features(raw_test, players, venues, include_player_history=False, include_sequence_features=True)
    assert list(X25_full.columns) == list(Xte_full.columns)

    # Check feature sets for Phase 1
    with_player_cols = [c for c in X25_full.columns if c not in EXCLUDE_IDS_AND_PROXIES]
    ctx_only_cols = [c for c in with_player_cols if c not in PLAYER_ATTR_FEATS]
    with_player_cats = [c for c in cat25 if c in with_player_cols]
    ctx_only_cats = [c for c in cat25 if c in ctx_only_cols]

    X_adv_both_wp = pd.concat([X25_full[with_player_cols], Xte_full[with_player_cols]], axis=0, ignore_index=True)
    X_adv_both_ctx = pd.concat([X25_full[ctx_only_cols], Xte_full[ctx_only_cols]], axis=0, ignore_index=True)
    y_adv = np.concatenate([np.zeros(len(val25), dtype=np.int32), np.ones(len(raw_test), dtype=np.int32)])
    # Match-grouped CV: 2025 grouped by match_id; test rows each unique group (1 row ~ 1 match)
    groups_adv = np.concatenate([val25["match_id"].to_numpy(), raw_test["id"].to_numpy()])

    print("=== PHASE 1: Adversarial Diagnosis (2025 Val N=64,328 vs 2026 Test N=30,000) ===")
    print(f"Context-only cols: {len(ctx_only_cols)} | With-player-attr cols: {len(with_player_cols)}")

    oof_ctx_lgb, auc_ctx_lgb, folds_ctx_lgb, imp_ctx = run_adversarial_lgb(X_adv_both_ctx, y_adv, groups_adv, ctx_only_cats)
    oof_wp_lgb, auc_wp_lgb, folds_wp_lgb, imp_wp = run_adversarial_lgb(X_adv_both_wp, y_adv, groups_adv, with_player_cats)
    oof_ctx_lr, auc_ctx_lr, folds_ctx_lr = run_adversarial_lr(X_adv_both_ctx, y_adv, groups_adv, ctx_only_cats)
    oof_wp_lr, auc_wp_lr, folds_wp_lr = run_adversarial_lr(X_adv_both_wp, y_adv, groups_adv, with_player_cats)

    print(f"  LGBM Context-Only  (5-fold match-grouped): ROC-AUC = {auc_ctx_lgb:.6f} | folds = {[round(x, 4) for x in folds_ctx_lgb]}")
    print(f"  LGBM With-Players  (5-fold match-grouped): ROC-AUC = {auc_wp_lgb:.6f} | folds = {[round(x, 4) for x in folds_wp_lgb]}")
    print(f"  LR   Context-Only  (5-fold match-grouped): ROC-AUC = {auc_ctx_lr:.6f} | folds = {[round(x, 4) for x in folds_ctx_lr]}")
    print(f"  LR   With-Players  (5-fold match-grouped): ROC-AUC = {auc_wp_lr:.6f} | folds = {[round(x, 4) for x in folds_wp_lr]}")

    print("\nTop 15 Adversarial Features (Context-Only LGBM):")
    print(imp_ctx.head(15).round(2).to_string(index=False))
    print("\nTop 15 Adversarial Features (With-Player-Attrs LGBM):")
    print(imp_wp.head(15).round(2).to_string(index=False))

    # Dominant contextual distribution shifts (2025 vs 2026 test)
    shift_summary = {
        "innings_2_pct": (float((val25["innings"] == 2).mean() * 100), float((raw_test["innings"] == 2).mean() * 100)),
        "over_16_pct": (float((val25["over"] == 16).mean() * 100), float((raw_test["over"] == 16).mean() * 100)),
        "over_20_pct": (float((val25["over"] == 20).mean() * 100), float((raw_test["over"] == 20).mean() * 100)),
        "ball_1_pct": (float((val25["ball"] == 1).mean() * 100), float((raw_test["ball"] == 1).mean() * 100)),
        "prev_ball_W_pct": (float((val25["prev_ball"] == "W").mean() * 100), float((raw_test["prev_ball"] == "W").mean() * 100)),
        "batter_balls_0_pct": (float((val25["batter_balls"] == 0).mean() * 100), float((raw_test["batter_balls"] == 0).mean() * 100)),
        "batter_balls_lt3_pct": (float((val25["batter_balls"] < 3).mean() * 100), float((raw_test["batter_balls"] < 3).mean() * 100)),
        "bowler_balls_0_pct": (float((val25["bowler_balls"] == 0).mean() * 100), float((raw_test["bowler_balls"] == 0).mean() * 100)),
        "dew_1_pct": (float((val25["dew"] == 1).mean() * 100), float((raw_test["dew"] == 1).mean() * 100)),
        "mean_wickets": (float(val25["wickets"].mean()), float(raw_test["wickets"].mean())),
        "mean_balls_remaining": (float(val25["balls_remaining"].mean()), float(raw_test["balls_remaining"].mean())),
        "mean_target": (float(val25["target"].dropna().mean()), float(raw_test["target"].dropna().mean())),
        "mean_batter_career_sr": (float(X25_full["batter_career_strike_rate"].mean()), float(Xte_full["batter_career_strike_rate"].mean())),
        "mean_bowler_career_econ": (float(X25_full["bowler_career_economy"].mean()), float(Xte_full["bowler_career_economy"].mean())),
    }
    print("\n=== Dominant Shift Checks (2025 Val vs 2026 Test) ===")
    for k, (v25, vte) in shift_summary.items():
        print(f"  {k:26s}: 2025={v25:.4f} | 2026_test={vte:.4f} | diff={vte - v25:+.4f}")

    # =========================================================================
    # PHASE 2: Density-Ratio Weights & SUB001 / SUB002 / SUB003 Weighted Eval
    # =========================================================================
    print("\n=== PHASE 2: Importance Weighting & Weighted Macro-F1 Evaluation on 2025 ===")
    n25 = len(val25)
    pi_test = len(raw_test) / (len(val25) + len(raw_test))
    prior_odds = (1.0 - pi_test) / pi_test

    # Adversarial probabilities on 2025 rows
    p25_ctx = np.clip(oof_ctx_lgb[:n25], 1e-4, 1.0 - 1e-4)
    p25_wp = np.clip(oof_wp_lgb[:n25], 1e-4, 1.0 - 1e-4)
    p25_ctx_lr = np.clip(oof_ctx_lr[:n25], 1e-4, 1.0 - 1e-4)

    ratio_ctx_raw = (p25_ctx / (1.0 - p25_ctx)) * prior_odds
    ratio_wp_raw = (p25_wp / (1.0 - p25_wp)) * prior_odds
    ratio_ctx_lr_raw = (p25_ctx_lr / (1.0 - p25_ctx_lr)) * prior_odds

    # Equal-match weights: 1 / deliveries_in_match
    match_sizes = val25.groupby("match_id")["id"].transform("count").to_numpy(dtype=np.float64)
    w_equal_match = 1.0 / match_sizes

    weight_schemes = {
        "unweighted": np.ones(n25, dtype=np.float64),
        "equal_match": w_equal_match,
        "ctx_lgb_clip_0.2_5": np.clip(ratio_ctx_raw, 0.2, 5.0),
        "ctx_lgb_clip_0.1_10": np.clip(ratio_ctx_raw, 0.1, 10.0),
        "wp_lgb_clip_0.2_5": np.clip(ratio_wp_raw, 0.2, 5.0),
        "ctx_lr_clip_0.2_5": np.clip(ratio_ctx_lr_raw, 0.2, 5.0),
    }

    y25 = val25["label"].to_numpy()
    diag_payload = {}
    print("Weight Scheme Diagnostics (Normalized to Mean=1.0):")
    for wname, w_arr in weight_schemes.items():
        d = weight_diagnostics(w_arr, y25, classes)
        diag_payload[wname] = {k: v for k, v in d.items() if k != "w_norm"}
        weight_schemes[wname] = d["w_norm"]
        print(
            f"  {wname:20s}: ESS={d['ess']:7.1f} ({d['ess_pct']:5.2f}%) | "
            f"min={d['min']:.3f}, med={d['median']:.3f}, p95={d['p95']:.3f}, p99={d['p99']:.3f}, max={d['max']:.3f}"
        )

    print("\nWeighted Class Support (%) Across Schemes:")
    sup_df = pd.DataFrame(
        {wname: {c: diag_payload[wname]["class_support"][c]["weighted_pct"] for c in classes} for wname in ["unweighted", "equal_match", "ctx_lgb_clip_0.2_5", "wp_lgb_clip_0.2_5"]}
    )
    print(sup_df.round(3).to_string())

    # Load exact SUB001, SUB002, SUB003 configurations on 2025 validation
    pcols = [f"prob_{c}" for c in classes]
    m002 = np.array([float(json.loads((EXP002_DIR / "decision_rule.json").read_text())["multipliers"][c]) for c in classes])
    m011 = np.array([float(json.loads((EXP011_DIR / "decision_rule.json").read_text())["multipliers"][c]) for c in classes])

    df1 = pd.read_csv(EXP001_DIR / "val_probs.csv")
    df5 = pd.read_csv(EXP005_DIR / "val_probs.csv")
    df7 = pd.read_csv(EXP007_DIR / "val_probs_lr.csv")
    df8 = pd.read_csv(EXP008_DIR / "val_probs_nn.csv")
    assert (df1["id"].to_numpy() == val25["id"].to_numpy()).all()
    assert (df5["id"].to_numpy() == val25["id"].to_numpy()).all()
    assert (df7["id"].to_numpy() == val25["id"].to_numpy()).all()
    assert (df8["id"].to_numpy() == val25["id"].to_numpy()).all()

    p_sub001 = df1[pcols].to_numpy(dtype=np.float64)
    p_sub001 = p_sub001 / p_sub001.sum(axis=1, keepdims=True)
    p7 = df7[[f"lr2_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    p7 = p7 / p7.sum(axis=1, keepdims=True)
    p_blend = 0.70 * df5[pcols].to_numpy(dtype=np.float64) + 0.20 * p7 + 0.10 * df8[pcols].to_numpy(dtype=np.float64)
    p_blend = p_blend / p_blend.sum(axis=1, keepdims=True)

    configs = {
        "SUB001_cfg": (p_sub001, np.array([classes[i] for i in np.argmax(p_sub001 * m002[None, :], axis=1)])),
        "SUB002_cfg": (p_blend, np.array([classes[i] for i in np.argmax(p_blend * m002[None, :], axis=1)])),
        "SUB003_cfg": (p_blend, np.array([classes[i] for i in np.argmax(p_blend * m011[None, :], axis=1)])),
    }

    eval_rows = []
    for wname, w_arr in weight_schemes.items():
        row = {"weight_scheme": wname, "ess_pct": diag_payload[wname]["ess_pct"]}
        for cname, (probs_c, preds_c) in configs.items():
            row[f"{cname}_F1"] = weighted_macro_f1(y25, preds_c, classes, sample_weight=w_arr)
            if cname in ("SUB001_cfg", "SUB002_cfg"):
                row[f"{cname}_LL"] = float(log_loss(y25, probs_c, labels=classes, sample_weight=w_arr))
        row["SUB002_minus_001_F1"] = row["SUB002_cfg_F1"] - row["SUB001_cfg_F1"]
        row["SUB003_minus_002_F1"] = row["SUB003_cfg_F1"] - row["SUB002_cfg_F1"]
        eval_rows.append(row)

    eval_df = pd.DataFrame(eval_rows)
    print("\n=== SUB001 vs SUB002 vs SUB003 Across Weighting Schemes (2025) ===")
    print(eval_df.round(6).to_string(index=False))

    # Also check unweighted vs weighted correlation with equal_match and check 20-seed 1-ball/match vs equal_match
    corr_ctx_wp = float(np.corrcoef(weight_schemes["ctx_lgb_clip_0.2_5"], weight_schemes["wp_lgb_clip_0.2_5"])[0, 1])
    corr_ctx_eq = float(np.corrcoef(weight_schemes["ctx_lgb_clip_0.2_5"], weight_schemes["equal_match"])[0, 1])
    corr_ctx_lr = float(np.corrcoef(weight_schemes["ctx_lgb_clip_0.2_5"], weight_schemes["ctx_lr_clip_0.2_5"])[0, 1])
    print(f"\nWeight correlations: corr(ctx_lgb, wp_lgb)={corr_ctx_wp:.4f}, corr(ctx_lgb, ctx_lr)={corr_ctx_lr:.4f}, corr(ctx_lgb, equal_match)={corr_ctx_eq:.4f}")

    # Brier / calibration of adversarial models
    brier_ctx = float(brier_score_loss(y_adv, oof_ctx_lgb))
    brier_wp = float(brier_score_loss(y_adv, oof_wp_lgb))
    print(f"Adversarial Brier: ctx_lgb={brier_ctx:.5f}, wp_lgb={brier_wp:.5f} (base pi={pi_test:.5f}, null_brier={pi_test*(1-pi_test):.5f})")

    payload = {
        "experiment": "EXP014",
        "phase": "phase1_and_phase2",
        "n_val_2025": n25,
        "n_test_2026": len(raw_test),
        "n_ctx_only_cols": len(ctx_only_cols),
        "n_with_player_cols": len(with_player_cols),
        "phase1_adversarial_auc": {
            "lgb_context_only": {"overall_auc": auc_ctx_lgb, "folds": folds_ctx_lgb, "brier": brier_ctx},
            "lgb_with_players": {"overall_auc": auc_wp_lgb, "folds": folds_wp_lgb, "brier": brier_wp},
            "lr_context_only": {"overall_auc": auc_ctx_lr, "folds": folds_ctx_lr},
            "lr_with_players": {"overall_auc": auc_wp_lr, "folds": folds_wp_lr},
        },
        "top_features_ctx_only": imp_ctx.head(20).to_dict(orient="records"),
        "top_features_with_players": imp_wp.head(20).to_dict(orient="records"),
        "dominant_shifts_2025_vs_2026": {
            k: {"val_2025": v[0], "test_2026": v[1], "diff": v[1] - v[0]} for k, v in shift_summary.items()
        },
        "weight_diagnostics": diag_payload,
        "weight_correlations": {
            "ctx_lgb_vs_wp_lgb": corr_ctx_wp,
            "ctx_lgb_vs_ctx_lr": corr_ctx_lr,
            "ctx_lgb_vs_equal_match": corr_ctx_eq,
        },
        "weighted_eval_2025": eval_rows,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (EXP014_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved EXP014 Phase 1 & 2 results to {EXP014_DIR} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
