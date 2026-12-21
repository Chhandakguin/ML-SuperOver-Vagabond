"""EXP014 Phase 3: Weighted vs unweighted LightGBM prototypes across 2024 and 2025."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exp014_distribution_shift import (
    EXCLUDE_IDS_AND_PROXIES,
    PLAYER_ATTR_FEATS,
    run_adversarial_lgb,
    weighted_macro_f1,
)
from src.features import OUTCOME_CLASSES, build_features, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP011_DIR = ROOT / "artifacts" / "exp011"
EXP014_DIR = ROOT / "artifacts" / "exp014"
SEED = 42


def estimate_source_to_target_weights(
    src_raw: pd.DataFrame,
    tgt_raw: pd.DataFrame,
    players: pd.DataFrame,
    venues: pd.DataFrame,
    tgt_group_col: str | None = None,
) -> tuple[np.ndarray, float, float]:
    """Estimate OOF context-only density-ratio weights P(target|x)/P(source|x) * prior_odds."""
    X_s, cat_s = build_features(src_raw, players, venues, include_player_history=False, include_sequence_features=True)
    X_t, _ = build_features(tgt_raw, players, venues, include_player_history=False, include_sequence_features=True)
    ctx_cols = [c for c in X_s.columns if c not in EXCLUDE_IDS_AND_PROXIES and c not in PLAYER_ATTR_FEATS]
    ctx_cats = [c for c in cat_s if c in ctx_cols]

    X_both = pd.concat([X_s[ctx_cols], X_t[ctx_cols]], axis=0, ignore_index=True)
    y_adv = np.concatenate([np.zeros(len(src_raw), dtype=np.int32), np.ones(len(tgt_raw), dtype=np.int32)])
    t_groups = tgt_raw[tgt_group_col].to_numpy() if tgt_group_col else tgt_raw["id"].to_numpy()
    groups = np.concatenate([src_raw["match_id"].to_numpy(), t_groups])

    oof_p, auc, _, _ = run_adversarial_lgb(X_both, y_adv, groups, ctx_cats, n_splits=5)
    n_s = len(src_raw)
    pi_t = len(tgt_raw) / (len(src_raw) + len(tgt_raw))
    p_s = np.clip(oof_p[:n_s], 1e-4, 1.0 - 1e-4)
    w = (p_s / (1.0 - p_s)) * ((1.0 - pi_t) / pi_t)
    w = np.clip(w, 0.2, 5.0)
    w = w / np.mean(w)
    ess_pct = float((np.sum(w) ** 2) / np.sum(w ** 2) / n_s * 100.0)
    return w, auc, ess_pct


def fit_eval_lgb(
    X_tr: pd.DataFrame,
    y_tr_idx: np.ndarray,
    X_va: pd.DataFrame,
    y_va_str: np.ndarray,
    cat_cols: list[str],
    classes: list[str],
    m002: np.ndarray,
    m011: np.ndarray,
    train_weight: np.ndarray | None = None,
    val_weights: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """Identical LightGBM model differing only in training sample_weight."""
    Xtr = X_tr.copy()
    Xva = X_va.copy()
    cat_set = set(cat_cols)
    for c in Xtr.columns:
        if c in cat_set:
            cats = pd.Index(sorted(set(Xtr[c].astype(str)) | set(Xva[c].astype(str))))
            Xtr[c] = pd.Categorical(Xtr[c].astype(str), categories=cats)
            Xva[c] = pd.Categorical(Xva[c].astype(str), categories=cats)
        else:
            Xtr[c] = Xtr[c].astype(np.float32)
            Xva[c] = Xva[c].astype(np.float32)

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
    clf.fit(Xtr, y_tr_idx, sample_weight=train_weight)
    probs = clf.predict_proba(Xva)
    probs = probs / probs.sum(axis=1, keepdims=True)
    pred_002 = np.array([classes[i] for i in np.argmax(probs * m002[None, :], axis=1)])
    pred_011 = np.array([classes[i] for i in np.argmax(probs * m011[None, :], axis=1)])

    out = {
        "unw_ll": float(log_loss(y_va_str, probs, labels=classes)),
        "unw_f1_002": weighted_macro_f1(y_va_str, pred_002, classes, None),
        "unw_f1_011": weighted_macro_f1(y_va_str, pred_011, classes, None),
    }
    if val_weights:
        for wname, vw in val_weights.items():
            out[f"{wname}_ll"] = float(log_loss(y_va_str, probs, labels=classes, sample_weight=vw))
            out[f"{wname}_f1_011"] = weighted_macro_f1(y_va_str, pred_011, classes, vw)
    return out


def main() -> None:
    t0 = time.perf_counter()
    classes = list(OUTCOME_CLASSES)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    m002 = np.array([float(json.loads((EXP002_DIR / "decision_rule.json").read_text())["multipliers"][c]) for c in classes])
    m011 = np.array([float(json.loads((EXP011_DIR / "decision_rule.json").read_text())["multipliers"][c]) for c in classes])

    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    raw_test = pd.read_csv(DATA_DIR / "test.csv")
    players, venues = load_reference_tables(DATA_DIR)

    tr22_23 = raw_train[raw_train["season"] <= 2023].reset_index(drop=True)
    tr22_24 = raw_train[raw_train["season"] <= 2024].reset_index(drop=True)
    val24 = raw_train[raw_train["season"] == 2024].reset_index(drop=True)
    val25 = raw_train[raw_train["season"] == 2025].reset_index(drop=True)

    # 1. Estimate training weights separately for each source & target distribution
    print("=== Estimating Training & Evaluation Density-Ratio Weights ===")
    w_tr23_to_24, auc_23_24, ess_23_24 = estimate_source_to_target_weights(tr22_23, val24, players, venues, tgt_group_col="match_id")
    w_tr23_to_test, auc_23_test, ess_23_test = estimate_source_to_target_weights(tr22_23, raw_test, players, venues, tgt_group_col=None)
    w_tr24_to_test, auc_24_test, ess_24_test = estimate_source_to_target_weights(tr22_24, raw_test, players, venues, tgt_group_col=None)
    w_val24_to_test, auc_24v_test, ess_24v_test = estimate_source_to_target_weights(val24, raw_test, players, venues, tgt_group_col=None)
    w_val25_to_test, auc_25v_test, ess_25v_test = estimate_source_to_target_weights(val25, raw_test, players, venues, tgt_group_col=None)

    w_eq_tr23 = (1.0 / tr22_23.groupby("match_id")["id"].transform("count").to_numpy(dtype=np.float64))
    w_eq_tr23 /= np.mean(w_eq_tr23)
    w_eq_tr24 = (1.0 / tr22_24.groupby("match_id")["id"].transform("count").to_numpy(dtype=np.float64))
    w_eq_tr24 /= np.mean(w_eq_tr24)
    w_eq_val24 = (1.0 / val24.groupby("match_id")["id"].transform("count").to_numpy(dtype=np.float64))
    w_eq_val24 /= np.mean(w_eq_val24)
    w_eq_val25 = (1.0 / val25.groupby("match_id")["id"].transform("count").to_numpy(dtype=np.float64))
    w_eq_val25 /= np.mean(w_eq_val25)

    print(f"  22-23 -> 2024     : AUC={auc_23_24:.4f}, ESS={ess_23_24:.2f}%")
    print(f"  22-23 -> 2026_test: AUC={auc_23_test:.4f}, ESS={ess_23_test:.2f}%")
    print(f"  22-24 -> 2026_test: AUC={auc_24_test:.4f}, ESS={ess_24_test:.2f}%")
    print(f"  2024  -> 2026_test: AUC={auc_24v_test:.4f}, ESS={ess_24v_test:.2f}%")
    print(f"  2025  -> 2026_test: AUC={auc_25v_test:.4f}, ESS={ess_25v_test:.2f}%")

    # 2. Build 95-feature matrices (EXP005)
    X23, cat95 = build_features(tr22_23, players, venues, include_player_history=True, history_df=tr22_23, include_sequence_features=True)
    X24v, _ = build_features(val24, players, venues, include_player_history=True, history_df=tr22_23, include_sequence_features=True)
    X24tr, _ = build_features(tr22_24, players, venues, include_player_history=True, history_df=tr22_24, include_sequence_features=True)
    X25v, _ = build_features(val25, players, venues, include_player_history=True, history_df=tr22_24, include_sequence_features=True)

    y23_idx = np.array([cls_to_idx[y] for y in tr22_23["label"]], dtype=np.int32)
    y24tr_idx = np.array([cls_to_idx[y] for y in tr22_24["label"]], dtype=np.int32)
    y24v_str = val24["label"].to_numpy()
    y25v_str = val25["label"].to_numpy()

    # 3. Retrospective 2022-2023 -> 2024 comparison
    print("\n=== Phase 3A: Retrospective 2022-2023 -> 2024 Weighted vs Unweighted LightGBM ===")
    val_w_24 = {"eq_match": w_eq_val24, "test_like": w_val24_to_test}
    res24_rows = []
    for name, tw in [("unweighted", None), ("equal_match", w_eq_tr23), ("adv_22_23_to_2024", w_tr23_to_24), ("adv_22_23_to_test", w_tr23_to_test)]:
        r = fit_eval_lgb(X23, y23_idx, X24v, y24v_str, cat95, classes, m002, m011, train_weight=tw, val_weights=val_w_24)
        r["train_weight"] = name
        res24_rows.append(r)
    df24_res = pd.DataFrame(res24_rows)[["train_weight", "unw_ll", "unw_f1_011", "eq_match_ll", "eq_match_f1_011", "test_like_ll", "test_like_f1_011"]]
    print(df24_res.round(6).to_string(index=False))

    # 4. Primary 2022-2024 -> 2025 comparison
    print("\n=== Phase 3B: Primary 2022-2024 -> 2025 Weighted vs Unweighted LightGBM ===")
    val_w_25 = {"eq_match": w_eq_val25, "test_like": w_val25_to_test}
    res25_rows = []
    for name, tw in [("unweighted", None), ("equal_match", w_eq_tr24), ("adv_22_24_to_test", w_tr24_to_test)]:
        r = fit_eval_lgb(X24tr, y24tr_idx, X25v, y25v_str, cat95, classes, m002, m011, train_weight=tw, val_weights=val_w_25)
        r["train_weight"] = name
        res25_rows.append(r)
    df25_res = pd.DataFrame(res25_rows)[["train_weight", "unw_ll", "unw_f1_011", "eq_match_ll", "eq_match_f1_011", "test_like_ll", "test_like_f1_011"]]
    print(df25_res.round(6).to_string(index=False))

    # Merge into artifacts/exp014/metrics.json
    metrics_path = EXP014_DIR / "metrics.json"
    existing = json.loads(metrics_path.read_text(encoding="utf-8"))
    existing["phase3_source_target_diagnostics"] = {
        "22_23_to_2024": {"auc": auc_23_24, "ess_pct": ess_23_24},
        "22_23_to_test": {"auc": auc_23_test, "ess_pct": ess_23_test},
        "22_24_to_test": {"auc": auc_24_test, "ess_pct": ess_24_test},
        "2024_to_test": {"auc": auc_24v_test, "ess_pct": ess_24v_test},
        "2025_to_test": {"auc": auc_25v_test, "ess_pct": ess_25v_test},
    }
    existing["phase3_lgb_2024"] = res24_rows
    existing["phase3_lgb_2025"] = res25_rows
    existing["phase3_runtime_seconds"] = round(time.perf_counter() - t0, 2)
    metrics_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"\nUpdated {metrics_path} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
