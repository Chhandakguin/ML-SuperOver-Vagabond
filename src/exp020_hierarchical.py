"""EXP020: Complete 4-node hierarchical probabilistic formulation (HierLR + HierNN) within 8-minute budget."""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, f1_score, log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exp007_linear_feasibility import build_lr_nonlinear_matrices
from src.exp008_tabular_nn import TabularEmbeddingMLP, encode_categoricals
from src.exp014_distribution_shift import weighted_macro_f1
from src.exp014_phase3_prototype import estimate_source_to_target_weights
from src.exp018_features import build_exp018_features
from src.exp019_generative_lr import build_discovered_cricket_signals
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
EXP020_DIR = ROOT / "artifacts" / "exp020"
FINAL_OPT_DIR = ROOT / "artifacts" / "final_opt"

SEED = 42
TRAIN_SEASONS = (2022, 2023, 2024)
VAL_SEASON = 2025
HARD_BUDGET_S = 450.0  # 7.5 min guard inside 8 min limit


def norm_p(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64, copy=True), 1e-12, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))


def reconstruct_7class_probs(
    p_l1: np.ndarray,  # cols: [wicket, extra, rem]
    p_l2: np.ndarray,  # cols: [boundary, non_boundary]
    p_l3a: np.ndarray, # cols: [four, six]
    p_l3b: np.ndarray, # cols: [dot, single, double]
    classes: list[str],
) -> np.ndarray:
    """Multiply conditional probabilities to reconstruct normalized 7-class outcome distribution."""
    p_rem = p_l1[:, 2]
    p_bnd = p_rem * p_l2[:, 0]
    p_non = p_rem * p_l2[:, 1]
    prob_map = {
        "wicket": p_l1[:, 0],
        "extra": p_l1[:, 1],
        "four": p_bnd * p_l3a[:, 0],
        "six": p_bnd * p_l3a[:, 1],
        "dot": p_non * p_l3b[:, 0],
        "single": p_non * p_l3b[:, 1],
        "double": p_non * p_l3b[:, 2],
    }
    out = np.column_stack([prob_map[c] for c in classes]).astype(np.float64)
    assert np.all(np.isfinite(out))
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-7), f"Sum deviation: max={np.max(np.abs(out.sum(axis=1)-1.0))}"
    return out / out.sum(axis=1, keepdims=True)


def build_node_targets(y_str: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build masks and integer targets for the 4 hierarchy nodes."""
    # Node 1: 0=wicket, 1=extra, 2=rem
    y_l1 = np.where(y_str == "wicket", 0, np.where(y_str == "extra", 1, 2)).astype(np.int32)
    m_l1 = np.ones(len(y_str), dtype=bool)

    # Node 2 (cond rem): 0=boundary, 1=non_boundary
    m_l2 = y_l1 == 2
    y_l2 = np.where(np.isin(y_str, ["four", "six"]), 0, 1).astype(np.int32)

    # Node 3a (cond boundary): 0=four, 1=six
    m_l3a = np.isin(y_str, ["four", "six"])
    y_l3a = np.where(y_str == "four", 0, 1).astype(np.int32)

    # Node 3b (cond non_boundary): 0=dot, 1=single, 2=double
    m_l3b = np.isin(y_str, ["dot", "single", "double"])
    y_l3b = np.where(y_str == "dot", 0, np.where(y_str == "single", 1, 2)).astype(np.int32)

    return {
        "l1": (m_l1, y_l1),
        "l2": (m_l2, y_l2),
        "l3a": (m_l3a, y_l3a),
        "l3b": (m_l3b, y_l3b),
    }


def fit_hier_lr(
    X_tr: sparse.csr_matrix,
    X_va: sparse.csr_matrix,
    y_tr_str: np.ndarray,
    y_va_str: np.ndarray,
    classes: list[str],
    t_start: float,
) -> tuple[np.ndarray, dict[str, object]]:
    """Train 4 sparse multinomial/binary logistic regressions for the exact hierarchy."""
    t0 = time.perf_counter()
    tr_nodes = build_node_targets(y_tr_str)
    va_nodes = build_node_targets(y_va_str)

    node_cfgs = [
        ("l1", 3, 200, 0.5),
        ("l2", 2, 160, 0.5),
        ("l3a", 2, 160, 0.5),
        ("l3b", 3, 200, 0.5),
    ]
    preds_va = {}
    info = {}
    for name, n_cls, max_it, C_val in node_cfgs:
        m_tr, y_tr_n = tr_nodes[name]
        m_va, y_va_n = va_nodes[name]
        t_n = time.perf_counter()
        clf = LogisticRegression(C=C_val, solver="lbfgs", max_iter=max_it, tol=1e-4, random_state=SEED)
        clf.fit(X_tr[m_tr], y_tr_n[m_tr])
        assert list(clf.classes_) == list(range(n_cls))
        p_all = clf.predict_proba(X_va).astype(np.float64)
        p_all /= p_all.sum(axis=1, keepdims=True)
        node_ll = float(log_loss(y_va_n[m_va], p_all[m_va], labels=list(range(n_cls))))
        n_it = int(clf.n_iter_[0]) if hasattr(clf.n_iter_, "__len__") else int(clf.n_iter_)
        preds_va[name] = p_all
        info[name] = {"n_tr": int(m_tr.sum()), "n_va": int(m_va.sum()), "ll": round(node_ll, 6), "n_iter": n_it, "fit_s": round(time.perf_counter() - t_n, 2)}
        print(f"  [HierLR {name:3s}] n_tr={m_tr.sum():6d} | val_LL={node_ll:.6f} | iter={n_it}/{max_it} | {info[name]['fit_s']:.1f}s")

    probs_7 = reconstruct_7class_probs(preds_va["l1"], preds_va["l2"], preds_va["l3a"], preds_va["l3b"], classes)
    info["total_s"] = round(time.perf_counter() - t0, 2)
    return probs_7, info


def fit_single_nn_node(
    name: str,
    X_tr_num: np.ndarray,
    X_tr_cat: np.ndarray,
    y_tr_all: np.ndarray,
    m_tr: np.ndarray,
    X_va_num: np.ndarray,
    X_va_cat: np.ndarray,
    y_va_all: np.ndarray,
    m_va: np.ndarray,
    emb_specs: list[tuple[int, int]],
    n_classes: int,
    hidden_dims: tuple[int, int],
    max_epochs: int = 12,
    patience: int = 3,
    batch_size: int = 1024,
    seed: int = SEED,
) -> tuple[np.ndarray, dict[str, object]]:
    t0 = time.perf_counter()
    xn_tr = X_tr_num[m_tr]
    xc_tr = X_tr_cat[m_tr]
    yt = y_tr_all[m_tr]
    xn_va = X_va_num[m_va]
    xc_va = X_va_cat[m_va]
    yv = y_va_all[m_va]

    mlp = TabularEmbeddingMLP(
        num_dim=X_tr_num.shape[1],
        emb_specs=emb_specs,
        hidden_dims=hidden_dims,
        dropouts=(0.25, 0.20),
        n_classes=n_classes,
        seed=seed,
    )

    best_ll = float("inf")
    best_ep = -1
    best_params = None
    no_imp = 0
    n_tr = len(xn_tr)

    for ep in range(1, max_epochs + 1):
        perm = mlp.rng.permutation(n_tr)
        for s in range(0, n_tr, batch_size):
            b = perm[s : min(s + batch_size, n_tr)]
            _, cache = mlp.forward(xn_tr[b], xc_tr[b], training=True, unk_mask_prob=0.05)
            mlp.backward_and_step(yt[b], cache, lr=1e-3, weight_decay=1e-4)

        pv = mlp.predict_proba(xn_va, xc_va, batch_size=4096)
        ll = float(log_loss(yv, pv, labels=list(range(n_classes))))
        if ll < best_ll - 1e-5:
            best_ll = ll
            best_ep = ep
            best_params = copy.deepcopy(mlp.params)
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    assert best_params is not None
    mlp.params = best_params
    p_all = mlp.predict_proba(X_va_num, X_va_cat, batch_size=4096)
    dt = time.perf_counter() - t0
    print(f"  [HierNN {name:3s}] n_tr={n_tr:6d} | best_ep={best_ep:2d} | val_LL={best_ll:.6f} | {dt:.1f}s")
    return p_all, {"n_tr": int(n_tr), "best_ep": int(best_ep), "ll": round(best_ll, 6), "fit_s": round(dt, 2)}


def fit_hier_nn(
    X_tr_num: np.ndarray,
    X_tr_cat: np.ndarray,
    X_va_num: np.ndarray,
    X_va_cat: np.ndarray,
    emb_specs: list[tuple[int, int]],
    y_tr_str: np.ndarray,
    y_va_str: np.ndarray,
    classes: list[str],
) -> tuple[np.ndarray, dict[str, object]]:
    t0 = time.perf_counter()
    tr_nodes = build_node_targets(y_tr_str)
    va_nodes = build_node_targets(y_va_str)

    cfgs = [
        ("l1", 3, (192, 96), 12, 3, SEED + 1),
        ("l2", 2, (128, 64), 10, 3, SEED + 2),
        ("l3a", 2, (128, 64), 12, 3, SEED + 3),
        ("l3b", 3, (192, 96), 12, 3, SEED + 4),
    ]
    preds_va = {}
    info = {}
    for name, n_cls, hid, max_ep, pat, sd in cfgs:
        m_tr, yt = tr_nodes[name]
        m_va, yv = va_nodes[name]
        p_all, ninfo = fit_single_nn_node(
            name, X_tr_num, X_tr_cat, yt, m_tr, X_va_num, X_va_cat, yv, m_va, emb_specs, n_cls, hid, max_ep, pat, 1024, sd
        )
        preds_va[name] = p_all
        info[name] = ninfo

    probs_7 = reconstruct_7class_probs(preds_va["l1"], preds_va["l2"], preds_va["l3a"], preds_va["l3b"], classes)
    info["total_s"] = round(time.perf_counter() - t0, 2)
    return probs_7, info


def pair_auc_pr(p: np.ndarray, y_str: np.ndarray, c1: str, c2: str, classes: list[str]) -> tuple[float, float]:
    i1, i2 = classes.index(c1), classes.index(c2)
    m = (y_str == c1) | (y_str == c2)
    yb = (y_str[m] == c1).astype(np.int32)
    r = p[m, i1] / np.clip(p[m, i1] + p[m, i2], 1e-12, 2.0)
    return float(roc_auc_score(yb, r)), float(average_precision_score(yb, r))


def ovr_pr(p: np.ndarray, y_str: np.ndarray, c: str, classes: list[str]) -> float:
    return float(average_precision_score((y_str == c).astype(np.int32), p[:, classes.index(c)]))


def main() -> None:
    t0 = time.perf_counter()
    EXP020_DIR.mkdir(parents=True, exist_ok=True)

    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    raw_test = pd.read_csv(DATA_DIR / "test.csv")
    players, venues = load_reference_tables(DATA_DIR)

    train_df = raw_train[raw_train["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    val_df = raw_train[raw_train["season"] == VAL_SEASON].reset_index(drop=True)
    y_tr_str = train_df[TARGET_COL].to_numpy()
    y_va_str = val_df[TARGET_COL].to_numpy()
    m_va = val_df["match_id"].to_numpy()

    rule002 = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    rule011 = json.loads((EXP011_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    t1 = json.loads((FINAL_OPT_DIR / "task1_results.json").read_text(encoding="utf-8"))
    t2 = json.loads((FINAL_OPT_DIR / "task2_results.json").read_text(encoding="utf-8"))
    classes: list[str] = rule002["classes"]
    assert classes == list(OUTCOME_CLASSES)
    pcols = [f"prob_{c}" for c in classes]
    m002 = np.array([float(rule002["multipliers"][c]) for c in classes], dtype=np.float64)
    m011 = np.array([float(rule011["multipliers"][c]) for c in classes], dtype=np.float64)
    shr = next(r for r in t1 if r["name"] == "Shrunk50_EXP011_Affine")
    a_shr, b_shr = np.array(shr["a"], dtype=np.float64), np.array(shr["b"], dtype=np.float64)

    # Load baselines & SUB006
    p1 = norm_p(pd.read_csv(EXP001_DIR / "val_probs.csv")[pcols].to_numpy())
    p3 = norm_p(pd.read_csv(EXP003_DIR / "val_probs.csv")[pcols].to_numpy())
    p5 = norm_p(pd.read_csv(EXP005_DIR / "val_probs.csv")[pcols].to_numpy())
    pb = norm_p(pd.read_csv(EXP018_DIR / "exp_b_oof_cond" / "val_probs.csv")[pcols].to_numpy())
    p7 = norm_p(pd.read_csv(EXP007_DIR / "val_probs_lr.csv")[[f"lr2_prob_{c}" for c in classes]].to_numpy())
    p8 = norm_p(pd.read_csv(EXP008_DIR / "val_probs_nn.csv")[pcols].to_numpy())
    tr24 = raw_train[raw_train["season"] <= 2024]
    u25_any = (
        ~val_df["batter_id"].isin(set(tr24["batter_id"].unique()))
        | ~val_df["bowler_id"].isin(set(tr24["bowler_id"].unique()))
        | ~val_df["non_striker_id"].isin(set(tr24["non_striker_id"].unique()))
    ).to_numpy()
    ws = np.array(t2["mean_6m_seen"], dtype=np.float64); ws /= ws.sum()
    wu = np.array(t2["mean_6m_unseen"], dtype=np.float64); wu /= wu.sum()
    p_sub6 = np.empty_like(p5)
    ml25 = [p1, p3, p5, pb, p7, p8]
    p_sub6[~u25_any] = sum(w * p[~u25_any] for w, p in zip(ws, ml25))
    p_sub6[u25_any] = sum(w * p[u25_any] for w, p in zip(wu, ml25))
    p_sub6 = norm_p(p_sub6)
    p_sub2 = norm_p(0.70 * p5 + 0.20 * p7 + 0.10 * p8)

    # Build leakage-safe 135-feature OOF matrices + discovered numeric indicators
    t_f = time.perf_counter()
    X_tr_95, cat_cols = build_features(train_df, players, venues, True, train_df, include_sequence_features=True)
    X_va_95, _ = build_features(val_df, players, venues, True, train_df, include_sequence_features=True)
    X_tr_135, X_va_135, _, _ = build_exp018_features(train_df, val_df, players, venues, n_folds=5, seed=SEED)
    assert X_va_135 is not None
    sig_num_tr, sig_cat_tr = build_discovered_cricket_signals(X_tr_95, train_df)
    sig_num_va, sig_cat_va = build_discovered_cricket_signals(X_va_95, val_df)
    cond_cols = [c for c in X_tr_135.columns if c not in X_tr_95.columns]

    # 1. Build sparse matrix for HierLR: EXP007 nonlinear (2804) + 135 OOF cond profiles + discovered numeric indicators + low-card context OHE
    X_tr_base, X_va_base = build_lr_nonlinear_matrices(X_tr_95, X_va_95, train_df, val_df, cat_cols)
    extra_num_tr = pd.concat([X_tr_135[cond_cols], sig_num_tr], axis=1)
    extra_num_va = pd.concat([X_va_135[cond_cols], sig_num_va], axis=1)
    sc_lr = StandardScaler()
    X_tr_ex = sparse.csr_matrix(sc_lr.fit_transform(extra_num_tr).astype(np.float32))
    X_va_ex = sparse.csr_matrix(sc_lr.transform(extra_num_va).astype(np.float32))
    low_cols = ["fp_x_bw2p", "role_x_tow", "rrr_easy_x_wickets"]
    ohe_low = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
    X_tr_low = ohe_low.fit_transform(sig_cat_tr[low_cols])
    X_va_low = ohe_low.transform(sig_cat_va[low_cols])
    X_tr_hlr = sparse.hstack([X_tr_base, X_tr_ex, X_tr_low], format="csr")
    X_va_hlr = sparse.hstack([X_va_base, X_va_ex, X_va_low], format="csr")
    feat_s = time.perf_counter() - t_f
    print(f"Features ready in {feat_s:.1f}s | HierLR sparse={X_tr_hlr.shape}")

    # Run HierLR (~50-70s)
    print("\n=== Training EXP020_HierLR (4 sparse conditional logistic nodes) ===")
    p_hlr, info_hlr = fit_hier_lr(X_tr_hlr, X_va_hlr, y_tr_str, y_va_str, classes, t0)

    # Prepare NN inputs (135 OOF features + discovered numeric signals + 23 embeddings)
    num_cols_135 = [c for c in X_tr_135.columns if c not in cat_cols]
    nn_num_tr_df = pd.concat([X_tr_135[num_cols_135], sig_num_tr], axis=1)
    nn_num_va_df = pd.concat([X_va_135[num_cols_135], sig_num_va], axis=1)
    imp_nn = SimpleImputer(strategy="median", add_indicator=True)
    sc_nn = StandardScaler()
    X_tr_nn_num = sc_nn.fit_transform(imp_nn.fit_transform(nn_num_tr_df)).astype(np.float32)
    X_va_nn_num = sc_nn.transform(imp_nn.transform(nn_num_va_df)).astype(np.float32)
    X_tr_nn_cat, X_va_nn_cat, emb_specs = encode_categoricals(X_tr_135, X_va_135, cat_cols)

    candidates = [
        ("SUB006_Baseline", p_sub6),
        ("SUB002_Baseline", p_sub2),
        ("EXP007_LR_NL", p7),
        ("EXP008_NN", p8),
        ("EXP020_HierLR", p_hlr),
    ]
    info_hnn = None
    p_hnn = None
    if (time.perf_counter() - t0) < HARD_BUDGET_S - 120.0:
        print("\n=== Training EXP020_HierNN_135 (4 TabularEmbeddingMLP nodes) ===")
        p_hnn, info_hnn = fit_hier_nn(
            X_tr_nn_num, X_tr_nn_cat, X_va_nn_num, X_va_nn_cat, emb_specs, y_tr_str, y_va_str, classes
        )
        candidates.append(("EXP020_HierNN_135", p_hnn))
        candidates.append(("Blend_50_HierLR_50_HierNN", norm_p(0.5 * p_hlr + 0.5 * p_hnn)))
        candidates.append(("SUB006_90_plus_10_HierNN", norm_p(0.90 * p_sub6 + 0.10 * p_hnn)))
        candidates.append(("SUB006_85_plus_15_HierBlend", norm_p(0.85 * p_sub6 + 0.075 * p_hlr + 0.075 * p_hnn)))
    else:
        print("Skipping HierNN due to 8-minute budget guard.")

    candidates.append(("SUB006_90_plus_10_HierLR", norm_p(0.90 * p_sub6 + 0.10 * p_hlr)))
    # Replace LR2/NN in SUB006 directly
    def sub6_rep(lr_p: np.ndarray, nn_p: np.ndarray) -> np.ndarray:
        ml = [p1, p3, p5, pb, lr_p, nn_p]
        out = np.empty_like(p5)
        out[~u25_any] = sum(w * p[~u25_any] for w, p in zip(ws, ml))
        out[u25_any] = sum(w * p[u25_any] for w, p in zip(wu, ml))
        return norm_p(out)

    if p_hnn is not None:
        candidates.append(("SUB006_rep_HierLR_HierNN", sub6_rep(p_hlr, p_hnn)))

    w25, _, _ = estimate_source_to_target_weights(val_df, raw_test, players, venues)
    sub6_pred_shr = np.array([classes[i] for i in np.argmax(p_sub6 * a_shr[None, :] - b_shr[None, :], axis=1)])
    sub6_pred_002 = np.array([classes[i] for i in np.argmax(p_sub6 * m002[None, :], axis=1)])

    rows = []
    for name, pr in candidates:
        pr002 = np.array([classes[i] for i in np.argmax(pr * m002[None, :], axis=1)])
        pr011 = np.array([classes[i] for i in np.argmax(pr * m011[None, :], axis=1)])
        prshr = np.array([classes[i] for i in np.argmax(pr * a_shr[None, :] - b_shr[None, :], axis=1)])
        auc_ds, _ = pair_auc_pr(pr, y_va_str, "double", "single", classes)
        auc_ed, _ = pair_auc_pr(pr, y_va_str, "extra", "dot", classes)
        b_s = paired_match_bootstrap_ci(m_va, y_va_str, sub6_pred_shr, prshr, classes)
        rows.append({
            "Model": name,
            "LL": float(log_loss(y_va_str, pr, labels=classes)),
            "testW_LL": float(log_loss(y_va_str, pr, labels=classes, sample_weight=w25)),
            "EXP002_F1": macro_f1(y_va_str, pr002, classes),
            "EXP011_F1": macro_f1(y_va_str, pr011, classes),
            "Shr50_F1": macro_f1(y_va_str, prshr, classes),
            "testW_Shr50": weighted_macro_f1(y_va_str, prshr, classes, w25),
            "dShr_vs_SUB6": b_s["observed_delta"],
            "P_gt_SUB6": b_s["prob_positive"],
            "dbl_PR": ovr_pr(pr, y_va_str, "double", classes),
            "ext_PR": ovr_pr(pr, y_va_str, "extra", classes),
            "AUC_ds": auc_ds,
            "AUC_ed": auc_ed,
        })

    df_res = pd.DataFrame(rows)
    with pd.option_context("display.max_columns", 20, "display.width", 220):
        print("\n=== EXP020 Hierarchical Comparison vs SUB006 (2025) ===")
        print(df_res.round(6).to_string(index=False))

    # Per-class F1 under Shr50Affine for top candidates
    print("\n=== Per-Class F1 (Shr50Affine) vs SUB006 ===")
    rep_s6 = classification_report(y_va_str, sub6_pred_shr, labels=classes, output_dict=True, zero_division=0)
    for cname, pr in candidates:
        if cname in ("EXP020_HierLR", "EXP020_HierNN_135", "Blend_50_HierLR_50_HierNN", "SUB006_90_plus_10_HierNN", "SUB006_85_plus_15_HierBlend", "SUB006_rep_HierLR_HierNN"):
            prs = np.array([classes[i] for i in np.argmax(pr * a_shr[None, :] - b_shr[None, :], axis=1)])
            rep_c = classification_report(y_va_str, prs, labels=classes, output_dict=True, zero_division=0)
            deltas = {c: round(rep_c[c]["f1-score"] - rep_s6[c]["f1-score"], 4) for c in classes}
            print(f"  {cname:28s}: {deltas}")

    # Save probabilities & metrics
    out_probs = pd.DataFrame({"id": val_df["id"].values, "label": y_va_str})
    for idx, c in enumerate(classes):
        out_probs[f"hlr_prob_{c}"] = p_hlr[:, idx]
        if p_hnn is not None:
            out_probs[f"hnn_prob_{c}"] = p_hnn[:, idx]
    out_probs.to_csv(EXP020_DIR / "val_probs.csv", index=False)
    (EXP020_DIR / "metrics.json").write_text(
        json.dumps({"info_hlr": info_hlr, "info_hnn": info_hnn, "table": rows, "total_s": round(time.perf_counter()-t0, 2)}, indent=2),
        encoding="utf-8",
    )
    print(f"\nEXP020 completed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
