"""EXP011: Cross-season decision-rule optimization on exact SUB002 ensemble probabilities (2024 & 2025)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP005_DIR = ROOT / "artifacts" / "exp005"
EXP007_DIR = ROOT / "artifacts" / "exp007"
EXP008_DIR = ROOT / "artifacts" / "exp008"
EXP010_DIR = ROOT / "artifacts" / "exp010"
EXP011_DIR = ROOT / "artifacts" / "exp011"

SEED = 42
BOOTSTRAP_REPS = 1000
ALPHA_GRID = [0.0, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0]
COARSE_GRID = np.round(np.linspace(0.5, 4.5, 41), 2)   # step 0.10
FINE_STEP = 0.05


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))


def macro_f1_idx(y_idx: np.ndarray, pred_idx: np.ndarray, n_classes: int) -> float:
    f1_sum = 0.0
    for k in range(n_classes):
        tp = int(np.sum((y_idx == k) & (pred_idx == k)))
        fp = int(np.sum((y_idx != k) & (pred_idx == k)))
        fn = int(np.sum((y_idx == k) & (pred_idx != k)))
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1_sum += (2.0 * tp) / denom
    return f1_sum / n_classes


def predict_with_weights(probs: np.ndarray, weights: np.ndarray, classes: list[str]) -> np.ndarray:
    idx = np.argmax(probs * weights[None, :], axis=1)
    return np.array([classes[i] for i in idx])


def paired_match_bootstrap_ci(
    match_ids: np.ndarray,
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_new: np.ndarray,
    classes: list[str],
    n_boot: int = BOOTSTRAP_REPS,
    seed: int = SEED,
) -> dict[str, float]:
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    k = len(classes)
    y_idx = np.array([cls_to_idx[y] for y in y_true], dtype=np.int32)
    b_idx = np.array([cls_to_idx[y] for y in pred_base], dtype=np.int32)
    n_idx = np.array([cls_to_idx[y] for y in pred_new], dtype=np.int32)

    uniq_m, inv = np.unique(match_ids, return_inverse=True)
    n_matches = len(uniq_m)

    tp_b = np.zeros((n_matches, k), dtype=np.int32)
    fp_b = np.zeros((n_matches, k), dtype=np.int32)
    fn_b = np.zeros((n_matches, k), dtype=np.int32)
    tp_n = np.zeros((n_matches, k), dtype=np.int32)
    fp_n = np.zeros((n_matches, k), dtype=np.int32)
    fn_n = np.zeros((n_matches, k), dtype=np.int32)

    for c in range(k):
        yc = y_idx == c
        bc = b_idx == c
        nc = n_idx == c
        np.add.at(tp_b[:, c], inv, (yc & bc).astype(np.int32))
        np.add.at(fp_b[:, c], inv, ((~yc) & bc).astype(np.int32))
        np.add.at(fn_b[:, c], inv, (yc & (~bc)).astype(np.int32))
        np.add.at(tp_n[:, c], inv, (yc & nc).astype(np.int32))
        np.add.at(fp_n[:, c], inv, ((~yc) & nc).astype(np.int32))
        np.add.at(fn_n[:, c], inv, (yc & (~nc)).astype(np.int32))

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=float)
    for r in range(n_boot):
        draw = rng.integers(0, n_matches, size=n_matches)
        counts = np.bincount(draw, minlength=n_matches)
        tb = (counts[:, None] * tp_b).sum(axis=0)
        fb = (counts[:, None] * fp_b).sum(axis=0)
        nb = (counts[:, None] * fn_b).sum(axis=0)
        tn = (counts[:, None] * tp_n).sum(axis=0)
        fn_ = (counts[:, None] * fp_n).sum(axis=0)
        nn = (counts[:, None] * fn_n).sum(axis=0)

        denom_b = 2 * tb + fb + nb
        denom_n = 2 * tn + fn_ + nn
        f1_b = np.where(denom_b > 0, (2.0 * tb) / denom_b, 0.0).mean()
        f1_n = np.where(denom_n > 0, (2.0 * tn) / denom_n, 0.0).mean()
        deltas[r] = f1_n - f1_b

    obs_b = macro_f1(y_true, pred_base, classes)
    obs_n = macro_f1(y_true, pred_new, classes)
    return {
        "n_matches": int(n_matches),
        "observed_delta": float(obs_n - obs_b),
        "ci95_low": float(np.percentile(deltas, 2.5)),
        "ci95_high": float(np.percentile(deltas, 97.5)),
        "prob_positive": float((deltas > 0).mean()),
    }


def coordinate_ascent_multi(
    datasets: list[tuple[np.ndarray, np.ndarray]],
    classes: list[str],
    init_weights: np.ndarray,
    grid: np.ndarray = COARSE_GRID,
    n_passes: int = 4,
    l2_prior: np.ndarray | None = None,
    l2_reg: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Bounded coordinate ascent optimizing average Macro-F1 across datasets (dot=1.0 fixed)."""
    n_classes = len(classes)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idxs = [np.array([cls_to_idx[y] for y in y_s], dtype=np.int32) for _, y_s in datasets]

    w = init_weights.astype(float).copy()
    w = w / w[0]
    w = np.clip(w, grid[0], grid[-1])
    w[0] = 1.0

    def eval_obj(weights: np.ndarray) -> float:
        scores = []
        for (p, _), y_idx in zip(datasets, y_idxs):
            pred_idx = np.argmax(p * weights[None, :], axis=1)
            scores.append(macro_f1_idx(y_idx, pred_idx, n_classes))
        obj = float(np.mean(scores))
        if l2_prior is not None and l2_reg > 0.0:
            obj -= l2_reg * float(np.mean((weights[1:] - l2_prior[1:]) ** 2))
        return obj

    best_obj = eval_obj(w)
    for _ in range(n_passes):
        improved = False
        for c in range(1, n_classes):
            precomp = []
            for (p, _), y_idx in zip(datasets, y_idxs):
                base_scores = p * w[None, :]
                other = np.delete(base_scores, c, axis=1)
                other_max = np.max(other, axis=1)
                other_argmax = np.argmax(other, axis=1)
                other_argmax = np.where(other_argmax >= c, other_argmax + 1, other_argmax)
                precomp.append((p[:, c], other_max, other_argmax, y_idx))

            best_cand_w = w[c]
            best_cand_obj = best_obj
            for cand in grid:
                scores = []
                for p_c, other_max, other_argmax, y_idx in precomp:
                    pred_idx = np.where(cand * p_c > other_max, c, other_argmax)
                    scores.append(macro_f1_idx(y_idx, pred_idx, n_classes))
                obj = float(np.mean(scores))
                if l2_prior is not None and l2_reg > 0.0:
                    w_tmp = w.copy()
                    w_tmp[c] = cand
                    obj -= l2_reg * float(np.mean((w_tmp[1:] - l2_prior[1:]) ** 2))
                if obj > best_cand_obj + 1e-12:
                    best_cand_obj = obj
                    best_cand_w = float(cand)
            if best_cand_w != w[c]:
                w[c] = best_cand_w
                best_obj = best_cand_obj
                improved = True
        if not improved:
            break
    return w, best_obj


def optimize_with_multistart(
    datasets: list[tuple[np.ndarray, np.ndarray]],
    classes: list[str],
    inits: list[tuple[str, np.ndarray]],
    l2_prior: np.ndarray | None = None,
    l2_reg: float = 0.0,
) -> tuple[np.ndarray, str, float]:
    best_w = None
    best_name = ""
    best_obj = -1e9
    for init_name, init_w in inits:
        w_c, _ = coordinate_ascent_multi(
            datasets, classes, init_w, grid=COARSE_GRID, n_passes=4, l2_prior=l2_prior, l2_reg=l2_reg
        )
        # Local fine pass (+/- 0.25 around coarse optimum at 0.05 step)
        fine_grid = np.round(np.linspace(0.5, 4.5, int(round((4.5 - 0.5) / FINE_STEP)) + 1), 2)
        w_f, obj_f = coordinate_ascent_multi(
            datasets, classes, w_c, grid=fine_grid, n_passes=3, l2_prior=l2_prior, l2_reg=l2_reg
        )
        if obj_f > best_obj + 1e-12:
            best_obj = obj_f
            best_w = w_f
            best_name = init_name
    assert best_w is not None
    return best_w, best_name, float(best_obj)


def summarize_split(
    y_true: np.ndarray, probs: np.ndarray, weights: np.ndarray, classes: list[str]
) -> dict[str, object]:
    y_pred = predict_with_weights(probs, weights, classes)
    rep = classification_report(y_true, y_pred, labels=classes, output_dict=True, zero_division=0)
    pred_counts = pd.Series(y_pred).value_counts().reindex(classes, fill_value=0)
    pred_pcts = (pred_counts / len(y_pred) * 100.0).round(4)
    return {
        "macro_f1": macro_f1(y_true, y_pred, classes),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class_f1": {c: float(rep[c]["f1-score"]) for c in classes},
        "per_class_precision": {c: float(rep[c]["precision"]) for c in classes},
        "per_class_recall": {c: float(rep[c]["recall"]) for c in classes},
        "predicted_counts": {c: int(pred_counts[c]) for c in classes},
        "predicted_pcts": {c: float(pred_pcts[c]) for c in classes},
    }


def main() -> None:
    t0 = time.perf_counter()
    EXP011_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen EXP002 rule & verify class ordering
    exp002_rule = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    exp010_metrics = json.loads((EXP010_DIR / "metrics.json").read_text(encoding="utf-8"))
    classes: list[str] = exp002_rule["classes"]
    prob_cols = [f"prob_{c}" for c in classes]
    mult_frozen = np.array([float(exp002_rule["multipliers"][c]) for c in classes], dtype=float)
    priors_22_24 = np.array([float(exp002_rule["train_priors_2022_2024"][c]) for c in classes], dtype=float)
    priors_22_23 = None

    # 2. Load exact SUB002 ensemble probabilities for 2024 and 2025
    df24 = pd.read_csv(EXP010_DIR / "val24_probs.csv")
    p24_5 = df24[[f"EXP005_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    p24_7 = df24[[f"LR_Nonlinear_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    p24_8 = df24[[f"EXP008_NN_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    p24_saved_blend = df24[[f"Blend_70_05_20_LR_10_NN_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    p24 = 0.70 * p24_5 + 0.20 * p24_7 + 0.10 * p24_8
    p24 = p24 / p24.sum(axis=1, keepdims=True)
    assert np.allclose(p24, p24_saved_blend, atol=1e-12), "2024 blend mismatch vs saved val24_probs.csv"
    assert np.allclose(p24.sum(axis=1), 1.0, atol=1e-12)
    y24 = df24["label"].to_numpy()
    m24 = df24["match_id"].to_numpy()

    df25_5 = pd.read_csv(EXP005_DIR / "val_probs.csv")
    df25_7 = pd.read_csv(EXP007_DIR / "val_probs_lr.csv")
    df25_8 = pd.read_csv(EXP008_DIR / "val_probs_nn.csv")
    df25_exp002 = pd.read_csv(EXP002_DIR / "val_adjusted_preds.csv")
    assert (df25_5["id"].to_numpy() == df25_7["id"].to_numpy()).all()
    assert (df25_5["id"].to_numpy() == df25_8["id"].to_numpy()).all()
    assert (df25_5["id"].to_numpy() == df25_exp002["id"].to_numpy()).all()

    p25_5 = df25_5[prob_cols].to_numpy(dtype=np.float64)
    p25_7 = df25_7[[f"lr2_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    p25_7 = p25_7 / p25_7.sum(axis=1, keepdims=True)
    p25_8 = df25_8[prob_cols].to_numpy(dtype=np.float64)
    p25 = 0.70 * p25_5 + 0.20 * p25_7 + 0.10 * p25_8
    p25 = p25 / p25.sum(axis=1, keepdims=True)
    assert np.allclose(p25.sum(axis=1), 1.0, atol=1e-12)
    y25 = df25_5["label"].to_numpy()
    m25 = df25_5["match_id"].to_numpy()

    # Reproduce exact EXP010 frozen EXP002 baseline metrics
    f1_24_arg = macro_f1(y24, predict_with_weights(p24, np.ones(len(classes)), classes), classes)
    f1_24_frz = macro_f1(y24, predict_with_weights(p24, mult_frozen, classes), classes)
    ll_24 = float(log_loss(y24, p24, labels=classes))

    f1_25_arg = macro_f1(y25, predict_with_weights(p25, np.ones(len(classes)), classes), classes)
    f1_25_frz = macro_f1(y25, predict_with_weights(p25, mult_frozen, classes), classes)
    ll_25 = float(log_loss(y25, p25, labels=classes))

    exp010_24 = [r for r in exp010_metrics["results_2024"] if r["model"] == "Blend_70_05_20_LR_10_NN"][0]
    exp010_25 = [r for r in exp010_metrics["results_2025_simplified_blend"] if r["model"] == "Blend_70_05_20_LR_10_NN"][0]
    assert np.isclose(f1_24_frz, exp010_24["frozen_exp002_f1"], atol=1e-6)
    assert np.isclose(ll_24, exp010_24["logloss"], atol=1e-6)
    assert np.isclose(f1_25_frz, exp010_25["frozen_exp002_f1"], atol=1e-6)
    assert np.isclose(ll_25, exp010_25["logloss"], atol=1e-6)

    print("=== 1. Exact SUB002 Baseline Reproduction (0.70*EXP005 + 0.20*LR_NL + 0.10*NN) ===")
    print(f"2024 Full (N={len(y24):,}, 1150 matches): argmax={f1_24_arg:.6f} | frozen_EXP002={f1_24_frz:.6f} | LogLoss={ll_24:.6f}")
    print(f"2025 Full (N={len(y25):,}, 1150 matches): argmax={f1_25_arg:.6f} | frozen_EXP002={f1_25_frz:.6f} | LogLoss={ll_25:.6f}")

    # Load raw train.csv for priors and unseen-player subsets
    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    tr22_23 = raw_train[raw_train["season"] <= 2023]
    tr22_24 = raw_train[raw_train["season"] <= 2024]
    val24_meta = raw_train[raw_train["season"] == 2024].reset_index(drop=True)
    val25_meta = raw_train[raw_train["season"] == 2025].reset_index(drop=True)
    assert (val24_meta["id"].to_numpy() == df24["id"].to_numpy()).all()
    assert (val25_meta["id"].to_numpy() == df25_5["id"].to_numpy()).all()
    priors_22_23 = tr22_23["label"].value_counts(normalize=True).reindex(classes).to_numpy()
    priors_22_25 = raw_train["label"].value_counts(normalize=True).reindex(classes).to_numpy()

    # 3. Match-disjoint 50/50 splits on 2024 and 2025
    # 2025: verify exact match with EXP002 split
    tune25_mask = (df25_exp002["split"] == "tune").to_numpy()
    eval25_mask = (df25_exp002["split"] == "eval").to_numpy()
    assert len(set(m25[tune25_mask]) & set(m25[eval25_mask])) == 0

    # 2024: deterministic 50/50 split with SEED=42 (identical procedure to EXP002)
    uniq_m24 = df24["match_id"].unique()
    rng24 = np.random.default_rng(SEED)
    shuf_m24 = rng24.permutation(uniq_m24)
    tune24_matches = set(shuf_m24[: len(shuf_m24) // 2])
    eval24_matches = set(shuf_m24[len(shuf_m24) // 2 :])
    assert len(tune24_matches & eval24_matches) == 0
    tune24_mask = df24["match_id"].isin(tune24_matches).to_numpy()
    eval24_mask = df24["match_id"].isin(eval24_matches).to_numpy()

    print(
        f"\n=== 2. Match-Disjoint Splits ===\n"
        f"2024 Tune: {len(tune24_matches)} matches ({tune24_mask.sum():,} rows) | "
        f"2024 Eval: {len(eval24_matches)} matches ({eval24_mask.sum():,} rows)\n"
        f"2025 Tune: {df25_exp002.loc[tune25_mask, 'match_id'].nunique()} matches ({tune25_mask.sum():,} rows) | "
        f"2025 Eval: {df25_exp002.loc[eval25_mask, 'match_id'].nunique()} matches ({eval25_mask.sum():,} rows)"
    )

    # 4. Inverse-frequency alpha scaling sweep (using 2022-2024 priors as frozen reference)
    inv_rows = []
    for alpha in ALPHA_GRID:
        w = (priors_22_24[0] / priors_22_24) ** alpha
        w[0] = 1.0
        f_t24 = macro_f1(y24[tune24_mask], predict_with_weights(p24[tune24_mask], w, classes), classes)
        f_e24 = macro_f1(y24[eval24_mask], predict_with_weights(p24[eval24_mask], w, classes), classes)
        f_t25 = macro_f1(y25[tune25_mask], predict_with_weights(p25[tune25_mask], w, classes), classes)
        f_e25 = macro_f1(y25[eval25_mask], predict_with_weights(p25[eval25_mask], w, classes), classes)
        inv_rows.append(
            {
                "alpha": alpha,
                "tune24_f1": f_t24,
                "eval24_f1": f_e24,
                "tune25_f1": f_t25,
                "eval25_f1": f_e25,
                "mean_tune_f1": 0.5 * (f_t24 + f_t25),
                "mean_eval_f1": 0.5 * (f_e24 + f_e25),
                "full24_f1": macro_f1(y24, predict_with_weights(p24, w, classes), classes),
                "full25_f1": macro_f1(y25, predict_with_weights(p25, w, classes), classes),
            }
        )
    inv_df = pd.DataFrame(inv_rows)
    print("\n=== 3. Inverse-Frequency Alpha Sweep (priors=2022-2024) ===")
    print(inv_df.round(6).to_string(index=False))

    best_alpha_t24 = float(inv_df.loc[inv_df["tune24_f1"].idxmax(), "alpha"])
    best_alpha_t25 = float(inv_df.loc[inv_df["tune25_f1"].idxmax(), "alpha"])
    best_alpha_joint = float(inv_df.loc[inv_df["mean_tune_f1"].idxmax(), "alpha"])
    w_inv_joint = (priors_22_24[0] / priors_22_24) ** best_alpha_joint
    w_inv_joint[0] = 1.0

    # Also compute season-specific past priors alpha=best_alpha_joint check
    w_inv_22_23 = (priors_22_23[0] / priors_22_23) ** best_alpha_joint
    w_inv_22_23[0] = 1.0
    w_inv_22_25 = (priors_22_25[0] / priors_22_25) ** best_alpha_joint
    w_inv_22_25[0] = 1.0

    # 5. Bounded coordinate ascent optimization on match-disjoint tuning splits
    inits = [
        ("frozen_exp002", mult_frozen.copy()),
        ("inv_joint", w_inv_joint.copy()),
        ("uniform_ones", np.ones(len(classes))),
    ]

    w_ca_24tune, init_24, obj_24t = optimize_with_multistart(
        [(p24[tune24_mask], y24[tune24_mask])], classes, inits
    )
    w_ca_25tune, init_25, obj_25t = optimize_with_multistart(
        [(p25[tune25_mask], y25[tune25_mask])], classes, inits
    )
    w_ca_joint, init_joint, obj_jt = optimize_with_multistart(
        [(p24[tune24_mask], y24[tune24_mask]), (p25[tune25_mask], y25[tune25_mask])],
        classes,
        inits,
    )
    # Regularized / shrunk & simple rounded variants centered on best inverse-freq / EXP002
    w_ca_reg, init_reg, obj_reg = optimize_with_multistart(
        [(p24[tune24_mask], y24[tune24_mask]), (p25[tune25_mask], y25[tune25_mask])],
        classes,
        inits,
        l2_prior=mult_frozen,
        l2_reg=0.002,
    )
    w_joint_round01 = np.round(w_ca_joint, 1)
    w_joint_round01[0] = 1.0

    w_shrunk_50 = np.round(0.5 * mult_frozen + 0.5 * w_ca_joint, 2)
    w_shrunk_50[0] = 1.0

    w_shrunk_round01 = np.round(0.5 * mult_frozen + 0.5 * w_ca_joint, 1)
    w_shrunk_round01[0] = 1.0

    # Combined held-out Eval (2024-Eval + 2025-Eval)
    p_eval_both = np.vstack([p24[eval24_mask], p25[eval25_mask]])
    y_eval_both = np.concatenate([y24[eval24_mask], y25[eval25_mask]])
    m_eval_both = np.concatenate([m24[eval24_mask], m25[eval25_mask]])

    candidates = {
        "argmax_baseline": np.ones(len(classes)),
        "frozen_exp002_a0.60": mult_frozen,
        f"inv_freq_a{best_alpha_joint:.2f}": w_inv_joint,
        "inv_freq_priors22_25": w_inv_22_25,
        "ca_2024_tune_only": w_ca_24tune,
        "ca_2025_tune_only": w_ca_25tune,
        "ca_joint_tune": w_ca_joint,
        "ca_joint_reg": w_ca_reg,
        "ca_joint_round01": w_joint_round01,
        "shrunk_50_exp002_ca": w_shrunk_50,
        "shrunk_50_round01": w_shrunk_round01,
    }

    print("\n=== 4. Candidate Multipliers (dot=1.0 fixed) ===")
    mult_table = []
    for name, w in candidates.items():
        row = {"rule": name}
        for i, c in enumerate(classes):
            row[c] = round(float(w[i]), 4)
        mult_table.append(row)
    print(pd.DataFrame(mult_table).to_string(index=False))

    print("\n=== 5. Cross-Season & Held-Out Evaluation Table ===")
    eval_rows = []
    for name, w in candidates.items():
        f_t24 = macro_f1(y24[tune24_mask], predict_with_weights(p24[tune24_mask], w, classes), classes)
        f_e24 = macro_f1(y24[eval24_mask], predict_with_weights(p24[eval24_mask], w, classes), classes)
        f_full24 = macro_f1(y24, predict_with_weights(p24, w, classes), classes)

        f_t25 = macro_f1(y25[tune25_mask], predict_with_weights(p25[tune25_mask], w, classes), classes)
        f_e25 = macro_f1(y25[eval25_mask], predict_with_weights(p25[eval25_mask], w, classes), classes)
        f_full25 = macro_f1(y25, predict_with_weights(p25, w, classes), classes)

        f_both_eval = macro_f1(y_eval_both, predict_with_weights(p_eval_both, w, classes), classes)
        eval_rows.append(
            {
                "rule": name,
                "tune24": f_t24,
                "eval24": f_e24,
                "full24": f_full24,
                "tune25": f_t25,
                "eval25": f_e25,
                "full25": f_full25,
                "mean_eval": 0.5 * (f_e24 + f_e25),
                "pooled_eval": f_both_eval,
                "d_eval24": f_e24 - eval_rows[1]["eval24"] if len(eval_rows) >= 2 else 0.0,
                "d_eval25": f_e25 - eval_rows[1]["eval25"] if len(eval_rows) >= 2 else 0.0,
            }
        )
    # Fix deltas against frozen_exp002_a0.60
    frz_row = [r for r in eval_rows if r["rule"] == "frozen_exp002_a0.60"][0]
    for r in eval_rows:
        r["d_eval24"] = r["eval24"] - frz_row["eval24"]
        r["d_eval25"] = r["eval25"] - frz_row["eval25"]
        r["d_mean_eval"] = r["mean_eval"] - frz_row["mean_eval"]
        r["d_pooled_eval"] = r["pooled_eval"] - frz_row["pooled_eval"]
    eval_df = pd.DataFrame(eval_rows)
    print(eval_df.round(6).to_string(index=False))

    # 6. Check 5-fold match CV stability of joint CA inside (2024-Tune + 2025-Tune) or across all 2024+2025 matches
    # Use 5-fold match CV strictly on (2024-Tune, 2025-Tune) to inspect multiplier variance without touching Eval
    rng_cv = np.random.default_rng(SEED)
    m24_t_list = rng_cv.permutation(sorted(tune24_matches))
    m25_t_list = rng_cv.permutation(sorted(df25_exp002.loc[tune25_mask, "match_id"].unique()))
    folds24 = np.array_split(m24_t_list, 5)
    folds25 = np.array_split(m25_t_list, 5)
    cv_weights = []
    for k in range(5):
        tr_m24 = tune24_mask & (~df24["match_id"].isin(set(folds24[k])).to_numpy())
        tr_m25 = tune25_mask & (~df25_5["match_id"].isin(set(folds25[k])).to_numpy())
        w_k, _, _ = optimize_with_multistart(
            [(p24[tr_m24], y24[tr_m24]), (p25[tr_m25], y25[tr_m25])],
            classes,
            [("frozen_exp002", mult_frozen.copy()), ("inv_joint", w_inv_joint.copy())],
        )
        cv_weights.append(w_k)
    cv_arr = np.vstack(cv_weights)
    cv_summary = {
        c: {"mean": float(cv_arr[:, i].mean()), "std": float(cv_arr[:, i].std(ddof=1)), "min": float(cv_arr[:, i].min()), "max": float(cv_arr[:, i].max())}
        for i, c in enumerate(classes)
    }
    print("\n=== 6. 5-Fold Match CV Multiplier Stability on Tune Matches ===")
    print(pd.DataFrame(cv_summary).T.round(4).to_string())

    # 7. Detailed Per-Class F1, Predicted Distributions, Paired Match-Bootstrap CIs, & Unseen-Player Subsets
    # Select best rule on held-out criterion (preferring simple/stable rule when tied/close)
    focus_rules = [
        "frozen_exp002_a0.60",
        f"inv_freq_a{best_alpha_joint:.2f}",
        "ca_2024_tune_only",
        "ca_2025_tune_only",
        "ca_joint_tune",
        "ca_joint_reg",
        "ca_joint_round01",
        "shrunk_50_exp002_ca",
        "shrunk_50_round01",
    ]

    pred_frz_24_e = predict_with_weights(p24[eval24_mask], mult_frozen, classes)
    pred_frz_25_e = predict_with_weights(p25[eval25_mask], mult_frozen, classes)
    pred_frz_24_f = predict_with_weights(p24, mult_frozen, classes)
    pred_frz_25_f = predict_with_weights(p25, mult_frozen, classes)
    pred_frz_both_e = predict_with_weights(p_eval_both, mult_frozen, classes)

    boot_rows = []
    boot_lookup = {}
    for rname in focus_rules:
        if rname == "frozen_exp002_a0.60":
            continue
        w = candidates[rname]
        b24e = paired_match_bootstrap_ci(m24[eval24_mask], y24[eval24_mask], pred_frz_24_e, predict_with_weights(p24[eval24_mask], w, classes), classes)
        b25e = paired_match_bootstrap_ci(m25[eval25_mask], y25[eval25_mask], pred_frz_25_e, predict_with_weights(p25[eval25_mask], w, classes), classes)
        b24f = paired_match_bootstrap_ci(m24, y24, pred_frz_24_f, predict_with_weights(p24, w, classes), classes)
        b25f = paired_match_bootstrap_ci(m25, y25, pred_frz_25_f, predict_with_weights(p25, w, classes), classes)
        bbe = paired_match_bootstrap_ci(m_eval_both, y_eval_both, pred_frz_both_e, predict_with_weights(p_eval_both, w, classes), classes)
        row_b = {
            "rule": rname,
            "d_eval24": b24e["observed_delta"],
            "ci_eval24": f"[{b24e['ci95_low']:+.5f}, {b24e['ci95_high']:+.5f}]",
            "p_eval24": b24e["prob_positive"],
            "d_eval25": b25e["observed_delta"],
            "ci_eval25": f"[{b25e['ci95_low']:+.5f}, {b25e['ci95_high']:+.5f}]",
            "p_eval25": b25e["prob_positive"],
            "d_pooled_eval": bbe["observed_delta"],
            "ci_pooled_eval": f"[{bbe['ci95_low']:+.5f}, {bbe['ci95_high']:+.5f}]",
            "p_pooled": bbe["prob_positive"],
            "d_full24": b24f["observed_delta"],
            "d_full25": b25f["observed_delta"],
        }
        boot_rows.append(row_b)
        boot_lookup[rname] = row_b
    print("\n=== 7. Paired Match-Bootstrap CIs vs Frozen EXP002 (B=1000) ===")
    print(pd.DataFrame(boot_rows).round(6).to_string(index=False))

    # Selection among consistent & statistically supported rules (both d_eval > 0, P(>0) >= 0.95 in both seasons)
    # Prefer simple/stable rule within 0.0005 of max pooled_eval
    cand_eval_lookup = {r["rule"]: r for r in eval_rows}
    eligible = [
        r for r in eval_rows
        if r["rule"] in boot_lookup
        and r["rule"] not in ("inv_freq_priors22_25", "ca_2024_tune_only", "ca_2025_tune_only")
        and r["d_eval24"] > 0 and r["d_eval25"] > 0
        and boot_lookup[r["rule"]]["p_eval24"] >= 0.95
        and boot_lookup[r["rule"]]["p_eval25"] >= 0.95
    ]
    if eligible:
        max_pooled = max(r["pooled_eval"] for r in eligible)
        simplicity_order = [
            f"inv_freq_a{best_alpha_joint:.2f}",
            "shrunk_50_round01",
            "ca_joint_round01",
            "shrunk_50_exp002_ca",
            "ca_joint_reg",
            "ca_joint_tune",
        ]
        chosen_rule_name = max(eligible, key=lambda r: r["pooled_eval"])["rule"]
        for s_name in simplicity_order:
            if s_name in {r["rule"] for r in eligible}:
                if cand_eval_lookup[s_name]["pooled_eval"] >= max_pooled - 0.0005:
                    chosen_rule_name = s_name
                    break
    else:
        chosen_rule_name = "frozen_exp002_a0.60"
    chosen_weights = candidates[chosen_rule_name]

    print(f"\nStrongest supported rule (with cross-season bootstrap & simplicity preference): {chosen_rule_name}")
    print("Multipliers:", {c: round(float(chosen_weights[i]), 6) for i, c in enumerate(classes)})

    # Per-class F1 & predicted distribution comparison on Eval24 and Eval25
    summary_splits = {}
    for split_label, y_s, p_s in [
        ("2024_eval", y24[eval24_mask], p24[eval24_mask]),
        ("2025_eval", y25[eval25_mask], p25[eval25_mask]),
        ("2024_full", y24, p24),
        ("2025_full", y25, p25),
    ]:
        summary_splits[split_label] = {}
        act_pcts = (pd.Series(y_s).value_counts(normalize=True).reindex(classes, fill_value=0) * 100.0).round(4).to_dict()
        summary_splits[split_label]["actual_pcts"] = {c: float(act_pcts[c]) for c in classes}
        for rname in ["frozen_exp002_a0.60", "shrunk_50_round01", "shrunk_50_exp002_ca", "ca_joint_round01", "ca_joint_tune"]:
            summary_splits[split_label][rname] = summarize_split(y_s, p_s, candidates[rname], classes)

    print("\n=== 8. Per-Class F1 & Predicted % on Held-Out Eval Splits ===")
    for split_label in ["2024_eval", "2025_eval"]:
        print(f"\n--- {split_label} ---")
        rows = []
        for c in classes:
            row = {"class": c, "actual_%": summary_splits[split_label]["actual_pcts"][c]}
            for rname, short in [("frozen_exp002_a0.60", "frz"), ("shrunk_50_round01", "sr1"), ("shrunk_50_exp002_ca", "s50"), ("ca_joint_tune", "ca")]:
                row[f"{short}_f1"] = summary_splits[split_label][rname]["per_class_f1"][c]
                row[f"{short}_%"] = summary_splits[split_label][rname]["predicted_pcts"][c]
            rows.append(row)
        print(pd.DataFrame(rows).round(4).to_string(index=False))

    # Unseen-player subset comparison (2024 vs 2022-2023, 2025 vs 2022-2024)
    unseen_24_any = (
        (~val24_meta["batter_id"].isin(set(tr22_23["batter_id"])))
        | (~val24_meta["non_striker_id"].isin(set(tr22_23["non_striker_id"])))
        | (~val24_meta["bowler_id"].isin(set(tr22_23["bowler_id"])))
    ).to_numpy()
    unseen_25_any = (
        (~val25_meta["batter_id"].isin(set(tr22_24["batter_id"])))
        | (~val25_meta["non_striker_id"].isin(set(tr22_24["non_striker_id"])))
        | (~val25_meta["bowler_id"].isin(set(tr22_24["bowler_id"])))
    ).to_numpy()

    unseen_rows = []
    for sname, mask, y_s, p_s in [
        ("2024_all_seen", ~unseen_24_any, y24, p24),
        ("2024_unseen_any", unseen_24_any, y24, p24),
        ("2025_all_seen", ~unseen_25_any, y25, p25),
        ("2025_unseen_any", unseen_25_any, y25, p25),
    ]:
        f_frz = macro_f1(y_s[mask], predict_with_weights(p_s[mask], mult_frozen, classes), classes)
        f_sr1 = macro_f1(y_s[mask], predict_with_weights(p_s[mask], w_shrunk_round01, classes), classes)
        f_s50 = macro_f1(y_s[mask], predict_with_weights(p_s[mask], w_shrunk_50, classes), classes)
        f_chs = macro_f1(y_s[mask], predict_with_weights(p_s[mask], chosen_weights, classes), classes)
        unseen_rows.append(
            {
                "subset": sname,
                "N": int(mask.sum()),
                "frozen_f1": f_frz,
                "shrunk_r01_f1": f_sr1,
                "shrunk_50_f1": f_s50,
                "chosen_f1": f_chs,
                "delta_chosen": f_chs - f_frz,
            }
        )
    print("\n=== 9. Seen vs Unseen-Player Subsets ===")
    print(pd.DataFrame(unseen_rows).round(6).to_string(index=False))

    # Save artifacts
    rule_payload = {
        "experiment": "EXP011",
        "source_model": "SUB002_ensemble_70_EXP005_20_LR_NL_10_NN",
        "rule_name": chosen_rule_name,
        "classes": classes,
        "multipliers": {c: round(float(chosen_weights[i]), 6) for i, c in enumerate(classes)},
        "frozen_exp002_multipliers": {c: float(mult_frozen[i]) for i, c in enumerate(classes)},
        "rule_formula": "argmax_c (multipliers[c] * prob[c])",
        "beats_frozen_exp002_both_heldout": bool(
            cand_eval_lookup[chosen_rule_name]["d_eval24"] > 0 and cand_eval_lookup[chosen_rule_name]["d_eval25"] > 0
        ),
        "success_criterion_plus_0003_met": bool(
            cand_eval_lookup[chosen_rule_name]["d_eval24"] >= 0.003
            and cand_eval_lookup[chosen_rule_name]["d_eval25"] >= 0.003
        ),
    }
    (EXP011_DIR / "decision_rule.json").write_text(json.dumps(rule_payload, indent=2), encoding="utf-8")

    metrics_payload = {
        "experiment": "EXP011",
        "seed": SEED,
        "classes": classes,
        "baseline_verification": {
            "2024_argmax_f1": f1_24_arg,
            "2024_frozen_exp002_f1": f1_24_frz,
            "2024_logloss": ll_24,
            "2025_argmax_f1": f1_25_arg,
            "2025_frozen_exp002_f1": f1_25_frz,
            "2025_logloss": ll_25,
        },
        "splits": {
            "2024_tune_matches": int(len(tune24_matches)),
            "2024_eval_matches": int(len(eval24_matches)),
            "2024_tune_rows": int(tune24_mask.sum()),
            "2024_eval_rows": int(eval24_mask.sum()),
            "2025_tune_matches": int(df25_exp002.loc[tune25_mask, "match_id"].nunique()),
            "2025_eval_matches": int(df25_exp002.loc[eval25_mask, "match_id"].nunique()),
            "2025_tune_rows": int(tune25_mask.sum()),
            "2025_eval_rows": int(eval25_mask.sum()),
        },
        "inverse_freq_sweep": inv_rows,
        "best_alpha_tune24": best_alpha_t24,
        "best_alpha_tune25": best_alpha_t25,
        "best_alpha_joint_tune": best_alpha_joint,
        "ca_inits": {"tune24": init_24, "tune25": init_25, "joint": init_joint, "joint_reg": init_reg},
        "candidate_multipliers": {
            name: {c: round(float(w[i]), 6) for i, c in enumerate(classes)}
            for name, w in candidates.items()
        },
        "eval_comparison": eval_rows,
        "five_fold_cv_stability_tune": cv_summary,
        "bootstrap_vs_frozen_exp002": boot_rows,
        "chosen_rule": rule_payload,
        "split_summaries": summary_splits,
        "unseen_subsets": unseen_rows,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (EXP011_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\nSaved EXP011 artifacts to {EXP011_DIR} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
