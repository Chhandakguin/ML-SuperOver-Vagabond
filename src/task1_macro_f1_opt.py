"""Task 1: Regularized direct Macro-F1 decision optimization (multiplicative + affine argmax(a_c*p_c - b_c)) with cross-season transfer."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exp011_decision_rule import macro_f1_idx, paired_match_bootstrap_ci
from src.exp014_distribution_shift import weighted_macro_f1
from src.exp014_phase3_prototype import estimate_source_to_target_weights
from src.features import OUTCOME_CLASSES, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP005_DIR = ROOT / "artifacts" / "exp005"
EXP006_DIR = ROOT / "artifacts" / "exp006"
EXP007_DIR = ROOT / "artifacts" / "exp007"
EXP008_DIR = ROOT / "artifacts" / "exp008"
EXP010_DIR = ROOT / "artifacts" / "exp010"
EXP011_DIR = ROOT / "artifacts" / "exp011"
EXP018_DIR = ROOT / "artifacts" / "exp018"
OUT_DIR = ROOT / "artifacts" / "final_opt"

SEED = 42


def split_matches(match_ids: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    uniq = np.sort(np.unique(match_ids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    half = len(perm) // 2
    tune_set = set(perm[:half])
    is_tune = np.array([m in tune_set for m in match_ids], dtype=bool)
    return is_tune, ~is_tune


def predict_affine(probs: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    scores = probs * a[None, :] - b[None, :]
    return np.argmax(scores, axis=1)


def dinkelbach_macro_f1_rule(
    probs: np.ndarray,
    y_idx: np.ndarray,
    n_iters: int = 20,
    damp: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-point Bayes-optimal Macro-F1 affine rule: score_c(x) = a_c * p_c(x) - b_c."""
    k = probs.shape[1]
    priors = np.bincount(y_idx, minlength=k).astype(np.float64) / len(y_idx)
    # Initialize with EXP011-like scaling
    a = priors ** (-0.6)
    a = a / a[0]
    b = np.zeros(k, dtype=np.float64)
    for _ in range(n_iters):
        pred = predict_affine(probs, a, b)
        tp = np.zeros(k, dtype=np.float64)
        fp = np.zeros(k, dtype=np.float64)
        fn = np.zeros(k, dtype=np.float64)
        for c in range(k):
            yc = y_idx == c
            pc = pred == c
            tp[c] = np.sum(yc & pc)
            fp[c] = np.sum((~yc) & pc)
            fn[c] = np.sum(yc & (~pc))
        denom = 2.0 * tp + fp + fn
        denom = np.maximum(denom, 1.0)
        f1_c = (2.0 * tp) / denom
        # Bayes optimal utility scaling for Macro-F1: (2 p_c - f1_c) / denom_c
        # Normalize so a[0] == 1.0 and shift so b[0] == 0.0 (equivalent argmax)
        a_new = (2.0 / denom)
        a_new = a_new / a_new[0]
        b_new = (f1_c / denom) / (2.0 / denom[0])
        b_new = b_new - b_new[0]
        a = (1.0 - damp) * a + damp * a_new
        b = (1.0 - damp) * b + damp * b_new
    return a, b


def coord_ascent_affine(
    probs: np.ndarray,
    y_idx: np.ndarray,
    a_init: np.ndarray,
    b_init: np.ndarray,
    a_anchor: np.ndarray,
    reg_a: float = 0.002,
    reg_b: float = 0.05,
    optimize_b: bool = True,
    n_rounds: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast regularized coordinate ascent for argmax(a_c * p_c - b_c) directly maximizing Macro-F1."""
    k = probs.shape[1]
    a = a_init.copy()
    b = b_init.copy()

    def obj(aa: np.ndarray, bb: np.ndarray) -> float:
        f1 = macro_f1_idx(y_idx, predict_affine(probs, aa, bb), k)
        pen = reg_a * float(np.sum((np.log(np.maximum(aa, 0.05) / a_anchor)) ** 2)) + reg_b * float(np.sum(bb ** 2))
        return f1 - pen

    best_val = obj(a, b)
    a_steps = [0.4, 0.2, 0.1, 0.05]
    b_steps = [0.06, 0.03, 0.015, 0.007]

    for rnd in range(n_rounds):
        for c in range(1, k):
            for step in a_steps:
                for direction in (-1.0, 1.0):
                    cand_a = a.copy()
                    cand_a[c] = float(np.clip(a[c] + direction * step, 0.4, 5.5))
                    v = obj(cand_a, b)
                    if v > best_val + 1e-7:
                        best_val = v
                        a = cand_a
        if optimize_b:
            for c in range(1, k):
                for step in b_steps:
                    for direction in (-1.0, 1.0):
                        cand_b = b.copy()
                        cand_b[c] = float(np.clip(b[c] + direction * step, -0.35, 0.35))
                        v = obj(a, cand_b)
                        if v > best_val + 1e-7:
                            best_val = v
                            b = cand_b
    return a, b


def eval_rule(
    name: str,
    probs24: np.ndarray,
    y24_str: np.ndarray,
    y24_idx: np.ndarray,
    m24: np.ndarray,
    w24: np.ndarray,
    probs25: np.ndarray,
    y25_str: np.ndarray,
    y25_idx: np.ndarray,
    m25: np.ndarray,
    w25: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    classes: list[str],
    base25_preds_011: np.ndarray,
    base24_preds_011: np.ndarray,
) -> dict[str, object]:
    p24_idx = predict_affine(probs24, a, b)
    p25_idx = predict_affine(probs25, a, b)
    p24_str = np.array([classes[i] for i in p24_idx])
    p25_str = np.array([classes[i] for i in p25_idx])

    rep25 = classification_report(y25_str, p25_str, labels=classes, output_dict=True, zero_division=0)
    boot25 = paired_match_bootstrap_ci(m25, y25_str, base25_preds_011, p25_str, classes)
    boot24 = paired_match_bootstrap_ci(m24, y24_str, base24_preds_011, p24_str, classes)

    return {
        "name": name,
        "a": [round(float(x), 4) for x in a],
        "b": [round(float(x), 4) for x in b],
        "f1_2024": macro_f1_idx(y24_idx, p24_idx, len(classes)),
        "testW_f1_2024": weighted_macro_f1(y24_str, p24_str, classes, w24),
        "f1_2025": macro_f1_idx(y25_idx, p25_idx, len(classes)),
        "testW_f1_2025": weighted_macro_f1(y25_str, p25_str, classes, w25),
        "acc_2025": float(accuracy_score(y25_str, p25_str)),
        "boot25_vs_011": boot25,
        "boot24_vs_011": boot24,
        "per_class_f1_2025": {c: round(float(rep25[c]["f1-score"]), 4) for c in classes},
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    raw_test = pd.read_csv(DATA_DIR / "test.csv")
    players, venues = load_reference_tables(DATA_DIR)

    v24 = raw_train[raw_train["season"] == 2024].reset_index(drop=True)
    v25 = raw_train[raw_train["season"] == 2025].reset_index(drop=True)

    rule002 = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    rule011 = json.loads((EXP011_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    classes: list[str] = rule002["classes"]
    assert classes == list(OUTCOME_CLASSES)
    m002 = np.array([float(rule002["multipliers"][c]) for c in classes], dtype=np.float64)
    m011 = np.array([float(rule011["multipliers"][c]) for c in classes], dtype=np.float64)
    zeros = np.zeros(len(classes), dtype=np.float64)
    ones = np.ones(len(classes), dtype=np.float64)

    # Load SUB002 probs on 2024 and 2025
    df24 = pd.read_csv(EXP010_DIR / "val24_probs.csv")
    p24_sub = df24[[f"Blend_70_05_20_LR_10_NN_prob_{c}" for c in classes]].to_numpy(dtype=np.float64, copy=True)
    p24_sub = p24_sub / p24_sub.sum(axis=1, keepdims=True)
    assert (df24["id"].to_numpy() == v24["id"].to_numpy()).all()

    pcols = [f"prob_{c}" for c in classes]
    df1 = pd.read_csv(ROOT / "artifacts" / "exp001" / "val_probs.csv")
    df3 = pd.read_csv(ROOT / "artifacts" / "exp003" / "val_probs.csv")
    df5 = pd.read_csv(EXP005_DIR / "val_probs.csv")
    df7 = pd.read_csv(EXP007_DIR / "val_probs_lr.csv")
    df8 = pd.read_csv(EXP008_DIR / "val_probs_nn.csv")
    dfb = pd.read_csv(EXP018_DIR / "exp_b_oof_cond" / "val_probs.csv")
    for d in (df1, df3, df5, df7, df8, dfb):
        assert (d["id"].to_numpy() == v25["id"].to_numpy()).all()

    p1 = df1[pcols].to_numpy(dtype=np.float64, copy=True); p1 /= p1.sum(axis=1, keepdims=True)
    p3 = df3[pcols].to_numpy(dtype=np.float64, copy=True); p3 /= p3.sum(axis=1, keepdims=True)
    p5 = df5[pcols].to_numpy(dtype=np.float64, copy=True); p5 /= p5.sum(axis=1, keepdims=True)
    p7 = df7[[f"lr2_prob_{c}" for c in classes]].to_numpy(dtype=np.float64, copy=True); p7 /= p7.sum(axis=1, keepdims=True)
    p8 = df8[pcols].to_numpy(dtype=np.float64, copy=True); p8 /= p8.sum(axis=1, keepdims=True)
    pb = dfb[pcols].to_numpy(dtype=np.float64, copy=True); pb /= pb.sum(axis=1, keepdims=True)

    p25_sub = 0.70 * p5 + 0.20 * p7 + 0.10 * p8
    p25_sub /= p25_sub.sum(axis=1, keepdims=True)
    p25_exp6 = 0.70 * ((p1 + p3 + p5) / 3.0) + 0.20 * p7 + 0.10 * p8
    p25_exp6 /= p25_exp6.sum(axis=1, keepdims=True)
    p25_c3 = 0.70 * (0.25 * (p1 + p3 + p5 + pb)) + 0.20 * p7 + 0.10 * p8
    p25_c3 /= p25_c3.sum(axis=1, keepdims=True)

    cls_map = {c: i for i, c in enumerate(classes)}
    y24_str = v24["label"].to_numpy()
    y25_str = v25["label"].to_numpy()
    y24_idx = np.array([cls_map[y] for y in y24_str], dtype=np.int32)
    y25_idx = np.array([cls_map[y] for y in y25_str], dtype=np.int32)
    m24 = v24["match_id"].to_numpy()
    m25 = v25["match_id"].to_numpy()

    w24, _, ess24 = estimate_source_to_target_weights(v24, raw_test, players, venues)
    w25, _, ess25 = estimate_source_to_target_weights(v25, raw_test, players, venues)
    print(f"Test weights ready: 2024 ESS={ess24:.1f}%, 2025 ESS={ess25:.1f}%")

    tune24, eval24 = split_matches(m24, seed=SEED)
    tune25, eval25 = split_matches(m25, seed=SEED)

    base24_011 = np.array([classes[i] for i in predict_affine(p24_sub, m011, zeros)])
    base25_011 = np.array([classes[i] for i in predict_affine(p25_sub, m011, zeros)])

    # Fit candidate rules on 2024 -> transfer to 2025, AND reverse (2025 -> 2024)
    a_dk24, b_dk24 = dinkelbach_macro_f1_rule(p24_sub[tune24], y24_idx[tune24])
    a_dk25, b_dk25 = dinkelbach_macro_f1_rule(p25_sub[tune25], y25_idx[tune25])

    a_m24, b_m24 = coord_ascent_affine(p24_sub[tune24], y24_idx[tune24], m011, zeros, m011, reg_a=0.005, reg_b=0.05, optimize_b=False)
    a_m25, b_m25 = coord_ascent_affine(p25_sub[tune25], y25_idx[tune25], m011, zeros, m011, reg_a=0.005, reg_b=0.05, optimize_b=False)

    # Regularized affine (a_c, b_c): mild and strong L2
    a_af24_m, b_af24_m = coord_ascent_affine(p24_sub[tune24], y24_idx[tune24], m011, zeros, m011, reg_a=0.005, reg_b=0.05, optimize_b=True)
    a_af24_s, b_af24_s = coord_ascent_affine(p24_sub[tune24], y24_idx[tune24], m011, zeros, m011, reg_a=0.015, reg_b=0.20, optimize_b=True)
    a_af25_m, b_af25_m = coord_ascent_affine(p25_sub[tune25], y25_idx[tune25], m011, zeros, m011, reg_a=0.005, reg_b=0.05, optimize_b=True)
    a_af25_s, b_af25_s = coord_ascent_affine(p25_sub[tune25], y25_idx[tune25], m011, zeros, m011, reg_a=0.015, reg_b=0.20, optimize_b=True)

    # Symmetric averaged robust affine rule (50% 24-fit + 50% 25-fit, regularized toward EXP011)
    a_sym = 0.5 * (a_af24_s + a_af25_s)
    b_sym = 0.5 * (b_af24_s + b_af25_s)
    a_sym_m = 0.5 * (a_m24 + a_m25)

    # Also test shrunk_50% interpolation from EXP011 toward affine_strong
    a_shr = 0.5 * (m011 + a_sym)
    b_shr = 0.5 * b_sym

    rules = [
        ("Argmax", ones, zeros),
        ("Frozen_EXP002", m002, zeros),
        ("Frozen_EXP011", m011, zeros),
        ("Dinkelbach_24tune", a_dk24, b_dk24),
        ("Dinkelbach_25tune", a_dk25, b_dk25),
        ("Mult_24tune_reg005", a_m24, zeros),
        ("Mult_25tune_reg005", a_m25, zeros),
        ("Affine_24tune_mild", a_af24_m, b_af24_m),
        ("Affine_24tune_strong", a_af24_s, b_af24_s),
        ("Affine_25tune_mild", a_af25_m, b_af25_m),
        ("Affine_25tune_strong", a_af25_s, b_af25_s),
        ("Sym_Mult_24_25", a_sym_m, zeros),
        ("Sym_Affine_24_25_strong", a_sym, b_sym),
        ("Shrunk50_EXP011_Affine", a_shr, b_shr),
    ]

    results = []
    for rname, aa, bb in rules:
        r = eval_rule(
            rname, p24_sub, y24_str, y24_idx, m24, w24, p25_sub, y25_str, y25_idx, m25, w25,
            aa, bb, classes, base25_011, base24_011
        )
        # Also evaluate match-disjoint eval halves for within-season check
        r["eval24_F1"] = macro_f1_idx(y24_idx[eval24], predict_affine(p24_sub[eval24], aa, bb), len(classes))
        r["eval25_F1"] = macro_f1_idx(y25_idx[eval25], predict_affine(p25_sub[eval25], aa, bb), len(classes))
        results.append(r)

    print("\n=== Task 1: Decision Rule Comparison on SUB002 (2024 & 2025) ===")
    tab = pd.DataFrame([{
        "Rule": r["name"],
        "2024_F1": r["f1_2024"],
        "24_eval": r["eval24_F1"],
        "24_testW": r["testW_f1_2024"],
        "2025_F1": r["f1_2025"],
        "25_eval": r["eval25_F1"],
        "25_testW": r["testW_f1_2025"],
        "d25_vs_011": r["boot25_vs_011"]["observed_delta"],
        "P25>011": r["boot25_vs_011"]["prob_positive"],
        "d24_vs_011": r["boot24_vs_011"]["observed_delta"],
    } for r in results])
    print(tab.round(6).to_string(index=False))

    # Apply top rules to EXP6 and C3 on 2025
    print("\n=== Applying Key Rules to 2025 EXP6 and C3_Blend ===")
    for ens_name, p_ens in [("SUB002", p25_sub), ("EXP6", p25_exp6), ("C3_Blend", p25_c3)]:
        rows_e = []
        for rname, aa, bb in [
            ("Frozen_EXP002", m002, zeros),
            ("Frozen_EXP011", m011, zeros),
            ("Affine_24tune_strong", a_af24_s, b_af24_s),
            ("Sym_Affine_24_25_strong", a_sym, b_sym),
            ("Shrunk50_EXP011_Affine", a_shr, b_shr),
        ]:
            pi = predict_affine(p_ens, aa, bb)
            ps = np.array([classes[i] for i in pi])
            rows_e.append({
                "Rule": rname,
                "2025_F1": macro_f1_idx(y25_idx, pi, len(classes)),
                "25_eval_F1": macro_f1_idx(y25_idx[eval25], pi[eval25], len(classes)),
                "25_testW_F1": weighted_macro_f1(y25_str, ps, classes, w25),
            })
        print(f"-- {ens_name} --")
        print(pd.DataFrame(rows_e).round(6).to_string(index=False))

    # Print parameter vectors & per-class deltas for strongest transfer rules
    print("\n=== Rule Parameters & 2025 Per-Class F1 vs EXP011 (on SUB002) ===")
    base_pc = next(r for r in results if r["name"] == "Frozen_EXP011")["per_class_f1_2025"]
    for r in results:
        if r["name"] in ("Frozen_EXP011", "Affine_24tune_strong", "Affine_25tune_strong", "Sym_Affine_24_25_strong", "Shrunk50_EXP011_Affine", "Dinkelbach_24tune"):
            deltas = {c: round(r["per_class_f1_2025"][c] - base_pc[c], 4) for c in classes}
            print(f"{r['name']:24s} | a={r['a']} | b={r['b']} | d_pc={deltas}")

    (OUT_DIR / "task1_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nTask 1 completed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()

