"""EXP002: Optimize multiclass decision rule on EXP001 validation probabilities (no retraining)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "ml-super-over-dataset"
EXP001_DIR = ROOT / "artifacts" / "exp001"
EXP002_DIR = ROOT / "artifacts" / "exp002"
SEED = 42
SAMPLE_SEEDS = list(range(20))
INVERSE_FREQ_EXPONENTS = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0)
MULT_GRID = np.round(np.linspace(0.5, 4.0, 36), 2)  # step 0.1, bounded [0.5, 4.0]


def predict_with_weights(probs: np.ndarray, weights: np.ndarray, classes: list[str]) -> np.ndarray:
    """Return class predictions maximizing weights[c] * probs[:, c]."""
    idx = np.argmax(probs * weights[None, :], axis=1)
    return np.array([classes[i] for i in idx])


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))


def coordinate_ascent_multipliers(
    probs: np.ndarray,
    y_true: np.ndarray,
    classes: list[str],
    init_weights: np.ndarray,
    n_passes: int = 3,
) -> tuple[np.ndarray, float]:
    """Deterministic bounded coordinate ascent on per-class multipliers (dot=1.0 fixed)."""
    w = init_weights.astype(float).copy()
    w = w / w[0]
    w = np.clip(w, MULT_GRID[0], MULT_GRID[-1])
    w[0] = 1.0

    best_score = macro_f1(y_true, predict_with_weights(probs, w, classes), classes)
    # Precompute integer labels for fast F1 evaluation
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[y] for y in y_true], dtype=np.int32)
    n_classes = len(classes)

    for _ in range(n_passes):
        improved = False
        for c in range(1, n_classes):
            base_scores = probs * w[None, :]
            # Max over all other classes j != c
            other_max = np.max(np.delete(base_scores, c, axis=1), axis=1)
            other_argmax = np.argmax(np.delete(base_scores, c, axis=1), axis=1)
            # Map back index >= c
            other_argmax = np.where(other_argmax >= c, other_argmax + 1, other_argmax)
            p_c = probs[:, c]

            best_cand_w = w[c]
            best_cand_score = best_score
            for cand in MULT_GRID:
                pred_idx = np.where(cand * p_c > other_max, c, other_argmax)
                # Fast exact Macro-F1 across 7 integer classes
                f1_sum = 0.0
                for k in range(n_classes):
                    tp = int(np.sum((y_idx == k) & (pred_idx == k)))
                    fp = int(np.sum((y_idx != k) & (pred_idx == k)))
                    fn = int(np.sum((y_idx == k) & (pred_idx != k)))
                    denom = 2 * tp + fp + fn
                    if denom > 0:
                        f1_sum += (2.0 * tp) / denom
                score = f1_sum / n_classes
                if score > best_cand_score + 1e-12:
                    best_cand_score = score
                    best_cand_w = float(cand)
            if best_cand_w != w[c]:
                w[c] = best_cand_w
                best_score = best_cand_score
                improved = True
        if not improved:
            break
    return w, best_score


def twenty_seed_eval(
    match_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]
) -> dict[str, object]:
    df_tmp = pd.DataFrame({"match_id": match_ids, "y_true": y_true, "y_pred": y_pred})
    scores = []
    for s in SAMPLE_SEEDS:
        sub = df_tmp.groupby("match_id", sort=False).sample(n=1, random_state=s)
        scores.append(macro_f1(sub["y_true"].to_numpy(), sub["y_pred"].to_numpy(), classes))
    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores, ddof=1)),
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
        "scores": [round(x, 6) for x in scores],
    }


def summarize_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]
) -> dict[str, object]:
    rep = classification_report(
        y_true, y_pred, labels=classes, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    pred_counts = pd.Series(y_pred).value_counts().reindex(classes, fill_value=0)
    pred_pcts = (pred_counts / len(y_pred) * 100.0).round(4)
    return {
        "macro_f1": macro_f1(y_true, y_pred, classes),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "classification_report": rep,
        "confusion_matrix": cm.tolist(),
        "predicted_counts": {k: int(v) for k, v in pred_counts.items()},
        "predicted_pcts": {k: float(v) for k, v in pred_pcts.items()},
    }


def main() -> None:
    t0 = time.perf_counter()
    EXP002_DIR.mkdir(parents=True, exist_ok=True)

    exp001_metrics = json.loads((EXP001_DIR / "metrics.json").read_text(encoding="utf-8"))
    classes: list[str] = exp001_metrics["classes"]
    prob_cols = [f"prob_{c}" for c in classes]

    val_probs_df = pd.read_csv(EXP001_DIR / "val_probs.csv")
    assert all(c in val_probs_df.columns for c in prob_cols), "Missing probability columns"
    assert [c.replace("prob_", "") for c in prob_cols] == classes, "Class column order mismatch"

    probs = val_probs_df[prob_cols].to_numpy(dtype=float)
    row_sums = probs.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-5), "Probabilities do not sum to 1"

    y_val = val_probs_df["label"].to_numpy()
    base_pred_full = predict_with_weights(probs, np.ones(len(classes)), classes)
    base_f1_full = macro_f1(y_val, base_pred_full, classes)
    base_acc_full = float(accuracy_score(y_val, base_pred_full))
    base_ll_full = float(log_loss(y_val, probs, labels=classes))

    assert np.isclose(base_f1_full, exp001_metrics["val_macro_f1"], atol=1e-6)
    assert np.isclose(base_acc_full, exp001_metrics["val_accuracy"], atol=1e-6)
    assert np.isclose(base_ll_full, exp001_metrics["val_multiclass_log_loss"], atol=1e-6)

    print("=== 1. EXP001 Verification (2025 Full, N=64328) ===")
    print(f"Verified probability column order: {prob_cols}")
    print(
        f"Reproduced baseline -> Macro-F1: {base_f1_full:.6f} | "
        f"Accuracy: {base_acc_full:.6f} | LogLoss: {base_ll_full:.6f}"
    )

    # Load train.csv for 2022-2024 priors and unseen-player flags (no retraining)
    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    tr22_24 = raw_train[raw_train["season"] <= 2024]
    val25_meta = raw_train[raw_train["season"] == 2025].reset_index(drop=True)
    assert (val25_meta["id"].to_numpy() == val_probs_df["id"].to_numpy()).all()

    train_priors = tr22_24["label"].value_counts(normalize=True).reindex(classes).to_numpy()

    # Deterministic 50/50 split of 2025 matches into tuning and untouched evaluation
    unique_matches = val_probs_df["match_id"].unique()
    rng = np.random.default_rng(SEED)
    shuffled_matches = rng.permutation(unique_matches)
    n_tune_matches = len(shuffled_matches) // 2
    tune_matches = set(shuffled_matches[:n_tune_matches])
    eval_matches = set(shuffled_matches[n_tune_matches:])
    assert len(tune_matches & eval_matches) == 0

    tune_mask = val_probs_df["match_id"].isin(tune_matches).to_numpy()
    eval_mask = val_probs_df["match_id"].isin(eval_matches).to_numpy()
    assert tune_mask.sum() + eval_mask.sum() == len(val_probs_df)

    probs_tune, y_tune = probs[tune_mask], y_val[tune_mask]
    probs_eval, y_eval = probs[eval_mask], y_val[eval_mask]
    m_eval = val_probs_df.loc[eval_mask, "match_id"].to_numpy()
    m_full = val_probs_df["match_id"].to_numpy()

    print(
        f"\n=== 2. Match-Disjoint 2025 Split ===\n"
        f"Tune: {len(tune_matches)} matches ({tune_mask.sum()} rows) | "
        f"Eval: {len(eval_matches)} matches ({eval_mask.sum()} rows)"
    )

    # Sweep inverse-frequency scaling on TUNE only
    inv_sweep = []
    best_alpha = 0.0
    best_inv_tune_f1 = -1.0
    best_inv_weights = np.ones(len(classes))
    for alpha in INVERSE_FREQ_EXPONENTS:
        w = (train_priors[0] / train_priors) ** alpha
        w = np.clip(w, 0.2, 10.0)
        w[0] = 1.0
        f1_t = macro_f1(y_tune, predict_with_weights(probs_tune, w, classes), classes)
        f1_e = macro_f1(y_eval, predict_with_weights(probs_eval, w, classes), classes)
        inv_sweep.append(
            {
                "alpha": alpha,
                "weights": {c: round(float(w[i]), 4) for i, c in enumerate(classes)},
                "tune_macro_f1": f1_t,
                "eval_macro_f1": f1_e,
            }
        )
        if f1_t > best_inv_tune_f1:
            best_inv_tune_f1 = f1_t
            best_alpha = alpha
            best_inv_weights = w.copy()

    print("\n=== 3. Inverse-Frequency Scaling Sweep (Selected Strictly on Tune) ===")
    print(pd.DataFrame([{k: v for k, v in r.items() if k != "weights"} for r in inv_sweep]).round(6).to_string(index=False))
    print(f"Selected alpha* on tune: {best_alpha} -> weights: { {c: round(float(best_inv_weights[i]), 4) for i, c in enumerate(classes)} }")

    # Bounded coordinate ascent from (a) uniform ones, and (b) best inverse-freq weights (clipped to [0.5, 4.0])
    w_ca_ones, f1_ca_ones_tune = coordinate_ascent_multipliers(
        probs_tune, y_tune, classes, np.ones(len(classes)), n_passes=3
    )
    w_ca_inv, f1_ca_inv_tune = coordinate_ascent_multipliers(
        probs_tune, y_tune, classes, best_inv_weights, n_passes=3
    )
    if f1_ca_inv_tune >= f1_ca_ones_tune:
        w_opt, opt_init_name, opt_tune_f1 = w_ca_inv, f"inv_freq(alpha={best_alpha})", f1_ca_inv_tune
    else:
        w_opt, opt_init_name, opt_tune_f1 = w_ca_ones, "uniform_ones", f1_ca_ones_tune

    print(
        f"\nBounded Coordinate Ascent on Tune (dot=1.0, others in [0.5, 4.0]):\n"
        f"  init=ones -> tune F1={f1_ca_ones_tune:.6f}, w={dict(zip(classes, np.round(w_ca_ones, 2)))}\n"
        f"  init=inv  -> tune F1={f1_ca_inv_tune:.6f}, w={dict(zip(classes, np.round(w_ca_inv, 2)))}\n"
        f"  Selected on tune: init={opt_init_name}"
    )

    # Compare the 3 candidates on untouched EVAL subset
    rules = {
        "baseline_argmax": np.ones(len(classes)),
        f"inv_freq_alpha_{best_alpha}": best_inv_weights,
        "bounded_multipliers": w_opt,
    }

    print("\n=== 4. Untouched Evaluation Subset Results (N={}) ===".format(eval_mask.sum()))
    eval_results = {}
    full_results = {}
    for name, w in rules.items():
        pred_e = predict_with_weights(probs_eval, w, classes)
        pred_f = predict_with_weights(probs, w, classes)
        res_e = summarize_predictions(y_eval, pred_e, classes)
        res_e["weights"] = {c: round(float(w[i]), 4) for i, c in enumerate(classes)}
        res_e["twenty_seed_eval"] = twenty_seed_eval(m_eval, y_eval, pred_e, classes)
        res_f = summarize_predictions(y_val, pred_f, classes)
        res_f["twenty_seed_full_2025"] = twenty_seed_eval(m_full, y_val, pred_f, classes)
        eval_results[name] = res_e
        full_results[name] = res_f
        print(
            f"\n[{name}] Eval Macro-F1={res_e['macro_f1']:.6f} | Acc={res_e['accuracy']:.6f} | "
            f"20-seed Eval Mean={res_e['twenty_seed_eval']['mean']:.6f} (std={res_e['twenty_seed_eval']['std']:.6f}) | "
            f"20-seed Full Mean={res_f['twenty_seed_full_2025']['mean']:.6f} (std={res_f['twenty_seed_full_2025']['std']:.6f})"
        )
        rows = []
        for c in classes:
            cr = res_e["classification_report"][c]
            rows.append(
                {
                    "class": c,
                    "precision": cr["precision"],
                    "recall": cr["recall"],
                    "f1": cr["f1-score"],
                    "support": int(cr["support"]),
                    "pred_count": res_e["predicted_counts"][c],
                    "pred_%": res_e["predicted_pcts"][c],
                }
            )
        print(pd.DataFrame(rows).round(4).to_string(index=False))

    # Choose strongest supported rule on untouched eval
    best_rule_name = max(eval_results.keys(), key=lambda k: eval_results[k]["macro_f1"])
    best_weights = rules[best_rule_name]
    print(f"\nStrongest supported decision rule on untouched eval: {best_rule_name}")

    # Unseen-player subset analysis (2025 players unseen in 2022-2024)
    seen_bat = set(tr22_24["batter_id"])
    seen_ns = set(tr22_24["non_striker_id"])
    seen_bowl = set(tr22_24["bowler_id"])

    unseen_bat = ~val25_meta["batter_id"].isin(seen_bat).to_numpy()
    unseen_bowl = ~val25_meta["bowler_id"].isin(seen_bowl).to_numpy()
    unseen_any = (
        (~val25_meta["batter_id"].isin(seen_bat))
        | (~val25_meta["non_striker_id"].isin(seen_ns))
        | (~val25_meta["bowler_id"].isin(seen_bowl))
    ).to_numpy()
    all_seen = ~unseen_any

    subsets = {
        "eval_all_seen_players": eval_mask & all_seen,
        "eval_unseen_batter": eval_mask & unseen_bat,
        "eval_unseen_bowler": eval_mask & unseen_bowl,
        "eval_unseen_any_player": eval_mask & unseen_any,
        "full25_unseen_any_player": unseen_any,
    }
    print("\n=== 5. Unseen-Player Subsets: Baseline vs Adjusted ===")
    unseen_summary = {}
    pred_base_all = predict_with_weights(probs, np.ones(len(classes)), classes)
    pred_best_all = predict_with_weights(probs, best_weights, classes)
    for sname, smask in subsets.items():
        f1_b = macro_f1(y_val[smask], pred_base_all[smask], classes)
        f1_a = macro_f1(y_val[smask], pred_best_all[smask], classes)
        delta = f1_a - f1_b
        unseen_summary[sname] = {
            "n": int(smask.sum()),
            "baseline_macro_f1": f1_b,
            "adjusted_macro_f1": f1_a,
            "delta": delta,
        }
        print(f"  {sname:26s} (N={smask.sum():5d}): base={f1_b:.6f} -> adj={f1_a:.6f} (delta={delta:+.6f})")

    # Save best decision rule, predictions, and metrics
    rule_payload = {
        "experiment": "EXP002",
        "source_model": "EXP001",
        "rule_name": best_rule_name,
        "classes": classes,
        "multipliers": {c: round(float(best_weights[i]), 6) for i, c in enumerate(classes)},
        "train_priors_2022_2024": {c: float(train_priors[i]) for i, c in enumerate(classes)},
        "rule_formula": "argmax_c (multipliers[c] * prob[c])",
    }
    (EXP002_DIR / "decision_rule.json").write_text(json.dumps(rule_payload, indent=2), encoding="utf-8")

    out_df = val_probs_df.copy()
    out_df["split"] = np.where(tune_mask, "tune", "eval")
    out_df["pred_adjusted"] = pred_best_all
    out_df.to_csv(EXP002_DIR / "val_adjusted_preds.csv", index=False)

    metrics_payload = {
        "experiment": "EXP002",
        "seed": SEED,
        "tune_matches": int(len(tune_matches)),
        "eval_matches": int(len(eval_matches)),
        "tune_rows": int(tune_mask.sum()),
        "eval_rows": int(eval_mask.sum()),
        "exp001_verified": {
            "macro_f1": base_f1_full,
            "accuracy": base_acc_full,
            "log_loss": base_ll_full,
        },
        "inverse_frequency_sweep": inv_sweep,
        "coordinate_ascent_candidates": {
            "init_ones_tune_macro_f1": f1_ca_ones_tune,
            "init_ones_weights": {c: round(float(w_ca_ones[i]), 4) for i, c in enumerate(classes)},
            "init_inv_tune_macro_f1": f1_ca_inv_tune,
            "init_inv_weights": {c: round(float(w_ca_inv[i]), 4) for i, c in enumerate(classes)},
            "selected_init": opt_init_name,
        },
        "eval_results": eval_results,
        "full_2025_results": full_results,
        "best_rule_name": best_rule_name,
        "unseen_player_subsets": unseen_summary,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (EXP002_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\nSaved EXP002 artifacts to {EXP002_DIR} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
