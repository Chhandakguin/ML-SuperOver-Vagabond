"""Prepare SUB003: apply saved EXP011 shrunk_50_round01 decision rule to SUB002 test ensemble probabilities (no retraining)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "ml-super-over-dataset"
EXP011_DIR = ROOT / "artifacts" / "exp011"
SUB001_DIR = ROOT / "artifacts" / "sub001"
SUB002_DIR = ROOT / "artifacts" / "sub002"
SUB003_DIR = ROOT / "artifacts" / "sub003"


def main() -> None:
    t0 = time.perf_counter()
    SUB003_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load saved EXP011 shrunk_50_round01 decision rule
    rule = json.loads((EXP011_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    assert rule["rule_name"] == "shrunk_50_round01", f"Unexpected rule: {rule['rule_name']}"
    classes: list[str] = rule["classes"]
    prob_cols = [f"prob_{c}" for c in classes]
    mult_sub003 = np.array([float(rule["multipliers"][c]) for c in classes], dtype=np.float64)
    mult_sub002 = np.array([float(rule["frozen_exp002_multipliers"][c]) for c in classes], dtype=np.float64)

    # 2. Load SUB002 test ensemble probabilities, SUB002/SUB001 submissions, test.csv, sample_submission.csv
    probs_df = pd.read_csv(SUB002_DIR / "test_probs_ensemble.csv")
    sub002_df = pd.read_csv(SUB002_DIR / "submission.csv")
    sub001_df = pd.read_csv(SUB001_DIR / "submission.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv", usecols=["id"])
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

    # 3. Verify class ordering, probability integrity, and exact ID alignment
    actual_prob_cols = [c for c in probs_df.columns if c.startswith("prob_")]
    assert actual_prob_cols == prob_cols, f"Class column order mismatch: {actual_prob_cols} vs {prob_cols}"

    probs = probs_df[prob_cols].to_numpy(dtype=np.float64)
    assert np.isfinite(probs).all(), "Non-finite probabilities found"
    assert (probs >= 0.0).all() and (probs <= 1.0).all(), "Probabilities outside [0, 1]"
    row_sums = probs.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-12), f"Probability row sums out of tolerance: [{row_sums.min()}, {row_sums.max()}]"

    assert len(probs_df) == 30000
    assert (probs_df["id"].to_numpy() == test_df["id"].to_numpy()).all()
    assert (probs_df["id"].to_numpy() == sample_sub["id"].to_numpy()).all()
    assert (probs_df["id"].to_numpy() == sub002_df["id"].to_numpy()).all()
    assert (probs_df["id"].to_numpy() == sub001_df["id"].to_numpy()).all()
    assert probs_df["id"].nunique() == 30000

    # Verify exact reproduction of SUB002 argmax and frozen-EXP002 predictions
    pred_argmax = np.array([classes[i] for i in np.argmax(probs, axis=1)])
    pred_sub002_repro = np.array([classes[i] for i in np.argmax(probs * mult_sub002[None, :], axis=1)])
    assert (pred_argmax == probs_df["pred_argmax"].to_numpy()).all()
    assert (pred_sub002_repro == probs_df["pred_label"].to_numpy()).all()
    assert (pred_sub002_repro == sub002_df["label"].to_numpy()).all()

    # 4. Apply EXP011 shrunk_50_round01 decision rule
    pred_sub003 = np.array([classes[i] for i in np.argmax(probs * mult_sub003[None, :], axis=1)])
    sub003_df = pd.DataFrame({"id": probs_df["id"], "label": pred_sub003})

    # Verify submission format strictly
    assert len(sub003_df) == 30000
    assert list(sub003_df.columns) == list(sample_sub.columns)
    assert (sub003_df["id"].to_numpy() == sample_sub["id"].to_numpy()).all()
    assert (sub003_df["id"].to_numpy() == test_df["id"].to_numpy()).all()
    assert int(sub003_df["id"].duplicated().sum()) == 0
    assert int(sub003_df.isna().sum().sum()) == 0
    assert set(sub003_df["label"].unique()).issubset(set(classes))

    # 5. Save artifacts under artifacts/sub003/
    sub003_path = SUB003_DIR / "submission.csv"
    sub003_df.to_csv(sub003_path, index=False)

    probs_out = probs_df.copy()
    probs_out["pred_label"] = pred_sub003
    probs_out.to_csv(SUB003_DIR / "test_probs_ensemble.csv", index=False)

    # Re-read written CSV to verify line count and schema on disk
    line_count = len(sub003_path.read_text(encoding="utf-8").splitlines())
    assert line_count == 30001, f"Expected 30001 lines, got {line_count}"

    # 6. Class distributions & disagreements
    y_sub002 = sub002_df["label"].to_numpy()
    y_sub001 = sub001_df["label"].to_numpy()
    disagree_vs_002 = int((pred_sub003 != y_sub002).sum())
    disagree_vs_001 = int((pred_sub003 != y_sub001).sum())

    dist_rows = []
    class_dist_payload = {}
    for c in classes:
        c2 = int((y_sub002 == c).sum())
        c3 = int((pred_sub003 == c).sum())
        c1 = int((y_sub001 == c).sum())
        p2 = c2 / 30000.0 * 100.0
        p3 = c3 / 30000.0 * 100.0
        p1 = c1 / 30000.0 * 100.0
        dist_rows.append(
            {
                "class": c,
                "sub002_count": c2,
                "sub002_%": round(p2, 4),
                "sub003_count": c3,
                "sub003_%": round(p3, 4),
                "delta_count": c3 - c2,
                "delta_pp": round(p3 - p2, 4),
                "sub001_%": round(p1, 4),
            }
        )
        class_dist_payload[c] = {
            "sub001_count": c1,
            "sub001_pct": round(p1, 4),
            "sub002_count": c2,
            "sub002_pct": round(p2, 4),
            "sub003_count": c3,
            "sub003_pct": round(p3, 4),
            "delta_count_vs_sub002": c3 - c2,
            "delta_pp_vs_sub002": round(p3 - p2, 4),
        }

    # Transition matrix SUB002 -> SUB003
    trans_ct = pd.crosstab(
        pd.Series(y_sub002, name="SUB002"),
        pd.Series(pred_sub003, name="SUB003"),
    ).reindex(index=classes, columns=classes, fill_value=0)

    top_flips = []
    for c_from in classes:
        for c_to in classes:
            if c_from != c_to and int(trans_ct.loc[c_from, c_to]) > 0:
                top_flips.append((c_from, c_to, int(trans_ct.loc[c_from, c_to])))
    top_flips.sort(key=lambda x: x[2], reverse=True)

    meta = {
        "submission": "SUB003",
        "source_probabilities": "artifacts/sub002/test_probs_ensemble.csv",
        "source_decision_rule": "artifacts/exp011/decision_rule.json",
        "decision_rule": rule["rule_name"],
        "classes": classes,
        "multipliers": rule["multipliers"],
        "verification_checks": {
            "row_count": 30000,
            "csv_line_count": line_count,
            "exact_30000_rows": True,
            "columns_match_sample": True,
            "ids_match_test_exact": True,
            "ids_match_sample_exact": True,
            "ids_match_sub002_exact": True,
            "duplicate_ids": 0,
            "missing_values": 0,
            "all_labels_valid": True,
            "class_order_exact": True,
            "all_probs_finite": True,
            "prob_min_sum": float(row_sums.min()),
            "prob_max_sum": float(row_sums.max()),
            "sub002_reproduction_exact": True,
        },
        "disagreement_vs_sub002": {
            "count": disagree_vs_002,
            "pct": round(disagree_vs_002 / 30000.0 * 100.0, 4),
        },
        "disagreement_vs_sub001": {
            "count": disagree_vs_001,
            "pct": round(disagree_vs_001 / 30000.0 * 100.0, 4),
        },
        "class_distribution": class_dist_payload,
        "top_transitions_sub002_to_sub003": [
            {"from": a, "to": b, "count": n} for a, b, n in top_flips[:10]
        ],
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }
    (SUB003_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("=== SUB003 Verification & Summary ===")
    print(f"Decision rule: {rule['rule_name']} | Multipliers: {rule['multipliers']}")
    print(f"Prob row sums: min={row_sums.min():.15f}, max={row_sums.max():.15f}")
    print(f"Rows: {len(sub003_df)} ({line_count} lines) | Missing: 0 | Duplicates: 0 | ID alignment: EXACT")
    print(f"Disagreement vs SUB002: {disagree_vs_002:,} / 30,000 ({disagree_vs_002 / 300.0:.4f}%)")
    print(f"Disagreement vs SUB001: {disagree_vs_001:,} / 30,000 ({disagree_vs_001 / 300.0:.4f}%)")
    print("\n=== Predicted Class Distribution (SUB002 vs SUB003) ===")
    print(pd.DataFrame(dist_rows).to_string(index=False))
    print("\n=== Transition Matrix (SUB002 rows -> SUB003 cols) ===")
    print(trans_ct.to_string())
    print(f"\nSaved SUB003 artifacts to {SUB003_DIR} in {time.perf_counter() - t0:.3f}s")


if __name__ == "__main__":
    main()
