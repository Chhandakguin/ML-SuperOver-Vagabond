"""SUB009: Apply frozen EXP002 inverse-frequency multipliers to existing SUB006 ensemble probabilities."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import OUTCOME_CLASSES

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP002_DIR = ROOT / "artifacts" / "exp002"
SUB006_DIR = ROOT / "artifacts" / "sub006"
SUB009_DIR = ROOT / "artifacts" / "sub009"
SUB010_DIR = ROOT / "artifacts" / "sub010"


def main() -> None:
    t0 = time.perf_counter()
    SUB009_DIR.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    sub6_probs_df = pd.read_csv(SUB006_DIR / "test_probs_ensemble.csv")
    sub6_sub_df = pd.read_csv(SUB006_DIR / "submission.csv")
    sub10_sub_df = pd.read_csv(SUB010_DIR / "submission.csv")

    rule002 = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    classes: list[str] = rule002["classes"]
    assert classes == list(OUTCOME_CLASSES)
    m002 = np.array([float(rule002["multipliers"][c]) for c in classes], dtype=np.float64)

    n_test = len(test_df)
    assert n_test == 30000
    assert (sub6_probs_df["id"].to_numpy() == test_df["id"].to_numpy()).all()
    assert (sub6_sub_df["id"].to_numpy() == test_df["id"].to_numpy()).all()
    assert (sub10_sub_df["id"].to_numpy() == test_df["id"].to_numpy()).all()
    assert (sample_sub["id"].to_numpy() == test_df["id"].to_numpy()).all()

    probs = sub6_probs_df[[f"prob_{c}" for c in classes]].to_numpy(dtype=np.float64, copy=True)
    assert np.isfinite(probs).all()
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    row_sums = probs.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-6)
    probs = probs / row_sums[:, None]

    preds = np.array([classes[i] for i in np.argmax(probs * m002[None, :], axis=1)])
    sub_df = pd.DataFrame({"id": test_df["id"].values, "label": preds})

    assert len(sub_df) == 30000
    assert list(sub_df.columns) == list(sample_sub.columns)
    assert (sub_df["id"].to_numpy() == test_df["id"].to_numpy()).all()
    assert (sub_df["id"].to_numpy() == sample_sub["id"].to_numpy()).all()
    assert sub_df["id"].nunique() == 30000
    assert not sub_df.isna().any().any()
    assert set(sub_df["label"].unique()).issubset(set(classes))

    sub_df.to_csv(SUB009_DIR / "submission.csv", index=False)

    dis_sub6 = float((sub6_sub_df["label"].to_numpy() != preds).mean() * 100.0)
    dis_sub10 = float((sub10_sub_df["label"].to_numpy() != preds).mean() * 100.0)

    meta = {
        "candidate": "SUB009_SUB006_probs_EXP002_rule",
        "source_probs": "artifacts/sub006/test_probs_ensemble.csv",
        "decision_rule": rule002["rule_name"],
        "classes": classes,
        "multipliers": rule002["multipliers"],
        "prob_checks": {"min_sum": float(row_sums.min()), "max_sum": float(row_sums.max())},
        "verification": {
            "rows": 30000,
            "columns_match_sample": True,
            "ids_match_test_and_sample": True,
            "duplicate_ids": 0,
            "nulls": 0,
            "valid_labels": True,
        },
        "disagreement_pct": {
            "vs_sub006": round(dis_sub6, 4),
            "vs_sub010": round(dis_sub10, 4),
        },
        "class_distribution": {c: int((preds == c).sum()) for c in classes},
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    (SUB009_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"SUB009 verified & saved in {meta['runtime_s']:.3f}s | dis vs SUB006={dis_sub6:.2f}% | dis vs SUB010={dis_sub10:.2f}%")
    print("Class counts:", meta["class_distribution"])


if __name__ == "__main__":
    main()
