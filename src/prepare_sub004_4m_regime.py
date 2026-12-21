"""Prepare SUB004 immediately from already-saved full-data 2022-2025 probabilities (4M_Regime_Sym + EXP011)."""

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
EXP011_DIR = ROOT / "artifacts" / "exp011"
EXP010_DIR = ROOT / "artifacts" / "exp010"
SUB001_DIR = ROOT / "artifacts" / "sub001"
SUB002_DIR = ROOT / "artifacts" / "sub002"
SUB003_DIR = ROOT / "artifacts" / "sub003"
SUB004_DIR = ROOT / "artifacts" / "sub004"
FINAL_OPT_DIR = ROOT / "artifacts" / "final_opt"


def normalize_probs(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def verify_submission(sub_df: pd.DataFrame, sample_sub: pd.DataFrame, test_df: pd.DataFrame, classes: list[str]) -> None:
    assert len(sub_df) == 30000
    assert list(sub_df.columns) == list(sample_sub.columns)
    assert (sub_df["id"].to_numpy() == test_df["id"].to_numpy()).all()
    assert (sub_df["id"].to_numpy() == sample_sub["id"].to_numpy()).all()
    assert sub_df["id"].nunique() == 30000
    assert not sub_df.isna().any().any()
    assert set(sub_df["label"].unique()).issubset(set(classes))


def main() -> None:
    t0 = time.perf_counter()
    SUB004_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    rule011 = json.loads((EXP011_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    t2 = json.loads((FINAL_OPT_DIR / "task2_results.json").read_text(encoding="utf-8"))
    classes: list[str] = rule011["classes"]
    assert classes == list(OUTCOME_CLASSES)
    m011 = np.array([float(rule011["multipliers"][c]) for c in classes], dtype=np.float64)

    # Symmetric 4-model weights from Task 2: average of 2024 & 2025 regularized regime weights
    w_seen = 0.5 * (np.array(t2["w24_seen"]) + np.array(t2["w25_seen"]))
    w_uns = 0.5 * (np.array(t2["w24_unseen"]) + np.array(t2["w25_unseen"]))
    w_seen = w_seen / w_seen.sum()
    w_uns = w_uns / w_uns.sum()

    # Seen vs unseen_any relative to full training set 2022-2025
    seen_bat = set(train_df["batter_id"].unique())
    seen_bwl = set(train_df["bowler_id"].unique())
    seen_ns = set(train_df["non_striker_id"].unique())
    unseen_any = (
        ~test_df["batter_id"].isin(seen_bat)
        | ~test_df["bowler_id"].isin(seen_bwl)
        | ~test_df["non_striker_id"].isin(seen_ns)
    ).to_numpy()

    # Load already-saved full 2022-2025 test probabilities
    df_s1 = pd.read_csv(SUB001_DIR / "test_probs.csv")
    df_s2_ind = pd.read_csv(SUB002_DIR / "test_probs_individual.csv")
    assert (df_s1["id"].to_numpy() == test_df["id"].to_numpy()).all()
    assert (df_s2_ind["id"].to_numpy() == test_df["id"].to_numpy()).all()

    p1 = normalize_probs(df_s1[[f"prob_{c}" for c in classes]].to_numpy())
    p5 = normalize_probs(df_s2_ind[[f"cb_prob_{c}" for c in classes]].to_numpy())
    plr = normalize_probs(df_s2_ind[[f"lr_prob_{c}" for c in classes]].to_numpy())
    pnn = normalize_probs(df_s2_ind[[f"nn_prob_{c}" for c in classes]].to_numpy())

    p_ens = np.empty_like(p5)
    s_mask = ~unseen_any
    p_ens[s_mask] = w_seen[0]*p1[s_mask] + w_seen[1]*p5[s_mask] + w_seen[2]*plr[s_mask] + w_seen[3]*pnn[s_mask]
    p_ens[unseen_any] = w_uns[0]*p1[unseen_any] + w_uns[1]*p5[unseen_any] + w_uns[2]*plr[unseen_any] + w_uns[3]*pnn[unseen_any]
    p_ens = normalize_probs(p_ens)

    preds = np.array([classes[i] for i in np.argmax(p_ens * m011[None, :], axis=1)])
    sub_df = pd.DataFrame({"id": test_df["id"].values, "label": preds})
    verify_submission(sub_df, sample_sub, test_df, classes)
    sub_df.to_csv(SUB004_DIR / "submission.csv", index=False)

    prob_out = pd.DataFrame(p_ens, columns=[f"prob_{c}" for c in classes])
    prob_out.insert(0, "id", test_df["id"].values)
    prob_out["pred_label"] = preds
    prob_out.to_csv(SUB004_DIR / "test_probs_ensemble.csv", index=False)

    sub2 = pd.read_csv(SUB002_DIR / "submission.csv")
    sub3 = pd.read_csv(SUB003_DIR / "submission.csv")
    dis_s2 = float((sub2["label"].to_numpy() != preds).mean() * 100.0)
    dis_s3 = float((sub3["label"].to_numpy() != preds).mean() * 100.0)

    meta = {
        "candidate": "SUB004_4M_Regime_Sym_EXP011",
        "models_used": ["EXP001 (SUB001)", "EXP005 (SUB002)", "LR_Nonlinear (SUB002)", "EXP008_NN (SUB002)"],
        "weights_seen": [round(float(x), 6) for x in w_seen],
        "weights_unseen_any": [round(float(x), 6) for x in w_uns],
        "unseen_any_test_count": int(unseen_any.sum()),
        "unseen_any_test_pct": round(float(unseen_any.mean() * 100.0), 4),
        "decision_rule": "EXP011_shrunk_50_round01",
        "disagreement_vs_sub002_pct": round(dis_s2, 4),
        "disagreement_vs_sub003_pct": round(dis_s3, 4),
        "class_distribution": {c: int((preds == c).sum()) for c in classes},
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    (SUB004_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"SUB004 verified & saved in {meta['runtime_s']:.2f}s | dis vs SUB002={dis_s2:.2f}% | dis vs SUB003={dis_s3:.2f}%")
    print("Class counts:", meta["class_distribution"])


if __name__ == "__main__":
    main()

