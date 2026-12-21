"""Prepare SUB010: SUB007 probabilities + validated Phase B unseen_any context-dependent Macro-F1 policy."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exp011_decision_rule import macro_f1_idx, paired_match_bootstrap_ci
from src.exp014_distribution_shift import weighted_macro_f1
from src.exp014_phase3_prototype import estimate_source_to_target_weights
from src.exp021_adaptive_policy import apply_context_delta, norm_p, optimize_context_delta_global
from src.features import OUTCOME_CLASSES, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP001_DIR = ROOT / "artifacts" / "exp001"
EXP003_DIR = ROOT / "artifacts" / "exp003"
EXP005_DIR = ROOT / "artifacts" / "exp005"
EXP007_DIR = ROOT / "artifacts" / "exp007"
EXP008_DIR = ROOT / "artifacts" / "exp008"
EXP018_DIR = ROOT / "artifacts" / "exp018"
EXP020_DIR = ROOT / "artifacts" / "exp020"
SUB002_DIR = ROOT / "artifacts" / "sub002"
SUB006_DIR = ROOT / "artifacts" / "sub006"
SUB007_DIR = ROOT / "artifacts" / "sub007"
SUB010_DIR = ROOT / "artifacts" / "sub010"
FINAL_OPT_DIR = ROOT / "artifacts" / "final_opt"

SEED = 42


def main() -> None:
    t0 = time.perf_counter()
    SUB010_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    players, venues = load_reference_tables(DATA_DIR)

    classes = list(OUTCOME_CLASSES)
    pcols = [f"prob_{c}" for c in classes]
    cls_map = {c: i for i, c in enumerate(classes)}

    t1 = json.loads((FINAL_OPT_DIR / "task1_results.json").read_text(encoding="utf-8"))
    t2 = json.loads((FINAL_OPT_DIR / "task2_results.json").read_text(encoding="utf-8"))
    shr = next(r for r in t1 if r["name"] == "Shrunk50_EXP011_Affine")
    a_shr, b_shr = np.array(shr["a"], dtype=np.float64), np.array(shr["b"], dtype=np.float64)

    # Recompute exact 5-fold OOF fold deltas for SUB007 unseen_any on 2025 to inspect stability
    tr24 = train_df[train_df["season"] <= 2024]
    v25 = train_df[train_df["season"] == 2025].reset_index(drop=True)
    y25_str = v25["label"].to_numpy()
    y25_idx = np.array([cls_map[y] for y in y25_str], dtype=np.int32)
    m25 = v25["match_id"].to_numpy()
    u25_any = (
        ~v25["batter_id"].isin(set(tr24["batter_id"].unique()))
        | ~v25["bowler_id"].isin(set(tr24["bowler_id"].unique()))
        | ~v25["non_striker_id"].isin(set(tr24["non_striker_id"].unique()))
    ).to_numpy()

    p25_1 = norm_p(pd.read_csv(EXP001_DIR / "val_probs.csv")[pcols].to_numpy())
    p25_3 = norm_p(pd.read_csv(EXP003_DIR / "val_probs.csv")[pcols].to_numpy())
    p25_5 = norm_p(pd.read_csv(EXP005_DIR / "val_probs.csv")[pcols].to_numpy())
    p25_b = norm_p(pd.read_csv(EXP018_DIR / "exp_b_oof_cond" / "val_probs.csv")[pcols].to_numpy())
    p25_7 = norm_p(pd.read_csv(EXP007_DIR / "val_probs_lr.csv")[[f"lr2_prob_{c}" for c in classes]].to_numpy())
    p25_8 = norm_p(pd.read_csv(EXP008_DIR / "val_probs_nn.csv")[pcols].to_numpy())
    p25_hnn = norm_p(pd.read_csv(EXP020_DIR / "val_probs.csv")[[f"hnn_prob_{c}" for c in classes]].to_numpy())

    ws = np.array(t2["mean_6m_seen"], dtype=np.float64); ws /= ws.sum()
    wu = np.array(t2["mean_6m_unseen"], dtype=np.float64); wu /= wu.sum()
    ml25 = [p25_1, p25_3, p25_5, p25_b, p25_7, p25_8]
    p25_sub6 = np.empty_like(p25_5)
    p25_sub6[~u25_any] = sum(w * p[~u25_any] for w, p in zip(ws, ml25))
    p25_sub6[u25_any] = sum(w * p[u25_any] for w, p in zip(wu, ml25))
    p25_sub6 = norm_p(p25_sub6)
    p25_sub7 = norm_p(0.90 * p25_sub6 + 0.10 * p25_hnn)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_deltas = []
    for tr_i, _ in sgkf.split(v25, y25_idx, m25):
        fold_deltas.append(
            optimize_context_delta_global(p25_sub7[tr_i], y25_idx[tr_i], u25_any[tr_i], a_shr, b_shr, reg_delta=0.015)
        )
    fold_deltas_arr = np.array(fold_deltas)
    mean_delta = fold_deltas_arr.mean(axis=0)
    print("5-fold unseen_any log-multiplier shifts [dot, double, extra, four, single, six, wicket]:")
    for f_i, fd in enumerate(fold_deltas):
        print(f"  fold {f_i}: {np.round(fd, 4)}")
    print(f"  MEAN  : {np.round(mean_delta, 4)} (exp mult={np.round(np.exp(mean_delta), 4)})")

    # Apply to 2026 test using existing SUB007 ensemble probabilities
    sub7_probs_df = pd.read_csv(SUB007_DIR / "test_probs_ensemble.csv")
    sub7_sub_df = pd.read_csv(SUB007_DIR / "submission.csv")
    sub6_sub_df = pd.read_csv(SUB006_DIR / "submission.csv")
    sub2_sub_df = pd.read_csv(SUB002_DIR / "submission.csv")
    assert (sub7_probs_df["id"].to_numpy() == test_df["id"].to_numpy()).all()
    p_te_sub7 = norm_p(sub7_probs_df[pcols].to_numpy())

    u_te_any = (
        ~test_df["batter_id"].isin(set(train_df["batter_id"].unique()))
        | ~test_df["bowler_id"].isin(set(train_df["bowler_id"].unique()))
        | ~test_df["non_striker_id"].isin(set(train_df["non_striker_id"].unique()))
    ).to_numpy()

    pred_te_idx = apply_context_delta(p_te_sub7, u_te_any, a_shr, b_shr, mean_delta)
    preds = np.array([classes[i] for i in pred_te_idx])
    sub_df = pd.DataFrame({"id": test_df["id"].values, "label": preds})

    assert len(sub_df) == 30000
    assert list(sub_df.columns) == list(sample_sub.columns)
    assert (sub_df["id"].to_numpy() == test_df["id"].to_numpy()).all()
    assert (sub_df["id"].to_numpy() == sample_sub["id"].to_numpy()).all()
    assert sub_df["id"].nunique() == 30000
    assert not sub_df.isna().any().any()
    assert set(sub_df["label"].unique()).issubset(set(classes))

    sub_df.to_csv(SUB010_DIR / "submission.csv", index=False)

    dis_sub7 = float((sub7_sub_df["label"].to_numpy() != preds).mean() * 100.0)
    dis_sub6 = float((sub6_sub_df["label"].to_numpy() != preds).mean() * 100.0)
    dis_sub2 = float((sub2_sub_df["label"].to_numpy() != preds).mean() * 100.0)

    meta = {
        "candidate": "SUB010_SUB007_plus_PhaseB_unseen_any_policy",
        "source_probs": "artifacts/sub007/test_probs_ensemble.csv",
        "base_rule": "Shrunk50_EXP011_Affine",
        "unseen_any_test_count": int(u_te_any.sum()),
        "unseen_any_test_pct": round(float(u_te_any.mean() * 100.0), 4),
        "classes": classes,
        "unseen_log_delta": [round(float(x), 6) for x in mean_delta],
        "unseen_mult_factor": [round(float(np.exp(x)), 6) for x in mean_delta],
        "fold_deltas": [[round(float(x), 4) for x in fd] for fd in fold_deltas],
        "disagreement_pct": {
            "vs_sub007": round(dis_sub7, 4),
            "vs_sub006": round(dis_sub6, 4),
            "vs_sub002": round(dis_sub2, 4),
        },
        "class_distribution": {c: int((preds == c).sum()) for c in classes},
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    (SUB010_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSUB010 verified & saved in {meta['runtime_s']:.2f}s | dis vs SUB007={dis_sub7:.2f}% | vs SUB006={dis_sub6:.2f}% | vs SUB002={dis_sub2:.2f}%")
    print("Class counts:", meta["class_distribution"])


if __name__ == "__main__":
    main()
