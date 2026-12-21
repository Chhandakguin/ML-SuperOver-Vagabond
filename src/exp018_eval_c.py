"""EXP018 Experiment C: Controlled combination & blend evaluation (no redundant CTR2 retraining)."""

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

from src.exp018_run import evaluate_probs, load_eval_context, macro_f1
from src.features import load_reference_tables
from src.train_exp005 import paired_match_bootstrap_ci

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP001_DIR = ROOT / "artifacts" / "exp001"
EXP003_DIR = ROOT / "artifacts" / "exp003"
EXP018_DIR = ROOT / "artifacts" / "exp018"
SAMPLE_SEEDS = list(range(20))


def twenty_seed_f1(
    match_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]
) -> dict[str, float]:
    df_tmp = pd.DataFrame({"match_id": match_ids, "y_true": y_true, "y_pred": y_pred})
    scores = []
    for s in SAMPLE_SEEDS:
        sub = df_tmp.groupby("match_id", sort=False).sample(n=1, random_state=s)
        scores.append(macro_f1(sub["y_true"].to_numpy(), sub["y_pred"].to_numpy(), classes))
    return {"mean": float(np.mean(scores)), "std": float(np.std(scores, ddof=1))}


def main() -> None:
    t0 = time.perf_counter()
    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    raw_test = pd.read_csv(DATA_DIR / "test.csv")
    players, venues = load_reference_tables(DATA_DIR)
    ctx = load_eval_context(raw_train, raw_test, players, venues)

    classes: list[str] = ctx["classes"]  # type: ignore[assignment]
    pcols: list[str] = ctx["pcols"]  # type: ignore[assignment]
    val_df: pd.DataFrame = ctx["val_df"]  # type: ignore[assignment]
    y_va: np.ndarray = ctx["y_va"]  # type: ignore[assignment]
    m_va: np.ndarray = ctx["m_va"]  # type: ignore[assignment]
    m002: np.ndarray = ctx["m002"]  # type: ignore[assignment]
    m011: np.ndarray = ctx["m011"]  # type: ignore[assignment]
    p5: np.ndarray = ctx["p5"]  # type: ignore[assignment]
    p7: np.ndarray = ctx["p7"]  # type: ignore[assignment]
    p8: np.ndarray = ctx["p8"]  # type: ignore[assignment]
    p_sub002: np.ndarray = ctx["p_sub002"]  # type: ignore[assignment]

    df1 = pd.read_csv(EXP001_DIR / "val_probs.csv")
    df3 = pd.read_csv(EXP003_DIR / "val_probs.csv")
    dfa = pd.read_csv(EXP018_DIR / "exp_a_ctr2" / "val_probs.csv")
    dfb = pd.read_csv(EXP018_DIR / "exp_b_oof_cond" / "val_probs.csv")
    for dfx in (df1, df3, dfa, dfb):
        assert (dfx["id"].to_numpy() == val_df["id"].to_numpy()).all()

    p1 = df1[pcols].to_numpy(dtype=np.float64, copy=True)
    p1 = p1 / p1.sum(axis=1, keepdims=True)
    p3 = df3[pcols].to_numpy(dtype=np.float64, copy=True)
    p3 = p3 / p3.sum(axis=1, keepdims=True)
    pa = dfa[pcols].to_numpy(dtype=np.float64, copy=True)
    pa = pa / pa.sum(axis=1, keepdims=True)
    pb = dfb[pcols].to_numpy(dtype=np.float64, copy=True)
    pb = pb / pb.sum(axis=1, keepdims=True)

    p_cb_50_50 = 0.50 * p5 + 0.50 * pb
    p_cb_4way = 0.25 * (p1 + p3 + p5 + pb)
    p_c1 = 0.70 * pb + 0.20 * p7 + 0.10 * p8
    p_c2 = 0.35 * p5 + 0.35 * pb + 0.20 * p7 + 0.10 * p8
    p_c3 = 0.70 * p_cb_4way + 0.20 * p7 + 0.10 * p8
    p_ens0135 = (p1 + p3 + p5) / 3.0
    p_exp006_sub = 0.70 * p_ens0135 + 0.20 * p7 + 0.10 * p8

    candidates = [
        ("EXP005_Control", p5),
        ("EXP_A_CTR2", pa),
        ("EXP_B_OOF_COND", pb),
        ("C0_CB_50_EXP005_50_B", p_cb_50_50),
        ("SUB002_Ctrl (70_05+20_LR+10_NN)", p_sub002),
        ("EXP6_Ctrl (70_0135+20_LR+10_NN)", p_exp006_sub),
        ("C1_Blend (70_B+20_LR+10_NN)", p_c1),
        ("C2_Blend (35_05+35_B+20_LR+10_NN)", p_c2),
        ("C3_Blend (70_0135B+20_LR+10_NN)", p_c3),
    ]

    sub002_pred_002 = np.array([classes[i] for i in np.argmax(p_sub002 * m002[None, :], axis=1)])
    sub002_pred_011 = np.array([classes[i] for i in np.argmax(p_sub002 * m011[None, :], axis=1)])

    summary_rows = []
    full_details = {}
    for name, pr in candidates:
        res = evaluate_probs(name, pr, ctx)
        pr_n = pr / pr.sum(axis=1, keepdims=True)
        pred_002 = np.array([classes[i] for i in np.argmax(pr_n * m002[None, :], axis=1)])
        pred_011 = np.array([classes[i] for i in np.argmax(pr_n * m011[None, :], axis=1)])
        boot_sub_002 = paired_match_bootstrap_ci(m_va, y_va, sub002_pred_002, pred_002, classes)
        boot_sub_011 = paired_match_bootstrap_ci(m_va, y_va, sub002_pred_011, pred_011, classes)
        ts_002 = twenty_seed_f1(m_va, y_va, pred_002, classes)
        ts_011 = twenty_seed_f1(m_va, y_va, pred_011, classes)

        res["boot_vs_sub002"] = {"exp002": boot_sub_002, "exp011": boot_sub_011}
        res["twenty_seed"] = {"exp002": ts_002, "exp011": ts_011}
        full_details[name] = res

        summary_rows.append({
            "Candidate": name,
            "LogLoss": res["full_logloss"],
            "testW_LL": res["test_weighted_logloss"],
            "Argmax_F1": res["argmax_f1"],
            "EXP002_F1": res["exp002_f1"],
            "Eval_002_F1": res["exp002_eval_f1"],
            "testW_002_F1": res["exp002_test_w_f1"],
            "20s_002": ts_002["mean"],
            "EXP011_F1": res["exp011_f1"],
            "testW_011_F1": res["exp011_test_w_f1"],
            "20s_011": ts_011["mean"],
            "d002_vs_SUB2": boot_sub_002["observed_delta"],
            "d011_vs_SUB2": boot_sub_011["observed_delta"],
            "P_gt_SUB2_011": boot_sub_011["prob_positive"],
        })

    df_sum = pd.DataFrame(summary_rows)
    with pd.option_context("display.max_columns", 20, "display.width", 220):
        print("\n=== EXP018 Comprehensive Candidate Comparison (2025 Validation) ===")
        print(df_sum.round(6).to_string(index=False))

    # Print unseen & per-class summary for top candidates vs EXP005 and SUB002
    print("\n=== Unseen-Any-Player Subset (N=22,376) ===")
    for name, _ in candidates:
        u = full_details[name]["unseen"]["unseen_any"]
        print(f"  {name:36s}: LL={u['logloss']:.6f} | EXP002_F1={u['exp002_f1']:.6f}")

    (EXP018_DIR / "summary.json").write_text(
        json.dumps({"table": summary_rows, "details": full_details}, indent=2), encoding="utf-8"
    )
    print(f"\nSaved artifacts/exp018/summary.json in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
