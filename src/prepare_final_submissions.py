"""Prepare verified final submission candidates (SUB005_EXP6 and SUB006_6M_Regime_Affine) and ranked table."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exp011_decision_rule import macro_f1_idx
from src.exp014_distribution_shift import weighted_macro_f1
from src.exp014_phase3_prototype import estimate_source_to_target_weights
from src.features import OUTCOME_CLASSES, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP001_DIR = ROOT / "artifacts" / "exp001"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP003_DIR = ROOT / "artifacts" / "exp003"
EXP003_FULL_DIR = ROOT / "artifacts" / "exp003_full"
EXP005_DIR = ROOT / "artifacts" / "exp005"
EXP007_DIR = ROOT / "artifacts" / "exp007"
EXP008_DIR = ROOT / "artifacts" / "exp008"
EXP011_DIR = ROOT / "artifacts" / "exp011"
EXP018_DIR = ROOT / "artifacts" / "exp018"
EXP018_FULL_DIR = ROOT / "artifacts" / "exp018_full"
SUB001_DIR = ROOT / "artifacts" / "sub001"
SUB002_DIR = ROOT / "artifacts" / "sub002"
SUB003_DIR = ROOT / "artifacts" / "sub003"
SUB004_DIR = ROOT / "artifacts" / "sub004"
SUB005_DIR = ROOT / "artifacts" / "sub005"
SUB006_DIR = ROOT / "artifacts" / "sub006"
FINAL_OPT_DIR = ROOT / "artifacts" / "final_opt"


def normalize_probs(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def verify_and_save(
    out_dir: Path,
    name: str,
    probs: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    test_df: pd.DataFrame,
    sample_sub: pd.DataFrame,
    sub2_df: pd.DataFrame,
    classes: list[str],
    meta_extra: dict[str, object],
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    probs = normalize_probs(probs)
    assert probs.shape == (len(test_df), len(classes))
    assert np.isfinite(probs).all()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-10)

    preds = np.array([classes[i] for i in np.argmax(probs * a[None, :] - b[None, :], axis=1)])
    sub_df = pd.DataFrame({"id": test_df["id"].values, "label": preds})
    assert len(sub_df) == 30000
    assert list(sub_df.columns) == list(sample_sub.columns)
    assert (sub_df["id"].to_numpy() == test_df["id"].to_numpy()).all()
    assert (sub_df["id"].to_numpy() == sample_sub["id"].to_numpy()).all()
    assert sub_df["id"].nunique() == 30000
    assert not sub_df.isna().any().any()
    assert set(sub_df["label"].unique()).issubset(set(classes))

    sub_df.to_csv(out_dir / "submission.csv", index=False)
    prob_df = pd.DataFrame(probs, columns=[f"prob_{c}" for c in classes])
    prob_df.insert(0, "id", test_df["id"].values)
    prob_df["pred_label"] = preds
    prob_df.to_csv(out_dir / "test_probs_ensemble.csv", index=False)

    dis_sub2 = float((sub2_df["label"].to_numpy() != preds).mean() * 100.0)
    meta = {
        "candidate": name,
        "a": [round(float(x), 6) for x in a],
        "b": [round(float(x), 6) for x in b],
        "disagreement_vs_sub002_pct": round(dis_sub2, 4),
        "class_distribution": {c: int((preds == c).sum()) for c in classes},
        **meta_extra,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[{name}] saved & verified | dis vs SUB002={dis_sub2:.2f}% | dist={meta['class_distribution']}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["sub005", "sub006", "rank"], required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    sub2_df = pd.read_csv(SUB002_DIR / "submission.csv")

    rule002 = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    rule011 = json.loads((EXP011_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    t1 = json.loads((FINAL_OPT_DIR / "task1_results.json").read_text(encoding="utf-8"))
    t2 = json.loads((FINAL_OPT_DIR / "task2_results.json").read_text(encoding="utf-8"))

    classes: list[str] = rule011["classes"]
    assert classes == list(OUTCOME_CLASSES)
    m002 = np.array([float(rule002["multipliers"][c]) for c in classes], dtype=np.float64)
    m011 = np.array([float(rule011["multipliers"][c]) for c in classes], dtype=np.float64)
    zeros = np.zeros(len(classes), dtype=np.float64)

    shr_rule = next(r for r in t1 if r["name"] == "Shrunk50_EXP011_Affine")
    a_shr = np.array(shr_rule["a"], dtype=np.float64)
    b_shr = np.array(shr_rule["b"], dtype=np.float64)

    df_s1 = pd.read_csv(SUB001_DIR / "test_probs.csv")
    df_s2_ind = pd.read_csv(SUB002_DIR / "test_probs_individual.csv")
    assert (df_s1["id"].to_numpy() == test_df["id"].to_numpy()).all()
    assert (df_s2_ind["id"].to_numpy() == test_df["id"].to_numpy()).all()

    p1 = normalize_probs(df_s1[[f"prob_{c}" for c in classes]].to_numpy())
    p5 = normalize_probs(df_s2_ind[[f"cb_prob_{c}" for c in classes]].to_numpy())
    plr = normalize_probs(df_s2_ind[[f"lr_prob_{c}" for c in classes]].to_numpy())
    pnn = normalize_probs(df_s2_ind[[f"nn_prob_{c}" for c in classes]].to_numpy())

    seen_bat = set(train_df["batter_id"].unique())
    seen_bwl = set(train_df["bowler_id"].unique())
    seen_ns = set(train_df["non_striker_id"].unique())
    unseen_any = (
        ~test_df["batter_id"].isin(seen_bat)
        | ~test_df["bowler_id"].isin(seen_bwl)
        | ~test_df["non_striker_id"].isin(seen_ns)
    ).to_numpy()

    if args.stage == "sub005":
        df_s3 = pd.read_csv(EXP003_FULL_DIR / "test_probs.csv")
        assert (df_s3["id"].to_numpy() == test_df["id"].to_numpy()).all()
        p3 = normalize_probs(df_s3[[f"prob_{c}" for c in classes]].to_numpy())
        p_exp6 = 0.70 * ((p1 + p3 + p5) / 3.0) + 0.20 * plr + 0.10 * pnn
        verify_and_save(
            SUB005_DIR,
            "SUB005_EXP6_EXP011",
            p_exp6,
            m011,
            zeros,
            test_df,
            sample_sub,
            sub2_df,
            classes,
            {"blend": "0.70*(EXP001+EXP003+EXP005)/3 + 0.20*LR2 + 0.10*NN", "rule": "EXP011"},
        )

    elif args.stage == "sub006":
        df_s3 = pd.read_csv(EXP003_FULL_DIR / "test_probs.csv")
        df_sb = pd.read_csv(EXP018_FULL_DIR / "test_probs.csv")
        assert (df_s3["id"].to_numpy() == test_df["id"].to_numpy()).all()
        assert (df_sb["id"].to_numpy() == test_df["id"].to_numpy()).all()
        p3 = normalize_probs(df_s3[[f"prob_{c}" for c in classes]].to_numpy())
        pb = normalize_probs(df_sb[[f"prob_{c}" for c in classes]].to_numpy())

        ws = np.array(t2["mean_6m_seen"], dtype=np.float64); ws /= ws.sum()
        wu = np.array(t2["mean_6m_unseen"], dtype=np.float64); wu /= wu.sum()
        mlist = [p1, p3, p5, pb, plr, pnn]
        p_6reg = np.empty_like(p5)
        sm = ~unseen_any
        p_6reg[sm] = sum(w * p[sm] for w, p in zip(ws, mlist))
        p_6reg[unseen_any] = sum(w * p[unseen_any] for w, p in zip(wu, mlist))
        p_6reg = normalize_probs(p_6reg)

        verify_and_save(
            SUB006_DIR,
            "SUB006_6M_Regime_Shrunk50Affine",
            p_6reg,
            a_shr,
            b_shr,
            test_df,
            sample_sub,
            sub2_df,
            classes,
            {
                "blend_seen": [round(float(x), 6) for x in ws],
                "blend_unseen": [round(float(x), 6) for x in wu],
                "rule": "Shrunk50_EXP011_Affine",
            },
        )
        # Also save C3 + EXP011 variant in artifacts/sub006_c3/ for clean comparison
        p_c3 = 0.70 * (0.25 * (p1 + p3 + p5 + pb)) + 0.20 * plr + 0.10 * pnn
        verify_and_save(
            ROOT / "artifacts" / "sub006_c3",
            "SUB006B_C3_EXP011",
            p_c3,
            m011,
            zeros,
            test_df,
            sample_sub,
            sub2_df,
            classes,
            {"blend": "0.70*(EXP001+EXP003+EXP005+EXP_B)/4 + 0.20*LR2 + 0.10*NN", "rule": "EXP011"},
        )

    elif args.stage == "rank":
        # Check exact 2025 validation score of 6M_Regime_5FoldOOF + Shrunk50_EXP011_Affine too, then rank all submissions!
        players, venues = load_reference_tables(DATA_DIR)
        v25 = train_df[train_df["season"] == 2025].reset_index(drop=True)
        w25, _, _ = estimate_source_to_target_weights(v25, test_df, players, venues)
        pcols = [f"prob_{c}" for c in classes]
        y25_str = v25["label"].to_numpy()
        cls_map = {c: i for i, c in enumerate(classes)}
        y25_idx = np.array([cls_map[y] for y in y25_str], dtype=np.int32)

        tr24 = train_df[train_df["season"] <= 2024].reset_index(drop=True)
        u25_any = (
            ~v25["batter_id"].isin(set(tr24["batter_id"].unique()))
            | ~v25["bowler_id"].isin(set(tr24["bowler_id"].unique()))
            | ~v25["non_striker_id"].isin(set(tr24["non_striker_id"].unique()))
        ).to_numpy()

        v25_1 = normalize_probs(pd.read_csv(EXP001_DIR / "val_probs.csv")[pcols].to_numpy())
        v25_3 = normalize_probs(pd.read_csv(EXP003_DIR / "val_probs.csv")[pcols].to_numpy())
        v25_5 = normalize_probs(pd.read_csv(EXP005_DIR / "val_probs.csv")[pcols].to_numpy())
        v25_b = normalize_probs(pd.read_csv(EXP018_DIR / "exp_b_oof_cond" / "val_probs.csv")[pcols].to_numpy())
        v25_lr = normalize_probs(pd.read_csv(EXP007_DIR / "val_probs_lr.csv")[[f"lr2_prob_{c}" for c in classes]].to_numpy())
        v25_nn = normalize_probs(pd.read_csv(EXP008_DIR / "val_probs_nn.csv")[pcols].to_numpy())

        ws = np.array(t2["mean_6m_seen"], dtype=np.float64); ws /= ws.sum()
        wu = np.array(t2["mean_6m_unseen"], dtype=np.float64); wu /= wu.sum()
        v25_6reg = np.empty_like(v25_5)
        sm25 = ~u25_any
        v_list = [v25_1, v25_3, v25_5, v25_b, v25_lr, v25_nn]
        v25_6reg[sm25] = sum(w * p[sm25] for w, p in zip(ws, v_list))
        v25_6reg[u25_any] = sum(w * p[u25_any] for w, p in zip(wu, v_list))
        v25_6reg = normalize_probs(v25_6reg)

        pr_idx = np.argmax(v25_6reg * a_shr[None, :] - b_shr[None, :], axis=1)
        pr_str = np.array([classes[i] for i in pr_idx])
        f1_6reg_shr = macro_f1_idx(y25_idx, pr_idx, len(classes))
        tw_6reg_shr = weighted_macro_f1(y25_str, pr_str, classes, w25)
        print(f"6M_Regime + Shrunk50Affine on 2025: F1={f1_6reg_shr:.6f} | testW_F1={tw_6reg_shr:.6f}")

        # Build disagreement & readiness table across prepared submissions
        sub_dirs = [
            ("SUB002 (uploaded ctrl)", SUB002_DIR / "submission.csv", 0.420019, 0.424027),
            ("SUB003 (SUB002 + EXP011)", SUB003_DIR / "submission.csv", 0.422220, 0.427037),
            ("SUB004 (4M_Regime_Sym + EXP011)", SUB004_DIR / "submission.csv", 0.423320, 0.427831),
            ("SUB005 (EXP6 + EXP011)", SUB005_DIR / "submission.csv", 0.423834, 0.428501),
            ("SUB006B (C3 + EXP011)", ROOT / "artifacts" / "sub006_c3" / "submission.csv", 0.424845, 0.428993),
            ("SUB006 (6M_Regime + Shrunk50Affine)", SUB006_DIR / "submission.csv", f1_6reg_shr, tw_6reg_shr),
        ]
        rows = []
        for sname, spath, f25, tw25 in sub_dirs:
            if spath.exists():
                sdf = pd.read_csv(spath)
                dis = float((sdf["label"].to_numpy() != sub2_df["label"].to_numpy()).mean() * 100.0)
                rows.append({
                    "Candidate": sname,
                    "2025_F1": f25,
                    "2025_testW_F1": tw25,
                    "Dis_vs_SUB002%": dis,
                    "Path": str(spath.relative_to(ROOT)),
                    "Ready": True,
                })
        df_rank = pd.DataFrame(rows).sort_values("2025_testW_F1", ascending=False)
        print("\n=== Ranked Ready Submission Candidates ===")
        print(df_rank.round(6).to_string(index=False))
        (FINAL_OPT_DIR / "ranked_candidates.json").write_text(df_rank.to_json(orient="records", indent=2), encoding="utf-8")

    print(f"Done in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()

