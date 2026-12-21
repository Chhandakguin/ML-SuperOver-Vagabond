"""EXP006: Probability ensemble analysis on EXP001, EXP003, and EXP005 (no retraining)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "ml-super-over-dataset"
EXP001_DIR = ROOT / "artifacts" / "exp001"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP003_DIR = ROOT / "artifacts" / "exp003"
EXP005_DIR = ROOT / "artifacts" / "exp005"
EXP006_DIR = ROOT / "artifacts" / "exp006"

SEED = 42
SAMPLE_SEEDS = list(range(20))
BOOTSTRAP_REPS = 1000


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))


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
        "n_boot": int(n_boot),
        "observed_delta": float(obs_n - obs_b),
        "boot_mean_delta": float(deltas.mean()),
        "boot_std_delta": float(deltas.std(ddof=1)),
        "ci95_low": float(np.percentile(deltas, 2.5)),
        "ci95_high": float(np.percentile(deltas, 97.5)),
        "prob_positive": float((deltas > 0).mean()),
    }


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


def main() -> None:
    t0 = time.perf_counter()
    EXP006_DIR.mkdir(parents=True, exist_ok=True)

    rule = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    classes: list[str] = rule["classes"]
    prob_cols = [f"prob_{c}" for c in classes]
    multipliers = np.array([float(rule["multipliers"][c]) for c in classes], dtype=float)

    df1 = pd.read_csv(EXP001_DIR / "val_probs.csv")
    df3 = pd.read_csv(EXP003_DIR / "val_probs.csv")
    df5 = pd.read_csv(EXP005_DIR / "val_probs.csv")
    df2 = pd.read_csv(EXP002_DIR / "val_adjusted_preds.csv")

    # Verify exact row alignment and class column ordering
    for name, d in [("EXP001", df1), ("EXP003", df3), ("EXP005", df5), ("EXP002", df2)]:
        assert len(d) == len(df1), f"Row count mismatch in {name}"
        assert (d["id"].to_numpy() == df1["id"].to_numpy()).all(), f"ID mismatch in {name}"
        assert (d["match_id"].to_numpy() == df1["match_id"].to_numpy()).all(), f"match_id mismatch in {name}"
        assert (d["label"].to_numpy() == df1["label"].to_numpy()).all(), f"label mismatch in {name}"
    for name, d in [("EXP001", df1), ("EXP003", df3), ("EXP005", df5)]:
        assert all(c in d.columns for c in prob_cols), f"Missing prob cols in {name}"
        p = d[prob_cols].to_numpy(dtype=float)
        assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5), f"Prob sum != 1 in {name}"

    p1 = df1[prob_cols].to_numpy(dtype=float)
    p3 = df3[prob_cols].to_numpy(dtype=float)
    p5 = df5[prob_cols].to_numpy(dtype=float)
    y_val = df1["label"].to_numpy()
    m_full = df1["match_id"].to_numpy()
    eval_mask = (df2["split"] == "eval").to_numpy()
    m_eval = m_full[eval_mask]

    print("=== 1. Alignment & Probability Verification ===")
    print(f"Verified exact alignment across EXP001, EXP003, EXP005, EXP002 ({len(y_val)} rows, 1150 matches)")
    print(f"Verified probability column order: {prob_cols}")

    models = {
        "EXP001": p1,
        "EXP003": p3,
        "EXP005": p5,
        "ENS_01_03": 0.5 * (p1 + p3),
        "ENS_01_05": 0.5 * (p1 + p5),
        "ENS_03_05": 0.5 * (p3 + p5),
        "ENS_01_03_05": (p1 + p3 + p5) / 3.0,
    }

    # Prediction disagreement & complementary class errors across EXP001, EXP003, EXP005
    base_preds_arg = {
        k: np.array([classes[i] for i in np.argmax(models[k], axis=1)])
        for k in ("EXP001", "EXP003", "EXP005")
    }
    base_preds_adj = {
        k: np.array([classes[i] for i in np.argmax(models[k] * multipliers[None, :], axis=1)])
        for k in ("EXP001", "EXP003", "EXP005")
    }

    print("\n=== 2. Pairwise Disagreement & Probability Divergence ===")
    disagree_rows = []
    for a, b in [("EXP001", "EXP003"), ("EXP001", "EXP005"), ("EXP003", "EXP005")]:
        dis_arg = float((base_preds_arg[a] != base_preds_arg[b]).mean() * 100.0)
        dis_adj = float((base_preds_adj[a] != base_preds_adj[b]).mean() * 100.0)
        l1 = float(np.abs(models[a] - models[b]).sum(axis=1).mean())
        # Complementary correctness under frozen EXP002 rule
        a_ok = base_preds_adj[a] == y_val
        b_ok = base_preds_adj[b] == y_val
        only_a = float((a_ok & (~b_ok)).mean() * 100.0)
        only_b = float(((~a_ok) & b_ok).mean() * 100.0)
        disagree_rows.append(
            {
                "pair": f"{a} vs {b}",
                "disagree_argmax_%": dis_arg,
                "disagree_exp002_%": dis_adj,
                "mean_prob_L1": l1,
                "only_A_right_%": only_a,
                "only_B_right_%": only_b,
            }
        )
    print(pd.DataFrame(disagree_rows).round(4).to_string(index=False))

    print("\n=== 3. Complementary Class-Specific Complementary Wins (EXP002 Rule) ===")
    comp_rows = []
    for c in classes:
        cm = y_val == c
        c1 = base_preds_adj["EXP001"] == y_val
        c3 = base_preds_adj["EXP003"] == y_val
        c5 = base_preds_adj["EXP005"] == y_val
        comp_rows.append(
            {
                "class": c,
                "N": int(cm.sum()),
                "all3_ok_%": float((c1[cm] & c3[cm] & c5[cm]).mean() * 100.0),
                "only_01_ok_%": float((c1[cm] & ~c3[cm] & ~c5[cm]).mean() * 100.0),
                "only_03_ok_%": float((~c1[cm] & c3[cm] & ~c5[cm]).mean() * 100.0),
                "only_05_ok_%": float((~c1[cm] & ~c3[cm] & c5[cm]).mean() * 100.0),
                "any_ok_%": float((c1[cm] | c3[cm] | c5[cm]).mean() * 100.0),
            }
        )
    print(pd.DataFrame(comp_rows).round(2).to_string(index=False))

    # Main comparison across all 7 candidates
    print("\n=== 4. Full 2025 & Dev-Eval Comparison (Reused Development Validation) ===")
    summary_rows = []
    preds_adj_all = {}
    preds_arg_all = {}
    per_class_f1_table = {}
    stab_results = {}

    for name, p in models.items():
        pred_arg = np.array([classes[i] for i in np.argmax(p, axis=1)])
        pred_adj = np.array([classes[i] for i in np.argmax(p * multipliers[None, :], axis=1)])
        preds_arg_all[name] = pred_arg
        preds_adj_all[name] = pred_adj

        f1_arg = macro_f1(y_val, pred_arg, classes)
        f1_adj = macro_f1(y_val, pred_adj, classes)
        f1_adj_eval = macro_f1(y_val[eval_mask], pred_adj[eval_mask], classes)
        acc_adj = float(accuracy_score(y_val, pred_adj))
        ll_full = float(log_loss(y_val, p, labels=classes))
        ll_eval = float(log_loss(y_val[eval_mask], p[eval_mask], labels=classes))

        rep = classification_report(y_val, pred_adj, labels=classes, output_dict=True, zero_division=0)
        per_class_f1_table[name] = {c: rep[c]["f1-score"] for c in classes}
        stab_full = twenty_seed_eval(m_full, y_val, pred_adj, classes)
        stab_eval = twenty_seed_eval(m_eval, y_val[eval_mask], pred_adj[eval_mask], classes)
        stab_results[name] = {"full_2025": stab_full, "dev_eval": stab_eval}

        summary_rows.append(
            {
                "candidate": name,
                "argmax_f1": f1_arg,
                "exp002_f1": f1_adj,
                "dev_eval_f1": f1_adj_eval,
                "exp002_acc": acc_adj,
                "full_logloss": ll_full,
                "eval_logloss": ll_eval,
                "20seed_full": stab_full["mean"],
                "20seed_std": stab_full["std"],
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.round(6).to_string(index=False))

    print("\n=== 5. Per-Class F1 Comparison (Full 2025, Frozen EXP002 Rule) ===")
    pcf1_df = pd.DataFrame(per_class_f1_table).T[classes]
    print(pcf1_df.round(4).to_string())

    # Paired match-bootstrap CIs vs EXP001, EXP003, and EXP005
    print("\n=== 6. Paired Match-Level Bootstrap CI (B=1000, Seed 42, Frozen EXP002 Rule) ===")
    boot_rows = []
    for ens_name in ["ENS_01_03", "ENS_01_05", "ENS_03_05", "ENS_01_03_05"]:
        for ref_name in ["EXP001", "EXP003", "EXP005"]:
            b_res = paired_match_bootstrap_ci(
                m_full, y_val, preds_adj_all[ref_name], preds_adj_all[ens_name], classes
            )
            boot_rows.append(
                {
                    "comparison": f"{ens_name} - {ref_name}",
                    "delta_f1": b_res["observed_delta"],
                    "ci95_low": b_res["ci95_low"],
                    "ci95_high": b_res["ci95_high"],
                    "P(>0)": b_res["prob_positive"],
                }
            )
    print(pd.DataFrame(boot_rows).round(6).to_string(index=False))

    # Unseen-player subsets
    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    tr22_24 = raw_train[raw_train["season"] <= 2024]
    val25 = raw_train[raw_train["season"] == 2025].reset_index(drop=True)
    assert (val25["id"].to_numpy() == df1["id"].to_numpy()).all()

    seen_bat = set(tr22_24["batter_id"])
    seen_ns = set(tr22_24["non_striker_id"])
    seen_bowl = set(tr22_24["bowler_id"])
    unseen_bat = ~val25["batter_id"].isin(seen_bat).to_numpy()
    unseen_bowl = ~val25["bowler_id"].isin(seen_bowl).to_numpy()
    unseen_any = (
        (~val25["batter_id"].isin(seen_bat))
        | (~val25["non_striker_id"].isin(seen_ns))
        | (~val25["bowler_id"].isin(seen_bowl))
    ).to_numpy()
    all_seen = ~unseen_any

    unseen_subsets = {
        "full25_all_seen": all_seen,
        "full25_unseen_batter": unseen_bat,
        "full25_unseen_bowler": unseen_bowl,
        "full25_unseen_any_player": unseen_any,
        "dev_eval_unseen_any": eval_mask & unseen_any,
    }
    print("\n=== 7. Unseen-Player Subsets (Macro-F1 under Frozen EXP002 Rule & LogLoss) ===")
    unseen_f1_rows = []
    unseen_ll_rows = []
    for sname, smask in unseen_subsets.items():
        row_f1 = {"subset": sname, "N": int(smask.sum())}
        row_ll = {"subset": sname, "N": int(smask.sum())}
        for name, p in models.items():
            row_f1[name] = macro_f1(y_val[smask], preds_adj_all[name][smask], classes)
            row_ll[name] = float(log_loss(y_val[smask], p[smask], labels=classes))
        unseen_f1_rows.append(row_f1)
        unseen_ll_rows.append(row_ll)
    print("-- Macro-F1 --")
    print(pd.DataFrame(unseen_f1_rows).round(6).to_string(index=False))
    print("-- Log Loss --")
    print(pd.DataFrame(unseen_ll_rows).round(6).to_string(index=False))

    # Save artifacts (metrics.json & ensemble_val_probs.csv for recommended configuration)
    best_by_ll = min(summary_rows, key=lambda r: r["full_logloss"])["candidate"]
    best_by_f1 = max(summary_rows, key=lambda r: r["exp002_f1"])["candidate"]
    print(f"\nBest by Full 2025 LogLoss: {best_by_ll} | Best by Full 2025 Macro-F1 (EXP002 rule): {best_by_f1}")

    out_probs = df1[["id", "match_id", "season", "label"]].copy()
    p_rec = models["ENS_01_03_05"]
    for i, c in enumerate(classes):
        out_probs[f"prob_{c}"] = p_rec[:, i]
    out_probs["pred_ens3_argmax"] = preds_arg_all["ENS_01_03_05"]
    out_probs["pred_ens3_exp002"] = preds_adj_all["ENS_01_03_05"]
    out_probs.to_csv(EXP006_DIR / "val_probs_ens_01_03_05.csv", index=False)

    payload = {
        "experiment": "EXP006",
        "seed": SEED,
        "classes": classes,
        "disagreement": disagree_rows,
        "complementary_class_correctness": comp_rows,
        "summary_comparison": summary_rows,
        "per_class_f1": per_class_f1_table,
        "paired_bootstrap_ci": boot_rows,
        "unseen_player_f1": unseen_f1_rows,
        "unseen_player_logloss": unseen_ll_rows,
        "twenty_seed_stability": stab_results,
        "best_by_logloss": best_by_ll,
        "best_by_exp002_f1": best_by_f1,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (EXP006_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved EXP006 artifacts to {EXP006_DIR} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
