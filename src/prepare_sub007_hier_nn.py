"""SUB007: Refit EXP020 HierNN_135 on full 2022-2025 data and blend 90% SUB006 + 10% HierNN with Shrunk50Affine."""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exp008_tabular_nn import TabularEmbeddingMLP, encode_categoricals
from src.exp018_features import build_exp018_features
from src.exp019_generative_lr import build_discovered_cricket_signals
from src.exp020_hierarchical import build_node_targets, norm_p, reconstruct_7class_probs
from src.features import EXCLUDE_COLS, OUTCOME_CLASSES, TARGET_COL, build_features, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
SUB002_DIR = ROOT / "artifacts" / "sub002"
SUB006_DIR = ROOT / "artifacts" / "sub006"
SUB007_DIR = ROOT / "artifacts" / "sub007"
FINAL_OPT_DIR = ROOT / "artifacts" / "final_opt"
EXP020_METRICS = ROOT / "artifacts" / "exp020" / "metrics.json"

SEED = 42
TRAIN_SEASONS = [2022, 2023, 2024, 2025]
TEST_SEASON = 2026

# Exact validated best_ep counts from EXP020_HierNN_135
NODE_SPECS = [
    ("l1", 3, (192, 96), 6, SEED + 1),
    ("l2", 2, (128, 64), 6, SEED + 2),
    ("l3a", 2, (128, 64), 6, SEED + 3),
    ("l3b", 3, (192, 96), 4, SEED + 4),
]


def train_fixed_epoch_nn(
    name: str,
    X_tr_num: np.ndarray,
    X_tr_cat: np.ndarray,
    y_tr_all: np.ndarray,
    m_tr: np.ndarray,
    X_te_num: np.ndarray,
    X_te_cat: np.ndarray,
    emb_specs: list[tuple[int, int]],
    n_classes: int,
    hidden_dims: tuple[int, int],
    epochs: int,
    seed: int,
    ckpt_path: Path,
) -> np.ndarray:
    t0 = time.perf_counter()
    xn_tr = X_tr_num[m_tr]
    xc_tr = X_tr_cat[m_tr]
    yt = y_tr_all[m_tr]

    mlp = TabularEmbeddingMLP(
        num_dim=X_tr_num.shape[1],
        emb_specs=emb_specs,
        hidden_dims=hidden_dims,
        dropouts=(0.25, 0.20),
        n_classes=n_classes,
        seed=seed,
    )
    n_tr = len(xn_tr)
    batch_size = 1024
    last_loss = 0.0
    for ep in range(1, epochs + 1):
        perm = mlp.rng.permutation(n_tr)
        losses = []
        for s in range(0, n_tr, batch_size):
            b = perm[s : min(s + batch_size, n_tr)]
            _, cache = mlp.forward(xn_tr[b], xc_tr[b], training=True, unk_mask_prob=0.05)
            losses.append(mlp.backward_and_step(yt[b], cache, lr=1e-3, weight_decay=1e-4))
        last_loss = float(np.mean(losses))

    np.savez(ckpt_path, **mlp.params)
    p_te = mlp.predict_proba(X_te_num, X_te_cat, batch_size=4096)
    dt = time.perf_counter() - t0
    print(f"  [Full HierNN {name:3s}] n_tr={n_tr:6d} | epochs={epochs} | last_tr_loss={last_loss:.4f} | {dt:.1f}s")
    return p_te


def main() -> None:
    t0 = time.perf_counter()
    SUB007_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = SUB007_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    assert sorted(train_df["season"].unique().tolist()) == TRAIN_SEASONS
    assert sorted(test_df["season"].unique().tolist()) == [TEST_SEASON]

    classes = list(OUTCOME_CLASSES)
    pcols = [f"prob_{c}" for c in classes]

    # Load existing SUB006 test probabilities & Shrunk50Affine rule
    sub6_probs_df = pd.read_csv(SUB006_DIR / "test_probs_ensemble.csv")
    sub6_sub_df = pd.read_csv(SUB006_DIR / "submission.csv")
    sub2_sub_df = pd.read_csv(SUB002_DIR / "submission.csv")
    assert (sub6_probs_df["id"].to_numpy() == test_df["id"].to_numpy()).all()
    assert (sub6_sub_df["id"].to_numpy() == test_df["id"].to_numpy()).all()
    p_sub6 = norm_p(sub6_probs_df[pcols].to_numpy())

    t1 = json.loads((FINAL_OPT_DIR / "task1_results.json").read_text(encoding="utf-8"))
    shr = next(r for r in t1 if r["name"] == "Shrunk50_EXP011_Affine")
    a_shr = np.array(shr["a"], dtype=np.float64)
    b_shr = np.array(shr["b"], dtype=np.float64)

    # Confirm validated epoch counts against EXP020 metrics.json
    exp20_m = json.loads(EXP020_METRICS.read_text(encoding="utf-8"))
    for name, _, _, ep, _ in NODE_SPECS:
        assert int(exp20_m["info_hnn"][name]["best_ep"]) == ep, f"Epoch mismatch for {name}"

    players, venues = load_reference_tables(DATA_DIR)
    t_f = time.perf_counter()
    X_tr_95, cat_cols = build_features(train_df, players, venues, True, train_df, include_sequence_features=True)
    X_te_95, _ = build_features(test_df, players, venues, True, train_df, include_sequence_features=True)
    X_tr_135, X_te_135, _, oof_audit = build_exp018_features(train_df, test_df, players, venues, n_folds=5, seed=SEED)
    assert X_te_135 is not None
    assert not (set(EXCLUDE_COLS) & set(X_tr_135.columns))

    sig_num_tr, _ = build_discovered_cricket_signals(X_tr_95, train_df)
    sig_num_te, _ = build_discovered_cricket_signals(X_te_95, test_df)

    num_cols_135 = [c for c in X_tr_135.columns if c not in cat_cols]
    nn_num_tr_df = pd.concat([X_tr_135[num_cols_135], sig_num_tr], axis=1)
    nn_num_te_df = pd.concat([X_te_135[num_cols_135], sig_num_te], axis=1)
    assert list(nn_num_tr_df.columns) == list(nn_num_te_df.columns)

    imp = SimpleImputer(strategy="median", add_indicator=True)
    scaler = StandardScaler()
    X_tr_num = scaler.fit_transform(imp.fit_transform(nn_num_tr_df)).astype(np.float32)
    X_te_num = scaler.transform(imp.transform(nn_num_te_df)).astype(np.float32)
    X_tr_cat, X_te_cat, emb_specs = encode_categoricals(X_tr_135, X_te_135, cat_cols)

    # Save preprocessing pipeline for full checkpoint reproducibility
    with open(ckpt_dir / "preproc.pkl", "wb") as f:
        pickle.dump(
            {
                "imputer": imp,
                "scaler": scaler,
                "cat_cols": cat_cols,
                "num_cols": list(nn_num_tr_df.columns),
                "emb_specs": emb_specs,
            },
            f,
        )

    feat_s = time.perf_counter() - t_f
    print(f"Features built in {feat_s:.2f}s | X_tr_num={X_tr_num.shape}, X_te_num={X_te_num.shape}")

    y_tr_str = train_df[TARGET_COL].to_numpy()
    tr_nodes = build_node_targets(y_tr_str)
    preds_te = {}
    t_fit = time.perf_counter()
    for name, n_cls, hid, ep, sd in NODE_SPECS:
        m_tr, yt = tr_nodes[name]
        preds_te[name] = train_fixed_epoch_nn(
            name,
            X_tr_num,
            X_tr_cat,
            yt,
            m_tr,
            X_te_num,
            X_te_cat,
            emb_specs,
            n_cls,
            hid,
            ep,
            sd,
            ckpt_dir / f"hier_nn_{name}.npz",
        )
    fit_s = time.perf_counter() - t_fit

    p_hier_nn = reconstruct_7class_probs(preds_te["l1"], preds_te["l2"], preds_te["l3a"], preds_te["l3b"], classes)
    assert np.all(np.isfinite(p_hier_nn))
    assert np.all((p_hier_nn >= 0.0) & (p_hier_nn <= 1.0))
    assert np.allclose(p_hier_nn.sum(axis=1), 1.0, atol=1e-10)

    # Save standalone HierNN test probabilities
    hnn_df = pd.DataFrame(p_hier_nn, columns=pcols)
    hnn_df.insert(0, "id", test_df["id"].values)
    hnn_df.to_csv(SUB007_DIR / "test_probs_hier_nn.csv", index=False)

    # Blend 90% SUB006 + 10% HierNN_135 and apply unchanged Shrunk50Affine
    p_sub7 = norm_p(0.90 * p_sub6 + 0.10 * p_hier_nn)
    assert np.all(np.isfinite(p_sub7))
    assert np.allclose(p_sub7.sum(axis=1), 1.0, atol=1e-10)

    preds = np.array([classes[i] for i in np.argmax(p_sub7 * a_shr[None, :] - b_shr[None, :], axis=1)])
    sub_df = pd.DataFrame({"id": test_df["id"].values, "label": preds})

    # Integrity checks
    assert len(sub_df) == 30000
    assert list(sub_df.columns) == list(sample_sub.columns)
    assert (sub_df["id"].to_numpy() == test_df["id"].to_numpy()).all()
    assert (sub_df["id"].to_numpy() == sample_sub["id"].to_numpy()).all()
    assert sub_df["id"].nunique() == 30000
    assert not sub_df.isna().any().any()
    assert set(sub_df["label"].unique()).issubset(set(classes))

    sub_df.to_csv(SUB007_DIR / "submission.csv", index=False)
    ens_df = pd.DataFrame(p_sub7, columns=pcols)
    ens_df.insert(0, "id", test_df["id"].values)
    ens_df["pred_label"] = preds
    ens_df.to_csv(SUB007_DIR / "test_probs_ensemble.csv", index=False)

    dis_sub6 = float((sub6_sub_df["label"].to_numpy() != preds).mean() * 100.0)
    dis_sub2 = float((sub2_sub_df["label"].to_numpy() != preds).mean() * 100.0)

    meta = {
        "candidate": "SUB007_90_SUB006_10_HierNN_135_Shrunk50Affine",
        "train_seasons": TRAIN_SEASONS,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "classes": classes,
        "node_specs": [
            {"node": n, "n_classes": k, "hidden_dims": list(h), "epochs": ep, "seed": sd}
            for n, k, h, ep, sd in NODE_SPECS
        ],
        "blend_weights": {"SUB006": 0.90, "EXP020_HierNN_135": 0.10},
        "decision_rule": "Shrunk50_EXP011_Affine",
        "a": [round(float(x), 6) for x in a_shr],
        "b": [round(float(x), 6) for x in b_shr],
        "prob_checks": {
            "hier_nn_sum_min": float(p_hier_nn.sum(axis=1).min()),
            "hier_nn_sum_max": float(p_hier_nn.sum(axis=1).max()),
            "sub007_sum_min": float(p_sub7.sum(axis=1).min()),
            "sub007_sum_max": float(p_sub7.sum(axis=1).max()),
        },
        "verification": {
            "rows": 30000,
            "exact_id_match_test": True,
            "exact_id_match_sample": True,
            "duplicate_ids": 0,
            "nulls": 0,
            "valid_labels": True,
        },
        "disagreement_vs_sub006_pct": round(dis_sub6, 4),
        "disagreement_vs_sub002_pct": round(dis_sub2, 4),
        "class_distribution": {c: int((preds == c).sum()) for c in classes},
        "oof_audit": oof_audit,
        "runtime_seconds": {"feat": round(feat_s, 2), "fit": round(fit_s, 2), "total": round(time.perf_counter() - t0, 2)},
    }
    (SUB007_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"\nSUB007 verified & saved in {meta['runtime_seconds']['total']:.2f}s "
        f"| dis vs SUB006={dis_sub6:.2f}% | dis vs SUB002={dis_sub2:.2f}%"
    )
    print("Class counts:", meta["class_distribution"])


if __name__ == "__main__":
    main()
