"""EXP008: Lightweight tabular embedding neural network feasibility study (NumPy CPU)."""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import TARGET_COL, build_features, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP006_DIR = ROOT / "artifacts" / "exp006"
EXP007_DIR = ROOT / "artifacts" / "exp007"
EXP008_DIR = ROOT / "artifacts" / "exp008"

SEED = 42
TRAIN_SEASONS = (2022, 2023, 2024)
VAL_SEASON = 2025
UNK_MASK_PROB = 0.05  # Trains <UNK> (index 0) representation without peeking at val


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))


def embedding_dim_for_col(col: str) -> int:
    if col in ("batter_id", "non_striker_id", "bowler_id"):
        return 16
    if col in ("venue_id", "batting_team", "bowling_team"):
        return 8
    return 4


class TabularEmbeddingMLP:
    """Compact MLP with learned categorical embeddings, LayerNorm, SiLU, Dropout, and AdamW."""

    def __init__(
        self,
        num_dim: int,
        emb_specs: list[tuple[int, int]],
        hidden_dims: tuple[int, int] = (192, 96),
        dropouts: tuple[float, float] = (0.25, 0.20),
        n_classes: int = 7,
        seed: int = SEED,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.num_dim = num_dim
        self.emb_specs = emb_specs
        self.hidden_dims = hidden_dims
        self.dropouts = dropouts
        self.n_classes = n_classes

        self.params: dict[str, np.ndarray] = {}
        total_emb = 0
        for j, (vocab_size, dim) in enumerate(emb_specs):
            self.params[f"emb_{j}"] = self.rng.normal(0.0, 0.05, size=(vocab_size, dim)).astype(np.float32)
            total_emb += dim

        in_dim = num_dim + total_emb
        self.in_dim = in_dim

        dims = [in_dim, hidden_dims[0], hidden_dims[1], n_classes]
        for l_idx in range(3):
            fan_in, fan_out = dims[l_idx], dims[l_idx + 1]
            scale = np.sqrt(2.0 / fan_in) if l_idx < 2 else np.sqrt(1.0 / fan_in)
            self.params[f"W{l_idx+1}"] = self.rng.normal(0.0, scale, size=(fan_in, fan_out)).astype(np.float32)
            self.params[f"b{l_idx+1}"] = np.zeros(fan_out, dtype=np.float32)
            if l_idx < 2:
                self.params[f"ln_g{l_idx+1}"] = np.ones(fan_out, dtype=np.float32)
                self.params[f"ln_b{l_idx+1}"] = np.zeros(fan_out, dtype=np.float32)

        # AdamW state
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step_count = 0

    def param_count(self) -> int:
        return sum(int(v.size) for v in self.params.values())

    @staticmethod
    def _layernorm_fwd(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5):
        mu = x.mean(axis=1, keepdims=True)
        xc = x - mu
        var = np.mean(xc * xc, axis=1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + eps)
        x_hat = xc * inv_std
        out = x_hat * gamma + beta
        return out, (x_hat, inv_std, gamma)

    @staticmethod
    def _layernorm_bwd(dout: np.ndarray, cache):
        x_hat, inv_std, gamma = cache
        dgamma = np.sum(dout * x_hat, axis=0)
        dbeta = np.sum(dout, axis=0)
        dxhat = dout * gamma
        D = dout.shape[1]
        dx = inv_std * (
            dxhat
            - np.mean(dxhat, axis=1, keepdims=True)
            - x_hat * np.mean(dxhat * x_hat, axis=1, keepdims=True)
        )
        return dx, dgamma, dbeta

    @staticmethod
    def _silu_fwd(x: np.ndarray):
        sig = 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
        return x * sig, (x, sig)

    @staticmethod
    def _silu_bwd(dout: np.ndarray, cache):
        x, sig = cache
        grad_silu = sig * (1.0 + x * (1.0 - sig))
        return dout * grad_silu

    def forward(
        self,
        x_num: np.ndarray,
        x_cat: np.ndarray,
        training: bool = False,
        unk_mask_prob: float = 0.0,
    ):
        B = x_num.shape[0]
        cat_used = x_cat
        if training and unk_mask_prob > 0.0:
            mask = self.rng.random(x_cat.shape) < unk_mask_prob
            cat_used = np.where(mask, 0, x_cat)

        parts = [x_num]
        for j in range(len(self.emb_specs)):
            parts.append(self.params[f"emb_{j}"][cat_used[:, j]])
        x_in = np.concatenate(parts, axis=1)

        # Block 1
        z1 = x_in @ self.params["W1"] + self.params["b1"]
        ln1, ln1_c = self._layernorm_fwd(z1, self.params["ln_g1"], self.params["ln_b1"])
        a1, silu1_c = self._silu_fwd(ln1)
        if training and self.dropouts[0] > 0.0:
            keep1 = 1.0 - self.dropouts[0]
            d1 = (self.rng.random(a1.shape) < keep1).astype(np.float32) / keep1
            a1 = a1 * d1
        else:
            d1 = None

        # Block 2
        z2 = a1 @ self.params["W2"] + self.params["b2"]
        ln2, ln2_c = self._layernorm_fwd(z2, self.params["ln_g2"], self.params["ln_b2"])
        a2, silu2_c = self._silu_fwd(ln2)
        if training and self.dropouts[1] > 0.0:
            keep2 = 1.0 - self.dropouts[1]
            d2 = (self.rng.random(a2.shape) < keep2).astype(np.float32) / keep2
            a2 = a2 * d2
        else:
            d2 = None

        logits = a2 @ self.params["W3"] + self.params["b3"]
        logits_shift = logits - logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits_shift)
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)

        cache = (cat_used, x_in, ln1_c, silu1_c, d1, a1, ln2_c, silu2_c, d2, a2, probs)
        return probs, cache

    def backward_and_step(
        self,
        y_idx: np.ndarray,
        cache,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> float:
        (cat_used, x_in, ln1_c, silu1_c, d1, a1, ln2_c, silu2_c, d2, a2, probs) = cache
        B = len(y_idx)
        loss = float(-np.mean(np.log(np.clip(probs[np.arange(B), y_idx], 1e-12, 1.0))))

        grads: dict[str, np.ndarray] = {}
        dlogits = probs.copy()
        dlogits[np.arange(B), y_idx] -= 1.0
        dlogits /= float(B)

        grads["W3"] = a2.T @ dlogits
        grads["b3"] = dlogits.sum(axis=0)
        da2 = dlogits @ self.params["W3"].T

        if d2 is not None:
            da2 = da2 * d2
        dln2 = self._silu_bwd(da2, silu2_c)
        dz2, grads["ln_g2"], grads["ln_b2"] = self._layernorm_bwd(dln2, ln2_c)
        grads["W2"] = a1.T @ dz2
        grads["b2"] = dz2.sum(axis=0)
        da1 = dz2 @ self.params["W2"].T

        if d1 is not None:
            da1 = da1 * d1
        dln1 = self._silu_bwd(da1, silu1_c)
        dz1, grads["ln_g1"], grads["ln_b1"] = self._layernorm_bwd(dln1, ln1_c)
        grads["W1"] = x_in.T @ dz1
        grads["b1"] = dz1.sum(axis=0)
        dx_in = dz1 @ self.params["W1"].T

        # Split embedding gradients cleanly
        offset = self.num_dim
        self.step_count += 1
        t = self.step_count
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - beta1**t
        bc2 = 1.0 - beta2**t

        for j, (vocab_size, dim) in enumerate(self.emb_specs):
            demb = dx_in[:, offset : offset + dim]
            offset += dim
            idx = cat_used[:, j]
            # Sparse-aware AdamW update only on touched rows + decoupled decay on touched rows
            g_emb = np.zeros((vocab_size, dim), dtype=np.float32)
            np.add.at(g_emb, idx, demb)
            # Standard AdamW step on full embedding matrix (tiny: max ~640x16)
            p = self.params[f"emb_{j}"]
            p *= 1.0 - lr * weight_decay
            self.m[f"emb_{j}"] = beta1 * self.m[f"emb_{j}"] + (1.0 - beta1) * g_emb
            self.v[f"emb_{j}"] = beta2 * self.v[f"emb_{j}"] + (1.0 - beta2) * (g_emb * g_emb)
            m_hat = self.m[f"emb_{j}"] / bc1
            v_hat = self.v[f"emb_{j}"] / bc2
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        for k, g in grads.items():
            p = self.params[k]
            if k.startswith("W"):
                p *= 1.0 - lr * weight_decay
            self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        return loss

    def predict_proba(self, x_num: np.ndarray, x_cat: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        n = len(x_num)
        out = np.empty((n, self.n_classes), dtype=np.float64)
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            p, _ = self.forward(x_num[s:e], x_cat[s:e], training=False)
            out[s:e] = p.astype(np.float64)
        # Ensure exact simplex normalization in float64
        out /= out.sum(axis=1, keepdims=True)
        return out


def verify_gradients() -> None:
    """Finite-difference sanity check on backprop (no dropout) before training."""
    rng = np.random.default_rng(123)
    mlp = TabularEmbeddingMLP(num_dim=4, emb_specs=[(5, 3), (4, 2)], hidden_dims=(8, 6), dropouts=(0.0, 0.0), n_classes=7, seed=123)
    # Cast to float64 for precise finite diff
    for k in mlp.params:
        mlp.params[k] = mlp.params[k].astype(np.float64)
    x_num = rng.normal(size=(6, 4))
    x_cat = np.array([[0, 1], [2, 3], [4, 0], [1, 2], [3, 1], [2, 2]], dtype=np.int32)
    y = np.array([0, 3, 6, 1, 4, 2], dtype=np.int32)

    probs, cache = mlp.forward(x_num, x_cat, training=True)
    # Compute analytical grad via backward without stepping by saving copy
    orig = {k: v.copy() for k, v in mlp.params.items()}
    # Check W1[0, 0] and emb_0[2, 1]
    loss0 = float(-np.mean(np.log(probs[np.arange(6), y])))
    # Use a tiny lr and zero wd to inspect step direction? Better: directly compute numerical vs analytical via temporary helper
    (cat_used, x_in, ln1_c, silu1_c, d1, a1, ln2_c, silu2_c, d2, a2, probs_c) = cache
    dlogits = probs_c.copy()
    dlogits[np.arange(6), y] -= 1.0
    dlogits /= 6.0
    da2 = dlogits @ orig["W3"].T
    dln2 = mlp._silu_bwd(da2, silu2_c)
    dz2, _, _ = mlp._layernorm_bwd(dln2, ln2_c)
    da1 = dz2 @ orig["W2"].T
    dln1 = mlp._silu_bwd(da1, silu1_c)
    dz1, _, _ = mlp._layernorm_bwd(dln1, ln1_c)
    dW1_ana = (x_in.T @ dz1)[0, 0]
    dx_in = dz1 @ orig["W1"].T
    demb0_ana = np.zeros_like(orig["emb_0"])
    np.add.at(demb0_ana, cat_used[:, 0], dx_in[:, 4:7])
    demb_ana = demb0_ana[2, 1]

    eps = 1e-6
    mlp.params["W1"][0, 0] = orig["W1"][0, 0] + eps
    p_plus, _ = mlp.forward(x_num, x_cat, training=False)
    l_plus = -np.mean(np.log(p_plus[np.arange(6), y]))
    mlp.params["W1"][0, 0] = orig["W1"][0, 0] - eps
    p_minus, _ = mlp.forward(x_num, x_cat, training=False)
    l_minus = -np.mean(np.log(p_minus[np.arange(6), y]))
    dW1_num = (l_plus - l_minus) / (2 * eps)
    mlp.params["W1"][0, 0] = orig["W1"][0, 0]

    mlp.params["emb_0"][2, 1] = orig["emb_0"][2, 1] + eps
    p_plus, _ = mlp.forward(x_num, x_cat, training=False)
    l_plus = -np.mean(np.log(p_plus[np.arange(6), y]))
    mlp.params["emb_0"][2, 1] = orig["emb_0"][2, 1] - eps
    p_minus, _ = mlp.forward(x_num, x_cat, training=False)
    l_minus = -np.mean(np.log(p_minus[np.arange(6), y]))
    demb_num = (l_plus - l_minus) / (2 * eps)

    assert abs(dW1_ana - dW1_num) < 1e-7, f"W1 grad mismatch: {dW1_ana} vs {dW1_num}"
    assert abs(demb_ana - demb_num) < 1e-7, f"emb grad mismatch: {demb_ana} vs {demb_num}"
    print(f"Gradient check PASSED: dW1 rel_err={abs(dW1_ana-dW1_num):.2e}, demb rel_err={abs(demb_ana-demb_num):.2e}")


def encode_categoricals(
    X_tr: pd.DataFrame, X_va: pd.DataFrame, cat_cols: list[str]
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Map categorical columns to integer IDs with 0 reserved strictly for <UNK>."""
    tr_ids = np.empty((len(X_tr), len(cat_cols)), dtype=np.int32)
    va_ids = np.empty((len(X_va), len(cat_cols)), dtype=np.int32)
    emb_specs: list[tuple[int, int]] = []

    for j, col in enumerate(cat_cols):
        uniq = sorted(X_tr[col].astype(str).unique().tolist())
        mapping = {val: idx + 1 for idx, val in enumerate(uniq)}
        tr_ids[:, j] = X_tr[col].astype(str).map(mapping).fillna(0).astype(np.int32).to_numpy()
        va_ids[:, j] = X_va[col].astype(str).map(mapping).fillna(0).astype(np.int32).to_numpy()
        emb_specs.append((len(uniq) + 1, embedding_dim_for_col(col)))

    return tr_ids, va_ids, emb_specs


def main() -> None:
    t0 = time.perf_counter()
    EXP008_DIR.mkdir(parents=True, exist_ok=True)
    verify_gradients()

    full_train = pd.read_csv(DATA_DIR / "train.csv")
    players, venues = load_reference_tables(DATA_DIR)
    train_df = full_train[full_train["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    val_df = full_train[full_train["season"] == VAL_SEASON].reset_index(drop=True)

    t_feat = time.perf_counter()
    X_train, cat_cols = build_features(
        train_df,
        players,
        venues,
        include_player_history=True,
        history_df=train_df,
        include_sequence_features=True,
    )
    X_val, _ = build_features(
        val_df,
        players,
        venues,
        include_player_history=True,
        history_df=train_df,
        include_sequence_features=True,
    )
    feat_time = time.perf_counter() - t_feat

    rule = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    classes: list[str] = rule["classes"]
    prob_cols = [f"prob_{c}" for c in classes]
    multipliers = np.array([float(rule["multipliers"][c]) for c in classes], dtype=float)
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    y_train_str = train_df[TARGET_COL].to_numpy()
    y_val_str = val_df[TARGET_COL].to_numpy()
    y_train = np.array([cls_to_idx[y] for y in y_train_str], dtype=np.int32)

    # Leakage-safe preprocessing fit strictly on 2022-2024
    num_cols = [c for c in X_train.columns if c not in cat_cols]
    imp = SimpleImputer(strategy="median", add_indicator=True)
    scaler = StandardScaler()
    X_tr_num = scaler.fit_transform(imp.fit_transform(X_train[num_cols])).astype(np.float32)
    X_va_num = scaler.transform(imp.transform(X_val[num_cols])).astype(np.float32)

    X_tr_cat, X_va_cat, emb_specs = encode_categoricals(X_train, X_val, cat_cols)

    # Verify unknown handling on unseen validation players
    for pcol in ("batter_id", "non_striker_id", "bowler_id"):
        j = cat_cols.index(pcol)
        n_unk = int((X_va_cat[:, j] == 0).sum())
        assert n_unk > 0, f"Expected unseen {pcol} mapped to <UNK>=0"
        print(f"  {pcol}: vocab={emb_specs[j][0]} (emb_dim={emb_specs[j][1]}), val <UNK> rows={n_unk}")

    mlp = TabularEmbeddingMLP(
        num_dim=X_tr_num.shape[1],
        emb_specs=emb_specs,
        hidden_dims=(192, 96),
        dropouts=(0.25, 0.20),
        n_classes=len(classes),
        seed=SEED,
    )
    print(
        f"EXP008 TabularEmbeddingMLP: num_dim={X_tr_num.shape[1]}, "
        f"in_dim={mlp.in_dim}, total_params={mlp.param_count():,}"
    )

    # Train with AdamW, UNK masking (0.05), Dropout, and Early Stopping
    batch_size = 1024
    max_epochs = 40
    patience = 6
    lr = 1e-3
    weight_decay = 1e-4

    best_val_ll = float("inf")
    best_epoch = -1
    best_params = None
    no_improve = 0

    n_tr = len(X_tr_num)
    t_fit = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        perm = mlp.rng.permutation(n_tr)
        epoch_losses = []
        for s in range(0, n_tr, batch_size):
            b_idx = perm[s : min(s + batch_size, n_tr)]
            _, cache = mlp.forward(
                X_tr_num[b_idx], x_cat=X_tr_cat[b_idx], training=True, unk_mask_prob=UNK_MASK_PROB
            )
            bloss = mlp.backward_and_step(y_train[b_idx], cache, lr=lr, weight_decay=weight_decay)
            epoch_losses.append(bloss)

        val_probs = mlp.predict_proba(X_va_num, X_va_cat)
        val_ll = float(log_loss(y_val_str, val_probs, labels=classes))
        val_pred_adj = np.array([classes[i] for i in np.argmax(val_probs * multipliers[None, :], axis=1)])
        val_f1_adj = macro_f1(y_val_str, val_pred_adj, classes)

        if val_ll < best_val_ll - 1e-6:
            best_val_ll = val_ll
            best_epoch = epoch
            best_params = {k: v.copy() for k, v in mlp.params.items()}
            no_improve = 0
            marker = "*"
        else:
            no_improve += 1
            marker = ""

        print(
            f"  Epoch {epoch:2d}: train_ce={np.mean(epoch_losses):.5f} | "
            f"val_ll={val_ll:.5f} | val_exp002_f1={val_f1_adj:.5f} {marker}"
        )
        if no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch} (best_epoch={best_epoch}, best_val_ll={best_val_ll:.6f})")
            break

    fit_time = time.perf_counter() - t_fit
    assert best_params is not None
    mlp.params = best_params
    p_nn = mlp.predict_proba(X_va_num, X_va_cat)

    # Probability integrity checks
    nn_sums = p_nn.sum(axis=1)
    assert np.all(np.isfinite(p_nn))
    assert np.allclose(nn_sums, 1.0, atol=1e-12)
    print(f"\nNN Probability Integrity: finite=True, min_sum={nn_sums.min():.15f}, max_sum={nn_sums.max():.15f}")

    # Load EXP006 & EXP007 probabilities
    df2 = pd.read_csv(EXP002_DIR / "val_adjusted_preds.csv")
    df6 = pd.read_csv(EXP006_DIR / "val_probs_ens_01_03_05.csv")
    df7 = pd.read_csv(EXP007_DIR / "val_probs_lr.csv")
    assert (df2["id"].to_numpy() == val_df["id"].to_numpy()).all()
    assert (df6["id"].to_numpy() == val_df["id"].to_numpy()).all()
    assert (df7["id"].to_numpy() == val_df["id"].to_numpy()).all()
    eval_mask = (df2["split"] == "eval").to_numpy()

    p_exp6 = df6[prob_cols].to_numpy(dtype=float).copy()
    p_lr2 = df7[[f"lr2_prob_{c}" for c in classes]].to_numpy(dtype=float).copy()
    p_lr2 = p_lr2 / p_lr2.sum(axis=1, keepdims=True)  # clean float64 normalization

    candidates = {
        "EXP008_NN": p_nn,
        "EXP007_LR_NL": p_lr2,
        "EXP006_ENS3": p_exp6,
        "EXP6_80_LR2_20": 0.80 * p_exp6 + 0.20 * p_lr2,
        "EXP6_90_NN_10": 0.90 * p_exp6 + 0.10 * p_nn,
        "EXP6_80_NN_20": 0.80 * p_exp6 + 0.20 * p_nn,
        "EXP6_75_LR2_15_NN_10": 0.75 * p_exp6 + 0.15 * p_lr2 + 0.10 * p_nn,
        "EXP6_70_LR2_20_NN_10": 0.70 * p_exp6 + 0.20 * p_lr2 + 0.10 * p_nn,
    }

    summary_rows = []
    preds_adj = {}
    per_class_f1 = {}
    for cname, p in candidates.items():
        p_safe = p / p.sum(axis=1, keepdims=True)
        p_arg = np.array([classes[i] for i in np.argmax(p_safe, axis=1)])
        p_adj = np.array([classes[i] for i in np.argmax(p_safe * multipliers[None, :], axis=1)])
        preds_adj[cname] = p_adj
        rep = classification_report(y_val_str, p_adj, labels=classes, output_dict=True, zero_division=0)
        per_class_f1[cname] = {c: rep[c]["f1-score"] for c in classes}
        summary_rows.append(
            {
                "model": cname,
                "argmax_f1": macro_f1(y_val_str, p_arg, classes),
                "exp002_f1": macro_f1(y_val_str, p_adj, classes),
                "dev_eval_f1": macro_f1(y_val_str[eval_mask], p_adj[eval_mask], classes),
                "exp002_acc": float(accuracy_score(y_val_str, p_adj)),
                "full_logloss": float(log_loss(y_val_str, p_safe, labels=classes)),
                "eval_logloss": float(log_loss(y_val_str[eval_mask], p_safe[eval_mask], labels=classes)),
            }
        )

    print("\n=== 1. Model & Blend Comparison (2025 Development Validation) ===")
    print(pd.DataFrame(summary_rows).round(6).to_string(index=False))

    print("\n=== 2. Per-Class F1 Comparison (Frozen EXP002 Rule) ===")
    print(pd.DataFrame(per_class_f1).T[classes].round(4).to_string())

    print("\n=== 3. Complementarity vs EXP006 & EXP007 (Frozen EXP002 Rule) ===")
    for ref_name, p_ref in [("EXP006_ENS3", p_exp6), ("EXP007_LR_NL", p_lr2)]:
        dis = float((preds_adj["EXP008_NN"] != preds_adj[ref_name]).mean() * 100.0)
        l1 = float(np.abs(p_nn - p_ref).sum(axis=1).mean())
        nn_ok = preds_adj["EXP008_NN"] == y_val_str
        ref_ok = preds_adj[ref_name] == y_val_str
        only_nn = float((nn_ok & (~ref_ok)).mean() * 100.0)
        only_ref = float(((~nn_ok) & ref_ok).mean() * 100.0)
        print(
            f"  EXP008_NN vs {ref_name:12s}: disagree={dis:.2f}%, mean_L1={l1:.4f}, "
            f"only_NN_right={only_nn:.2f}%, only_ref_right={only_ref:.2f}%"
        )

    # Unseen-player subsets
    seen_bat = set(train_df["batter_id"])
    seen_ns = set(train_df["non_striker_id"])
    seen_bowl = set(train_df["bowler_id"])
    unseen_bat = ~val_df["batter_id"].isin(seen_bat).to_numpy()
    unseen_bowl = ~val_df["bowler_id"].isin(seen_bowl).to_numpy()
    unseen_any = (
        (~val_df["batter_id"].isin(seen_bat))
        | (~val_df["non_striker_id"].isin(seen_ns))
        | (~val_df["bowler_id"].isin(seen_bowl))
    ).to_numpy()
    all_seen = ~unseen_any

    unseen_rows = []
    for sname, smask in [
        ("full25_all_seen", all_seen),
        ("full25_unseen_batter", unseen_bat),
        ("full25_unseen_bowler", unseen_bowl),
        ("full25_unseen_any_player", unseen_any),
    ]:
        row = {"subset": sname, "N": int(smask.sum())}
        for cname in ["EXP008_NN", "EXP006_ENS3", "EXP6_80_LR2_20", "EXP6_75_LR2_15_NN_10"]:
            p_c = candidates[cname]
            p_c = p_c / p_c.sum(axis=1, keepdims=True)
            row[f"{cname}_f1"] = macro_f1(y_val_str[smask], preds_adj[cname][smask], classes)
            row[f"{cname}_ll"] = float(log_loss(y_val_str[smask], p_c[smask], labels=classes))
        unseen_rows.append(row)
    print("\n=== 4. Unseen-Player Subsets ===")
    print(pd.DataFrame(unseen_rows).round(6).to_string(index=False))

    # Save artifacts
    out_df = val_df[["id", "match_id", "season", "label"]].copy()
    for i, c in enumerate(classes):
        out_df[f"prob_{c}"] = p_nn[:, i]
    out_df["pred_argmax"] = np.array([classes[i] for i in np.argmax(p_nn, axis=1)])
    out_df["pred_exp002_rule"] = preds_adj["EXP008_NN"]
    out_df.to_csv(EXP008_DIR / "val_probs_nn.csv", index=False)

    total_time = time.perf_counter() - t0
    payload = {
        "experiment": "EXP008",
        "seed": SEED,
        "architecture": {
            "num_dim": int(X_tr_num.shape[1]),
            "emb_specs": [{"col": cat_cols[j], "vocab": emb_specs[j][0], "dim": emb_specs[j][1]} for j in range(len(cat_cols))],
            "hidden_dims": [192, 96],
            "dropouts": [0.25, 0.20],
            "unk_mask_prob": UNK_MASK_PROB,
            "total_params": int(mlp.param_count()),
            "best_epoch": int(best_epoch),
            "best_val_ll": float(best_val_ll),
        },
        "probability_integrity": {
            "all_finite": True,
            "min_sum": float(nn_sums.min()),
            "max_sum": float(nn_sums.max()),
        },
        "summary_comparison": summary_rows,
        "per_class_f1": per_class_f1,
        "unseen_player_subsets": unseen_rows,
        "runtime_seconds": {
            "feature_build": round(feat_time, 2),
            "nn_fit": round(fit_time, 2),
            "total": round(total_time, 2),
        },
    }
    (EXP008_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nRuntime: feat={feat_time:.2f}s | nn_fit={fit_time:.2f}s | total={total_time:.2f}s")
    print(f"Saved EXP008 artifacts to {EXP008_DIR}")


if __name__ == "__main__":
    main()
