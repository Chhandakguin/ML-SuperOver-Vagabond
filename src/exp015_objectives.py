"""EXP015: Controlled learning-objective comparison on EXP008 TabularEmbeddingMLP (2024 & 2025)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exp008_tabular_nn import TabularEmbeddingMLP, UNK_MASK_PROB, encode_categoricals
from src.exp010_retrospective import paired_match_bootstrap_ci
from src.exp014_distribution_shift import weighted_macro_f1
from src.exp014_phase3_prototype import estimate_source_to_target_weights
from src.features import TARGET_COL, build_features, load_reference_tables

DATA_DIR = ROOT / "ml-super-over-dataset"
EXP002_DIR = ROOT / "artifacts" / "exp002"
EXP005_DIR = ROOT / "artifacts" / "exp005"
EXP007_DIR = ROOT / "artifacts" / "exp007"
EXP008_DIR = ROOT / "artifacts" / "exp008"
EXP010_DIR = ROOT / "artifacts" / "exp010"
EXP011_DIR = ROOT / "artifacts" / "exp011"
EXP015_DIR = ROOT / "artifacts" / "exp015"

SEED = 42
FIXED_EPOCHS = 6
BATCH_SIZE = 1024
LR = 1e-3
WEIGHT_DECAY = 1e-4
FOCAL_GAMMA = 2.0


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))


class ObjectiveTabularMLP(TabularEmbeddingMLP):
    """Identical architecture/AdamW to EXP008 TabularEmbeddingMLP with selectable loss objective."""

    @staticmethod
    def compute_loss_and_dlogits(
        logits: np.ndarray,
        y_idx: np.ndarray,
        objective: str,
        class_weights: np.ndarray | None = None,
        log_priors: np.ndarray | None = None,
        focal_gamma: float = FOCAL_GAMMA,
    ) -> tuple[float, np.ndarray]:
        B = len(y_idx)
        row_idx = np.arange(B)

        if objective == "ce":
            l_shift = logits - logits.max(axis=1, keepdims=True)
            exp_l = np.exp(l_shift)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)
            loss = float(-np.mean(np.log(np.clip(probs[row_idx, y_idx], 1e-12, 1.0))))
            dlogits = probs.copy()
            dlogits[row_idx, y_idx] -= 1.0
            dlogits /= float(B)
            return loss, dlogits

        if objective == "weighted_ce":
            assert class_weights is not None
            l_shift = logits - logits.max(axis=1, keepdims=True)
            exp_l = np.exp(l_shift)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)
            w_i = class_weights[y_idx]
            loss = float(-np.mean(w_i * np.log(np.clip(probs[row_idx, y_idx], 1e-12, 1.0))))
            dlogits = probs.copy()
            dlogits[row_idx, y_idx] -= 1.0
            dlogits *= (w_i[:, None] / float(B))
            return loss, dlogits

        if objective == "focal":
            l_shift = logits - logits.max(axis=1, keepdims=True)
            exp_l = np.exp(l_shift)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)
            pt = np.clip(probs[row_idx, y_idx], 1e-12, 1.0)
            qt = 1.0 - pt
            log_pt = np.log(pt)
            loss = float(-np.mean((qt ** focal_gamma) * log_pt))
            # Exact dL/dz_k = [(1-pt)^g - g * pt * (1-pt)^(g-1) * log(pt)] * (p_k - 1{k==y})
            coeff = (qt ** focal_gamma) - focal_gamma * pt * (qt ** (focal_gamma - 1.0)) * log_pt
            dlogits = probs.copy()
            dlogits[row_idx, y_idx] -= 1.0
            dlogits *= (coeff[:, None] / float(B))
            return loss, dlogits

        if objective == "balanced_softmax":
            assert log_priors is not None
            logits_bal = logits + log_priors[None, :]
            l_shift = logits_bal - logits_bal.max(axis=1, keepdims=True)
            exp_l = np.exp(l_shift)
            p_bal = exp_l / exp_l.sum(axis=1, keepdims=True)
            loss = float(-np.mean(np.log(np.clip(p_bal[row_idx, y_idx], 1e-12, 1.0))))
            dlogits = p_bal.copy()
            dlogits[row_idx, y_idx] -= 1.0
            dlogits /= float(B)
            return loss, dlogits

        raise ValueError(f"Unknown objective: {objective}")

    def forward_logits(
        self,
        x_num: np.ndarray,
        x_cat: np.ndarray,
        training: bool = False,
        unk_mask_prob: float = 0.0,
    ):
        cat_used = x_cat
        if training and unk_mask_prob > 0.0:
            mask = self.rng.random(x_cat.shape) < unk_mask_prob
            cat_used = np.where(mask, 0, x_cat)

        parts = [x_num]
        for j in range(len(self.emb_specs)):
            parts.append(self.params[f"emb_{j}"][cat_used[:, j]])
        x_in = np.concatenate(parts, axis=1)

        z1 = x_in @ self.params["W1"] + self.params["b1"]
        ln1, ln1_c = self._layernorm_fwd(z1, self.params["ln_g1"], self.params["ln_b1"])
        a1, silu1_c = self._silu_fwd(ln1)
        if training and self.dropouts[0] > 0.0:
            keep1 = 1.0 - self.dropouts[0]
            d1 = (self.rng.random(a1.shape) < keep1).astype(np.float32) / keep1
            a1 = a1 * d1
        else:
            d1 = None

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
        cache = (cat_used, x_in, ln1_c, silu1_c, d1, a1, ln2_c, silu2_c, d2, a2, logits)
        return logits, cache

    def backward_and_step_obj(
        self,
        y_idx: np.ndarray,
        cache,
        objective: str,
        class_weights: np.ndarray | None = None,
        log_priors: np.ndarray | None = None,
        lr: float = LR,
        weight_decay: float = WEIGHT_DECAY,
    ) -> float:
        (cat_used, x_in, ln1_c, silu1_c, d1, a1, ln2_c, silu2_c, d2, a2, logits) = cache
        loss, dlogits = self.compute_loss_and_dlogits(
            logits, y_idx, objective, class_weights=class_weights, log_priors=log_priors
        )

        grads: dict[str, np.ndarray] = {}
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
            g_emb = np.zeros((vocab_size, dim), dtype=np.float32)
            np.add.at(g_emb, idx, demb)
            p = self.params[f"emb_{j}"]
            p *= 1.0 - lr * weight_decay
            self.m[f"emb_{j}"] = beta1 * self.m[f"emb_{j}"] + (1.0 - beta1) * g_emb
            self.v[f"emb_{j}"] = beta2 * self.v[f"emb_{j}"] + (1.0 - beta2) * (g_emb * g_emb)
            p -= lr * (self.m[f"emb_{j}"] / bc1) / (np.sqrt(self.v[f"emb_{j}"] / bc2) + eps)

        for k, g in grads.items():
            p = self.params[k]
            if k.startswith("W"):
                p *= 1.0 - lr * weight_decay
            self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (g * g)
            p -= lr * (self.m[k] / bc1) / (np.sqrt(self.v[k] / bc2) + eps)

        return loss

    def predict_logits(self, x_num: np.ndarray, x_cat: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        n = len(x_num)
        out = np.empty((n, self.n_classes), dtype=np.float64)
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            lg, _ = self.forward_logits(x_num[s:e], x_cat[s:e], training=False)
            out[s:e] = lg.astype(np.float64)
        return out


def verify_all_objective_gradients() -> dict[str, dict[str, float]]:
    """Numerically verify logits, W1, and embedding gradients for all 4 objectives."""
    rng = np.random.default_rng(123)
    x_num = rng.normal(size=(8, 4))
    x_cat = np.array([[0, 1], [2, 3], [4, 0], [1, 2], [3, 1], [2, 2], [0, 3], [4, 1]], dtype=np.int32)
    y = np.array([0, 3, 6, 1, 4, 2, 5, 1], dtype=np.int32)
    priors = np.array([0.30, 0.06, 0.05, 0.11, 0.28, 0.12, 0.08], dtype=np.float64)
    w_raw = (1.0 / priors) ** 0.5
    class_w = (w_raw / np.sum(priors * w_raw)).astype(np.float64)
    log_priors = np.log(priors)

    report = {}
    for obj in ("ce", "weighted_ce", "focal", "balanced_softmax"):
        mlp = ObjectiveTabularMLP(
            num_dim=4, emb_specs=[(5, 3), (4, 2)], hidden_dims=(8, 6), dropouts=(0.0, 0.0), n_classes=7, seed=123
        )
        for k in mlp.params:
            mlp.params[k] = mlp.params[k].astype(np.float64)

        logits, cache = mlp.forward_logits(x_num, x_cat, training=False)
        loss0, dlogits = mlp.compute_loss_and_dlogits(
            logits, y, obj, class_weights=class_w, log_priors=log_priors
        )
        # Backprop manually through MLP without stepping to inspect W1 and emb_0
        (cat_used, x_in, ln1_c, silu1_c, _, a1, ln2_c, silu2_c, _, a2, _) = cache
        da2 = dlogits @ mlp.params["W3"].T
        dln2 = mlp._silu_bwd(da2, silu2_c)
        dz2, _, _ = mlp._layernorm_bwd(dln2, ln2_c)
        da1 = dz2 @ mlp.params["W2"].T
        dln1 = mlp._silu_bwd(da1, silu1_c)
        dz1, _, _ = mlp._layernorm_bwd(dln1, ln1_c)
        g_W1_ana = x_in.T @ dz1
        dx_in = dz1 @ mlp.params["W1"].T
        g_emb0_ana = np.zeros_like(mlp.params["emb_0"])
        np.add.at(g_emb0_ana, cat_used[:, 0], dx_in[:, 4:7])

        eps = 1e-6
        # Check W1 full Frobenius relative error (sampling 6 entries)
        errs_w1 = []
        for r_i, c_i in [(0, 0), (1, 3), (4, 2), (6, 5), (8, 7), (2, 1)]:
            orig_v = mlp.params["W1"][r_i, c_i]
            mlp.params["W1"][r_i, c_i] = orig_v + eps
            lp, _ = mlp.forward_logits(x_num, x_cat, training=False)
            l_p, _ = mlp.compute_loss_and_dlogits(lp, y, obj, class_w, log_priors)
            mlp.params["W1"][r_i, c_i] = orig_v - eps
            lm, _ = mlp.forward_logits(x_num, x_cat, training=False)
            l_m, _ = mlp.compute_loss_and_dlogits(lm, y, obj, class_w, log_priors)
            mlp.params["W1"][r_i, c_i] = orig_v
            num_g = (l_p - l_m) / (2.0 * eps)
            ana_g = g_W1_ana[r_i, c_i]
            errs_w1.append(abs(ana_g - num_g) / max(1e-8, abs(ana_g) + abs(num_g)))

        # Check emb_0 entry
        orig_e = mlp.params["emb_0"][2, 1]
        mlp.params["emb_0"][2, 1] = orig_e + eps
        lp, _ = mlp.forward_logits(x_num, x_cat, training=False)
        l_p, _ = mlp.compute_loss_and_dlogits(lp, y, obj, class_w, log_priors)
        mlp.params["emb_0"][2, 1] = orig_e - eps
        lm, _ = mlp.forward_logits(x_num, x_cat, training=False)
        l_m, _ = mlp.compute_loss_and_dlogits(lm, y, obj, class_w, log_priors)
        mlp.params["emb_0"][2, 1] = orig_e
        num_e = (l_p - l_m) / (2.0 * eps)
        ana_e = g_emb0_ana[2, 1]
        err_emb = abs(ana_e - num_e) / max(1e-8, abs(ana_e) + abs(num_e))

        max_w1_err = float(max(errs_w1))
        assert max_w1_err < 1e-6 and err_emb < 1e-6, f"{obj} grad failed: W1={max_w1_err}, emb={err_emb}"
        report[obj] = {"loss0": loss0, "max_W1_rel_err": max_w1_err, "emb_rel_err": float(err_emb)}
        print(f"  Grad check [{obj:16s}]: W1_rel_err={max_w1_err:.2e}, emb_rel_err={err_emb:.2e} PASSED")
    return report


def train_and_eval_split(
    split_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    players: pd.DataFrame,
    venues: pd.DataFrame,
    classes: list[str],
    m002: np.ndarray,
    m011: np.ndarray,
    val_test_weights: np.ndarray,
    p_blend_base: np.ndarray,
    p_lr2: np.ndarray,
    p_cb5: np.ndarray,
    epochs: int = FIXED_EPOCHS,
) -> dict[str, object]:
    """Train all 4 objectives identically on train_df and evaluate on val_df."""
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    X_tr, cat_cols = build_features(
        train_df, players, venues, include_player_history=True, history_df=train_df, include_sequence_features=True
    )
    X_va, _ = build_features(
        val_df, players, venues, include_player_history=True, history_df=train_df, include_sequence_features=True
    )

    num_cols = [c for c in X_tr.columns if c not in cat_cols]
    imp = SimpleImputer(strategy="median", add_indicator=True)
    scaler = StandardScaler()
    X_tr_num = scaler.fit_transform(imp.fit_transform(X_tr[num_cols])).astype(np.float32)
    X_va_num = scaler.transform(imp.transform(X_va[num_cols])).astype(np.float32)
    X_tr_cat, X_va_cat, emb_specs = encode_categoricals(X_tr, X_va, cat_cols)

    y_tr_str = train_df[TARGET_COL].to_numpy()
    y_va_str = val_df[TARGET_COL].to_numpy()
    y_tr_idx = np.array([cls_to_idx[y] for y in y_tr_str], dtype=np.int32)
    m_va = val_df["match_id"].to_numpy()

    # Training-split priors (strictly past-only, zero val leakage)
    tr_priors = np.array([(y_tr_str == c).mean() for c in classes], dtype=np.float64)
    w_raw = (1.0 / tr_priors) ** 0.5
    # Normalize so mean sample weight across training rows is exactly 1.0
    class_weights = (w_raw / np.sum(tr_priors * w_raw)).astype(np.float32)
    log_class_weights = np.log(class_weights.astype(np.float64))
    log_priors = np.log(tr_priors).astype(np.float32)

    print(f"\n================ {split_name} (N_tr={len(train_df):,}, N_va={len(val_df):,}, epochs={epochs}) ================")
    print("  Train priors :", {c: round(float(tr_priors[i]), 4) for i, c in enumerate(classes)})
    print("  WeightedCE w :", {c: round(float(class_weights[i]), 4) for i, c in enumerate(classes)})

    results = []
    per_class = {}
    pred_dists = {}
    boot_rows = []
    probs_calibrated: dict[str, np.ndarray] = {}
    logits_raw_store: dict[str, np.ndarray] = {}
    train_logits_store: dict[str, np.ndarray] = {}

    # Base SUB002 metrics on this split
    base_pred_002 = np.array([classes[i] for i in np.argmax(p_blend_base * m002[None, :], axis=1)])
    base_pred_011 = np.array([classes[i] for i in np.argmax(p_blend_base * m011[None, :], axis=1)])
    base_ll = float(log_loss(y_va_str, p_blend_base, labels=classes))
    base_f1_002 = macro_f1(y_va_str, base_pred_002, classes)
    base_f1_011 = macro_f1(y_va_str, base_pred_011, classes)
    base_wf1_011 = weighted_macro_f1(y_va_str, base_pred_011, classes, val_test_weights)

    n_tr = len(X_tr_num)
    for obj in ("ce", "weighted_ce", "focal", "balanced_softmax"):
        t_obj = time.perf_counter()
        mlp = ObjectiveTabularMLP(
            num_dim=X_tr_num.shape[1],
            emb_specs=emb_specs,
            hidden_dims=(192, 96),
            dropouts=(0.25, 0.20),
            n_classes=len(classes),
            seed=SEED,
        )
        for ep in range(1, epochs + 1):
            perm = mlp.rng.permutation(n_tr)
            ep_losses = []
            for s in range(0, n_tr, BATCH_SIZE):
                b = perm[s : min(s + BATCH_SIZE, n_tr)]
                _, cache = mlp.forward_logits(
                    X_tr_num[b], X_tr_cat[b], training=True, unk_mask_prob=UNK_MASK_PROB
                )
                bl = mlp.backward_and_step_obj(
                    y_tr_idx[b],
                    cache,
                    objective=obj,
                    class_weights=class_weights,
                    log_priors=log_priors,
                    lr=LR,
                    weight_decay=WEIGHT_DECAY,
                )
                ep_losses.append(bl)

        fit_s = time.perf_counter() - t_obj
        val_logits = mlp.predict_logits(X_va_num, X_va_cat)
        tr_logits = mlp.predict_logits(X_tr_num, X_tr_cat)
        logits_raw_store[obj] = val_logits
        train_logits_store[obj] = tr_logits

        # Raw output probabilities vs calibrated posterior probabilities
        if obj == "ce":
            p_raw = softmax(val_logits, axis=1)
            p_cal = p_raw.copy()
        elif obj == "weighted_ce":
            p_raw = softmax(val_logits, axis=1)
            # Invert class weighting w_c in logit space to recover calibrated posterior P(y|x)
            p_cal = softmax(val_logits - log_class_weights[None, :], axis=1)
        elif obj == "focal":
            p_raw = softmax(val_logits, axis=1)
            # Fit 1D temperature scalar strictly on training logits (no val label leakage)
            res_t = minimize_scalar(
                lambda temp: float(log_loss(y_tr_str, softmax(tr_logits * temp, axis=1), labels=classes)),
                bounds=(0.3, 3.0),
                method="bounded",
            )
            t_opt = float(res_t.x)
            p_cal = softmax(val_logits * t_opt, axis=1)
        elif obj == "balanced_softmax":
            # Raw z estimates class-balanced distribution (alpha=1.0); z + log(pi) recovers calibrated posterior
            p_raw = softmax(val_logits, axis=1)
            p_cal = softmax(val_logits + log_priors.astype(np.float64)[None, :], axis=1)
        else:
            raise ValueError(obj)

        p_raw = p_raw / p_raw.sum(axis=1, keepdims=True)
        p_cal = p_cal / p_cal.sum(axis=1, keepdims=True)
        assert np.isfinite(p_raw).all() and np.isfinite(p_cal).all()
        assert np.allclose(p_cal.sum(axis=1), 1.0, atol=1e-12)
        probs_calibrated[obj] = p_cal

        # Predictions
        pred_raw_arg = np.array([classes[i] for i in np.argmax(p_raw, axis=1)])
        pred_cal_arg = np.array([classes[i] for i in np.argmax(p_cal, axis=1)])
        pred_cal_002 = np.array([classes[i] for i in np.argmax(p_cal * m002[None, :], axis=1)])
        pred_cal_011 = np.array([classes[i] for i in np.argmax(p_cal * m011[None, :], axis=1)])

        # Also log naive multiplier on raw WeightedCE/BalancedSoftmax to demonstrate why blind application fails
        pred_raw_011 = np.array([classes[i] for i in np.argmax(p_raw * m011[None, :], axis=1)])

        ll_raw = float(log_loss(y_va_str, p_raw, labels=classes))
        ll_cal = float(log_loss(y_va_str, p_cal, labels=classes))
        ll_cal_w = float(log_loss(y_va_str, p_cal, labels=classes, sample_weight=val_test_weights))

        # Blend with SUB002 components: 0.70*EXP005 + 0.20*LR_NL + 0.10*NN_cal (and also 0.85*SUB002 + 0.15*NN_cal)
        p_ens_rep = 0.70 * p_cb5 + 0.20 * p_lr2 + 0.10 * p_cal
        p_ens_rep = p_ens_rep / p_ens_rep.sum(axis=1, keepdims=True)
        ens_pred_002 = np.array([classes[i] for i in np.argmax(p_ens_rep * m002[None, :], axis=1)])
        ens_pred_011 = np.array([classes[i] for i in np.argmax(p_ens_rep * m011[None, :], axis=1)])
        ens_ll = float(log_loss(y_va_str, p_ens_rep, labels=classes))

        rep_best_nn = classification_report(y_va_str, pred_cal_011, labels=classes, output_dict=True, zero_division=0)
        per_class[obj] = {
            c: {
                "precision": float(rep_best_nn[c]["precision"]),
                "recall": float(rep_best_nn[c]["recall"]),
                "f1": float(rep_best_nn[c]["f1-score"]),
            }
            for c in classes
        }
        # Predicted class distributions (raw_argmax and cal_011)
        vc_raw = pd.Series(pred_raw_arg).value_counts(normalize=True).reindex(classes, fill_value=0.0) * 100.0
        vc_cal011 = pd.Series(pred_cal_011).value_counts(normalize=True).reindex(classes, fill_value=0.0) * 100.0
        pred_dists[obj] = {
            "raw_argmax_pct": {c: round(float(vc_raw[c]), 3) for c in classes},
            "cal_exp011_pct": {c: round(float(vc_cal011[c]), 3) for c in classes},
        }

        row = {
            "objective": obj,
            "raw_ll": ll_raw,
            "cal_ll": ll_cal,
            "cal_test_weighted_ll": ll_cal_w,
            "raw_arg_f1": macro_f1(y_va_str, pred_raw_arg, classes),
            "cal_arg_f1": macro_f1(y_va_str, pred_cal_arg, classes),
            "blind_raw_exp011_f1": macro_f1(y_va_str, pred_raw_011, classes),
            "cal_exp002_f1": macro_f1(y_va_str, pred_cal_002, classes),
            "cal_exp011_f1": macro_f1(y_va_str, pred_cal_011, classes),
            "cal_test_w_exp011_f1": weighted_macro_f1(y_va_str, pred_cal_011, classes, val_test_weights),
            "ens_ll": ens_ll,
            "ens_exp002_f1": macro_f1(y_va_str, ens_pred_002, classes),
            "ens_exp011_f1": macro_f1(y_va_str, ens_pred_011, classes),
            "ens_test_w_exp011_f1": weighted_macro_f1(y_va_str, ens_pred_011, classes, val_test_weights),
            "fit_s": round(fit_s, 2),
        }
        if obj == "focal":
            row["focal_temp_mult"] = round(t_opt, 4)
        results.append(row)

        # Paired match-bootstrap CI vs CE_Control (standalone) and vs Base_SUB002 (ensemble)
        if obj == "ce":
            ce_pred_011 = pred_cal_011
        else:
            b_standalone = paired_match_bootstrap_ci(m_va, y_va_str, ce_pred_011, pred_cal_011, classes)
            b_ens_011 = paired_match_bootstrap_ci(m_va, y_va_str, base_pred_011, ens_pred_011, classes)
            b_ens_002 = paired_match_bootstrap_ci(m_va, y_va_str, base_pred_002, ens_pred_002, classes)
            boot_rows.append({"obj": obj, "comp": "standalone_cal011_vs_CE", **b_standalone})
            boot_rows.append({"obj": obj, "comp": "ens011_vs_SUB002", **b_ens_011})
            boot_rows.append({"obj": obj, "comp": "ens002_vs_SUB002", **b_ens_002})

    res_df = pd.DataFrame(results)
    print(f"Base SUB002 -> LL={base_ll:.6f} | EXP002_F1={base_f1_002:.6f} | EXP011_F1={base_f1_011:.6f} | testW_011_F1={base_wf1_011:.6f}")
    print(res_df.round(6).to_string(index=False))

    print("\nPaired Match-Bootstrap CIs (B=1000):")
    print(pd.DataFrame(boot_rows).round(6).to_string(index=False))

    print("\nPer-Class F1 (cal_exp011):")
    pc_table = {obj: {c: per_class[obj][c]["f1"] for c in classes} for obj in ("ce", "weighted_ce", "focal", "balanced_softmax")}
    print(pd.DataFrame(pc_table).T[classes].round(4).to_string())

    print("\nPredicted Class % (raw_argmax -> cal_exp011):")
    for obj in ("ce", "weighted_ce", "focal", "balanced_softmax"):
        print(f"  {obj:16s} raw_arg={pred_dists[obj]['raw_argmax_pct']}")
        print(f"  {obj:16s} cal_011={pred_dists[obj]['cal_exp011_pct']}")

    return {
        "split": split_name,
        "base_sub002": {
            "logloss": base_ll,
            "exp002_f1": base_f1_002,
            "exp011_f1": base_f1_011,
            "test_w_exp011_f1": base_wf1_011,
        },
        "results": results,
        "bootstrap": boot_rows,
        "per_class": per_class,
        "pred_distributions": pred_dists,
    }


def main() -> None:
    t0 = time.perf_counter()
    EXP015_DIR.mkdir(parents=True, exist_ok=True)
    print("=== 1. Numerical Gradient Verification (All 4 Objectives) ===")
    grad_report = verify_all_objective_gradients()

    rule_002 = json.loads((EXP002_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    rule_011 = json.loads((EXP011_DIR / "decision_rule.json").read_text(encoding="utf-8"))
    classes: list[str] = rule_002["classes"]
    pcols = [f"prob_{c}" for c in classes]
    m002 = np.array([float(rule_002["multipliers"][c]) for c in classes], dtype=np.float64)
    m011 = np.array([float(rule_011["multipliers"][c]) for c in classes], dtype=np.float64)

    raw_train = pd.read_csv(DATA_DIR / "train.csv")
    raw_test = pd.read_csv(DATA_DIR / "test.csv")
    players, venues = load_reference_tables(DATA_DIR)

    tr22_23 = raw_train[raw_train["season"] <= 2023].reset_index(drop=True)
    val24 = raw_train[raw_train["season"] == 2024].reset_index(drop=True)
    tr22_24 = raw_train[raw_train["season"] <= 2024].reset_index(drop=True)
    val25 = raw_train[raw_train["season"] == 2025].reset_index(drop=True)

    # Load SUB002 ensemble components for 2024 (EXP010) and 2025 (EXP005+EXP007+EXP008)
    df24 = pd.read_csv(EXP010_DIR / "val24_probs.csv")
    assert (df24["id"].to_numpy() == val24["id"].to_numpy()).all()
    p24_cb5 = df24[[f"EXP005_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    p24_lr2 = df24[[f"LR_Nonlinear_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    p24_base = df24[[f"Blend_70_05_20_LR_10_NN_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    p24_base = p24_base / p24_base.sum(axis=1, keepdims=True)

    df25_5 = pd.read_csv(EXP005_DIR / "val_probs.csv")
    df25_7 = pd.read_csv(EXP007_DIR / "val_probs_lr.csv")
    df25_8 = pd.read_csv(EXP008_DIR / "val_probs_nn.csv")
    assert (df25_5["id"].to_numpy() == val25["id"].to_numpy()).all()
    p25_cb5 = df25_5[pcols].to_numpy(dtype=np.float64)
    p25_lr2 = df25_7[[f"lr2_prob_{c}" for c in classes]].to_numpy(dtype=np.float64)
    p25_lr2 = p25_lr2 / p25_lr2.sum(axis=1, keepdims=True)
    p25_nn = df25_8[pcols].to_numpy(dtype=np.float64)
    p25_base = 0.70 * p25_cb5 + 0.20 * p25_lr2 + 0.10 * p25_nn
    p25_base = p25_base / p25_base.sum(axis=1, keepdims=True)

    # Test-like contextual validation weights from EXP014 protocol
    w_val24_test, auc24, ess24 = estimate_source_to_target_weights(val24, raw_test, players, venues)
    w_val25_test, auc25, ess25 = estimate_source_to_target_weights(val25, raw_test, players, venues)
    print(f"\nTest-like weights: 2024->test AUC={auc24:.4f} (ESS={ess24:.2f}%), 2025->test AUC={auc25:.4f} (ESS={ess25:.2f}%)")

    # Run 2024 and 2025 splits identically
    res_2025 = train_and_eval_split(
        "2025 Temporal Validation (2022-2024 -> 2025)",
        tr22_24, val25, players, venues, classes, m002, m011, w_val25_test, p25_base, p25_lr2, p25_cb5, epochs=FIXED_EPOCHS
    )
    res_2024 = train_and_eval_split(
        "2024 Temporal Validation (2022-2023 -> 2024)",
        tr22_23, val24, players, venues, classes, m002, m011, w_val24_test, p24_base, p24_lr2, p24_cb5, epochs=FIXED_EPOCHS
    )

    payload = {
        "experiment": "EXP015",
        "seed": SEED,
        "fixed_epochs": FIXED_EPOCHS,
        "focal_gamma": FOCAL_GAMMA,
        "gradient_verification": grad_report,
        "test_like_weights": {
            "2024": {"auc": auc24, "ess_pct": ess24},
            "2025": {"auc": auc25, "ess_pct": ess25},
        },
        "eval_2025": res_2025,
        "eval_2024": res_2024,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (EXP015_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved EXP015 artifacts to {EXP015_DIR} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
