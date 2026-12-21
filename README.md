# ML Super Over — Next Death-Over Delivery Prediction

Solution repository for the **ML Super Over** 7-class multiclass prediction challenge: predicting the outcome of the next death-over delivery (`over` 16–20) into `dot`, `double`, `extra`, `four`, `single`, `six`, or `wicket`, evaluated by **Macro-F1**.

## Competition & Data Summary
- **Training set (`ml-super-over-dataset/train.csv`):** `256,529` deliveries across `4,600` matches (`1,150` matches/season across `2022–2025`).
- **Test set (`ml-super-over-dataset/test.csv`):** `30,000` deliveries from `2026` (~1 delivery sampled per match; `match_id` and `label` absent).
- **Reference tables:** `players.csv` (`994` players), `venues.csv` (`36` venues), `teams.csv` (`40` teams).
- **Validation strategy:** Temporal holdout (`2022–2024 → 2025`, `N = 64,328`, `1,150` matches) plus retrospective temporal validation (`2022–2023 → 2024`, `N = 64,066`, `1,150` matches), paired match-level bootstrap CIs (`B = 1,000`), and test-like density-ratio weighted checks (`EXP014`).

## Repository Structure
```text
├── README.md
├── requirements.txt          # Pinned Python 3.14.3 dependencies
├── .gitignore
├── docs/
│   ├── STATE.md              # Current project state, guardrails, and findings
│   └── EXPERIMENTS.md        # Chronological ledger (EXP001–EXP016, SUB001–SUB003)
├── src/
│   ├── features.py           # Authoritative pre-delivery feature pipeline (74 / 90 / 95 features)
│   ├── train_exp001.py       # EXP001: CatBoost 74-feature baseline
│   ├── exp002_decision_rule.py # EXP002: Inverse-frequency scaling (alpha=0.6)
│   ├── train_exp003.py       # EXP003: Leakage-safe <season player history (90 features)
│   ├── train_exp005.py       # EXP005: Sequence & dew interaction extension (95 features)
│   ├── exp006_ensemble_analysis.py
│   ├── exp007_linear_feasibility.py # LR_Nonlinear spline/interaction prototypes
│   ├── exp008_tabular_nn.py  # NumPy TabularEmbeddingMLP (98,803 params)
│   ├── exp010_retrospective.py # 2022-2023 -> 2024 retrospective validation
│   ├── exp011_decision_rule.py # Cross-season decision rule (shrunk_50_round01)
│   ├── train_sub001.py       # Full 2022-2025 refit for SUB001
│   ├── train_sub002.py       # Full 2022-2025 refit for SUB002 (best public submission)
│   └── prepare_sub003.py     # Apply EXP011 shrunk_50_round01 rule to SUB002 test probs
└── artifacts/                # Tracked configs, decision rules, metrics JSONs, and submission CSVs
```

*(Raw datasets under `ml-super-over-dataset/`, `.cbm` model weights, and large `val*.csv` / `test_probs*.csv` dumps are excluded via `.gitignore`.)*

## Authoritative Feature Pipeline (`src/features.py`)
`build_features(...)` operates strictly row-wise on pre-delivery information (`id`, `match_id`, `season`, `label`, and raw `this_over` excluded from model inputs):
1. **Base (`74` features, `EXP001`):** Joins player attributes (`role`, `bat_hand`, `bowl_style`, `born`, `debut_season`, career batting/bowling metrics) for `batter`, `non_striker`, and `bowler`, venue attributes (`boundary_m`, `altitude_m`, `dew_prone`), chasing features (`runs_required`, `required_run_rate`), `batter_innings_sr`, and `this_over` token summaries (`len == delivery - 1`, preserving `'3'` tokens).
2. **Historical Player Profiles (`90` features, `EXP003`):** Adds `hist_n` and 7-class Dirichlet-smoothed outcome probabilities ($m = 30.0$ toward `role`/`bowl_style` priors) computed strictly from earlier seasons (`season < row_season`; uniform `1/7` in `2022`, `0` lookahead).
3. **Sequence & Dew Extension (`95` features, `EXP005`):** Adds `this_over_prev2`, `this_over_prev3`, `this_over_streak_len`, `this_over_extra_streak`, and `dew_x_bowl_style`.

## Submissions & Best-Performing Configuration

| Submission | Model Ensemble (All `2022–2025` Refit, `95` feats for `002`/`003`) | Decision Rule | `2024` / `2025` Val Macro-F1 | Public Leaderboard |
|---|---|---|---:|---|
| `SUB001` | `EXP001` CatBoost (`74` feats, `610` trees) | `EXP002` `inv_freq_alpha_0.6` | `0.413505` / `0.415194` | `0.4315` (`Rank 23`) |
| **`SUB002`** | **`0.70 * CatBoost_EXP005 (330 trees) + 0.20 * LR_Nonlinear + 0.10 * EXP008_NN (6 epochs)`** | `EXP002` `inv_freq_alpha_0.6` | `0.418605` / `0.420019` | **`0.4339` (`Rank 25`, best uploaded)** |
| `SUB003` | Exact `SUB002` test ensemble probabilities | `EXP011` `shrunk_50_round01` | `0.421203` / `0.422220` | Local candidate (`not uploaded`) |
| `SUB004` | `4M_Regime_Sym` (`EXP001+EXP005+LR2+NN` seen/unseen) | `EXP011` `shrunk_50_round01` | `0.422496` / `0.423320` | Local candidate (`not uploaded`) |
| `SUB005` | `EXP6` (`0.70*(EXP001+EXP003+EXP005)/3 + 0.20*LR2 + 0.10*NN`) | `EXP011` `shrunk_50_round01` | `—` / `0.423834` (`testW 0.428501`) | Local candidate (`not uploaded`) |
| `SUB006B` | `C3` (`0.70*(01+03+05+EXP_B)/4 + 0.20*LR2 + 0.10*NN`) | `EXP011` `shrunk_50_round01` | `—` / `0.424845` (`testW 0.428993`) | Local candidate (`not uploaded`) |
| `SUB006` | `6M_Regime` (seen/unseen weights over `01,03,05,EXP_B,LR2,NN`) | `Shrunk50_EXP011_Affine` | `—` / `0.425763` (`testW 0.430339`) | Local candidate (`not uploaded`) |
| **`SUB007`** | **`0.90 * SUB006 + 0.10 * EXP020_HierNN_135` (`2022–2025` OOF)** | `Shrunk50_EXP011_Affine` | `—` / **`0.426567` (`testW 0.431040`)** | Local candidate (`1.75%` dis vs `SUB006`) |

## Environment & Reproduction

### 1. Setup
Place the competition CSV files (`train.csv`, `test.csv`, `players.csv`, `venues.csv`, `teams.csv`, `sample_submission.csv`) inside `ml-super-over-dataset/`, then install pinned dependencies (verified on Python `3.14.3`):

```bash
pip install -r requirements.txt
```

Pinned dependencies in `requirements.txt`: `numpy==2.5.2`, `pandas==3.1.1`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `catboost==1.2.10`, `lightgbm==4.7.0`.

### 2. Reproduce `SUB002` (Best Uploaded Public Submission, `0.4339`)
All configuration dependencies required by `src/train_sub002.py` (`artifacts/exp002/decision_rule.json` and `artifacts/exp005/metrics.json`) are committed in this repository, so `SUB002` can be reproduced directly or end-to-end from a clean slate:

- **Direct `SUB002` refit (~`14 min` on 12-core CPU):**
  ```bash
  python src/train_sub002.py
  ```
- **Full end-to-end clean reproduction (regenerating upstream `EXP002` rule and `EXP005` feature schema):**
  ```bash
  python src/train_exp001.py
  python src/exp002_decision_rule.py
  python src/train_exp003.py
  python src/train_exp005.py
  python src/train_sub002.py
  ```

### 3. Reproduce `SUB001`, `SUB003`, `SUB006`, and `SUB007`
- **`SUB001`:** `python src/train_exp001.py && python src/exp002_decision_rule.py && python src/train_sub001.py`
- **`SUB003` (after `SUB002`):** `python src/exp011_decision_rule.py && python src/prepare_sub003.py`
- **`SUB006` (after `SUB001` & `SUB002`):**
  ```bash
  python src/exp018_run.py --stage B
  python src/task1_macro_f1_opt.py
  python src/task2_conditional_ens.py
  python src/refit_exp003_and_exp_b.py --model exp003
  python src/refit_exp003_and_exp_b.py --model exp_b
  python src/prepare_final_submissions.py --stage sub006
  ```
- **`SUB007` (after `SUB006`):**
  ```bash
  python src/exp020_hierarchical.py
  python src/prepare_sub007_hier_nn.py
  ```

*(Note: `LogisticRegression(..., max_iter=250, solver='lbfgs')` emits an expected `ConvergenceWarning` at iteration 250 on the sparse 3,028-column `LR_Nonlinear` matrix; this behavior is intentionally preserved for exact reproducibility.)*

See [docs/STATE.md](docs/STATE.md) and [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for the complete technical log.
