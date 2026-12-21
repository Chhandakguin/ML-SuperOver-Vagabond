# Experiments Log — ML Super Over

## EXP001 — CatBoost Multiclass Baseline (CPU, Seed 42)
- **Date:** 2026-12-21
- **Script:** `src/train_exp001.py`
- **Feature Pipeline:** `src/features.py` (`build_features`)
- **Split:** Train `2022–2024` (`192,201` rows) / Validation `2025` (`64,328` rows)
- **Features:** `74` total (`20` categorical, `54` numeric); excludes `id`, `match_id`, `season`, `label`.
  - Categorical (`20`): `league`, `venue_id`, `pitch`, `batting_team`, `bowling_team`, `batter_id`, `non_striker_id`, `bowler_id`, `field_plan`, `prev_ball`, `this_over_last`, plus `role`, `bat_hand`, `bowl_style` for batter, non-striker, and bowler.
  - Derived (`15`): `runs_required`, `required_run_rate`, `batter_innings_sr`, `this_over_len`, `this_over_dots`, `this_over_ones`, `this_over_twos`, `this_over_threes`, `this_over_fours`, `this_over_sixes`, `this_over_wickets`, `this_over_extras`, `this_over_runs`, `this_over_boundaries`, `this_over_last`.
- **Model & Config:** `CatBoostClassifier` (`loss_function='MultiClass'`, `eval_metric='MultiClass'`, `iterations=1000`, `early_stopping_rounds=50`, `max_ctr_complexity=1`, `one_hot_max_size=16`, `random_seed=42`, `task_type='CPU'`, `thread_count=-1`, no class weights, no target encoding, no hyperparameter search). Auto learning rate: `0.119951`.
- **Convergence & Runtime:** Best iteration `609` (`610` trees); feature build `0.63s`, model fit `595.44s`, total `604.45s`.

### Validation Results (`2025` Full, `N = 64,328`)
- **Macro-F1:** `0.376402`
- **Accuracy:** `0.505752`
- **Multiclass Log Loss:** `1.315591`
- **20-Seed 1-Delivery-Per-Match (`N = 1,150` each):** Mean `0.379511`, Std `0.015812`, Min `0.349912`, Max `0.413634`.

| Class | Precision | Recall | F1 | Support | True % | Pred Count | Pred % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dot` | 0.5517 | 0.6805 | 0.6094 | 19,780 | 30.75% | 24,398 | 37.93% |
| `double` | 0.3466 | 0.0275 | 0.0509 | 4,111 | 6.39% | 326 | 0.51% |
| `extra` | 0.4440 | 0.1387 | 0.2114 | 2,883 | 4.48% | 901 | 1.40% |
| `four` | 0.4564 | 0.3325 | 0.3847 | 7,401 | 11.51% | 5,392 | 8.38% |
| `single` | 0.4811 | 0.6242 | 0.5434 | 17,953 | 27.91% | 23,294 | 36.21% |
| `six` | 0.4817 | 0.4961 | 0.4888 | 7,236 | 11.25% | 7,452 | 11.58% |
| `wicket` | 0.5080 | 0.2625 | 0.3461 | 4,964 | 7.72% | 2,565 | 3.99% |

### Leakage & Integrity Checks
- `match_id` overlap (train vs val): `0`
- `id` overlap (train vs val): `0`
- Forbidden columns (`id`, `match_id`, `season`, `label`) in `X`: `[]`
- Train/val/test feature schema parity: `True`
- `this_over_len == delivery - 1` across train/val/test: `True`
- Preserved anomalies: `score < 0` (`71` train, `4` val), `bowler_balls > 24` (`12,147` train, `4,168` val).

### Artifacts
- `artifacts/exp001/model.cbm`
- `artifacts/exp001/val_probs.csv`
- `artifacts/exp001/metrics.json`

---

## EXP002 — Decision-Rule Optimization on EXP001 Probabilities (No Retraining)
- **Date:** 2026-12-21
- **Script:** `src/exp002_decision_rule.py`
- **Inputs:** `artifacts/exp001/val_probs.csv` (`64,328` rows, `classes = ['dot', 'double', 'extra', 'four', 'single', 'six', 'wicket']`; baseline reproduced identically: Macro-F1 `0.376402`, Accuracy `0.505752`, LogLoss `1.315591`).
- **Match-Disjoint 2025 Split (seed 42):**
  - `tune`: `575` matches (`32,391` rows) — used exclusively for exponent sweep and bounded coordinate ascent.
  - `eval`: `575` matches (`31,937` rows) — strictly untouched until final evaluation.
- **Methods Compared:**
  1. `baseline_argmax`: uniform multipliers `1.0`.
  2. `inv_freq_alpha`: $w_c = (\pi_{\text{dot}} / \pi_c)^\alpha$ using `2022–2024` training priors across $\alpha \in \{0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0\}$. Best on `tune`: $\alpha = 0.6$ (`0.415881` tune Macro-F1), weights `{dot: 1.0, double: 2.6093, extra: 3.1921, four: 1.8628, single: 1.0658, six: 1.7754, wicket: 2.2613}`.
  3. `bounded_multipliers`: 3-pass deterministic coordinate ascent on `tune` (`dot=1.0` fixed, others in `[0.5, 4.0]`, step `0.1`). Best on `tune`: `init=uniform_ones` (`0.419525` tune Macro-F1), weights `{dot: 1.0, double: 2.1, extra: 3.0, four: 1.2, single: 0.9, six: 1.2, wicket: 1.9}`.

### Untouched Evaluation Subset Results (`N = 31,937`, `575` matches)
| Method | Eval Macro-F1 | Eval Acc | 20-Seed Eval Mean (Std) | 20-Seed Full 2025 Mean (Std) |
|---|---:|---:|---:|---:|
| `baseline_argmax` | 0.373114 | 0.500047 | 0.377592 (0.016615) | 0.379511 (0.015812) |
| **`inv_freq_alpha_0.6` (selected)** | **0.414378** | 0.469643 | 0.413644 (0.019306) | 0.417739 (0.016507) |
| `bounded_multipliers` | 0.414232 | 0.478285 | 0.414629 (0.020415) | 0.420643 (0.017174) |

- **Selection Rationale:** `inv_freq_alpha_0.6` achieved the highest untouched `eval` Macro-F1 (`0.414378`, `+0.041264` over baseline) using only a single scalar parameter (`alpha = 0.6`) and `2022–2024` training priors, whereas 6-parameter coordinate ascent slightly overfit `tune` (`0.419525` tune → `0.414232` eval).

### Unseen-Player Generalization (`inv_freq_alpha_0.6` vs `baseline_argmax`)
| Subset | N | Baseline Macro-F1 | Adjusted Macro-F1 | Delta |
|---|---:|---:|---:|---:|
| `eval_all_seen_players` | 20,631 | 0.383026 | 0.424919 | +0.041893 |
| `eval_unseen_batter` | 4,270 | 0.354196 | 0.387657 | +0.033461 |
| `eval_unseen_bowler` | 4,411 | 0.347432 | 0.370985 | +0.023552 |
| `eval_unseen_any_player` | 11,306 | 0.352709 | 0.394407 | +0.041698 |
| `full25_unseen_any_player` | 22,376 | 0.362647 | 0.394628 | +0.031981 |

### Artifacts
- `artifacts/exp002/decision_rule.json`
- `artifacts/exp002/val_adjusted_preds.csv`
- `artifacts/exp002/metrics.json`

---

## SUB001 — Full 2022–2025 Refit (EXP001 + EXP002)
- **Date:** 2026-12-21
- **Script:** `src/train_sub001.py`
- **Feature Pipeline:** `src/features.py` (`build_features`, `74` features: `20` categorical, `54` numeric)
- **Training Data:** All `2022–2025` rows (`256,529` rows)
- **Model & Config:** `CatBoostClassifier` (`loss_function='MultiClass'`, `eval_metric='MultiClass'`, `iterations=610`, `learning_rate=0.1199510023`, `max_ctr_complexity=1`, `one_hot_max_size=16`, `random_seed=42`, `task_type='CPU'`, `thread_count=-1`, final train MultiClass loss `1.2239815`).
- **Decision Rule Applied:** `artifacts/exp002/decision_rule.json` (`inv_freq_alpha_0.6`, unchanged multipliers `{dot: 1.0, double: 2.609272, extra: 3.192149, four: 1.86276, single: 1.065755, six: 1.775422, wicket: 2.26132}`).
- **Runtime:** feature engineering `0.60s`, model fit `917.31s`, test prediction `0.05s`, total `920.56s`.
- **Verification:** `30,000` prediction rows (`30,001` CSV lines), `columns == ['id', 'label']`, exact `id` match to `test.csv` and `sample_submission.csv`, `0` duplicate IDs, `0` missing values, all labels valid, probability row sums in `[1.0 - 4e-16, 1.0 + 4e-16]`.

### 2026 Test Predicted Class Distribution (`N = 30,000`)
| Class | Raw `argmax` Count | Raw `argmax` % | `SUB001` Adjusted Count | `SUB001` Adjusted % |
|---|---:|---:|---:|---:|
| `dot` | 11,400 | 38.0000% | 8,081 | 26.9367% |
| `double` | 107 | 0.3567% | 1,955 | 6.5167% |
| `extra` | 366 | 1.2200% | 1,312 | 4.3733% |
| `four` | 2,343 | 7.8100% | 3,452 | 11.5067% |
| `single` | 10,757 | 35.8567% | 7,134 | 23.7800% |
| `six` | 3,154 | 10.5133% | 4,133 | 13.7767% |
| `wicket` | 1,873 | 6.2433% | 3,933 | 13.1100% |

### Artifacts
- `artifacts/sub001/model.cbm`
- `artifacts/sub001/test_probs.csv`
- `artifacts/sub001/submission.csv`
- `artifacts/sub001/metadata.json`

---

## EXP003 — Leakage-Safe Historical Batter & Bowler Outcome Profiles
- **Date:** 2026-12-21
- **Script:** `src/train_exp003.py`
- **Feature Pipeline:** `src/features.py` (`build_features(..., include_player_history=True)`, `90` features: `20` categorical, `70` numeric; `include_player_history=False` preserves EXP001 `74`-column parity identically).
- **Historical Profile Construction:** Strictly earlier seasons (`season < row_season`) for `batter_id` and `bowler_id`:
  - `batter_hist_n`, `batter_hist_prob_<7 classes>` smoothed with $m = 30.0$ toward `role` prior (smoothed with $10.0$ toward overall `< season` prior).
  - `bowler_hist_n`, `bowler_hist_prob_<7 classes>` smoothed with $m = 30.0$ toward `bowl_style` prior (smoothed with $10.0$ toward overall `< season` prior).
  - `2022` rows (`< 2022` empty): `hist_n = 0` and uniform `1/7` priors (`0` label leakage).
  - Unseen players in `2023–2025`: `hist_n = 0` and strictly earlier-season `role`/`bowl_style` prior.
- **Model & Split:** Identical EXP001 CatBoost config (`iterations=1000`, `early_stopping_rounds=50`, `max_ctr_complexity=1`, `one_hot_max_size=16`, `random_seed=42`, `task_type='CPU'`, auto `lr=0.119951`); `2022–2024` train (`192,201`) / `2025` val (`64,328`).
- **Convergence & Runtime:** Best iteration `458` (`459` trees vs `610` in EXP001); feature build `2.82s`, model fit `1091.74s`, total `1110.88s`.

### Overall Comparison on Identical `2025` Validation Rows
| Model + Rule | Full `2025` Macro-F1 | Full `2025` Acc | Full `2025` Log Loss | Untouched `eval` Macro-F1 | Untouched `eval` Log Loss |
|---|---:|---:|---:|---:|---:|
| `EXP001_argmax` | 0.376402 | 0.505752 | 1.315591 | 0.373114 | 1.323746 |
| `EXP003_argmax` | 0.378628 | 0.504088 | 1.312653 | 0.378089 | 1.321149 |
| `EXP001 + EXP002_rule` | 0.415194 | 0.472842 | 1.315591 | 0.414378 | 1.323746 |
| **`EXP003 + EXP002_rule`** | **0.417292** | 0.472438 | **1.312653** | **0.415202** | **1.321149** |

### Per-Class Performance (Full `2025`, Frozen EXP002 Rule)
| Class | Support | EXP001+002 F1 | EXP003+002 Prec | EXP003+002 Rec | EXP003+002 F1 | Delta F1 |
|---|---:|---:|---:|---:|---:|---:|
| `dot` | 19,780 | 0.5725 | 0.6016 | 0.5463 | 0.5726 | +0.0002 |
| `double` | 4,111 | 0.2276 | 0.2129 | 0.2467 | 0.2286 | +0.0010 |
| `extra` | 2,883 | 0.2959 | 0.2970 | 0.3333 | **0.3141** | **+0.0182** |
| `four` | 7,401 | 0.4095 | 0.3890 | 0.4271 | 0.4072 | -0.0023 |
| `single` | 17,953 | 0.4961 | 0.5454 | 0.4517 | 0.4942 | -0.0019 |
| `six` | 7,236 | 0.4914 | 0.4358 | 0.5601 | 0.4902 | -0.0012 |
| `wicket` | 4,964 | 0.4134 | 0.3763 | 0.4605 | 0.4142 | +0.0008 |

### Unseen-Player Performance & 20-Seed Match Stability (Frozen EXP002 Rule)
| Subset | N | EXP001+002 F1 | EXP003+002 F1 | Delta F1 | EXP001 LogLoss | EXP003 LogLoss | Delta LogLoss |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full25_all_seen` | 41,952 | 0.425977 | 0.428572 | +0.002595 | 1.289534 | 1.285069 | -0.004466 |
| `full25_unseen_batter` | 8,426 | 0.384231 | 0.390598 | +0.006367 | 1.395254 | 1.391412 | -0.003842 |
| `full25_unseen_bowler` | 8,992 | 0.369974 | 0.366489 | -0.003484 | 1.413618 | 1.421946 | +0.008327 |
| `full25_unseen_any_player` | 22,376 | 0.394628 | 0.395839 | +0.001211 | 1.364444 | 1.364371 | -0.000073 |
| `eval_unseen_any_player` | 11,306 | 0.394407 | 0.393272 | -0.001135 | 1.366468 | 1.368826 | +0.002358 |

- **20-Seed 1-Delivery-Per-Match Stability (Frozen EXP002 Rule):**
  - Full `2025` (`N = 1,150`/seed): `EXP001+002` `0.417739 (std=0.016507)` → `EXP003+002` **`0.418560 (std=0.014103)`**
  - Untouched `eval` (`N = 575`/seed): `EXP001+002` `0.413644 (std=0.019306)` → `EXP003+002` **`0.414848 (std=0.022739)`**

### Artifacts
- `artifacts/exp003/model.cbm`
- `artifacts/exp003/val_probs.csv`
- `artifacts/exp003/metrics.json`
- (`artifacts/sub001/` preserved untouched as fallback)

- **Leaderboard Result (SUB001):** `Public F1 = 0.4315`, `Rank = 23`, `Uploads = 1/10`.

---

## EXP004 — Targeted Simulator Behaviour Analysis (Read-Only)
- **Date:** 2026-12-21
- **Script:** `src/exp004_simulator_eda.py` (no CatBoost retraining, no permanent pipeline changes, no submission).

### Key Findings
1. **Multi-step Over Transitions (`t-1`, `t-2`, `t-3`):**
   - Beyond `t-1` (`delivery > 2`), `t-2 == t-1` boosts same-outcome rates by `+17.11 pp` (`.`), `+13.43 pp` (`1`), `+6.58 pp` (`2`), `+23.13 pp` (`4`), `+24.42 pp` (`6`), `+23.29 pp` (`W`), and `+7.22 pp` (`wd`).
   - Beyond `t-2 == t-1` (`delivery > 3`), `t-3 == t-1` adds another `+7.76 pp` (`.`), `+12.57 pp` (`1`), `+18.25 pp` (`4`), `+14.07 pp` (`6`), `+15.94 pp` (`W`), and **`+25.49 pp`** (`wd`: `47.00%` vs `21.50%`).
2. **Consecutive Streak Lengths (`1 → 2 → 3 → 4+` within over):** Repetition probability grows strongly across `.`, `1`, `4`, `6`, and `W`, whereas **`extra` repetition is not strictly monotonic** (`23.58%` at `len=1` dips slightly to `22.00%` at `len=2` before surging to `37.56%` at `len=3` and `57.69%` at `len=4+`; `double` also peaks at `len=2` `19.79%`):
   - `. → dot`: `39.87% → 53.28% → 58.11% → 65.74%` (`N = 42,179 / 14,061 / 6,014 / 3,611`)
   - `1 → single`: `34.85% → 45.80% → 48.92% → 62.17%` (`N = 41,432 / 11,917 / 4,450 / 2,366`)
   - `4 → four`: `25.87% → 42.57% → 58.41% → 62.28%` (`N = 17,635 / 3,674 / 1,207 / 676`)
   - `6 → six`: `32.21% → 49.64% → 59.41% → 67.47%` (`N = 17,075 / 4,623 / 1,897 / 1,199`)
   - `W → wicket`: `24.18% → 43.16% → 54.68% → 67.84%` (`N = 12,432 / 2,092 / 523 / 171`)
   - `wd → extra`: `23.58% → 22.00% → 37.56% → 57.69%` (`N = 8,554 / 2,009 / 442 / 390`)
3. **Controlled Persistence & Fast Prototype Verification:**
   - Inside a fixed homogeneous stratum (`pace`, `bat`, `yorker_field`, `innings=1`, `career_sr 130–150`, `career_econ 7.5–9.0`, `N = 3,566`), `t-1` retains large lifts (`six`: `+24.18 pp`, `four`: `+18.73 pp`, `extra`: `+17.39 pp`, `dot`: `+16.20 pp`).
   - Fast `HistGradientBoostingClassifier` (`2022–2024 → 2025`): controls only `1.402508` LogLoss → `+ t1`: `1.392807` (`-0.009701`) → `+ t2 + t3 + streak_len + extra_streak`: **`1.387808`** (`-0.004999` additional gain).
4. **`dew × bowl_style × extra_streak` Interaction:**
   - Spin bowlers suffer a `2.74x` (`+5.81 pp`) `extra` surge in dew (`3.34% → 9.15%`, e.g., `off_spin` `4.31% → 10.63%`, `leg_spin` `2.75% → 8.88%`) vs `1.60x` (`+2.57 pp`) for pace (`4.31% → 6.88%`).
   - For spin with `dew = 0`, `extra_streak` `1 → 2+` is flat (`20.33% → 20.00%`), whereas with `dew = 1` it climbs (`28.65% → 33.98%`).
5. **Season Consistency (`2022–2025`):** All effects hold across all 4 seasons (`6→six` `37.2%–41.0%`, `len>=2` `53.3%–57.3%`; `wd→extra` `22.8%–27.6%`, `len>=2` `27.3%–32.0%`; `spin extra dew=0/1`: `3.0%–3.7%` vs `7.9%–11.7%`).
6. **Gaps Remaining in 90-Feature Pipeline (`EXP003` Calibration Gaps on `2025`):**
   - `4` streak `len>=2 / len>=3`: `+7.48 pp` / `+12.12 pp` actual vs EXP003 predicted probability (`N = 1,528 / 539`)
   - `wd` streak `len>=3`: `+8.14 pp` (`43.81%` actual vs `35.68%` pred, `N = 194`)
   - `6` streak `len>=3`: `+3.62 pp` (`N = 702`); `1` streak `len>=3`: `+3.44 pp` (`N = 1,722`); `.` streak `len>=3`: `+3.40 pp` (`N = 2,406`)
   - `spin, dew = 1 -> extra`: `+1.63 pp` (`7.92%` actual vs `6.29%` pred, `N = 3,169`)

### Recommended Features (Max 5, Evidence-Backed)
1. `this_over_prev2`: token at `t-2` in `this_over` (`'NONE'` if `<2` balls).
2. `this_over_prev3`: token at `t-3` in `this_over` (`'NONE'` if `<3` balls).
3. `this_over_streak_len`: trailing consecutive run length of `this_over_last` (`0` at `delivery == 1`).
4. `this_over_extra_streak`: trailing consecutive `wd` count at the end of `this_over`.
5. `dew_x_bowl_style`: categorical interaction combining `dew` and `bowler_bowl_style`.

---

## EXP005 — Sequence-Aware CatBoost Extension of EXP003
- **Date:** 2026-12-21
- **Script:** `src/train_exp005.py` (single training run)
- **Feature Pipeline:** `src/features.py` (`build_features(..., include_player_history=True, include_sequence_features=True)`, `95` features = `90` EXP003 features + `5` new features: `this_over_prev2`, `this_over_prev3`, `this_over_streak_len`, `this_over_extra_streak`, `dew_x_bowl_style`; `23` categorical, `72` numeric).
- **Model & Validation Protocol:** Identical EXP001/EXP003 CatBoost config (`iterations=1000`, `early_stopping_rounds=50`, `max_ctr_complexity=1`, `one_hot_max_size=16`, `random_seed=42`, `task_type='CPU'`, auto `lr=0.119951`) and frozen EXP002 rule (`inv_freq_alpha_0.6`). Note: `2025` (including `dev_eval`) serves as development validation.
- **Convergence & Runtime:** Best iteration `329` (`330` trees vs `459` in EXP003); feature build `3.01s`, model fit `648.59s`, total `670.91s`.
- **Success Criterion (`>= +0.005` Macro-F1 over EXP003):** **NOT MET** (`+0.000554` full `2025`, 95% match-bootstrap CI `[-0.001903, +0.003024]`).

### Overall Comparison (`2025` Development Validation)
| Model + Rule | Full `2025` Macro-F1 (`N=64,328`) | Full `2025` Acc | Full `2025` Log Loss | Dev `eval` Macro-F1 (`N=31,937`) | Dev `eval` Log Loss |
|---|---:|---:|---:|---:|---:|
| `EXP003_argmax` | 0.378628 | 0.504088 | **1.312653** | 0.378089 | **1.321149** |
| `EXP005_argmax` | 0.373984 | 0.504291 | 1.313623 | 0.372508 | 1.322945 |
| `EXP003 + EXP002_rule` | 0.417292 | 0.472438 | **1.312653** | 0.415202 | **1.321149** |
| `EXP005 + EXP002_rule` | **0.417845** | 0.474428 | 1.313623 | **0.416233** | 1.322945 |

### Paired Match-Level Bootstrap Confidence Intervals (`EXP005 - EXP003`, `B = 1,000`, Seed 42)
| Evaluation Slice & Rule | Matches | Observed Delta | 95% Bootstrap CI | `P(Delta > 0)` |
|---|---:|---:|---|---:|
| Full `2025` (EXP002 rule) | 1,150 | +0.000554 | `[-0.001903, +0.003024]` | 0.658 |
| Full `2025` (raw `argmax`) | 1,150 | -0.004644 | `[-0.007472, -0.001847]` | 0.000 |
| Dev `eval` (EXP002 rule) | 575 | +0.001031 | `[-0.002277, +0.004310]` | 0.706 |

### Per-Class Performance (Full `2025`, Frozen EXP002 Rule)
| Class | Support | EXP003+002 F1 | EXP005+002 Prec | EXP005+002 Rec | EXP005+002 F1 | Delta F1 |
|---|---:|---:|---:|---:|---:|---:|
| `dot` | 19,780 | 0.5726 | 0.6005 | 0.5458 | 0.5718 | -0.0008 |
| `double` | 4,111 | 0.2286 | 0.2209 | 0.2377 | 0.2290 | +0.0004 |
| `extra` | 2,883 | 0.3141 | 0.2979 | 0.3281 | 0.3123 | -0.0018 |
| `four` | 7,401 | 0.4072 | 0.3926 | 0.4297 | 0.4103 | +0.0031 |
| `single` | 17,953 | 0.4942 | 0.5427 | 0.4618 | 0.4990 | +0.0048 |
| `six` | 7,236 | 0.4902 | 0.4361 | 0.5603 | 0.4905 | +0.0003 |
| `wicket` | 4,964 | 0.4142 | 0.3743 | 0.4583 | 0.4121 | -0.0021 |

### Unseen-Player Subsets & 20-Seed Match Stability (Frozen EXP002 Rule)
| Subset | N | EXP003 F1 | EXP005 F1 | Delta F1 | EXP003 LogLoss | EXP005 LogLoss | Delta LogLoss |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full25_all_seen` | 41,952 | 0.428572 | 0.427701 | -0.000871 | 1.285069 | 1.287500 | +0.002432 |
| `full25_unseen_batter` | 8,426 | 0.390598 | 0.390064 | -0.000534 | 1.391412 | 1.392799 | +0.001387 |
| `full25_unseen_bowler` | 8,992 | 0.366489 | 0.376334 | +0.009845 | 1.421946 | 1.412131 | -0.009815 |
| `full25_unseen_any_player` | 22,376 | 0.395839 | 0.399286 | +0.003447 | 1.364371 | 1.362600 | -0.001771 |
| `dev_eval_unseen_any` | 11,306 | 0.393272 | 0.394632 | +0.001360 | 1.368826 | 1.367906 | -0.000921 |

- **20-Seed Match-Sampling Stability (Frozen EXP002 Rule):**
  - Full `2025` (`N = 1,150`/seed): `EXP003` `0.418560 (std=0.014103)` → `EXP005` `0.423825 (std=0.012158)`
  - Dev `eval` (`N = 575`/seed): `EXP003` `0.414848 (std=0.022739)` → `EXP005` `0.422118 (std=0.023377)`

### Residual Calibration & New Feature Importances
- Streak calibration gaps (`actual% - pred%`) narrowed on most slices (e.g., `6 len>=2` `+2.28 → +0.35 pp`, `6 len>=3` `+3.62 → +1.77 pp`, `. len>=2` `+2.52 → +1.59 pp`, `1 len>=2` `+1.84 → +1.00 pp`, `4 len>=2` `+7.48 → +6.55 pp`, `spin dew=1` `+1.63 → +1.51 pp`), though `4 len>=3` (`+11.34 pp`) and `wd len>=3` (`+8.11 pp`) remain under-predicted.
- New feature ranks/importances: `this_over_extra_streak` (`#24`, `1.0486`), `dew_x_bowl_style` (`#43`, `0.2891`), `this_over_prev2` (`#61`, `0.1394`), `this_over_prev3` (`#63`, `0.1244`), `this_over_streak_len` (`#86`, `0.0225`).
- **Artifacts:** `artifacts/exp005/model.cbm`, `artifacts/exp005/val_probs.csv`, `artifacts/exp005/metrics.json` (`artifacts/sub001/` and all earlier artifacts preserved).

---

## EXP006 — Equal-Weight Probability Ensemble Analysis (No Retraining)
- **Date:** 2026-12-21
- **Script:** `src/exp006_ensemble_analysis.py` (runtime `34.72s`)
- **Inputs:** `artifacts/exp001/val_probs.csv`, `artifacts/exp003/val_probs.csv`, `artifacts/exp005/val_probs.csv`, `artifacts/exp002/val_adjusted_preds.csv`, and frozen `artifacts/exp002/decision_rule.json` (`inv_freq_alpha_0.6`). Verified exact alignment across all `64,328` rows (`1,150` matches) and exact class order `['dot', 'double', 'extra', 'four', 'single', 'six', 'wicket']`. Note: `2025` (including `dev_eval`) is treated as reused development validation.

### Disagreement & Complementary Wins (Frozen EXP002 Rule)
| Pair | `argmax` Disagree % | `EXP002` Disagree % | Mean Prob L1 | Only A Right % | Only B Right % |
|---|---:|---:|---:|---:|---:|
| `EXP001 vs EXP003` | 9.4749% | 12.9959% | 0.1323 | 3.9516% | 3.9112% |
| `EXP001 vs EXP005` | 9.3645% | 12.6119% | 0.1285 | 3.8102% | 3.9687% |
| `EXP003 vs EXP005` | 8.1660% | 10.8320% | 0.1101 | 3.2117% | 3.4106% |

### Individual & Ensemble Comparison (`2025` Reused Development Validation)
| Candidate | `argmax` F1 | `EXP002` F1 | `dev_eval` F1 | `EXP002` Acc | Full LogLoss | `dev_eval` LogLoss | 20-Seed Full Mean (Std) |
|---|---:|---:|---:|---:|---:|---:|---|
| `EXP001` | 0.376402 | 0.415194 | 0.414378 | 0.472842 | 1.315591 | 1.323746 | 0.417739 (0.016507) |
| `EXP003` | **0.378628** | 0.417292 | 0.415202 | 0.472438 | 1.312653 | 1.321149 | 0.418560 (0.014103) |
| `EXP005` | 0.373984 | 0.417845 | 0.416233 | 0.474428 | 1.313623 | 1.322945 | **0.423825** (0.012158) |
| `ENS_01_03` | 0.377595 | 0.417452 | **0.417969** | 0.473946 | 1.309822 | 1.318083 | 0.419287 (0.013415) |
| `ENS_01_05` | 0.376031 | 0.416979 | 0.416751 | 0.473837 | 1.310602 | 1.319283 | 0.420859 (0.013189) |
| `ENS_03_05` | 0.376648 | 0.417995 | 0.416503 | 0.474008 | 1.310175 | 1.319031 | 0.420106 (0.011444) |
| **`ENS_01_03_05` (rec)** | 0.376379 | **0.418459** | 0.417881 | **0.474599** | **1.308935** | **1.317513** | 0.420419 (0.012805) |

### Paired Match-Bootstrap CIs (`B = 1,000`, Seed 42, Frozen EXP002 Rule)
| Comparison | Delta F1 | 95% CI | `P(>0)` |
|---|---:|---|---:|
| `ENS_01_03_05 - EXP001` | **+0.003265** | `[+0.001226, +0.005389]` | **0.996** |
| `ENS_01_03_05 - EXP003` | +0.001167 | `[-0.000758, +0.002985]` | 0.864 |
| `ENS_01_03_05 - EXP005` | +0.000614 | `[-0.001353, +0.002443]` | 0.733 |
| `ENS_01_03 - EXP001` | +0.002258 | `[+0.000291, +0.004203]` | 0.992 |
| `ENS_03_05 - EXP001` | +0.002800 | `[+0.000391, +0.005276]` | 0.990 |

### Unseen-Player Performance (`ENS_01_03_05` vs `EXP001` / `EXP003` / `EXP005`)
- `full25_unseen_any_player` (`N = 22,376`): Macro-F1 **`0.401511`** (vs `0.394628` EXP001, `0.395839` EXP003, `0.399286` EXP005); LogLoss **`1.357467`** (vs `1.364444`, `1.364371`, `1.362600`).
- `dev_eval_unseen_any` (`N = 11,306`): Macro-F1 **`0.400157`** (vs `0.394407` EXP001); LogLoss **`1.361349`** (vs `1.366468` EXP001).
- `full25_unseen_batter` (`N = 8,426`): Macro-F1 **`0.393718`**, LogLoss **`1.386086`** (best of all 7).
- `full25_unseen_bowler` (`N = 8,992`): Macro-F1 `0.375443` (`+0.008954` over EXP003), LogLoss `1.408264` (`-0.013682` vs EXP003).

### Recommendation & Artifacts
- **Recommended Configuration:** **`ENS_01_03_05` + frozen `EXP002` rule (`inv_freq_alpha_0.6`)** — delivers the best overall LogLoss (`1.308935` full / `1.317513` dev_eval), highest full-2025 Macro-F1 (`0.418459`, statistically significant `+0.003265` over `EXP001`), highest unseen-player Macro-F1 (`0.401511`), and strong 20-seed stability (`0.420419 ± 0.012805`).
- **Artifacts:** `artifacts/exp006/metrics.json`, `artifacts/exp006/val_probs_ens_01_03_05.csv` (all prior artifacts preserved).

---

## EXP007 — Alternative Modelling Feasibility Study (Multinomial Logistic Regression)
- **Date:** 2026-12-21
- **Script:** `src/exp007_linear_feasibility.py` (total runtime `235.29s` < 4 min; `2022–2024` train / `2025` dev validation)
- **Prototypes Built (leakage-safe preprocessing fit strictly on `2022–2024`):**
  1. `LR_Base` (`(192201, 2469)` sparse matrix; `74.22s`, `max_iter=250`, `C=1.0`): median-imputed + missing-indicator + `StandardScaler` numerics + `OneHotEncoder` categoricals from the `95`-feature pipeline.
  2. `LR_Nonlinear` (`(192201, 2804)` sparse matrix; `149.92s`, `max_iter=250`, `C=0.5`): adds cubic `SplineTransformer(n_knots=5)` on `rrr_clip`, `batter_balls`, `batter_career_strike_rate`, `batter_career_bat_avg`, `batter_innings_sr`, `bowler_career_economy`, `bowler_career_bowl_sr`, `wickets`, `score`, `balls_remaining`, `boundary_m`; `log1p` transforms (`rrr`, `runs_req`, `batter_balls`, `bowler_balls`, `hist_n`); `log(hist_prob)` offsets for batter/bowler; batter×bowler products; and domain categorical interactions (`in_over_x_prev`, `t1_x_t2`, `streak_tok_x_len`, `pitch_x_field_plan`, `pitch_x_bowl_style`, `field_plan_x_role`, `wickets_bin_x_role`, `innings_x_over`, `dew_style_x_wdprev`).

### Model & Blend Comparison (`2025` Development Validation)
| Model / Blend | `argmax` F1 | `EXP002` F1 (`N=64,328`) | `dev_eval` F1 (`N=31,937`) | `EXP002` Acc | Full LogLoss | `dev_eval` LogLoss |
|---|---:|---:|---:|---:|---:|---:|
| `LR_Base` | 0.364563 | 0.400388 | 0.400107 | 0.464634 | 1.344726 | 1.356411 |
| `LR_Nonlinear` | 0.376920 | 0.410469 | 0.407938 | 0.471832 | 1.323376 | 1.333839 |
| `EXP006_ENS3` | 0.376379 | 0.418459 | 0.417881 | 0.474599 | 1.308935 | 1.317513 |
| `Blend_90_EXP6_10_LR_Base` | 0.376342 | 0.419887 | 0.418771 | 0.476573 | 1.305979 | 1.314905 |
| `Blend_90_EXP6_10_LR_NL` | 0.377487 | 0.420073 | **0.419682** | 0.476806 | 1.305592 | 1.314307 |
| **`Blend_80_EXP6_20_LR_NL`** | 0.378917 | **0.420881** | 0.418890 | 0.477957 | 1.303327 | 1.312182 |
| `Blend_50_EXP6_50_LR_NL` | **0.379795** | 0.419558 | 0.417495 | **0.478485** | **1.302531** | **1.311854** |

### Per-Class F1 (Frozen EXP002 Rule) & Complementarity
| Model / Blend | `dot` | `double` | `extra` | `four` | `single` | `six` | `wicket` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LR_Base` | 0.5770 | 0.2096 | 0.2808 | 0.3919 | 0.4868 | 0.4581 | 0.3986 |
| `LR_Nonlinear` | **0.5788** | 0.2234 | 0.2850 | 0.3909 | 0.4943 | 0.4893 | 0.4115 |
| `EXP006_ENS3` | 0.5741 | **0.2294** | 0.3112 | 0.4094 | 0.4968 | 0.4925 | 0.4159 |
| `Blend_90_EXP6_10_LR_NL` | 0.5760 | 0.2290 | **0.3119** | 0.4109 | 0.5002 | 0.4937 | 0.4188 |
| `Blend_80_EXP6_20_LR_NL` | 0.5764 | 0.2277 | 0.3110 | **0.4136** | **0.5016** | **0.4955** | **0.4204** |

- **Complementarity vs `EXP006_ENS3` (`EXP002` rule):**
  - `LR_Base`: `25.10%` disagreement, `mean_L1 = 0.2643`, `only_LR_right = 7.32%` vs `only_EXP6_right = 8.32%`.
  - `LR_Nonlinear`: `21.38%` disagreement, `mean_L1 = 0.2318`, `only_LR_right = 6.42%` vs `only_EXP6_right = 6.70%`.
- **Unseen-Player Impact (`Blend_90_EXP6_10_LR_NL` vs `EXP006_ENS3`):**
  - `full25_all_seen` (`41,952`): F1 `0.427286 → 0.429566`, LogLoss `1.283050 → 1.279623`
  - `full25_unseen_batter` (`8,426`): F1 `0.393718 → 0.391820`, LogLoss `1.386086 → 1.384276`
  - `full25_unseen_bowler` (`8,992`): F1 `0.375443 → 0.378837`, LogLoss `1.408264 → 1.403631`
  - `full25_unseen_any_player` (`22,376`): F1 `0.401511 → 0.401936`, LogLoss `1.357467 → 1.354280`
- **Conclusion:** **Yes — nonlinear multinomial logistic regression (`LR_Nonlinear`) provides strong complementary predictive information**, cutting `EXP006` LogLoss by up to `-0.006404` (`1.308935 → 1.302531`) and raising `EXP002` Macro-F1 by up to `+0.002422` (`0.418459 → 0.420881`).
- **Artifacts:** `artifacts/exp007/metrics.json`, `artifacts/exp007/val_probs_lr.csv` (all earlier artifacts preserved).

---

## EXP008 — Lightweight Tabular Embedding Neural Network Feasibility Study
- **Date:** 2026-12-21
- **Script:** `src/exp008_tabular_nn.py` (total runtime `58.14s`: `2.03s` feature build, `39.72s` NN fit)
- **Environment Check:** `12`-core Windows 11 CPU (no CUDA/GPU); `torch`, `tensorflow`, `jax` not installed (`lightgbm 4.7.0`, `catboost 1.2.10`, `sklearn 1.9.1`, `numpy 2.5.2` installed). Implemented a vectorized NumPy BLAS MLP (`AdamW`, `LayerNorm`, `SiLU`, `Dropout`), verified by finite-difference gradient check (`dW1 rel_err=9.42e-11`, `demb rel_err=7.68e-11`).
- **Pre-EXP008 Audit of EXP007:**
  - `id` and `label` alignment across `EXP007`, `EXP006`, `EXP002`: exact match (`lr.classes_ == ['dot', 'double', 'extra', 'four', 'single', 'six', 'wicket']`).
  - Normalization warning cause: `float32` matrix cast gave `max |sum - 1| = 2.64e-7` (`lr1`) and `2.56e-7` (`lr2`). Actual impact after `float64` normalization: `LogLoss` delta `2.90e-12` (`lr1`) / `1.31e-11` (`lr2`), `0` prediction changes.
  - Convergence warning: L-BFGS stopped at `max_iter=250` on sparse OHE IDs without hurting generalization (`1.3234` LogLoss, `-0.0064` ensemble LogLoss gain).
- **Architecture & Training (`95`-feature pipeline, `2022–2024` train / `2025` val):**
  - Numerics (`72` + `10` missing indicators = `82`): `SimpleImputer(strategy='median', add_indicator=True)` + `StandardScaler()` fit strictly on `2022–2024`.
  - Categoricals (`23`): `<UNK>` index `0` trained with `unk_mask_prob=0.05` (`emb_dim=16` for `batter_id`/`non_striker_id`/`bowler_id`, `8` for `venue_id`/`batting_team`/`bowling_team`, `4` for remaining `17` cols; total `140` emb dims). `val` `<UNK>` counts: `batter_id=8,426`, `non_striker_id=8,726`, `bowler_id=8,992`.
  - MLP (`98,803` params): `222 → 192 (LN + SiLU + Dropout 0.25) → 96 (LN + SiLU + Dropout 0.20) → 7` (multiclass cross-entropy, `AdamW lr=1e-3, wd=1e-4, batch_size=1024`, early stopping `patience=6`). Best epoch `6` (`best_val_ll=1.322812`).
  - Probability integrity: `all_finite=True`, `min_sum=1.000000000000000`, `max_sum=1.000000000000000`.

### Model & 3-Family Blend Comparison (`2025` Development Validation)
| Model / Blend | `argmax` F1 | `EXP002` F1 (`N=64,328`) | `dev_eval` F1 (`N=31,937`) | `EXP002` Acc | Full LogLoss | `dev_eval` LogLoss |
|---|---:|---:|---:|---:|---:|---:|
| `EXP008_NN` | 0.363655 | 0.410244 | 0.409762 | 0.474412 | 1.322812 | 1.332493 |
| `EXP007_LR_NL` | 0.376920 | 0.410469 | 0.407938 | 0.471832 | 1.323376 | 1.333839 |
| `EXP006_ENS3` | 0.376379 | 0.418459 | 0.417881 | 0.474599 | 1.308935 | 1.317513 |
| `EXP6_80_LR2_20` | **0.378917** | 0.420881 | 0.418890 | 0.477957 | 1.303327 | 1.312182 |
| `EXP6_90_NN_10` | 0.376014 | 0.420243 | 0.419460 | 0.477397 | 1.306276 | 1.314884 |
| `EXP6_80_NN_20` | 0.374749 | 0.420657 | **0.420004** | 0.478345 | 1.304542 | 1.313195 |
| `EXP6_75_LR2_15_NN_10` | 0.377212 | 0.421573 | 0.419987 | 0.479278 | 1.302404 | 1.311231 |
| **`EXP6_70_LR2_20_NN_10`** | 0.377914 | **0.421599** | 0.419910 | **0.479807** | **1.301633** | **1.310534** |

### Per-Class F1, Complementarity & Unseen Players
- **Per-Class F1 (`EXP008_NN` vs `EXP6_70_LR2_20_NN_10`):**
  - `EXP008_NN`: `dot=0.5827` (highest standalone!), `double=0.2148`, `extra=0.2948`, `four=0.3988`, `single=0.4976`, `six=0.4815`, `wicket=0.4015`.
  - `EXP6_70_LR2_20_NN_10`: `dot=0.5787`, `double=0.2276`, `extra=0.3096`, `four=0.4138`, `single=0.5032`, `six=0.4980`, `wicket=0.4204`.
- **Complementarity (`EXP002` rule):**
  - `EXP008_NN vs EXP006_ENS3`: `19.59%` disagreement, `mean_L1 = 0.2143`, `only_NN_right = 6.14%` vs `only_EXP6_right = 6.15%`.
  - `EXP008_NN vs EXP007_LR_NL`: `19.88%` disagreement, `mean_L1 = 0.2167`, `only_NN_right = 6.31%` vs `only_LR_right = 6.05%`.
- **Unseen-Player Subsets:**
  - `full25_unseen_bowler` (`8,992`): `EXP008_NN` alone achieves **`0.383262`** F1 / `1.404486` LogLoss (best single model); `EXP6_75_LR2_15_NN_10` achieves `0.382428` F1 / **`1.396885`** LogLoss.
  - `full25_unseen_any_player` (`22,376`): `EXP6_75_LR2_15_NN_10` reaches **`0.403305`** F1 / **`1.350405`** LogLoss (vs `0.401511` / `1.357467` in `EXP006`).
  - `full25_all_seen` (`41,952`): `EXP6_75_LR2_15_NN_10` reaches **`0.431169`** F1 / **`1.276802`** LogLoss.
- **Artifacts:** `artifacts/exp008/metrics.json`, `artifacts/exp008/val_probs_nn.csv` (all prior artifacts preserved).

---

## EXP009 — Targeted Minority-Class Error Analysis (`double` & `extra`)
- **Date:** 2026-12-21
- **Script:** `src/exp009_minority_analysis.py` (total runtime `39.58s`)
- **Base Probabilities:** Strongest EXP008 3-family ensemble `EXP6_70_LR2_20_NN_10` (`0.421599` full `2025` Macro-F1 under frozen EXP002 rule, `0.377914` `argmax` F1, `1.301633` LogLoss, `0.419910` `dev_eval` F1).

### 1. Error Profiles & `double` vs `single` Confusion
- **`double` (`N = 4,111`, `6.39%`; `TP = 963`, `FN = 3,148`, `FP = 3,390` under EXP002):**
  - Under `argmax`, only `79 / 4,111` (`1.92%`) are predicted `double`; **`2,334` (`56.77%`)** are predicted `single` and `1,118` (`27.19%`) `dot`.
  - Under frozen EXP002 (`double` mult `2.609` vs `single` `1.066`), `1,268` FNs go to `single` (`795` `dot`), and `1,594` FPs come from true `single` (`842` `dot`).
  - `double` vs `single` conditional separability (`N = 22,064`, `18.63%` double): `ROC-AUC = 0.7281`, `PR-AUC = 0.3567`. `TP` doubles occur on larger boundaries (`73.32m` vs `70.47m`), low dew (`dew = 0.025` vs `0.126` FN), and higher `batter_hist_prob_double` (`0.1020` vs `0.0722`).
- **`extra` (`N = 2,883`, `4.48%`; `TP = 934`, `FN = 1,949`, `FP = 2,216` under EXP002):**
  - `TP` extras have high `this_over_extra_streak` (`0.910` vs `0.122` FN), high `bowler_hist_prob_extra` (`0.209` vs `0.066` FN), longer `this_over_len` (`3.60` vs `2.76`), and earlier `ball` (`2.91` vs `3.38`). FNs split across `dot` (`498`), `single` (`443`), `six` (`355`), `four` (`344`).

### 2. High-Probability Slices (`2022–2024` Consistent in `2025`) & Calibration
- **`double` hot spots:** `boundary_m >= 70 & prev_ball == '2'` (`16.07%` 22–24 / `16.98%` 2025, pred `15.59%`), `prev_ball == '2' & pitch != 'slow'` (`13.64%` / `14.22%`, pred `13.47%`), `prev_ball == '2' & wide_line_field` (`15.07%` / `13.16%`, pred `13.39%`).
- **`extra` hot spots (and under-prediction):** `this_over_extra_streak >= 3` (`47.96%` 22–24 / `43.81%` 2025, pred `34.86%`, **`+8.95 pp` gap**), `bowler_hist_prob_extra >= 0.08 & prev == 'wd'` (`29.63%` / `34.17%`, pred `31.96%`), `prev == 'wd' & wide_line_field` (`31.93%` / `32.42%`, pred `28.12%`), `dew == 1 & wide_line_field` (`12.63%` / `10.96%`, pred `8.99%`), `dew == 1 & spin` (`9.62%` / `7.92%`, pred `6.60%`).
- **Calibration & PR Curves (`EXP008` Ensemble):**
  - `double`: `PR-AUC = 0.1906`, `ROC-AUC = 0.7696`, `Brier = 0.0557`, `ECE = 0.198 pp` (well calibrated across all deciles; `MaxBinaryF1 = 0.2662` @ `thr = 0.1369`, `P@R=20% = 0.2533`, `P@R=30% = 0.2207`).
  - `extra`: `PR-AUC = 0.2585`, `ROC-AUC = 0.8275`, `Brier = 0.0377`, `ECE = 0.583 pp`, `MaxBinaryF1 = 0.3238` @ `thr = 0.1210` (`P@R=10% = 0.5256`, `P@R=20% = 0.3821`, `P@R=30% = 0.3169`). Top decile (`0.0894–0.839`) under-predicts by **`+2.854 pp`** (`19.079%` pred vs `21.934%` actual); 9th decile by `+1.067 pp`.

### 3. Lightweight Binary Specialist Classifiers (`LightGBM`, `21.65s` total)
- **PR-AUC Comparison:**
  - `double`: `EXP008 = 0.1906` vs `LGB_OvR = 0.1487`, `LGB_CondDS = 0.1610`, `Blend(80/20) = 0.1894` / `0.1892`.
  - `extra`: `EXP008 = 0.2585` vs `LGB_OvR = 0.1892`, `Blend(80/20) = 0.2572`.
- **7-Class Simplex Integration + Frozen EXP002 Rule (`8` configs tested):**
  - All 8 specialist blends worsened `LogLoss` (`1.301633 → 1.301761..1.303355`).
  - Best Macro-F1 variant (`Spec_CondDS_w15`): `0.422042` (`+0.000443` full `2025`, 95% match-bootstrap CI `[-0.000499, +0.001377]`, `P(>0) = 0.809`; `dev_eval` `+0.000103`), while `double_f1` did not improve (`0.2283` vs `0.2276`–`0.2285`) and `Spec_Extra_w15/w30` dropped Macro-F1 (`-0.000741` / `-0.001457`).
- **Takeaway:** Separate LightGBM binary specialists are redundant/weaker than the 3-family joint probabilities. Actionable opportunity is calibrating `extra`'s top-decile under-confidence and updating the decision rule for the `EXP008` ensemble (closing the gap between `EXP002` `double`/`extra` F1 `0.2276`/`0.3096` and binary F1 `0.2662`/`0.3238`).
- **Artifact:** `artifacts/exp009/metrics.json` (all prior artifacts preserved).

---

## EXP010 — Retrospective Temporal Validation (`2022–2023 → 2024`) & SUB002 Audit
- **Date:** 2026-12-21
- **Script:** `src/exp010_retrospective.py` (total runtime `964.71s` / `16m 05s` within `30m` hard budget: `feature_build=1.91s`, `EXP001=436.02s`, `EXP005=395.00s`, `LR_Nonlinear=96.79s`, `EXP008_NN=15.38s`)
- **Protocol:** Train on `2022–2023` (`128,135` rows), validate on `2024` (`64,066` rows, `1,150` matches). Fixed configurations (`EXP001=610` trees, `EXP005=330` trees, `lr=0.1199510023`, `LR_Nonlinear` `C=0.5`/`max_iter=250`, `EXP008_NN=6` epochs), strictly past-only `history_df=2022–2023` (`0` `2024` labels used).
- **Methodological Limitations:** Fixed tree/epoch counts and frozen EXP002 multipliers were derived from `2025`, so `2024` serves as retrospective robustness evidence rather than completely independent confirmation; the simplified 3-model blend (`70% EXP005 + 20% LR_NL + 10% NN`) validates the multi-family strategy rather than the full 5-model EXP008 ensemble.

### Retrospective `2024` Results (`N = 64,066`, `1,150` matches)
| Model | `argmax` F1 | Frozen `EXP002` F1 | `2022–2023` `alpha=0.6` F1 | Frozen Acc | LogLoss |
|---|---:|---:|---:|---:|---:|
| `EXP001` | 0.371844 | 0.413505 | 0.413560 | 0.469656 | 1.310631 |
| `EXP005` | 0.371989 | 0.412399 | 0.412509 | 0.470234 | 1.307786 |
| `LR_Nonlinear` | 0.373053 | 0.408124 | 0.407935 | 0.471233 | 1.319354 |
| `EXP008_NN` | 0.361953 | 0.405066 | 0.405122 | **0.482362** | 1.324720 |
| **`Blend_70_05_20_LR_10_NN`** | **0.374067** | **0.418605** | **0.418564** | 0.479006 | **1.296308** |

- **2024 Per-Class F1 (Frozen EXP002 / `2022–2023` `alpha=0.6` for `Blend`):**
  - `Blend` (Frozen EXP002): `dot=0.5817`, `double=0.2203`, `extra=0.3032`, `four=0.3965`, `single=0.4920`, `six=0.5137`, `wicket=0.4228`.
  - `Blend` (`2022–2023 alpha=0.6`): `dot=0.5828`, `double=0.2190`, `extra=0.3033`, `four=0.3964`, `single=0.4923`, `six=0.5137`, `wicket=0.4223`.
- **2024 Paired Match-Bootstrap CI (`B = 1,000`, `1,150` matches):**
  - Frozen EXP002: `Blend - EXP001 = +0.005100` (`95% CI [+0.002573, +0.007642]`, `P(>0) = 1.000`); `Blend - EXP005 = +0.006205` (`95% CI [+0.004395, +0.008018]`, `P(>0) = 1.000`); `EXP005 - EXP001 = -0.001105` (`[-0.003755, +0.001840]`, `P(>0) = 0.207`).
  - `2022–2023 alpha=0.6`: `Blend - EXP001 = +0.005004` (`95% CI [+0.002427, +0.007604]`, `P(>0) = 1.000`); `Blend - EXP005 = +0.006055` (`95% CI [+0.004255, +0.007934]`, `P(>0) = 1.000`).
- **2024 Unseen-Player Subsets (`Blend` vs `EXP001` under Frozen EXP002):**
  - `2024_all_seen` (`40,414`): F1 `0.433121 → 0.436338`, LogLoss `1.278128 → 1.268093`
  - `2024_unseen_batter` (`9,863`): F1 `0.351015 → 0.362030`, LogLoss `1.424557 → 1.404216`
  - `2024_unseen_bowler` (`9,290`): F1 `0.345584 → 0.350037`, LogLoss `1.382744 → 1.348090`
  - `2024_unseen_any_player` (`23,652`): F1 `0.378935 → 0.387155`, LogLoss `1.366169 → 1.344517`
- **Same Simplified Blend on Saved `2025` Probabilities (`N = 64,328`):**
  - `Blend_70_05_20_LR_10_NN`: `argmax` F1 `0.377116`, Frozen EXP002 F1 **`0.420019`** (vs `0.415194` EXP001, `0.417845` EXP005), LogLoss **`1.303971`** (vs `1.315591`, `1.313623`). Bootstrap: `+0.004825` vs `EXP001` (`95% CI [+0.002141, +0.007438]`, `P(>0) = 1.000`), `+0.002174` vs `EXP005` (`95% CI [+0.000442, +0.004028]`, `P(>0) = 0.988`).

### SUB002 Full-Data Refitting Audit (`2022–2025`, `256,529` train → `30,000` test)
- **Requirements:**
  - Build `train` features (`2022–2025`) with `history_df=full_train` (strictly `< season` per row) and `test` (`2026`) with `history_df=full_train` (`2022–2025` histories for seen players, `2022–2025` `role`/`bowl_style` priors for the `74` `2026` debutants).
  - Fit `LR_Nonlinear` (`SimpleImputer`, `StandardScaler`, `SplineTransformer`, `OneHotEncoder`) and `EXP008_NN` (`SimpleImputer`, `StandardScaler`, vocab `<UNK>=0`) strictly on `2022–2025`.
  - Apply frozen `EXP002` multipliers (`2022–2024` `alpha=0.6`) or `2022–2025` `alpha=0.6` multipliers (`{dot: 1.0, double: 2.5984, extra: 3.1880, four: 1.8475, single: 1.0643, six: 1.7883, wicket: 2.2689}`).
- **Estimated Wall-Clock Cost (12-core CPU):**
  - Simplified 3-model ensemble (`0.70 * EXP005 + 0.20 * LR_NL + 0.10 * NN`): `EXP005` (~`790–870s`) + `LR_NL` (~`200s`) + `NN` (~`33s`) ≈ **`17–18.5 minutes`**.
  - Full 5-model EXP008 ensemble (`0.70 * (EXP001+EXP003+EXP005)/3 + 0.20 * LR_NL + 0.10 * NN`, reusing `artifacts/sub001/test_probs.csv` for `EXP001`): `EXP003` (~`1,350–1,460s`) + `EXP005` (~`790–870s`) + `LR_NL` (~`200s`) + `NN` (~`33s`) ≈ **`40–43 minutes`** (~`55–58 min` if refitting `EXP001` from scratch).
- **Artifacts:** `artifacts/exp010/metrics.json`, `artifacts/exp010/val24_probs.csv` (all prior artifacts preserved).

---

## SUB002 — Full 2022–2025 Refit of EXP010-Supported Simplified Ensemble
- **Date:** 2026-12-21
- **Script:** `src/train_sub002.py`
- **Training Data:** All `2022–2025` rows (`256,529` rows) → `2026` test (`30,000` rows) using the `95`-feature pipeline (`src/features.py`, strictly `< season` historical profiles).
- **Models & Fixed Configurations:**
  1. `CatBoost EXP005`: fixed `330` trees, `learning_rate=0.1199510023`, `max_ctr_complexity=1`, `one_hot_max_size=16`, `seed=42` (`624.80s`; final train MultiClass loss `1.2476991`).
  2. `LR_Nonlinear` (`EXP007`): `(256529, 3028)` sparse matrix fit strictly on `2022–2025`, `LogisticRegression(C=0.5, max_iter=250, solver='lbfgs', random_state=42)` (`188.50s`).
  3. `EXP008_NN`: `TabularEmbeddingMLP(192, 96)` with `StandardScaler` + missing indicators + `<UNK>=0` (`0.05` masking) fit strictly on `2022–2025`, fixed `6` epochs (`31.29s`; epoch 6 `train_ce=1.27725`).
- **Blend & Decision Rule:** `P = 0.70 * P_CatBoost + 0.20 * P_LR + 0.10 * P_NN`, followed by unchanged frozen `EXP002` multipliers (`inv_freq_alpha_0.6`).
- **Total Runtime:** `849.74s` (`feature_engineering=2.56s`, `catboost=624.80s`, `lr=188.50s`, `nn=31.29s`).
- **Verification:** `30,000` rows (`30,001` CSV lines), exact `id` match to `test.csv`, `sample_submission.csv`, and `SUB001`, `0` duplicates, `0` missing values, all labels valid, all individual & ensemble probability row sums in `[0.9999999999999996, 1.0000000000000004]`.
- **Disagreement vs `SUB001`:** `3,733 / 30,000` rows (`12.44%`).

### 2026 Test Predicted Class Distribution (`SUB002` vs `SUB001`, `N = 30,000`)
| Class | `SUB001` Count | `SUB001` % | `SUB002` Raw `argmax` Count | `SUB002` Raw `argmax` % | `SUB002` Count | `SUB002` % |
|---|---:|---:|---:|---:|---:|---:|
| `dot` | 8,081 | 26.9367% | 11,843 | 39.4767% | 8,441 | 28.1367% |
| `double` | 1,955 | 6.5167% | 75 | 0.2500% | 1,904 | 6.3467% |
| `extra` | 1,312 | 4.3733% | 421 | 1.4033% | 1,538 | 5.1267% |
| `four` | 3,452 | 11.5067% | 2,376 | 7.9200% | 3,408 | 11.3600% |
| `single` | 7,134 | 23.7800% | 10,410 | 34.7000% | 6,863 | 22.8767% |
| `six` | 4,133 | 13.7767% | 2,953 | 9.8433% | 3,862 | 12.8733% |
| `wicket` | 3,933 | 13.1100% | 1,922 | 6.4067% | 3,984 | 13.2800% |

### Artifacts
- `artifacts/sub002/catboost_exp005.cbm`
- `artifacts/sub002/test_probs_individual.csv`
- `artifacts/sub002/test_probs_ensemble.csv`
- `artifacts/sub002/submission.csv`
- `artifacts/sub002/metadata.json`
- (`artifacts/sub001/` preserved untouched)

- **Upload Status (SUB002):** Uploaded manually (`Public F1 = 0.4339`, `rank = 25`, `Uploads = 2/10`).

---

## Reproducibility Checkpoint (2026-12-21)
- **Dependency Manifest:** Created `requirements.txt` (`numpy==2.5.2`, `pandas==3.1.1`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `catboost==1.2.10`, `lightgbm==4.7.0`; verified on Python `3.14.3`, Windows 11).
- **Saved vs Missing Artifacts:**
  - `SUB001`: `model.cbm`, `test_probs.csv`, `submission.csv`, `metadata.json` saved; `train_sub001.py` requires `artifacts/exp001/model.cbm` and `artifacts/exp002/decision_rule.json`.
  - `SUB002`: `catboost_exp005.cbm`, `test_probs_individual.csv`, `test_probs_ensemble.csv`, `submission.csv`, `metadata.json` saved; `train_sub002.py` requires `artifacts/exp002/decision_rule.json` and `artifacts/exp005/metrics.json`. **Missing:** serialized `LR_Nonlinear` model + fitted `SimpleImputer`/`StandardScaler`/`SplineTransformer`/`OneHotEncoder`, and serialized `EXP008_NN` weights (`params`/`emb_specs`) + fitted `SimpleImputer`/`StandardScaler`/vocab (also unsaved in `EXP007`/`EXP008`).
- **Reproduction Commands:**
  - `SUB001`: `python src/train_exp001.py && python src/exp002_decision_rule.py && python src/train_sub001.py`
  - `SUB002`: `python src/train_exp001.py && python src/exp002_decision_rule.py && python src/train_exp003.py && python src/train_exp005.py && python src/train_sub002.py`
- **Known Warnings:** `LogisticRegression(..., max_iter=250, solver='lbfgs')` emitted `ConvergenceWarning` (reached 250-iteration limit) in `EXP007`, `EXP010`, and `SUB002`. `EXP007` `float32` sum warning (`max |sum-1| = 2.64e-7`, LogLoss delta `<= 1.31e-11`, `0` label changes) was resolved by `float64` normalization in `EXP008+`.
- **Git Readiness:** Not yet a Git repo (`no .git`, `no .gitignore`, `no remote`). Needs `.gitignore` (excluding `ml-super-over-dataset/`, `audit_bundle.zip`, `catboost_info/`, `__pycache__/`, large `*.csv` caches) before `git init` and pushing code for leaderboard code verification.

---

## EXP011 — Cross-Season Decision-Rule Optimization (`SUB002` Ensemble, `2024` & `2025`)
- **Date:** 2026-12-21
- **Script:** `src/exp011_decision_rule.py` (runtime `148.38s` within `300s` budget; zero model retraining or feature modifications)
- **Probabilities Used:** Exact `SUB002` ensemble (`0.70 * EXP005 + 0.20 * LR_Nonlinear + 0.10 * EXP008_NN`, normalized `float64`) from saved `2024` (`artifacts/exp010/val24_probs.csv`, `N = 64,066`, `1,150` matches) and `2025` (`artifacts/exp005/val_probs.csv`, `artifacts/exp007/val_probs_lr.csv`, `artifacts/exp008/val_probs_nn.csv`, `N = 64,328`, `1,150` matches).
- **Verified Baseline Reproduction:**
  - `2024` Full: `argmax` F1 = `0.374067`, Frozen `EXP002` (`alpha=0.60`) F1 = `0.418605`, LogLoss = `1.296308`.
  - `2025` Full: `argmax` F1 = `0.377116`, Frozen `EXP002` (`alpha=0.60`) F1 = `0.420019`, LogLoss = `1.303971`.
- **Match-Disjoint Splits (`seed=42`):**
  - `2024`: `575` tune matches (`31,910` rows) / `575` eval matches (`32,156` rows).
  - `2025` (exact `EXP002` split): `575` tune matches (`32,391` rows) / `575` eval matches (`31,937` rows).
- **Methodological Limitations:** Both `2024` and `2025` are treated strictly as retrospective development evidence (`SUB002` tree/epoch counts and `EXP002` originated from prior dev cycles); no optimization was performed against leaderboard scores.

### 1. Inverse-Frequency Scaling vs Bounded Class Multipliers
- **Inverse-frequency sweep (`2022–2024` priors):** `alpha = 0.60` (`frozen EXP002`) remained the joint-tune optimum (`mean_tune = 0.418447`, `tune24 = 0.415099`, `tune25 = 0.421795`; `mean_eval = 0.420001`). Using `2022–2025` priors at `alpha = 0.60` slightly degraded both eval sets (`-0.000052` on `eval24`, `-0.000429` on `eval25`).
- **5-Fold Match-CV Multiplier Stability on Tune (`dot=1.0`):** `double = 2.98 ± 0.067`, `extra = 3.07 ± 0.249`, `four = 1.57 ± 0.157`, `single = 1.12 ± 0.045`, `six = 1.30 ± 0.224`, `wicket = 1.77 ± 0.098`.

| Rule | Multipliers (`dot=1.0, dbl, ext, 4, 1, 6, W`) | `eval24` F1 (`Δ vs frz`) | `eval25` F1 (`Δ vs frz`) | `pooled_eval` (`1,150` matches) | `full24` / `full25` |
|---|---|---:|---:|---:|---:|
| `argmax_baseline` | `1.0, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00` | `0.376277 (-0.045663)` | `0.376115 (-0.041947)` | `0.376369 (-0.043776)` | `0.374067 / 0.377116` |
| `frozen_exp002_a0.60` | `1.0, 2.61, 3.19, 1.86, 1.07, 1.78, 2.26` | `0.421940 (+0.000000)` | `0.418062 (+0.000000)` | `0.420145 (+0.000000)` | `0.418605 / 0.420019` |
| `ca_2024_tune_only` | `1.0, 2.75, 3.10, 1.65, 1.10, 1.75, 1.85` | `0.424061 (+0.002121)` | `0.418808 (+0.000746)` | `0.421563 (+0.001418)` | `0.421631 / 0.420749` |
| `ca_2025_tune_only` | `1.0, 2.95, 2.75, 1.50, 1.10, 1.20, 1.75` | `0.424988 (+0.003048)` | `0.420278 (+0.002215)` | `0.422798 (+0.002654)` | `0.420994 / 0.423561` |
| `ca_joint_tune` | `1.0, 2.95, 3.05, 1.50, 1.10, 1.20, 1.70` | `0.425720 (+0.003780)` | `0.419752 (+0.001690)` | `0.422891 (+0.002746)` | `0.421754 / 0.423200` |
| `ca_joint_round01` | `1.0, 3.00, 3.00, 1.50, 1.10, 1.20, 1.70` | `0.425176 (+0.003236)` | `0.419540 (+0.001478)` | `0.422516 (+0.002372)` | `0.420928 / 0.423057` |
| `shrunk_50_exp002_ca` | `1.0, 2.78, 3.12, 1.68, 1.08, 1.49, 1.98` | `0.424123 (+0.002183)` | `0.420939 (+0.002877)` | `0.422703 (+0.002558)` | `0.421106 / 0.422529` |
| **`shrunk_50_round01`** | **`1.0, 2.80, 3.10, 1.70, 1.10, 1.50, 2.00`** | **`0.424323 (+0.002384)`** | **`0.421175 (+0.003113)`** | **`0.422915 (+0.002771)`** | **`0.421203 / 0.422220`** |

### 2. Paired Match-Bootstrap CIs (`B = 1,000` vs Frozen `EXP002`)
| Rule | `2024_eval` Delta & 95% CI | `P(>0)` | `2025_eval` Delta & 95% CI | `P(>0)` | `pooled_eval` Delta & 95% CI | `P(>0)` |
|---|---|---:|---|---:|---|---:|
| `ca_2024_tune_only` | `+0.002121 [-0.00011, +0.00435]` | `0.970` | `+0.000746 [-0.00150, +0.00303]` | `0.764` | `+0.001418 [-0.00011, +0.00290]` | `0.962` |
| `ca_2025_tune_only` | `+0.003048 [-0.00019, +0.00633]` | `0.968` | `+0.002215 [-0.00075, +0.00518]` | `0.931` | `+0.002654 [+0.00031, +0.00497]` | `0.988` |
| `ca_joint_tune` | `+0.003780 [+0.00060, +0.00710]` | `0.992` | `+0.001690 [-0.00121, +0.00469]` | `0.873` | `+0.002746 [+0.00058, +0.00491]` | `0.994` |
| `ca_joint_round01` | `+0.003236 [+0.00012, +0.00666]` | `0.978` | `+0.001478 [-0.00141, +0.00454]` | `0.851` | `+0.002372 [+0.00021, +0.00463]` | `0.982` |
| `shrunk_50_exp002_ca` | `+0.002183 [+0.00007, +0.00419]` | `0.981` | `+0.002877 [+0.00078, +0.00480]` | `0.995` | `+0.002558 [+0.00116, +0.00402]` | `0.999` |
| **`shrunk_50_round01`** | **`+0.002384 [+0.00027, +0.00443]`** | **`0.988`** | **`+0.003113 [+0.00101, +0.00516]`** | **`0.998`** | **`+0.002771 [+0.00139, +0.00424]`** | **`1.000`** |

### 3. Per-Class F1, Predicted Distributions & Seen/Unseen Subsets (`shrunk_50_round01` vs Frozen `EXP002`)
- **Why it helps:** Frozen `EXP002` over-predicted `six` (`14.90%` / `14.98%` vs `11.97%` / `11.12%` actual) and `wicket` (`10.07%` / `9.36%` vs `7.87%` / `7.66%` actual) while under-predicting `dot` (`27.06%` / `28.18%` vs `30.90%` / `30.14%`) and `single` (`25.09%` / `23.47%` vs `28.23%` / `28.28%`). Unshrunk `ca_joint_tune` moved `double` up (`8.47–9.39%`) and hurt `2024_all_seen` when rounded (`ca_joint_round01`: `-0.001695` on `2024_all_seen`), whereas `shrunk_50_round01` moderates `four`/`six`/`wicket` (`1.7/1.5/2.0`) and gently lifts `double`/`single` (`2.8/1.1`):
  - `2024_eval` (`frz → sr1` F1 | pred%): `dot` `0.5769→0.5843` (`27.06→27.93%`), `double` `0.2228→0.2313` (`5.97→7.11%`), `extra` `0.3043→0.3035` (`4.63→4.66%`), `four` `0.3966→0.3903` (`12.29→11.30%`), `single` `0.5039→0.5094` (`25.09→27.00%`), `six` `0.5190→0.5185` (`14.90→13.10%`), `wicket` `0.4300→0.4329` (`10.07→8.90%`).
  - `2025_eval` (`frz → sr1` F1 | pred%): `dot` `0.5705→0.5762` (`28.18→29.01%`), `double` `0.2345→0.2449` (`6.75→7.98%`), `extra` `0.3021→0.3022` (`4.83→4.80%`), `four` `0.4176→0.4160` (`12.44→11.55%`), `single` `0.4956→0.5022` (`23.47→25.13%`), `six` `0.4854→0.4827` (`14.98→13.24%`), `wicket` `0.4207→0.4240` (`9.36→8.29%`).
- **Seen vs Unseen-Player Subsets (`frozen → shrunk_50_round01`):**
  - `2024_all_seen` (`40,414`): `0.436338 → 0.437173` (`+0.000835`)
  - `2024_unseen_any` (`23,652`): `0.387155 → 0.392395` (`+0.005241`)
  - `2025_all_seen` (`41,952`): `0.430428 → 0.432695` (`+0.002267`)
  - `2025_unseen_any` (`22,376`): `0.400414 → 0.402406` (`+0.001992`)
- **Success Criterion Assessment (`+0.003` held-out Macro-F1 across seasons):** **Partially met** (`+0.003113` on `2025_eval`, `+0.002384` on `2024_eval`, `+0.002771` pooled across `1,150` held-out matches with `95% CI [+0.00139, +0.00424]`, `P(>0) = 1.000`). Saved `shrunk_50_round01` as the strongest simple, cross-season-consistent rule.
- **Artifacts:** `artifacts/exp011/decision_rule.json`, `artifacts/exp011/metrics.json` (all prior artifacts and `SUB001`/`SUB002` preserved untouched).

---

## SUB003 — `SUB002` Ensemble Probabilities + EXP011 `shrunk_50_round01` Decision Rule
- **Date:** 2026-12-21
- **Script:** `src/prepare_sub003.py` (runtime `0.568s`; zero retraining)
- **Inputs:** Existing `artifacts/sub002/test_probs_ensemble.csv` (`30,000` test rows) and saved `artifacts/exp011/decision_rule.json` (`shrunk_50_round01`: `dot=1.0, double=2.8, extra=3.1, four=1.7, single=1.1, six=1.5, wicket=2.0`).
- **Verification:** Class order `["dot", "double", "extra", "four", "single", "six", "wicket"]` verified; all probabilities finite and in `[0, 1]` with row sums `[1.000000000000000, 1.000000000000000]`; exact `SUB002` argmax and frozen-EXP002 reproduction confirmed; `30,000` rows (`30,001` lines), exact column/ID match to `sample_submission.csv` and `test.csv`, `0` duplicates, `0` missing values, all labels valid.
- **Disagreement:** `1,449 / 30,000` (`4.8300%`) vs `SUB002`; `3,970 / 30,000` (`13.2333%`) vs `SUB001`.

### 2026 Test Predicted Class Distribution (`SUB002` vs `SUB003`, `N = 30,000`)
| Class | `SUB002` Count | `SUB002` % | `SUB003` Count | `SUB003` % | `Δ Count` | `Δ pp` | `SUB001` % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dot` | 8,441 | 28.1367% | 8,727 | 29.0900% | +286 | +0.9533 | 26.9367% |
| `double` | 1,904 | 6.3467% | 2,227 | 7.4233% | +323 | +1.0767 | 6.5167% |
| `extra` | 1,538 | 5.1267% | 1,537 | 5.1233% | -1 | -0.0033 | 4.3733% |
| `four` | 3,408 | 11.3600% | 3,146 | 10.4867% | -262 | -0.8733 | 11.5067% |
| `single` | 6,863 | 22.8767% | 7,346 | 24.4867% | +483 | +1.6100 | 23.7800% |
| `six` | 3,862 | 12.8733% | 3,434 | 11.4467% | -428 | -1.4267 | 13.7767% |
| `wicket` | 3,984 | 13.2800% | 3,583 | 11.9433% | -401 | -1.3367 | 13.1100% |

- **Top `SUB002 → SUB003` Transitions:** `wicket → dot` (`256`), `six → single` (`223`), `four → single` (`178`), `single → double` (`110`), `six → dot` (`102`), `wicket → single` (`88`), `dot → single` (`77`).
- **Artifacts:** `artifacts/sub003/submission.csv`, `artifacts/sub003/test_probs_ensemble.csv`, `artifacts/sub003/metadata.json` (`artifacts/sub001/` and `artifacts/sub002/` preserved untouched). Not uploaded automatically.

---

## EXP012 — Targeted Predictive Feature Discovery (`2022–2024` Discovery / `2025` Dev Validation)
- **Date:** 2026-12-21
- **Scripts:** `src/exp012_feature_discovery.py` (`10.61s`), `src/exp012_prototypes.py` (`464.62s`), `src/exp012_validate_top.py` (`293.10s`). No permanent pipeline changes, expensive CatBoost retraining, or uploads.
- **Methodology:** Discovered signals on `2022–2024` (`N = 192,201`) and `2024` `SUB002` out-of-sample residuals (`EXP010`), verified against `2025` `SUB002` development-validation residuals (`1.303971` LogLoss, `0.422220` EXP011 F1, `0.420019` EXP002 F1), and tested with three lightweight controlled prototype probes:
  1. Unregularized `LGBMClassifier` (`220` trees, `lr=0.07`, `num_leaves=31`; `2022–2024 → 2025`, `BASE_95` LL `1.410571`).
  2. Regularized `LGBMClassifier` (`cat_smooth=50`, `cat_l2=50`, `180` trees; cross-season `2024` LL `1.355571` & `2025` LL `1.358369`).
  3. Shallow `LGBM` residual corrector (`40` rounds, `max_depth=3`, `lambda_l2=20`) fit on `2024` `log(P_sub002)` offset and evaluated on `2025` `SUB002` (`CTRL_context` LL `1.304788`, F1_011 `0.420968`).

### 1. Discovery & Residual Findings Across the 5 Hypotheses
1. **Smoothed Historical Batter–Bowler Matchups (`m = 15.0`, strictly `< row_season`):**
   - High sample support: `71.59%` (`N>0`) / `59.36%` (`N>=11`) in `2024`; `73.49%` / `63.32%` in `2025`; `78.05%` / `67.42%` in `2026` test.
   - `matchup_shift` correlated consistently with `SUB002` residuals for `wicket` (`r = +0.0159` / `+0.0397`; `N>=6`: `+0.0127` / `+0.0481`) and `four` (`+0.0212` / `+0.0188`; `N>=6`: `+0.0262` / `+0.0242`), but was near zero/negative for `dot`/`single`/`six`. Adding all 8 matchup columns lowered `SUB002` residual LL vs `CTRL_context` (`-0.000631`, F1 `+0.000034`) yet slightly hurt `2025` unregularized LightGBM (`+0.000235` LL, `-0.000510` F1) due to low-count noise.
2. **Current Bowler Economy, Wicket Rate & Workload (`96.90%–97.03%` valid across `2022–2025`):**
   - Raw `2022–2024` `bowler_innings_econ` Q1→Q4: `dot` `43.37% → 18.15%`, `wicket` `11.43% → 4.23%`, `six` `5.46% → 23.14%`. Workload: `bowler_balls % 6 == 0` showed `26.5%–27.7%` `dot` vs `31.3%–32.2%` off-multiple (confounded with `ball == 1`); `bb > 24` (`N=4,196` / `4,168`) showed positive `dot` residuals (`+1.49 pp` / `+0.84 pp`).
   - `in_econ` and `econ_diff` correlated consistently with `SUB002` residuals across `2024` and `2025`: `dot` (`-0.0239` / `-0.0109`), `six` (`+0.0311` / `+0.0139`), `four` (`+0.0086` / `+0.0204`), `single` (`-0.0074` / `-0.0108`).
3. **Batter vs Non-Striker Strength Differences:**
   - Strongly stratified raw outcomes (`B_mid`: `single` `26.43% → 31.79%`, `six` `11.89% → 8.17%` across NS terciles), but `SUB002` already absorbed most signal via existing player features: residual correlations flipped across `2024`/`2025` (`sr_diff` on `six`: `+0.0122` vs `-0.0108`; `avg_diff` on `four`: `+0.0040` vs `-0.0089`), and `G3_ns_diff` worsened `SUB002` residual probes (`+0.001414` LL alone, `+0.000060` vs `CTRL_context`, `-0.000514` F1 vs `CTRL`).
4. **Abrupt Numerical Thresholds (`2022–2024` cliffs & `SUB002` residuals):**
   - `required_run_rate`: abrupt step at `RRR <= 6.0` (`single` jumps from `35.57%` in `(6, 7]` to `51.43%` in `(5, 6]` and `62.79%–64.17%` below `5`; consistent across `2022–2025` at `57.72%–61.74%` vs `31.74%–33.10%` for `6 < RRR <= 12`, `N = 3,243–3,444`/season). `required_run_rate` had the highest numerical residual $R^2$ in both `2024` (`0.00113`, `(-1, 6]` `single` `+3.04 pp` vs `(6, 9]` `-3.80 pp`) and `2025` (`0.00118`, `+4.52 pp` vs `-2.72 pp`).
   - `batter_balls < 3` (`0, 1, 2` vs `3+`): `dot` drops `-13.72 pp` from `ball=2` (`52.58%`) to `ball=3` (`38.86%`) and `six` jumps `3.25% → 8.18%` (consistent `50.48%–53.57%` vs `26.57%–27.35%` `dot` across `2022–2025`, `N = 9,968–10,342`/season). Other raw cliffs (`fielders_out == 5`: `-9.34 pp` dot / `+10.22 pp` six; `wickets >= 7`) were largely captured by `SUB002`.
5. **Low-Importance Features with Class-Specific Residual Interactions:**
   - **`bat_hand_x_bowl_style`** achieved the highest residual $R^2$ of all 15 tested interactions in both `2024` (`0.00086` on `four`, `max|m|=3.14 pp`) and `2025` (`0.00167` on `dot`, `max|m|=8.56 pp`, `g_corr = +0.541`, `k=14`). Cricket-consistent residuals repeated across `2024`/`2025`: `L_off_spin` (`six` `+2.57 pp` / `+1.87 pp`, `four` `+1.90 pp` / `+1.66 pp`), `L_left_arm_spin` (`four` `-2.54 pp` / `-2.00 pp`), `R_leg_spin` (`wicket` `+1.07 pp` / `+1.28 pp`).
   - `innings_x_over` showed high cross-year group correlation (`g_corr = +0.746`, `k=10` on `six`); `dew_x_dew_prone` showed `g_corr = +0.996` (`k=3`).

### 2. Controlled Prototype Results
| Probe / Variant | `2025` ΔLogLoss | `2025` ΔMacro-F1 (`EXP011`) | `2024` ΔLogLoss | `2024` ΔMacro-F1 (`EXP011`) | `SUB002` Resid Probe (`2025`, vs `CTRL` / standalone) |
|---|---:|---:|---:|---:|---|
| `C2a_bowler_econ` (Unreg LGBM / Reg LGBM) | `-0.001669` / `+0.000646` | `+0.000104` / `-0.001715` | `—` / `+0.001140` | `—` / `+0.000871` | `ΔLL=-0.000345, ΔF1=+0.000255` (alone `ΔF1=+0.000217`) |
| `C5_hand_x_style` (Unreg / Reg LGBM) | `-0.001063` / **`-0.001730`** | `-0.000117` / `-0.000774` | `—` / **`-0.000380`** | `—` / **`+0.001110`** | `ΔLL=-0.000131, ΔF1=-0.000272` |
| `F_innings_x_over` (Reg LGBM) | `-0.000696` | `-0.001004` | `-0.000226` | `+0.000252` | *(in `G5_interactions`: Unreg LGBM `ΔLL=-0.003192, ΔF1=+0.001390`)* |
| `G4_thresholds` (`lt3, rrr<=6, rrr>=24, req<=0`) | `-0.002784` | `+0.000455` (`002: +0.001480`) | `—` | `—` | `ΔLL=+0.000035, ΔF1=-0.000381` |
| `G1_matchup_all` (`+8`) | `+0.000235` | `-0.000510` | `—` | `—` | `ΔLL=-0.000631, ΔF1=+0.000034` |
| `G3_ns_diff` (`+4`) | `-0.001573` | `-0.000174` | `—` | `—` | `ΔLL=+0.000060, ΔF1=-0.000514` |

### 3. Top Evidence-Backed Feature Recommendations (Max 3, Not Added to Pipeline Yet)
1. **`bat_hand_x_bowl_style`**: Pairs `batter_bat_hand` and `bowler_bowl_style` to supply the pairwise matchup interaction blocked by CatBoost's `max_ctr_complexity=1` and omitted from `LR_Nonlinear`. Supported by consistent `2022–2025` outcome splits (`L_off_spin` `14.70%–17.25%` `six` vs `11.17%–13.07%` `R_off_spin`), strongest `SUB002` residual $R^2$ (`0.00086`/`0.00167`, `g_corr=+0.541`), and consistent LogLoss gains in both `2024` and `2025` regularized LightGBM.
2. **`rrr_easy_le6`** (`(innings == 2) & (required_run_rate <= 6.0)`): Captures the abrupt simulator chase-control cliff at `RRR <= 6.0` (`57.72%–61.74%` `single` vs `31.74%–33.10%` in `(6, 12]`) that smooth splines and tree splits leave as `+3.04 / +4.52 pp` `SUB002` `single` residuals (`R^2 = 0.00113 / 0.00118`), contributing to `G4_thresholds`' `-0.002784` LogLoss and `+0.001480` EXP002-F1 improvement.
3. **`bowler_innings_econ`** *(recommend Bayesian-smoothed toward `bowler_career_economy` when `bowler_balls` is small)*: Fills the symmetry gap alongside `batter_innings_sr` (`96.9%–97.0%` support), aligns with `SUB002` boundary/dot residuals in both `2024` and `2025`, and was the sole feature improving standalone `SUB002` Macro-F1 (`+0.000217`) as well as reducing unregularized LightGBM LogLoss (`-0.001669`).
- **Artifact:** `artifacts/exp012/metrics.json` (`src/features.py` and all prior submissions/artifacts preserved untouched).

---

## EXP013 — Conditional Player-Skill Residual Modelling (`2024` Offset Fit → `2025` Transfer)
- **Date:** 2026-12-21
- **Script:** `src/exp013_player_residual.py` (runtime `128.18s` within `480s` budget; zero CatBoost retraining or pipeline edits)
- **Formulation:** Minimized $\sum_i \text{CE}(y_i, \text{softmax}(\log P_{\text{SUB002}, i} + X_i W)) + \frac{\alpha}{2} \|W\|_F^2$ via `L-BFGS-B` on `2024` (`N = 64,066`, `EXP010` exact `SUB002` blend offset, finite-diff gradient check `rel_err = 1.705e-09`). `OneHotEncoder(handle_unknown="ignore")` fit strictly on `2024`, ensuring unseen `2025` identities receive exact `0.0` ID adjustments.
- **Model Variants:**
  - `Resid_IDs` (`1,051` OHE cols): `batter_id + bowler_id + venue_id`.
  - `Resid_IDs_Context` (`1,066` cols): adds `bat_hand_x_bowl_style` and `rrr_easy_le6`.
  - `Resid_ContextOnly` (`15` cols): `bat_hand_x_bowl_style` + `rrr_easy_le6` only.

### 1. 5-Fold Match-Disjoint CV Inside `2024` (Leakage-Safe Regularization Check)
- Base `2024` LogLoss = `1.296308`:
  - `Resid_IDs`: OOF LogLoss monotonically favored `L2 = 25.0` (`1.274838`, `dLL = -0.021470`, `F1_011 = 0.430825`) vs `L2 = 200` (`1.287837`), `L2 = 1500` (`1.294639`), `L2 = 3000` (`1.295431`).
  - `Resid_IDs_Context`: `L2 = 25.0` (`1.274645`, `dLL = -0.021662`, `F1_011 = 0.432309`) vs `L2 = 3000` (`1.295124`).
  - `Resid_ContextOnly`: `L2 = 200.0` (`1.295436`, `dLL = -0.000872`, `F1_011 = 0.421559`).

### 2. Transfer Results to `2025` (`N = 64,328`, `1,150` matches; `B = 1,000` Match-Bootstrap)
- `Base_SUB002` `2025`: LogLoss = `1.303971`, `argmax` F1 = `0.377116`, `EXP002` F1 = `0.420019`, `EXP011` F1 = `0.422220`.

| Model (`L2 alpha`) | `2025` LogLoss (`ΔLL`) | `EXP002` F1 (`Δ`, 95% CI, `P(>0)`) | `EXP011` F1 (`Δ`, 95% CI, `P(>0)`) |
|---|---:|---|---|
| `Resid_IDs` (`25.0`, 24-CV pick) | `1.314124 (+0.010153)` | `0.415558 (-0.004461, [-0.00675, -0.00214], 0.000)` | `0.416762 (-0.005458, [-0.00782, -0.00325], 0.000)` |
| `Resid_IDs_L2_200` (`200.0`) | `1.304960 (+0.000989)` | `0.419457 (-0.000562, [-0.00214, +0.00083], 0.211)` | `0.422579 (+0.000359, [-0.00111, +0.00177], 0.671)` |
| `Resid_IDs_L2_800` (`800.0`) | `1.304023 (+0.000053)` | `0.420265 (+0.000246, [-0.00064, +0.00117], 0.678)` | `0.422178 (-0.000042, [-0.00097, +0.00093], 0.459)` |
| `Resid_IDs_L2_1500` (`1500.0`) | `1.303952 (-0.000019)` | `0.420420 (+0.000401, [-0.00027, +0.00108], 0.862)` | `0.422092 (-0.000128, [-0.00088, +0.00064], 0.381)` |
| **`Resid_IDs_L2_3000`** (`3000.0`) | **`1.303942 (-0.000029)`** | **`0.420603 (+0.000583, [+0.00006, +0.00109], 0.986)`** | **`0.422401 (+0.000181, [-0.00027, +0.00069], 0.750)`** |
| `Resid_IDs_Context` (`25.0`, 24-CV) | `1.313549 (+0.009579)` | `0.415296 (-0.004723, [-0.00712, -0.00239], 0.000)` | `0.417125 (-0.005095, [-0.00751, -0.00274], 0.000)` |
| `Resid_IDs_Context_L2_1500` | `1.303942 (-0.000029)` | `0.420024 (+0.000004, [-0.00088, +0.00077], 0.492)` | `0.421794 (-0.000427, [-0.00136, +0.00046], 0.161)` |
| `Resid_IDs_Context_L2_3000` | `1.303931 (-0.000039)` | `0.420276 (+0.000256, [-0.00042, +0.00090], 0.740)` | `0.421730 (-0.000490, [-0.00119, +0.00019], 0.091)` |
| `Resid_ContextOnly` (`200.0`) | `1.304156 (+0.000186)` | `0.419848 (-0.000172, [-0.00161, +0.00120], 0.425)` | `0.421317 (-0.000903, [-0.00220, +0.00029], 0.069)` |

### 3. Diagnosis: Why `2024` ID Residuals Do Not Transfer Strongly to `2025`
- **Training-vintage mismatch:** `2024` `SUB002` probabilities came from a `2022–2023`-trained model (unexposed to `2024` debutants/form), whereas `2025` `SUB002` was already retrained on `2022–2024` (`100%` of `2024` included). Consequently, weak regularization (`L2 = 25.0`) double-counted `2024` player effects on `vs24_all_id_seen` (`N = 48,372`: LogLoss `+0.011834`, `EXP011` F1 `-0.006378`), while unseen `2025` IDs received `0.0` ID adjustment (`vs24_unseen_both_bat_bowl` `N = 1,462`: only venue weights applied, `ΔLL = +0.002397`).
- **Context vs context-free:** Adding `bat_hand_x_bowl_style + rrr_easy_le6` slightly reduced LogLoss across matching `L2` levels (`1.303931` vs `1.303942` at `L2=3000`; `dot` F1 `0.5847` vs `0.5837`) but did not improve `EXP011` Macro-F1 (`0.421730` vs `0.422401`).
- **Success Criterion (`+0.005` Macro-F1 on `2025` without worsening LogLoss):** **NOT MET** (best non-worsening variant `Resid_IDs_L2_3000` delivers `+0.000583` `EXP002` / `+0.000181` `EXP011` F1 and `-0.000029` LogLoss).
- **Artifacts:** `artifacts/exp013/metrics.json`, `artifacts/exp013/val25_corrected_probs.csv` (`SUB002`, `SUB003`, and `SUB001` preserved untouched as fallback).

---

## EXP014 — Test Sampling & Distribution-Shift Investigation (`2025` Val vs `2026` Test)
- **Date:** 2026-12-21
- **Scripts:** `src/exp014_distribution_shift.py` (`80.89s`), `src/exp014_phase3_prototype.py` (`377.12s`; total `458.01s` < `900s` budget).

### Phase 1 — Adversarial Diagnosis (5-Fold Match-Grouped CV on `2025`, `N = 64,328` vs `2026` Test `N = 30,000`)
- Excluded `id`, `match_id`, `season`, `label`, `this_over`, `batter_id`, `non_striker_id`, `bowler_id`, `venue_id`, `batting_team`, `bowling_team`, `*_debut_season`, `*_born`, and `*_hist_*`.
- **Adversarial ROC-AUC:**
  - `Context-Only` (`45` cols): `LGBM = 0.548979` (`folds [0.5608, 0.5440, 0.5438, 0.5463, 0.5500]`, Brier `0.21735` vs `null = 0.21689`); `LR = 0.541888`.
  - `With-Player-Attributes` (`67` cols): `LGBM = 0.618450` (`folds [0.6248, 0.6288, 0.6193, 0.6204, 0.6003]`, Brier `0.20798`); `LR = 0.558014`.
- **Mechanism:** `LGBM` gains came heavily from match weather (`temperature_c`, `humidity`, `boundary_m`, `altitude_m`) distinguishing `1,150` `2025` matches from `30,000` test draws, and from continuous player career floats (`bowler_career_strike_rate`, `bowler_career_bowl_sr`, etc.) fingerprinting `2026` debutants (`mean_batter_sr` `133.10 → 132.25`, `mean_bowler_econ` `7.945 → 7.949`). Genuine structural shifts (`2025 → 2026 test`): `innings == 2` (`45.57% → 49.68%`), `over == 16` (`22.46% → 25.47%`), `batter_balls < 3` (`15.50% → 18.94%`), `prev_ball == 'W'` (`6.77% → 8.90%`), `mean_wickets` (`4.07 → 4.30`).

### Phase 2 — Density-Ratio Weights & Weighted `2025` Evaluation (`SUB001` vs `SUB002` vs `SUB003`)
| Weight Scheme | ESS % | `wicket` % | `SUB001` F1 (`LL`) | `SUB002` F1 (`LL`) | `SUB003` F1 | `SUB002-001` | `SUB003-002` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unweighted` | 100.00% | 7.717% | 0.415194 (`1.315591`) | 0.420019 (`1.303971`) | 0.422220 | +0.004825 | +0.002201 |
| `equal_match` (`1/n_match`) | 97.30% | 8.234% | 0.415730 (`1.311561`) | 0.420736 (`1.299972`) | 0.423076 | +0.005005 | +0.002340 |
| `ctx_lgb_clip_0.2_5` | 82.78% | 8.877% | 0.418930 (`1.303699`) | 0.424027 (`1.292141`) | **0.427037** | +0.005097 | **+0.003010** |
| `ctx_lgb_clip_0.1_10` | 80.68% | — | 0.419139 (`1.303275`) | 0.424333 (`1.291648`) | **0.427327** | +0.005194 | +0.002995 |
| `wp_lgb_clip_0.2_5` | 85.50% | 8.980% | 0.418718 (`1.305033`) | 0.424246 (`1.293122`) | 0.427124 | **+0.005529** | +0.002878 |
| `ctx_lr_clip_0.2_5` | 94.46% | — | 0.415519 (`1.304490`) | 0.420160 (`1.292753`) | 0.422752 | +0.004641 | +0.002593 |

### Phase 3 — Weighted vs Unweighted LightGBM Prototypes (`2024` & `2025`)
- Estimated separate OOF context-only density weights: `22–23 → 2024` (`AUC=0.4830, ESS=84.06%`), `22–23 → test` (`AUC=0.5550, ESS=87.72%`), `22–24 → test` (`AUC=0.5530, ESS=90.06%`).
- **2024 (`2022–2023 → 2024`):** `unweighted` beat all weighted models on LogLoss across every eval weight (`unw 1.355571`, `eq_match 1.350148`, `test_like 1.350222`), while `adv_22_23_to_test` worsened LogLoss (`1.359219` / `1.353952` / `1.355683`) and lowered `test_like` F1 (`0.399144` vs `0.399178`).
- **2025 (`2022–2024 → 2025`):** `unweighted` again beat weighted models on LogLoss (`unw 1.358369`, `eq_match 1.353734`, `test_like 1.346160`), while `adv_22_24_to_test` worsened LogLoss (`1.360888` / `1.356736` / `1.349803`) AND dropped `EXP011` Macro-F1 across all eval weights (`0.397434` vs `0.398961` unw; `0.400896` vs `0.402384` test_like). `equal_match` training weights worsened LogLoss (`+0.0011`–`+0.0019`) with minor F1 changes (`+0.00044` in `2025`, `-0.00059` `test_like` `2024`).
- **Conclusion:** **Do not use importance weighting during training** (reduced ESS and noisy match/weather ratios hurt calibration without transferring F1). However, `test`-like evaluation weights reinforce **`SUB003 > SUB002 > SUB001`**.
- **Artifact:** `artifacts/exp014/metrics.json` (all prior submissions and artifacts preserved).

---

## EXP015 — Controlled Learning-Objective Optimization (`EXP008` Tabular NN, `2024` & `2025`)
- **Date:** 2026-12-21
- **Script:** `src/exp015_objectives.py` (runtime `300.37s` < `900s` budget; identical `98,803`-param `TabularEmbeddingMLP`, `95` features, `seed=42`, `6` epochs, `batch_size=1024`, `AdamW lr=1e-3, wd=1e-4`, `unk_mask_prob=0.05`)
- **Numerical Gradient Verification (all `< 3.7e-08` rel_err on `W1` & `emb_0`):** `ce` (`8.40e-09` / `1.81e-08`), `weighted_ce` (`3.59e-08` / `3.09e-09`), `focal` (`3.68e-08` / `2.81e-09`), `balanced_softmax` (`2.59e-08` / `1.09e-08`).
- **Probability Calibration Protocol:**
  - `weighted_ce` (`alpha=0.5`, mean weight `1.0` on train): debias logits via $z - \log w_c$ to recover calibrated posteriors before `LogLoss`, `EXP002`/`EXP011` multipliers, or ensembling.
  - `balanced_softmax`: unshifted $z$ outputs balanced probabilities ($\alpha=1.0$); $z + \log \pi_{\text{train}}$ recovers calibrated posteriors.
  - `focal` (`gamma=2.0`): 1-parameter temperature scalar fit strictly on training logits (`t = 1.3198` on `2025`, `1.3164` on `2024`).

### 1. `2025` Temporal Validation (`2022–2024 → 2025`, `N = 64,328`, `1,150` matches; `Base SUB002`: `LL=1.303971`, `EXP002=0.420019`, `EXP011=0.422220`, `testW_011=0.427037`)
| Objective | `raw_ll` / `cal_ll` | `raw_arg` F1 | `blind_raw_011` F1 | `cal_002` F1 | `cal_011` F1 (`testW`) | `ens_ll` (`011` F1 / `testW`) |
|---|---:|---:|---:|---:|---|---|
| `ce` (control) | `1.322812` / `1.322812` | `0.363655` | `0.413559` | `0.410244` | **`0.413559`** (`0.418576`) | `1.303971` (`0.422220` / `0.427037`) |
| `weighted_ce` (`a=0.5`) | `1.359305` / `1.323773` | **`0.408617`** | `0.378826` *(collapses)* | **`0.410340`** | `0.412586` (`0.416862`) | `1.303919` (`0.422192` / `0.427001`; `002: 0.420502`) |
| `focal` (`gamma=2.0`) | `1.342213` / `1.337586` | `0.366204` | `0.403038` | `0.407798` | `0.412578` (`0.416690`) | **`1.303882`** (`0.422275` / `0.427026`) |
| `balanced_softmax` | `1.493661` / `1.323221` | `0.389695` | `0.317571` *(collapses)* | `0.410218` | `0.412980` (`0.417850`) | `1.303942` (**`0.422492`** / **`0.427344`**) |

### 2. `2024` Temporal Validation (`2022–2023 → 2024`, `N = 64,066`, `1,150` matches; `Base SUB002`: `LL=1.296308`, `EXP002=0.418605`, `EXP011=0.421203`, `testW_011=0.424994`)
| Objective | `raw_ll` / `cal_ll` | `raw_arg` F1 | `blind_raw_011` F1 | `cal_002` F1 | `cal_011` F1 (`testW`) | `ens_ll` (`011` F1 / `testW`) |
|---|---:|---:|---:|---:|---|---|
| `ce` (control) | `1.324720` / `1.324720` | `0.361953` | `0.407444` | `0.405066` | `0.407444` (`0.410529`) | `1.296308` (`0.421203` / `0.424994`) |
| `weighted_ce` (`a=0.5`) | `1.351657` / **`1.324251`** | **`0.402195`** | `0.386987` | `0.406277` | `0.408423` (`0.411521`) | **`1.296208`** (`0.421110` / `0.424882`; `002: 0.419173`) |
| `focal` (`gamma=2.0`) | `1.337431` / `1.334763` | `0.365278` | `0.404891` | `0.405709` | `0.408161` (`0.411400`) | `1.296223` (`0.421105` / `0.424860`) |
| `balanced_softmax` | `1.480988` / `1.324751` | `0.393731` | `0.323690` | **`0.406528`** | **`0.408444`** (**`0.411819`**) | `1.296288` (**`0.421276`** / **`0.425069`**) |

### 3. Bootstrap CIs, Per-Class Trade-offs & Predicted Distributions (`B = 1,000`)
- **Bootstrap (`cal_011` standalone vs `ce`):**
  - `2025`: `weighted_ce -0.000973` (`[-0.002512, +0.000654]`, `P=0.137`), `focal -0.000981` (`[-0.003013, +0.001092]`, `P=0.186`), `balanced_softmax -0.000579` (`[-0.001780, +0.000738]`, `P=0.191`).
  - `2024`: `weighted_ce +0.000979` (`[-0.000582, +0.002536]`, `P=0.884`), `focal +0.000717` (`[-0.001251, +0.002732]`, `P=0.767`), `balanced_softmax +0.001001` (`[-0.000467, +0.002478]`, `P=0.917`).
- **Bootstrap (`ens011` vs `SUB002` / `ens002` vs `SUB002`):**
  - `balanced_softmax` `ens011`: `+0.000272` (`[-0.000130, +0.000673]`, `P=0.906`) on `2025`, `+0.000074` (`[-0.000370, +0.000493]`, `P=0.642`) on `2024`.
  - `weighted_ce` `ens002`: `+0.000483` (`P=0.961`) on `2025`, `+0.000568` (`P=0.968`) on `2024` (but `-0.000028` / `-0.000093` under `EXP011`).
- **Per-Class F1 (`2025` `cal_011`, `ce → focal / weighted_ce / balanced_softmax`):** `focal` lifts minority `double` (`0.2284 → 0.2487` in `2025`; `0.1794 → 0.2067` in `2024`) and `wicket` (`0.3980 → 0.4118`; `0.3972 → 0.4111`) at the cost of `dot` (`0.5882 → 0.5681`) and `single` (`0.5026 → 0.4827`), predicting more `double`/`wicket` (`8.18%`/`8.99%` vs `ce` `6.79%`/`7.21%`) and degrading calibrated LogLoss (`+0.0148` `2025`, `+0.0100` `2024`). `weighted_ce` and `balanced_softmax` calibrated predictions stay closely aligned with `ce`.
- **Success Criterion (`+0.005` standalone or `+0.003` ensemble with cross-season consistency):** **NOT MET** (once post-hoc prior calibration is applied properly, `CE_Control` remains optimal on `2025`, and ensemble complementarity stays `< 0.0003` under `EXP011`).
- **Artifact:** `artifacts/exp015/metrics.json` (all prior artifacts preserved).

---

## EXP016 — Controlled CatBoost Capacity & Regularization Optimization (`25m` Hard Budget)
- **Date:** 2026-12-21
- **Script:** `src/exp016_catboost_capacity.py` (total runtime `1338.14s` / `22m 18s` inside `1,500s` budget; identical `95` features, `max_ctr_complexity=1`, `one_hot_max_size=16`, `seed=42`, `2022–2024 → 2025`)
- **Pre-Training Cost Estimate:** `EXP005` (`380` trees in `648.6s`, `~1.71s/tree`). Config A (`depth=6, lr=0.05, l2=10`) estimated `~18–25 min`; Config B (`depth=7`) estimated `~30–45 min`. Prioritized Config A first.
- **Training Trajectory & Budget Cutoff (`Config A: depth=6, lr=0.05, l2_leaf_reg=10`):**
  - Observed `~2.12s/tree`, stopping cleanly at the `1,320s` callback budget guard (`iter = 613`, `best_iter = 612`, `fit = 1300.65s`).
  - Trajectory (`iter`: `train_ll → val_ll`): `1` (`1.9035 → 1.9010`), `200` (`1.3179 → 1.3475`), `400` (`1.2793 → 1.3231`), `500` (`1.2687 → 1.3188`), `600` (`1.2600 → 1.3157`), `613` (`val_ll = 1.315398`). `val_ll` was still declining (`-0.0014` over `550→600`) when the budget guard triggered at `~78%` of `EXP005`'s effective gradient mass (`lr*iter = 30.65` vs `39.5`); therefore **do not treat this budget cutoff as definitive failure of slow-LR CatBoost**.

### Checkpoint Learning Curve & Comparison vs `EXP005` Control (`2025`)
| Model / Checkpoint | `full_logloss` | `dev_eval_LL` | `test_w_LL` | `argmax_F1` | `EXP002_F1` | `EXP011_F1` | `testW_011_F1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `EXP005_Control` (`330` trees, `lr=0.12, l2=3`) | **1.313623** | **1.322945** | **1.301968** | **0.373984** | **0.417845** | **0.419079** | **0.423439** |
| `Config_A @ 200 trees` | 1.347539 | — | — | — | 0.405998 | 0.408246 | 0.412797 |
| `Config_A @ 400 trees` | 1.323053 | — | — | — | 0.413607 | 0.415554 | 0.419669 |
| `Config_A @ 600 trees` | 1.315680 | — | — | — | 0.414991 | 0.417679 | 0.422294 |
| `Config_A @ 613 trees` (`budget cutoff`) | 1.315398 | 1.323456 | 1.303722 | 0.372025 | 0.415548 | 0.417311 | 0.421654 |

- **Per-Class F1 (`EXP011`, `EXP005 → Config_A@613`):** `dot` `0.5787→0.5775`, `double` `0.2384→0.2306`, `extra` `0.3109→0.3081`, `four` `0.4065→0.4039`, `single` `0.5050→0.5040`, `six` `0.4877→0.4869`, `wicket` `0.4063→0.4100`.
- **Bootstrap (`Config_A@613 - EXP005`, `B=1,000`):** `-0.002297` (`EXP002`, 95% CI `[-0.00462, -0.00008]`, `P=0.025`), `-0.001768` (`EXP011`, 95% CI `[-0.00408, +0.00062]`, `P=0.082`).
- **SUB002 Compatibility (`0.70*Config_A + 0.20*LR_NL + 0.10*NN` vs `SUB002`):** LogLoss `1.305292` (vs `1.303971`), `EXP002 F1 = 0.419007` (`-0.001013`), `EXP011 F1 = 0.422285` (`+0.000064`, 95% CI `[-0.00174, +0.00199]`, `P=0.539`), `testW_011 = 0.426998` (vs `0.427037`).
- **Config B & 2024 Check:** Skipped cleanly (`161.9s < 300s` remaining budget). Target (`+0.010` over `EXP005`) not achieved within the 25-minute CPU budget.
- **Artifacts:** `artifacts/exp016/model_a.cbm`, `artifacts/exp016/val25_probs_a.csv`, `artifacts/exp016/metrics.json` (all prior submissions/artifacts preserved).

---

## EXP018 — Conditional Player Profiles & Categorical Interactions (`2022–2024 → 2025`)
- **Date:** 2026-12-21
- **Scripts:** `src/exp018_features.py` (5-fold match-grouped `StratifiedGroupKFold` OOF marginal & conditional encoder), `src/exp018_run.py`, `src/exp018_eval_c.py`
- **Leakage Checks:** Verified zero `match_id` overlap across all 5 training OOF folds (`fit ~153.8k / oof ~38.4k` rows), exact row sum `== 1.0` (`atol=1e-9`) across all 7 probability blocks, `val_df` label-permutation bit-exact invariance (`X_tr` & `X_va` unchanged), and `2022` non-uniform coverage (`batter_hist_n` mean `376.56`, `prob_wicket` std `0.0724`).
- **Setup:**
  - **Experiment A (`EXP_A_CTR2`):** Exact `EXP005` `95`-feature pipeline & CatBoost config (`iterations=1000, es=50, one_hot_max_size=16, seed=42`), changing only `max_ctr_complexity=2`.
  - **Experiment B (`EXP_B_OOF_COND`):** `EXP005` `max_ctr_complexity=1` + `135` features: replaced the `16` earlier-season marginal `batter_hist_*` / `bowler_hist_*` features with match-grouped 5-fold OOF marginal profiles (eliminating `2022` uniform `1/7` priors) and added `5 × (1 count + 7 Bayesian independence-shrunk probs)` conditional profiles for `batter_id × pace_spin` (`m=20`), `batter_id × field_plan` (`m=15`), `batter_id × bowl_style` (`m=15`), `bowler_id × field_plan` (`m=15`), and `venue_id × pitch` (`m=30`).
  - **Experiment C (Gate-Guided Combine/Blend):** Rejected `max_ctr_complexity=2` (failed badly in Exp A); evaluated `EXP_B_OOF_COND` blended with `EXP005` / `EXP006` / `SUB002` components without redundant retraining.

### Comparison (`2025` Validation, `N = 64,328`, `1,150` matches)
| Candidate | Runtime (`fit/tot`) | LogLoss (`testW_LL`) | `argmax` F1 | `EXP002` F1 (`testW`) | `EXP011` F1 (`testW`) | Unseen-Any F1 (`LL`) | `ΔEXP002` / `ΔEXP011` vs `SUB002` |
|---|---|---:|---:|---:|---:|---:|---:|
| `EXP005_Control` (`95` feat, `CTR=1`) | `648.6s / 670.9s` | `1.313623` (`1.301968`) | `0.373984` | `0.417845` (`0.421660`) | `0.419079` (`0.423439`) | `0.399286` (`1.362600`) | `-0.002174` / `-0.003141` |
| `EXP_A_CTR2` (`95` feat, `CTR=2`) | `789.7s / 830.6s` | `1.328245` (`1.317059`) | `0.366605` | `0.404511` (`0.406577`) | `0.407847` (`0.411264`) | `0.376882` (`1.388249`) | `-0.015509` / `-0.014374` |
| `EXP_B_OOF_COND` (`135` feat, `CTR=1`) | `777.9s / 832.3s` | `1.312238` (`1.300840`) | `0.376142` | `0.416172` (`0.419564`) | `0.419059` (`0.423127`) | `0.390408` (`1.379256`) | `-0.003847` / `-0.003161` |
| `SUB002_Ctrl` (`70_05+20_LR+10_NN`) | baseline | `1.303971` (`1.292141`) | `0.377116` | `0.420019` (`0.424027`) | `0.422220` (`0.427037`) | `0.400414` (`1.352468`) | `0.000000` / `0.000000` |
| `EXP6_Ctrl` (`70_0135+20_LR+10_NN`) | baseline | `1.301633` (`1.289578`) | `0.377914` | **`0.421599`** (`0.425913`) | `0.423834` (`0.428501`) | **`0.402623`** (`1.349870`) | `+0.001580` / `+0.001614` |
| `C1_Blend` (`70_B+20_LR+10_NN`) | eval only | `1.302183` (`1.290537`) | `0.376732` | `0.420577` (`0.424224`) | `0.423555` (`0.427263`) | `0.397428` (`1.362041`) | `+0.000558` / `+0.001335` |
| `C2_Blend` (`35_05+35_B+20_LR+10_NN`) | eval only | `1.299386` (`1.287633`) | `0.377772` | `0.421038` (`0.424810`) | `0.424541` (`0.428323`) | `0.399601` (`1.352507`) | `+0.001019` / `+0.002321` (`P=0.989`) |
| `C3_Blend` (`70_0135B+20_LR+10_NN`) | eval only | **`1.299264`** (**`1.287300`**) | **`0.378022`** | `0.421485` (`0.425178`) | **`0.424845`** (**`0.428993`**) | `0.400613` (`1.349704`) | **`+0.001466`** / **`+0.002625`** (`P=0.997`) |

- **Per-Class F1 (`EXP002` frozen, `EXP005 → EXP_A / EXP_B`):**
  - `EXP_A`: broad collapse (`wicket -0.0329`, `extra -0.0238`, `dot -0.0184`, `double -0.0099`, `six -0.0062`, `four -0.0049`, `single +0.0027`); `batter_id` (`17.10%`) and `bowler_id` (`10.97%`) pairwise CTRs heavily overfit training permutations (`learn 1.2634` vs `val 1.3282`).
  - `EXP_B`: strong `wicket` gain (`0.4121 → 0.4246`, `+0.0125`), `six` (`+0.0018`), `single` (`+0.0014`), offset by `extra` (`-0.0127`), `four` (`-0.0079`), `dot` (`-0.0041`), `double` (`-0.0028`) and unseen-player regression (`unseen_bowler` F1 `0.3763 → 0.3548`, LL `1.4121 → 1.4504`). Conditional features (`cond_bwl_fp_prob_extra` `#3`, `cond_bat_bs_prob_dot` `#5`, `cond_bat_ps_prob_six` `#10`, `cond_bat_bs_prob_wicket` `#11`, `cond_ven_pt_prob_six` `#19`) ranked strongly, lowering standalone `dev_eval` LL by `-0.003629` and enabling sub-`1.300` ensemble LogLoss (`1.299264` in `C3_Blend`).
- **Decision Gate Assessment:** **Below `0.003` gate.** No standalone model or controlled blend clears `+0.003` Macro-F1 over `EXP005` / `SUB002` under frozen `EXP002` multipliers (max `+0.001466` `C3_Blend`, or `+0.002625` under `EXP011`). Per gate rules, do not pursue expensive extra tuning/refit without explicit approval; existing **`SUB003` (`SUB002` + `EXP011`, ready to upload)** remains the lowest-risk submission candidate (`0.422220` `EXP011`, `0.427037` `testW_011`, strongest unseen-player stability, zero OOF refit cost).
- **Artifacts:** `artifacts/exp018/exp_a_ctr2/`, `artifacts/exp018/exp_b_oof_cond/`, `artifacts/exp018/summary.json` (`SUB001`, `SUB002`, `SUB003`, and all prior artifacts preserved).

---

## EXP019 — Structured Generative-Inspired Sparse Multinomial Model (`2022–2024 → 2025`)
- **Date:** 2026-12-21
- **Script:** `src/exp019_generative_lr.py` (total runtime `154.61s` < `300s` budget: `15.98s` sparse matrix build, `116.8s` L-BFGS fit at `220/220` iters `ConvergenceWarning`)
- **Sparse Design (`(192201, 12556)` CSR):** Combined `EXP007` nonlinear base (`2,804` cols) + standardized empirically discovered regime indicators (`RRR <= 6` + hinges, `batter_balls` settlement bins, non-monotonic `this_over_extras x streak` & `dew` regimes, multi-wicket over pressure `bb<=2 & tow>=2 & bw>=2`, `bwl 13-18 & bw>=3`, `bowler_econ` bins) + low-card context OHE (`fp_x_bw2p`, `role_x_tow`, `rrr_easy_x_wickets`) + 5 block-scaled interaction OHE matrices (`bat_x_ps` `1583` cols $\gamma=0.45$ [$4.94\times$ L2], `bat_x_fp` `3278` cols $\gamma=0.35$ [$8.16\times$], `bat_x_bs` `3436` cols $\gamma=0.30$ [$11.11\times$], `bwl_x_fp` `1235` cols $\gamma=0.35$ [$8.16\times$], `ven_x_pt` `144` cols $\gamma=0.60$ [$2.78\times$]).

### `2025` Validation Comparison
| Model | LogLoss (`testW_LL`) | `argmax` F1 | `EXP002` F1 (`testW`) | `EXP011` F1 (`testW`) |
|---|---:|---:|---:|---:|
| `EXP007_LR_Nonlinear` | `1.323376` (`1.311545`) | `0.376920` | `0.410469` (`0.414085`) | `0.412398` (`0.416494`) |
| `EXP008_NN` | `1.322812` (`1.311251`) | `0.363655` | `0.410244` (`0.414820`) | `0.413559` (`0.418576`) |
| `EXP019_StructMLR` | `1.325907` (`1.314202`) | `0.377218` | `0.408500` (`0.411657`) | `0.410853` (`0.414301`) |
| `Blend_50_LR7_50_EXP19` | `1.321113` (`1.309292`) | `0.378182` | `0.410844` (`0.413674`) | `0.413234` (`0.416833`) |
| `SUB002 (70_05+20_LR7+10_NN)` | `1.303971` (`1.292141`) | `0.377116` | `0.420019` (`0.424027`) | `0.422220` (`0.427037`) |
| `SUB002_rep_EXP19` | `1.303351` (`1.291560`) | `0.376728` | `0.420465` (`0.423978`) | `0.422318` (`0.427026`) |
| `6M_Regime_LR7` | `1.297343` (`1.285447`) | `0.379060` | `0.422783` (`0.426581`) | `0.425141` (`0.429267`) |
| `6M_Regime_EXP19` | `1.297020` (`1.285158`) | **`0.379437`** | `0.422116` (`0.425743`) | **`0.425571`** (`0.429255`) |
| `6M_Regime_mix_LR7_EXP19` | **`1.296999`** (**`1.285118`**) | `0.379299` | `0.422605` (`0.426210`) | `0.425403` (`0.429312`) |

- **Per-Class F1 (`EXP002`, `EXP019` vs `EXP007` / `EXP008_NN`):** `dot` `0.5667` (`-0.0121` / `-0.0160`), `double` `0.2189` (`-0.0046` / `+0.0041`), `extra` `0.2896` (`+0.0046` / `-0.0052`), `four` `0.3844` (`-0.0065` / `-0.0144`), `single` `0.4976` (`+0.0032` / `0.0000`), `six` `0.4890` (`-0.0002` / `+0.0075`), `wicket` `0.4133` (`+0.0018` / `+0.0118`).
- **Bootstrap & Gate:** `EXP019 - EXP007` (`EXP002`): `-0.001970` (`[-0.004254, +0.000273]`, `P=0.044`); `EXP019 - EXP008_NN`: `-0.001744` (`[-0.005418, +0.001961]`, `P=0.195`). **Target (`+0.010` Macro-F1) NOT MET** — no full-data refitting performed; `SUB006` and all existing submissions preserved.
- **Artifacts:** `artifacts/exp019/val_probs.csv`, `artifacts/exp019/metrics.json`.

---

## EXP020 — Complete 4-Node Hierarchical Factorization (`HierLR` & `HierNN_135`, `2022–2024 → 2025`)
- **Date:** 2026-12-21
- **Script:** `src/exp020_hierarchical.py` (`264.84s` < `480s` limit; `0` CatBoost training)
- **Factorization:** `Node L1`: `{wicket, extra, rem}` → `Node L2|rem`: `{boundary, non_boundary}` → `Node L3a|bnd`: `{four, six}` & `Node L3b|non_bnd`: `{dot, single, double}`. Verified exact product reconstruction (`sum == 1.0`, `atol=1e-7`).
- **`EXP020_HierLR` (`143.0s`, `(192201, 2920)` CSR with 135 OOF profiles + discovered indicators):** `LL = 1.327142`, `EXP002 F1 = 0.408691`, `Shr50 F1 = 0.410180` (worse than flat `EXP007`).
- **`EXP020_HierNN_135` (`65.3s` across 4 dedicated `TabularEmbeddingMLP` nodes: `l1` ep6 `0.3497`, `l2` ep6 `0.4346`, `l3a` ep6 `0.4706`, `l3b` ep4 `0.7395`):**
  - Best non-CatBoost single model: **`LL = 1.319334`** (`testW_LL = 1.307785`, `-0.003478` vs `EXP008_NN`), **`EXP002 F1 = 0.413949`** (`+0.003705` vs `EXP008_NN`), `Shr50 F1 = 0.415763` (`dbl_PR 0.184254` vs `EXP008 0.179423`, `ext_PR 0.246932` vs `0.238820`). Still trails `SUB006` standalone (`1.297343` LL, `0.425763` `Shr50 F1`).
- **Blends with `SUB006`:**
  - `SUB006_90_plus_10_HierNN`: **`LL = 1.296114`** (`testW = 1.284212`), `EXP002 F1 = 0.423015` (`+0.000232`), `EXP011 F1 = 0.426007` (`+0.000866`), **`Shr50 F1 = 0.426567`** (`+0.000804`, `P(>SUB006)=0.955`, `testW_Shr50 = 0.431040`), `dbl_PR 0.191402`, `ext_PR 0.260199` (per-class vs `SUB006`: `wicket +0.0035`, `double +0.0022`, `four +0.0009`, `dot +0.0001`, `extra +0.0001`, `six -0.0004`, `single -0.0008`).
  - `SUB006_85_plus_15_HierBlend` (`7.5% HierLR + 7.5% HierNN`): `LL = 1.295635` (`testW = 1.283759`), `Shr50 F1 = 0.426360` (`+0.000598`, `P=0.859`).
- **Refit Decision:** Modest ensemble gain (`+0.00080` F1 / `-0.00123` LL) does not trigger automatic refitting; `SUB006` preserved intact (`~90s` full-data refit estimated if `SUB006 + 10% HierNN_135` is approved). Later approved as **`SUB007`** (`src/prepare_sub007_hier_nn.py`, `71.55s` full `2022–2025` refit, `1.75%` disagreement vs `SUB006`).
- **Artifacts:** `artifacts/exp020/val_probs.csv`, `artifacts/exp020/metrics.json`.

---

## EXP021 — Adaptive Macro-F1 Decision Policy & `SUB010` (`2024` & `2025`, Zero Retraining)
- **Date:** 2026-12-21
- **Scripts:** `src/exp021_adaptive_policy.py` (`35.38s` < `300s` limit), `src/prepare_sub010_adaptive.py` (`1.76s`)
- **Phase A (Combined Residual Corrections `Z` without intercept):** Jointly modeled `rrr_le6`, `runs_req_eq1`, `ex1_st0`, `ex1_st0_dew`, `ex2_st0`, `ex4p_st1`, `prev_3_last`, `to_threes_gt0`, `bb_le2_tow2p_bw2p`, `bb_ge3_tow1_bw2p`, `bb_1_2_tow0`. On `SUB008` cross-season (`l2=1500`): `24→25` improved LL `1.3025→1.3023` and F1 `0.421221→0.421441`, `25→24` dropped F1 slightly `0.420548→0.420480`. Inside `2025` 5-fold match OOF on `SUB007`, LogLoss nudged `1.296114→1.295917` with `+0.000070` F1 (`P=0.663`) — marginal.
- **Phase B (Context-Dependent Global Macro-F1 Policy):** Evaluated 4 single-regime perturbations regularized toward base rules (`reg=0.015`):
  - `unseen_any`: **consistent across every split** (`SUB008 24→25 +0.000510`, `25→24 +0.000274`; **`SUB007 25-OOF +0.001014`, `P(>SUB007)=0.995`, `P(>SUB006)=0.999`**, `testW_F1 0.431040→0.431988`), raising `double` (`+0.0033`), `extra` (`+0.0019`), `four` (`+0.0052`). Mean 5-fold `unseen_any` log-deltas `[dot, double, extra, four, single, six, wicket] = [-0.056, +0.020, +0.040, +0.080, -0.028, -0.092, -0.016]`.
  - Rejected `ex_or_wkt_pressure` (`25→24 -0.000404`, `25-OOF -0.000655`) and `rrr_easy_le6` (`24→25 -0.000036`, `25→24 -0.000238`); `bat_new_le2` was tiny (`+0.000139`, `P=0.873`).
- **Selected Candidate (`SUB010`):** **`SUB007 + PhaseB_unseen_any`** (`2025 Macro-F1 = 0.427581` [`+0.001819` vs `SUB006`, 95% CI `[+0.00071, +0.00297]`, `P=0.999`], `testW_F1 = 0.431988`, `LL = 1.296114`; `1.10%` disagreement vs `SUB007`, `2.41%` vs `SUB006`, `8.74%` vs `SUB002`).
- **Artifacts:** `artifacts/exp021/results.json`, `artifacts/sub010/submission.csv`, `artifacts/sub010/metadata.json`.
