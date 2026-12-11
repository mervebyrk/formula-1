# Leakage-Free Formula 1 Race Outcome Prediction Across the Hybrid Era (2014–2026): Benchmarking Gradient Boosting, Tabular Foundation Models, Listwise Neural Rankers, Metaheuristic Feature Selection, and Split Conformal Prediction

**Authors:** Merve Bayrak  
**Affiliation:** Department of Artificial Intelligence Engineering, Üsküdar University (Alumni / Independent Researcher)  
**Code & Data Availability:** https://github.com/mervebyrk/formula-1  

---

## Abstract

Predicting Formula 1 (F1) Grand Prix outcomes is a challenging temporal, zero-sum ranking problem characterized by non-stationary technical regulations, strong class imbalance (1 winner and 3 podium finishers among 20–22 starters), and severe susceptibility to post-race data leakage. Many prior sports-analytics studies inadvertently leak post-race variables (e.g., race points, finish time gaps) or rely on random train-test splits, inflating accuracy metrics above 99% and distorting conclusions about feature selection and deep learning. In this study, we present a strictly leakage-free, reproducible benchmarking framework spanning **13 Hybrid Era seasons (2014–2026; 275 Grands Prix; 5,611 driver-race entries)** built from the Jolpica F1 API and Open-Meteo race-window meteorological archives. We enforce a programmatic **Pre-Race Feature Contract**—verified via automated future-perturbation unit tests—engineering **90 strictly pre-race features**, including race-normalized qualifying pace deltas, unified constructor lineages, chronological multiplayer Elo ratings, within-race relative context features, and wet-weather affinity. Across **6-season expanding-window temporal cross-validation (2021–2026; 137 unseen races covering both the 2022 ground-effect and 2026 active-aero regulatory transitions)**, we benchmark classical classifiers, gradient-boosted trees (CatBoost, LightGBM, XGBoost), listwise rankers (`LGBMRanker`, `CatBoostRanker`), tabular foundation models (`TabICL v2`), modern tabular deep learning (`RealMLP`), true 8-race sequential PyTorch `TemporalGRU` and `TemporalAttnLSTM`, and a custom grid-level `RaceSetTransformer` trained with Plackett-Luce listwise loss. Our multi-family ensemble (`SOTA_Ensemble`) achieves a 6-season mean ROC-AUC of **0.9450 ± 0.0082** versus **0.9150 ± 0.0116** for the Grid-Position Baseline (**Wilcoxon $p = 0.0013$**), and reaches **0.9519 ROC-AUC** and **68.12% Podium Precision@3** (+8.70 percentage points over Grid Baseline) in the unseen 2025–2026 split. For full-grid ordering, `LGBMRanker` significantly outperforms starting grid order across 137 races (**Spearman 0.6697 vs. 0.6322, $p = 0.00044$**). Dedicated per-race Softmax winner modeling (`CatBoost_Winner_Softmax`) achieves **60.46% 6-season mean winner accuracy** (vs. **56.14%** for Pole Position) and **73.91% (17/23)** in 2026. Re-evaluating metaheuristic feature selection (`OriginalSHIO`) and SHAP selection on leak-free data reverses earlier leaky-data findings: compressing 88 numeric features to 34 via `OriginalSHIO` (61% reduction) *improves* CatBoost ROC-AUC (`0.9455 → 0.9486`), Decision Tree P@3 (`+7.80 pts`), and Naive Bayes ROC-AUC (`+1.37 pts`; `+3.32 pts` with SHAP Top-15). Finally, rolling Split Conformal Prediction attains **95.73% mean empirical coverage** across 2021–2026 at a 95% nominal target while quantifying mild undercoverage (~2.3%) during the 2026 regulatory distribution shift.

**Keywords:** Formula 1, Sports Analytics, Data Leakage Prevention, Tabular Foundation Models, Plackett-Luce Ranking, Metaheuristic Feature Selection, Conformal Prediction, Temporal Cross-Validation.

---

## 1. Introduction

Formula 1 (F1) represents one of the most complex data-driven competitive domains in modern sport. Each Grand Prix involves 20 to 22 drivers competing across varying circuit topologies, meteorological conditions, and rapidly evolving technical regulations—from the introduction of V6 turbo-hybrid power units in 2014, to the 2022 ground-effect aerodynamic overhaul, to the 2026 sustainable-fuel active-aerodynamics era featuring an expanded 11-team grid. Predicting race outcomes prior to lights out is inherently difficult because finishing positions form a coupled, mutually exclusive permutation subject to nonlinear car-driver interactions, mechanical failures, strategic pit windows, and stochastic race incidents.

Despite growing academic interest in applying machine learning (ML) and deep learning (DL) to F1 prediction [1–5], a systematic review of prior literature and our own earlier 2024 M.Sc. thesis audit reveals **four recurring methodological pitfalls**:
1. **Unintentional Post-Race Data Leakage:** Retaining race-outcome artifacts (such as race points earned, finish-time splits to the winner, or unshifted same-race teammate aggregates) inside input matrices artificially inflates Decision Tree and Random Forest accuracies toward 99–100%, masking true predictive skill and invalidating feature-selection conclusions.
2. **Non-Temporal Splitting & Deprecated Data Pipelines:** Random train-test splits mix future and past races across the same season, while legacy pipelines dependent on the now-retired Ergast API or brittle HTML scrapers fail reproducibility.
3. **Misaligned Evaluation Metrics & Neural Architectures:** Raw accuracy is dominated by the 85% non-podium majority class; similarly, reshaping a single static feature vector into `(F, 1)` to feed an LSTM misuses recurrent architectures that require true chronological sequences.
4. **Lack of Uncertainty Quantification:** Standard point probability outputs offer no finite-sample guarantees, especially under abrupt regulatory distribution shifts (e.g., 2022 and 2026).

### Contributions
This paper addresses all four limitations through five concrete contributions:
1. **Leakage-Free Open Benchmark (2014–2026):** An end-to-end reproducible pipeline combining the Jolpica F1 API and Open-Meteo historical weather archives across 275 Grands Prix (5,611 driver starts), backed by automated **future-perturbation unit tests** proving zero same-race or lookahead leakage.
2. **Comprehensive 6-Season Expanding-Window Evaluation (2021–2026):** Rigorous benchmarking of 25+ models—spanning classical ML, GBDTs, listwise rankers, **TabICL v2** (zero-shot tabular foundation model), **RealMLP**, **8-race sequential PyTorch GRU / Attention-LSTM**, and a custom **Plackett-Luce Race Set-Transformer**—evaluated with paired Wilcoxon signed-rank tests across 137 unseen races.
3. **Resolution of the Feature Selection Paradox:** Demonstrating on clean data that metaheuristic (`OriginalSHIO`) and `SHAP` feature selection preserve or *improve* generalization across tree and probabilistic models once leaked post-race columns are eliminated.
4. **Task-Aligned Winner & Ranking Formulations:** Showing that dedicated per-race Softmax winner modeling (`CatBoost_Winner_Softmax`) beats the Pole Position baseline across four consecutive seasons (2023–2026), while `LGBMRanker` significantly improves full-grid Spearman ordering ($p = 0.00044$).
5. **Distribution-Free Uncertainty under Regulatory Shift:** Evaluating rolling Split Conformal Prediction across six consecutive seasons, demonstrating strong empirical coverage in stable eras and exposing measurable shift effects during the 2022 and 2026 technical overhauls.

---

## 2. Related Work

Statistical modeling of F1 performance began with multilevel driver-constructor decomposition by Bell et al. [1], isolating driver skill from machinery across 1950–2014. Subsequent ML studies explored classical classifiers such as Random Forests, SVMs, Naive Bayes, and Gradient Boosting [2–4], often relying on Ergast API extracts and achieving strong in-sample fit but varying substantially in temporal rigor. Rondelli [5] and García Tejada [6] applied neural networks (LSTM/GRU) and tree ensembles to FastF1 telemetry for mid-race pit-stop and tire-strategy forecasting. In parallel, probabilistic ranking frameworks such as dynamic Plackett-Luce models have gained traction in motorsport and horse racing because they respect the mutually exclusive permutation structure of finishing orders [7].

Recent advances in tabular machine learning (2024–2026) introduce three paradigm shifts not yet systematically benchmarked in F1 pre-race prediction: (i) **Tabular Foundation Models** such as TabPFN [8] and open-weights **TabICL** [9], which perform in-context learning on small-to-medium tabular datasets ($N < 10{,}000$) without hyperparameter tuning; (ii) **RealMLP** [10], a regularized modern neural architecture competitive with GBDTs; and (iii) **Split Conformal Prediction** [11], which wraps any black-box classifier to yield distribution-free prediction sets with finite-sample coverage guarantees under exchangeability.

---

## 3. Data and Leakage-Free Methodology

### 3.1 Modern Data Acquisition (2014–2026)
We restrict our scope to the modern Hybrid Era (**2014–2026**, 13 seasons, 275 completed Grands Prix, 5,611 driver-race rows). Because the legacy Ergast API retired at the end of 2024, we retrieve race schedules, qualifying sessions (Q1/Q2/Q3), Saturday Sprint results (2021–2026), and Grand Prix results from the Ergast-compatible **Jolpica F1 API**. To replace fragile web scraping, we query the **Open-Meteo Historical Weather Archive** at each circuit's exact `(latitude, longitude)` and UTC race-start window (`[h, h+1]`), obtaining continuous air temperature, humidity, precipitation, rain, wind speed, and cloud cover, merged strictly on `(season, round)`.

### 3.2 Pre-Race Feature Contract (90 Features)
Every engineered feature belongs strictly to information available **prior to Sunday race start**:
- **Qualifying & Grid Context (10 features):** `grid_position` (mapping pit-lane starts `grid == 0` to `max_grid + 1` with an explicit `started_from_pit_lane` indicator), `qual_position`, `grid_penalty_delta`, Q2/Q3 progression indicators, race-normalized `qual_gap_to_pole_pct` (removing track-length confounding), `qual_gap_to_teammate_pct`, `teammate_grid_position`, and `constructor_best_grid`.
- **Saturday Sprint Features (3 features):** `is_sprint_weekend`, `sprint_points_weekend`, and `sprint_pos_delta_vs_grid` (Saturday Sprint concludes before Sunday's GP).
- **Pre-Race Championship Standings (6 features):** Cumulative season points, championship rank, and gap to leader strictly prior to Sunday's race.
- **Unified Constructor Lineage & Rolling Form (15 features):** Rebranded teams are unified across 2014–2026 (e.g., Force India → Racing Point → Aston Martin; Sauber → Alfa Romeo → Kick Sauber → Audi; Toro Rosso → AlphaTauri → RB). Crucially, to prevent **same-race teammate leakage**, constructor performance metrics are aggregated to one row per `(constructor_lineage, season, round)` *before* applying a strict race-level `shift(1)` across rolling windows $w \in \{3, 5, 10\}$ (average finish, best finish, podium rate, points, and mechanical DNF reliability).
- **Driver Rolling Form & Career Context (24 features):** Strictly shifted `shift(1)` rolling windows ($w \in \{3, 5, 10\}$) of finish position, grid position, positions gained (`grid - finish`), podium rate, win rate, points, and DNF rate, plus Hybrid-Era experience, age, and home-race flag.
- **Track, Weather & Wet-Weather Affinity (16 features):** Circuit type (street vs. permanent), circuit length, season progress, regulatory era (`2014–2016`, `2017–2021`, `2022–2025`, `2026+`), Open-Meteo weather metrics, historical driver/constructor finish averages at the same circuit, and historical driver finish average in strictly prior wet races.
- **Chronological Multiplayer Elo Ratings (4 features):** Pre-race driver and constructor Elo ratings (initialized at 1500, $K=24$, 20% off-season mean reversion) recorded *before* each race and updated pairwise afterward.
- **Within-Race Relative Context (8 features):** Per-race grid percentile, pole-gap z-score, driver/constructor Elo ranks within the starting field, 5-race form z-scores, `driver_vs_teammate_elo`, and `grid_vs_expected_elo_rank` (identifying fast cars starting out of position).
- **Categorical Identifiers (2 features):** `constructor_lineage` and `circuit_id`.

### 3.3 Automated Zero-Leakage Verification
We enforce the contract via an automated `pytest` suite (`tests/test_no_leakage.py`) executed on every commit in GitHub Actions CI: (i) static assertion that no post-race column (`finish_position`, `points`, `laps`, `status`, `filled_splits`, etc.) enters `FEATURE_COLS`; (ii) **future-perturbation test** proving that scrambling `finish_position`, `points`, and `status` in round $t$ and $t+1$ produces **bit-for-bit identical** features at rounds $t-1$ and $t$; and (iii) verification that teammates share identical pre-race constructor features.

---

## 4. Models and Experimental Design

### 4.1 Model Families Evaluated
1. **Domain Baseline:** `Grid_Baseline` (ranking drivers strictly by `-grid_position`).
2. **Classical ML & Imbalance Ablation:** Logistic Regression, regularized Decision Tree, Random Forest, Calibrated RBF-SVM, Gaussian Naive Bayes, plus train-fold-only `SMOTE` and `class_weight="balanced"` ablations.
3. **Gradient-Boosted Trees & Listwise Rankers:** `LightGBM`, `XGBoost`, `CatBoost` (native categoricals + exponential recency weights $w_s = \exp(-0.14(S_{\max} - s))$), `LGBMRanker` (`lambdarank`), and `CatBoostRanker` (`YetiRank`, `PairLogit`).
4. **2025–2026 Tabular SOTA:** Zero-shot **`TabICL v2`** (`tabicl-classifier-v2`) and **`RealMLP`** (`pytabkit`), both executed on NVIDIA Tesla T4 GPU.
5. **Custom Neural Architectures (PyTorch, 5-seed ensembles):**
   - **`RaceSetTransformer` (Plackett-Luce):** Processes all $N \in [18, 22]$ drivers in a race simultaneously as a padded `(B, 24, D)` tensor through 2 Pre-Norm Multi-Head Self-Attention layers (`d_model=128, nhead=4`), optimizing top-10 **Plackett-Luce listwise negative log-likelihood** plus auxiliary podium BCE, with Gumbel-Top-3 marginal probability calibration.
   - **`TemporalGRU_Fusion` & `TemporalAttnLSTM_Fusion`:** Dual-stream networks encoding each driver's strictly prior 8-race chronological sequence `(B, 8, 10)` via a 2-layer GRU or attention-pooled LSTM fused with the current 90-feature pre-race context vector.
6. **Dedicated Race Winner Modeling:** `CatBoost_Winner_Softmax` trained directly on `is_winner` with per-race Softmax normalization ($\sum_{i \in \text{race}} P_i(\text{win}) = 1$).
7. **Feature Selection Showdown:** Comparing all 88 numeric features against train-only **SHAP Top-40 / Top-25 / Top-15** and **`OriginalSHIO`** (Success History Intelligent Optimizer [12], binary V-shaped transfer wrapper with 3-fold CV inside Train 2014–2023).
8. **Uncertainty Quantification:** **Split Conformal Prediction** (Least Ambiguous Classifier nonconformity score $s_i = 1 - \hat{P}(Y = y_i \mid X_i)$) calibrated on season $S-1$ and audited on unseen season $S$ at nominal coverages $1 - \alpha \in \{90\%, 95\%\}$.

### 4.2 Evaluation Protocol & Metrics
We run two complementary temporal protocols:
- **Protocol A (Held-Out Modern Era Test):** Train `2014–2023` (204 races) → Validation/Calibration `2024` (24 races) → Unseen Test `2025–2026` (47 races; 24 in 2025, 23 in 2026).
- **Protocol B (6-Season Expanding-Window CV):** Six rolling folds testing every season $S \in \{2021, 2022, 2023, 2024, 2025, 2026\}$ (**137 total unseen races**), training strictly on `2014..S-1`. Paired two-sided **Wilcoxon signed-rank tests** compare per-race model performance against `Grid_Baseline`.

Metrics include **ROC-AUC**, **PR-AUC**, **F1 (positive class)**, **Log-Loss**, **Brier Score**, **Winner Top-1 Hit Rate**, **Podium Precision@3 (P@3)**, and **Mean Spearman Rank Correlation**.

---

## 5. Experimental Results

### 5.1 Six-Season Expanding-Window CV (2021–2026, 137 Unseen Races)

Table 1 summarizes mean ± standard deviation across all six test seasons (2021–2026) along with paired Wilcoxon signed-rank $p$-values over the 137 races.

| Model | ROC-AUC (Mean ± Std) | Wilcoxon $p$ (AUC vs Grid) | PR-AUC Mean | Podium P@3 (Mean ± Std) | Winner Top-1 Mean | Spearman (Mean ± Std) | Wilcoxon $p$ (Spr vs Grid) | Brier Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Grid_Baseline* | *0.9150 ± 0.0116* | *—* | *0.6621* | *66.34 ± 5.46%* | *56.14%* | *0.6322 ± 0.0689* | *—* | *—* |
| LogReg_Raw | 0.9247 ± 0.0273 | 0.2898 | 0.6689 | 64.16 ± 6.18% | 47.50% | 0.6362 ± 0.0688 | 0.5335 | 0.0733 |
| RandomForest_Raw | 0.9410 ± 0.0073 | 0.0759 | 0.7122 | 66.88 ± 4.36% | 49.80% | 0.6399 ± 0.0553 | 0.8754 | 0.0666 |
| LightGBM | 0.9291 ± 0.0104 | 0.4812 | 0.6682 | 64.29 ± 5.24% | 42.38% | 0.6462 ± 0.0542 | 0.5021 | 0.0748 |
| **CatBoost_Recency** | **0.9406 ± 0.0076** | **0.0043\*\*** | 0.6927 | 66.20 ± 5.06% | 52.51% | **0.6642 ± 0.0493** | **0.0143\*** | 0.0671 |
| **LGBMRanker** | 0.9371 ± 0.0120 | 0.2723 | 0.6954 | 65.94 ± 5.54% | 50.23% | **0.6697 ± 0.0509** | **0.0004\*\*\*** | — |
| **TabICL_v2 (Zero-Shot)** | **0.9408 ± 0.0080** | **0.0197\*** | **0.7221** | 65.88 ± 6.36% | 56.92% | 0.6454 ± 0.0683 | 0.2949 | 0.0662 |
| RealMLP_PyTabKit | 0.9317 ± 0.0170 | 0.2111 | 0.6944 | 63.85 ± 7.68% | 49.38% | 0.5422 ± 0.0981 | <0.0001 | 0.0725 |
| **SOTA_Ensemble_3Fam** | **0.9450 ± 0.0082** | **0.0013\*\*** | **0.7201** | 65.70 ± 4.81% | 56.86% | 0.6088 ± 0.0599 | 0.0159 | **0.0655** |
| **CatBoost_Winner_Softmax** | **0.9631 ± 0.0253** *(Win)* | — | 0.6212 | **67.61 ± 4.13%** | **60.46%** | 0.6095 ± 0.0503 | 0.0163 | **0.0276** |

*\*p < 0.05, \*\*p < 0.005, \*\*\*p < 0.001 (two-sided Wilcoxon signed-rank test across 137 races vs. Grid_Baseline).*

**Key 6-season findings:**
- `SOTA_Ensemble_3Fam` outperformed `Grid_Baseline` in **6 out of 6 seasons** on ROC-AUC (`+3.00 pts` mean, $p = 0.0013$) and achieved the lowest 6-season mean Brier score (`0.0655`).
- `TabICL v2` achieved statistically significant ROC-AUC gains ($p = 0.0197$) and the highest 6-season PR-AUC (`0.7221`) with **zero hyperparameter tuning**.
- `LGBMRanker` achieved a highly significant improvement in full-grid Spearman ordering across 137 races (`0.6697` vs. `0.6322`, $p = 0.00044$).
- `CatBoost_Winner_Softmax` outperformed Pole Position on race-winner prediction in **four consecutive seasons (2023–2026)**, peaking at **86.4% (19/22)** in 2023 (vs. 63.6% Grid) and **69.6%–73.9%** in 2026, while also recording the highest 6-season mean Podium P@3 (**67.61 ± 4.13%**).

![6-Season Expanding-Window CV 2021-2026](../reports/exp3_expanding_cv_2021_2026.png)

### 5.2 Held-Out 2025–2026 SOTA & Neural Benchmark (Protocol A, 47 Races)

In Protocol A (Train `2014–2023`, Val `2024`, Test `2025–2026`), combining all five distinct model families (`CatBoost_RecencyWeighted`, `RealMLP`, `CatBoostRanker_YetiRank`, `RaceSetTransformer_Hybrid`, and `TabICL v2`) via Val-2024 calibrated weights (`SOTA_Ensemble_ValOpt`) achieved **0.9519 Test ROC-AUC** (`0.9543` in 2025; `0.9468` in 2026), **0.7534 PR-AUC**, **0.0603 Brier Score**, and **70.92% Podium P@3**. Among single models, `RealMLP` reached **71.63% Test P@3** and **68.12% in 2026** (+8.70 pts above Grid Baseline's 59.42%), while our true 8-race sequential PyTorch models `TemporalGRU_Fusion` (**0.9469 AUC**, 2025 F1 **0.7692**) and `TemporalAttnLSTM_Fusion` (**70.21% P@3**, 2025 P@3 **76.39%**) vastly outperformed the legacy flat-tabular LSTM formulation. The custom `RaceSetTransformer_Hybrid` achieved **0.9442 ROC-AUC** and **0.6907 Spearman in 2026** (+3.91 pts over Grid Baseline).

### 5.3 Resolution of the Feature Selection Paradox (`OriginalSHIO` vs. `SHAP`)

On the clean, leak-free 88 numeric pre-race features (Test 2025–2026):
- **`OriginalSHIO` (34/88 features; 61% compression):** Improved CatBoost ROC-AUC from `0.9455` to **`0.9486`** (`PR-AUC 0.7161 → 0.7454`), maintained Random Forest (`0.9490` AUC, `68.79%` P@3), increased Decision Tree P@3 by **+7.80 pts** (`57.45% → 65.25%`), and improved Naive Bayes (`0.8917 → 0.9054`).
- **`SHAP Top-15 / Top-40`:** Elevated Naive Bayes to **`0.9249` ROC-AUC (+3.32 pts)** and Decision Tree to **`65.96%` P@3 (+8.51 pts)**, while LightGBM improved with `SHAP Top-40` (`0.9419 → 0.9450` AUC, `65.96% → 68.09%` P@3).

This directly overturns our 2024 leaky-data thesis conclusion, proving that the earlier post-selection collapse was an artifact of removing leaked post-race columns rather than an intrinsic failure of feature selection in Formula 1.

### 5.4 Wet Weather, Regulatory Shifts, and Split Conformal Prediction

Race-by-race error analysis across the 47 test races (2025–2026) revealed that our model outperformed Grid Baseline most dramatically under **wet conditions** (**75.0% vs. 66.7% P@3**, +8.3 pts across 8 wet races) and under the **2026 regulation change** (**68.1% vs. 59.4% P@3**, +8.7 pts). Across all 47 test races, at least 2 of 3 podium finishers were identified in **39/47 (83.0%)** races.

Rolling Split Conformal Prediction (Table 2) confirmed reliable uncertainty quantification across stable seasons (`2021, 2023, 2024, 2025`: **96.1%–97.1%** empirical coverage at a 95% target) while exposing expected finite-sample undercoverage under abrupt regulatory shift (`2022`: **94.77%**, `2026`: **92.69%**; 6-season average **95.73%**, shortlisting **4.28 drivers/race** to capture **82.6%** of actual podium finishers).

| Test Season | Regulatory Regime | Target 90% Empirical Coverage | Target 95% Empirical Coverage | 95% Avg. Shortlist (Drivers/Race) | 95% True Podium Recall |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 2021 | Stable High-Downforce | 91.82% | 97.05% | 4.00 | 83.3% |
| 2022 | **Ground-Effect Shift** | 88.86% | 94.77% | 4.18 | 81.8% |
| 2023 | Stable Ground-Effect | 91.14% | 96.14% | 4.73 | 81.8% |
| 2024 | Stable Ground-Effect | 89.77% | 96.66% | 4.88 | 90.3% |
| 2025 | Mature Ground-Effect | 92.90% | 97.08% | 4.25 | 87.5% |
| 2026 | **Active-Aero 22-Car Shift** | 87.35% | 92.69% | 3.61 | 71.0% |
| **6-Season Mean** | **2021–2026 (137 races)** | **90.31%** | **95.73%** | **4.28** | **82.6%** |

---

## 6. Discussion and Limitations

Our empirical results yield three practical guidelines for sports prediction systems:
1. **Task Alignment Matters:** Binary podium classifiers optimize separating P1–P3 from P4–P20, whereas per-race Softmax winner models optimize P1 vs. P2–P3 and listwise `LGBMRanker` optimizes full-grid ordering ($p = 0.00044$). Choosing the right loss function yields larger real-world gains than hyperparameter tuning alone.
2. **Diversity Beats Single-Model Complexity:** Combining heterogeneous model families (GBDT + modern neural MLP + zero-shot tabular foundation model + Plackett-Luce self-attention) consistently yields the strongest calibration and ROC-AUC across six consecutive seasons ($p = 0.0013$).
3. **Irreducible Race Stochasticity:** Error analysis confirms that our largest misses occur in races dominated by unpredictable mid-race events (first-lap collisions, safety-car timing, mechanical DNFs—e.g., a P19 starter winning Monza 2026). Pre-race models cannot foresee mid-race crashes, which is precisely why **Conformal Prediction sets** add operational value over bare point estimates.

**Limitations & Future Work:** This study intentionally uses lightweight, universally available pre-race data (Jolpica + Open-Meteo) without lap-by-lap practice telemetry or tire-compound degradation traces. Future work could explore adaptive conformal inference (ACI) to maintain exact 95% coverage even during regulatory-shift years such as 2026.

---

## 7. Conclusion

We introduced a fully reproducible, unit-tested, leakage-free Formula 1 race prediction benchmark spanning 2014–2026. Across 6-season expanding-window temporal cross-validation (137 races), multi-family ensembling (`0.9450 ± 0.0082` ROC-AUC, $p = 0.0013$), zero-shot `TabICL v2` ($p = 0.0197$), `CatBoost_Winner_Softmax` (60.5% 6-season winner accuracy; 73.9% in 2026), and listwise `LGBMRanker` ($p = 0.00044$) deliver statistically significant improvements over starting-grid baselines, while reversing leaky-data misconceptions regarding metaheuristic feature selection (`OriginalSHIO`) and providing verified Conformal uncertainty guarantees.

---

## References

[1] Bell, A., Smith, J., Sabel, C. E., & Jones, K. (2016). Formula for success: Multilevel modelling of Formula One driver and constructor performance, 1950–2014. *Journal of Quantitative Analysis in Sports*, 12(2), 99–112.  
[2] Keertish Kumar, M., & Preethi, N. (2023). Formula One Race Analysis Using Machine Learning. *Lecture Notes in Networks and Systems*, 540, 533–540.  
[3] Carvalho, A. (2022). *Using Historical Data to Identify the Best Driver in Formula 1 History*. National College of Ireland.  
[4] Sicoie, D. (2022). *Predicting Formula 1 Race Outcomes Using Machine Learning*.  
[5] Rondelli, M. (2022). *The Future of Formula 1 Racing: Neural Networks to Predict Tyre Strategy*. Università di Bologna.  
[6] García Tejada, L. (2023). *Applying Machine Learning to Forecast Formula 1 Race Outcomes*. Master's Thesis, EIT Digital / ICT Innovation.  
[7] Henderson, D. A., & Kirrane, L. J. (2018). A comparison of truncated and time-weighted Plackett-Luce models for probabilistic forecasting of Formula One results. *Bayesian Analysis*, 13(2), 335–358.  
[8] Hollmann, N., Müller, S., Purucker, L., et al. (2025). Accurate predictions on small data with a tabular foundation model (TabPFN). *Nature*, 637, 319–326.  
[9] Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2025). TabICL: A Tabular Foundation Model for In-Context Learning on Large Data. *ICML 2025* (v2 checkpoint, 2026).  
[10] Holzmüller, D., Grinsztajn, L., & Steinwart, I. (2024). Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data (RealMLP / PyTabKit). *NeurIPS 2024*.  
[11] Angelopoulos, A. N., & Bates, S. (2023). Conformal Prediction: A Gentle Introduction. *Foundations and Trends in Machine Learning*, 16(4), 494–591.  
[12] Fakhouri, H. N., Hamad, F., & Alawamrah, A. (2022). Success History Intelligent Optimizer (SHIO). *The Journal of Supercomputing*, 78(5), 6461–6502.  
[13] Thieu, N. T., Nguyen, T. M., & Tran, H. T. (2024). MAFESE: Metaheuristic Algorithms for Feature Selection.  
[14] Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. *NeurIPS 2018*.  
[15] Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16, 321–357.
