# Formula 1 Race Outcome Prediction (2014–2026 Hybrid Era)

[![Live Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://formula-1-v33aihygqborwfyi7urelj.streamlit.app/)
[![CI — Leakage & Integrity Tests](https://github.com/mervebyrk/formula-1/actions/workflows/ci.yml/badge.svg)](https://github.com/mervebyrk/formula-1/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mervebyrk/formula-1/blob/main/notebooks/01_colab_baseline_and_ml.ipynb)

A modular, **strictly leakage-free** machine learning & deep learning research pipeline predicting Formula 1 Grand Prix outcomes (Podium Top-3, Race Winner, Full Race Ranking, and Conformal Uncertainty Sets) across **13 Hybrid Era seasons (2014–2026, 275 races, 5,611 driver-race starts)**.

This repository is a ground-up engineering and methodological rebuild of an M.Sc. thesis (*"Comparison of Machine Learning Approaches for Predicting Formula 1 Race Results"*, 2024), modernizing the data stack, mathematically eliminating post-race leakage, and benchmarking **2025–2026 State-of-the-Art (SOTA)** tabular foundation models, listwise neural rankers, true sequential RNNs, metaheuristic feature selection (`OriginalSHIO`), and split conformal prediction on **Google Colab Pro (Tesla T4 GPU)**.

---

## Key Improvements Over the Original 2024 Thesis

| Dimension | Original Thesis (2024) | Rebuilt Pipeline (2026) |
| :--- | :--- | :--- |
| **Data Sources** | Ergast API (retired) + Selenium scraping | **Jolpica F1 API** (2014–2026) + **Open-Meteo Historical Weather API** |
| **Leakage Control** | Post-race `points` & `filled_splits` leaked into `X` | Strict **Pre-Race Feature Contract** + automated perturbation tests (`pytest`) |
| **Feature Space** | 117 mostly one-hot columns | **90 high-signal pre-race features**: pole/teammate pace deltas, unified constructor lineage rolling form, chronological multiplayer **Elo**, within-race relative z-scores & ranks, Sprint & weather features |
| **Temporal Validation** | Random split in several experiments | Strict chronological splits: **Train `2014–2023`** (204 races) → **Val `2024`** (24 races) → **Test `2025–2026`** (47 races, including the 2026 new regulation era) |
| **Deep Learning** | Flat tabular features reshaped into LSTM `(F, 1)` | True **8-race Sequential PyTorch GRU / Attention-LSTM** + **Grid-Level PyTorch Race Set-Transformer (Plackett-Luce)** + **RealMLP** + **TabICL v2** |
| **Uncertainty** | Point predictions only | **Split Conformal Prediction** with verified 90%/95% empirical coverage across 2025 & 2026 |

---

## Headline Benchmark Results (Unseen Test: 2025–2026, 47 Races)

### 1. Podium Prediction (Top-3) & Ranking

| Model Family | Model | Test ROC-AUC | Test PR-AUC | Test Podium P@3 | 2026 Podium P@3 | Brier (↓) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| *Baseline* | *Grid Position Rule* | *0.9235* | *0.6889* | *67.38%* | *59.42%* | *—* |
| **Multi-Family SOTA** | **SOTA Ensemble (Val-2024 Opt)** | **0.9519** | **0.7534** | **70.92%** | **68.12%** (+8.7 pts) | **0.0603** |
| **Tabular Deep Learning** | **RealMLP (PyTabKit)** | 0.9453 | 0.7423 | **71.63%** | **68.12%** (+8.7 pts) | 0.0640 |
| **Gradient Boosting** | **CatBoost (NativeCat, 90f)** | 0.9487 | 0.7379 | 69.50% | 63.77% | 0.0613 |
| **Sequential DL (PyTorch)** | **TemporalGRU Fusion (8-race seq)** | 0.9469 | 0.7493 | 68.79% | 63.77% | 0.0644 |
| **Sequential DL (PyTorch)** | **TemporalAttnLSTM Fusion (8-race seq)** | 0.9451 | 0.7405 | 70.21% | 63.77% | 0.0676 |
| **Foundation Model** | **TabICL v2 (Zero-Shot GPU)** | 0.9448 | 0.7359 | 68.79% | 63.77% | 0.0634 |
| **Listwise Neural Ranker** | **Race Set-Transformer (Plackett-Luce)** | 0.9442 | 0.7163 | 66.67% | 62.32% | 0.0647 |
| **Listwise GBDT Ranker** | **LGBMRanker** *(2026 Spearman: **0.7183**)* | 0.9417 | 0.7062 | 68.09% | 62.32% | — |

### 2. Dedicated Race Winner (`is_winner`) Prediction + Per-Race Softmax
- **`CatBoost_Winner_Softmax`**: **0.9771 Test ROC-AUC** (`Brier 0.0271`), **12/24** on Val 2024 (beating Grid Baseline `11/24`), and **17/23 (73.91%) in the 2026 new regulation era** — beating Grid Baseline (`15/23 = 65.22%`) by **+8.7 percentage points**!
- **`TabICL_Winner_Softmax`** (Zero-Shot): **0.9735 Test ROC-AUC** (`Brier 0.0274`).

### 3. Leakage-Free Feature Selection Showdown (`All 88` vs `SHAP Top-K` vs `OriginalSHIO`)
Re-evaluating the original thesis's central hypothesis on **leakage-free** data revealed the exact opposite of the leaky-data artifact:
- **`OriginalSHIO` (34/88 features — 61% compression):** **CatBoost** *improved* from `0.9455` → **`0.9486` ROC-AUC** (`PR-AUC 0.7161 → 0.7454`), **RandomForest** held `0.9490` AUC & `68.79%` P@3, **DecisionTree** jumped **+7.8 pts** (`57.45% → 65.25%` P@3), and **Naive Bayes** jumped (`0.8917 → 0.9054`, and **`0.9249` with SHAP Top-15**).

### 4. Split Conformal Prediction (Calibrated on Val 2024 → Tested on 2025–2026)
- **Target 90% coverage:** Achieved **91.78%** empirical coverage (**93.1%** in 2025, **90.5%** in 2026) with **99.0%** singleton certainty, shortlisting **3.15 contenders/race** (71.6% podium recall).
- **Target 95% coverage:** Achieved **96.35%** empirical coverage (**96.5%** in 2025, **96.2%** in 2026) with **87.7%** singleton certainty, shortlisting **4.26 contenders/race** (83.0% podium recall).

---

### 5. Six-Season Expanding-Window CV (2021–2026, 137 Unseen Races + Wilcoxon Tests)

| Model | 6-Season ROC-AUC (Mean ± Std) | Wilcoxon $p$ (AUC vs Grid) | 6-Season Podium P@3 | 6-Season Winner Top-1 | 6-Season Spearman |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Grid Baseline* | *0.9150 ± 0.0116* | *—* | *66.34 ± 5.46%* | *56.14%* | *0.6322 ± 0.0689* |
| **SOTA Ensemble (3-Family)** | **0.9450 ± 0.0082** | **0.0013\*\*** | 65.70 ± 4.81% | 56.86% | 0.6088 |
| **TabICL v2 (Zero-Shot)** | **0.9408 ± 0.0080** | **0.0197\*** | 65.88 ± 6.36% | 56.92% | 0.6454 |
| **CatBoost Recency** | **0.9406 ± 0.0076** | **0.0043\*\*** | 66.20 ± 5.06% | 52.51% | **0.6642** ($p=0.0143^*$) |
| **LGBMRanker** | 0.9371 ± 0.0120 | 0.2723 | 65.94 ± 5.54% | 50.23% | **0.6697** (**$p=0.0004^{***}$**) |
| **CatBoost Winner Softmax** | **0.9631 ± 0.0253** *(Win)* | — | **67.61 ± 4.13%** | **60.46%** | 0.6095 |

---

## Papers, Reports & Social Launch

- **Academic Manuscript Draft (English):** [paper/MANUSCRIPT_DRAFT_EN.md](paper/MANUSCRIPT_DRAFT_EN.md)
- **Academic Manuscript Draft (Turkish):** [paper/MAKALE_TASLAGI_TR.md](paper/MAKALE_TASLAGI_TR.md)
- **Detailed Old (2024 Thesis) vs. New (2026 SOTA) Comparison Article (Turkish):** [reports/ESKI_VE_YENI_CALISMA_KARSILASTIRMA.md](reports/ESKI_VE_YENI_CALISMA_KARSILASTIRMA.md)
- **Executive & Status Summary (Turkish):** [reports/PROJE_OZET_RAPORU.md](reports/PROJE_OZET_RAPORU.md)
- **LinkedIn Launch Posts (TR & EN):** [reports/LINKEDIN_POST_TR_EN.md](reports/LINKEDIN_POST_TR_EN.md)
- **Race-by-Race Error Analysis (2025–2026):** [reports/error_analysis_2025_2026.md](reports/error_analysis_2025_2026.md) & `reports/error_analysis_chart.png`
- `reports/exp3_expanding_cv_2021_2026.png` — 6-Season Expanding-Window CV & Rolling Conformal Coverage (2021–2026)
- `reports/model_comparison.png` & `reports/shap_summary.png` — Experiment 1 (15 classical/GBDT models + SHAP)
- `reports/exp2a_sota_comparison.png` — Experiment 2A (TabICL, RealMLP, CatBoostRanker, Race Set-Transformer, SOTA Ensemble)
- `reports/exp2b_feature_selection.png` & `reports/exp2b_seq_and_conformal.png` — Experiment 2B (Feature Selection, Temporal GRU/LSTM, Winner Softmax, Conformal Coverage)

---

## Interactive Dashboard & Live Race Prediction CLI

```bash
# 1. Replay any unseen 2025–2026 Grand Prix prediction (zero ML dependencies needed)
PYTHONPATH=src python -m f1_predictor.predict_race --season 2026 --round 1

# 2. Live upcoming GP prediction (fetches Saturday Qualifying from Jolpica + Sunday weather from Open-Meteo)
PYTHONPATH=src python -m f1_predictor.predict_race --season 2026 --round 1 --live-upcoming --force-weather auto

# 3. Launch the interactive 5-tab Streamlit dashboard (free to deploy on Streamlit Community Cloud via requirements.txt)
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

---

## Repository Structure

```text
formula-1/
├── configs/experiment.yaml                      # Season bounds, rolling windows, split config
├── data/
│   ├── raw/                                     # Cached Jolpica & Open-Meteo parquet tables (232 KB)
│   └── processed/                               # Clean 2014-2026 dataset (654 KB .parquet + .csv)
├── notebooks/
│   ├── 01_colab_baseline_and_ml.ipynb           # Interactive Colab Pro starter notebook
│   ├── 02a_sota_gpu_executed.ipynb              # Executed Experiment 2A Colab T4 GPU log
│   └── 02b_seq_fs_conformal_executed.ipynb      # Executed Experiment 2B Colab T4 GPU log
├── reports/                                     # JSON audit/benchmark outputs & publication charts
├── scripts/
│   ├── run_colab_benchmark.py                   # Experiment 1 (15 models + SMOTE + SHAP)
│   ├── run_colab_exp2a_sota.py                  # Experiment 2A (TabICL, RealMLP, Set-Transformer, Ensemble)
│   └── run_colab_exp2b_seq_fs_conformal.py      # Experiment 2B (GRU/LSTM, SHIO/SHAP FS, Winner, Conformal)
├── src/f1_predictor/
│   ├── data/                                    # jolpica_client.py, weather_client.py, mappings.py
│   ├── features/                                # engineering.py, elo.py, schema.py
│   ├── evaluation/                              # metrics.py
│   └── pipeline.py                              # CLI entrypoint: f1-build-dataset
└── tests/
    └── test_no_leakage.py                       # Perturbation zero-leakage & integrity test suite
```

## Quickstart

```bash
# 1. Lightweight local data preparation & leakage verification
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
PYTHONPATH=src python -m f1_predictor.pipeline --use-cached-raw
pytest -v

# 2. Run GPU experiments on Google Colab Pro via google-colab-cli
pip install google-colab-cli
colab --auth oauth2 sessions
colab new -s f1-gpu --gpu T4
colab install -s f1-gpu catboost tabicl pytabkit shap
colab upload -s f1-gpu data/processed/f1_dataset_2014_2026.parquet /content/f1_dataset_2014_2026.parquet
colab exec -s f1-gpu --timeout 300 -f scripts/run_colab_exp2a_sota.py
colab stop -s f1-gpu
```
