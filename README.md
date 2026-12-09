# Formula 1 Race Outcome Prediction (2014–2026 Hybrid Era)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mervebyrk/formula-1/blob/main/notebooks/01_colab_baseline_and_ml.ipynb)

A modular, **leakage-free** machine learning pipeline for predicting Formula 1 Grand Prix outcomes (Podium Top-3, Race Winner, Points Finish, and Full Race Ranking) across the modern Hybrid Era (**2014–2026**).

This project is a ground-up engineering and methodological rebuild of a 2024 M.Sc. thesis (*"Comparison of Machine Learning Approaches for Predicting Formula 1 Race Results"*), modernizing the data stack, eliminating post-race data leakage, introducing dynamic Elo & rolling pre-race features, and enabling lightweight local preparation with GPU/CPU training on **Google Colab Pro**.

## Key Improvements Over the Original Thesis

| Dimension | Original Thesis (2024) | Rebuilt Pipeline (2026) |
| :--- | :--- | :--- |
| **Data Sources** | Ergast API (retired) + Selenium scraping | **Jolpica F1 API** (2014–2026) + **Open-Meteo Historical Weather API** |
| **Leakage Control** | Post-race `points` & `filled_splits` leaked into `X` | Strict **Pre-Race Feature Contract** + automated perturbation tests (`pytest`) |
| **Qualifying Signals** | Raw lap times binned across all tracks | Race-normalized `qual_gap_to_pole_pct`, `qual_gap_to_teammate_pct`, `grid_penalty_delta` |
| **Constructor Continuity** | Partial manual renaming | Unified **Constructor Lineage** across 2014–2026 rebrands (e.g. Force India → Aston Martin, Sauber → Audi) |
| **Temporal Validation** | Random split in several experiments | Strict chronological splits (Train `<=2023`, Val `2024`, Test `2025–2026`) |
| **Evaluation** | Imbalanced Accuracy | ROC-AUC, PR-AUC, Log-Loss, Brier Score, **Top-1 Winner Hit Rate**, **Podium Precision@3**, Spearman Rank Corr |
| **Workflow** | Scattered local notebooks | Modular `src/` package + tiny `.parquet` dataset + **Colab Pro** training notebooks |

## Repository Structure

```text
formula-1/
├── configs/experiment.yaml                 # Season bounds, rolling windows, split config
├── data/
│   ├── raw/                                # Lightweight cached Jolpica & Open-Meteo parquet tables
│   └── processed/                          # Clean, training-ready 2014-2026 dataset (.parquet & .csv)
├── notebooks/
│   └── 01_colab_baseline_and_ml.ipynb      # Ready-to-run Colab Pro benchmark & SHAP notebook
├── reports/
│   └── data_audit.json                     # Automated dataset audit & Grid-Position baseline metrics
├── src/f1_predictor/
│   ├── data/                               # jolpica_client.py, weather_client.py, mappings.py
│   ├── features/                           # engineering.py, elo.py, schema.py
│   ├── evaluation/                         # metrics.py
│   └── pipeline.py                         # CLI entrypoint: f1-build-dataset
└── tests/
    └── test_no_leakage.py                  # Perturbation zero-leakage & integrity test suite
```

## Quickstart

### 1. Local Data Preparation (Lightweight — No Heavy ML Libraries Required)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Fetch 2014-2026 data & build leakage-free dataset
f1-build-dataset

# Verify zero data leakage and dataset integrity
pytest -v
```

### 2. Model Training on Google Colab Pro

1. Open `notebooks/01_colab_baseline_and_ml.ipynb` in Google Colab Pro.
2. Set `REPO_URL` to your GitHub repository URL and run all cells.
3. Download or commit `reports/colab_benchmark_results.json` to compare models and iterate on feature selection / deep learning architectures.
