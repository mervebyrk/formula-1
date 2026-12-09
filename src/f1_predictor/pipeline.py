"""End-to-end dataset building CLI and audit report generator."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from f1_predictor.config import load_config, resolve_path
from f1_predictor.data.jolpica_client import JolpicaClient
from f1_predictor.data.weather_client import OpenMeteoWeatherClient
from f1_predictor.features.engineering import build_features
from f1_predictor.features.schema import BANNED_LEAKAGE_COLS, ID_COLS, TARGET_COLS, get_feature_columns

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def compute_grid_baseline_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute naive pre-race Grid-Position baseline per split for benchmarking."""
    summary: dict[str, Any] = {}
    for label, sub in [
        ("all", df),
        ("2014_2023", df[df["season"] <= 2023]),
        ("2024", df[df["season"] == 2024]),
        ("2025_2026", df[df["season"] >= 2025]),
    ]:
        if sub.empty:
            continue
        races = sub.groupby(["season", "round"])
        n_races = races.ngroups
        # Top-1 winner hit rate when picking P1 on grid
        p1_hits = 0
        podium_overlaps = []
        for _, grp in races:
            top_grid = grp.sort_values(["grid_position", "qual_position"])
            if int(top_grid.iloc[0]["is_winner"]) == 1:
                p1_hits += 1
            podium_overlaps.append(int(top_grid.iloc[:3]["is_podium"].sum()) / 3.0)
        summary[label] = {
            "races": int(n_races),
            "rows": int(len(sub)),
            "grid_p1_winner_hit_rate": round(p1_hits / n_races, 4) if n_races else 0.0,
            "grid_top3_podium_precision_at_3": round(float(sum(podium_overlaps) / n_races), 4)
            if n_races
            else 0.0,
        }
    return summary


def run_pipeline(
    config_path: str | Path | None = None,
    use_cached_raw: bool = False,
) -> Path:
    """Fetch (or reuse cached) raw data, engineer pre-race features, and write outputs."""
    cfg = load_config(config_path)
    start_season = int(cfg["project"]["start_season"])
    end_season = int(cfg["project"]["end_season"])

    raw_dir = resolve_path(cfg["data"]["raw_dir"])
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    reports_dir = resolve_path(cfg["data"]["reports_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    raw_files = {
        name: raw_dir / f"{name}.parquet"
        for name in ("races", "results", "qualifying", "sprint")
    }
    weather_cache = raw_dir / "weather.parquet"

    if use_cached_raw and all(p.exists() for p in raw_files.values()) and weather_cache.exists():
        logger.info("Loading cached raw parquet tables from %s", raw_dir)
        tables = {k: pd.read_parquet(p) for k, p in raw_files.items()}
        weather_df = pd.read_parquet(weather_cache)
    else:
        jolpica = JolpicaClient(
            base_url=cfg["data"]["jolpica_base_url"],
            request_delay_sec=float(cfg["data"].get("request_delay_sec", 0.35)),
        )
        tables = jolpica.fetch_all(start_season, end_season)
        for name, frame in tables.items():
            frame.to_parquet(raw_files[name], index=False)

        # Fetch weather only for races that actually have completed results
        completed_races = tables["races"].merge(
            tables["results"][["season", "round"]].drop_duplicates(),
            on=["season", "round"],
            how="inner",
        )
        weather_client = OpenMeteoWeatherClient(
            archive_url=cfg["data"]["open_meteo_archive_url"],
        )
        weather_df = weather_client.fetch_for_races(completed_races, cache_path=weather_cache)

    logger.info("Building leakage-free pre-race features...")
    dataset = build_features(
        races_df=tables["races"],
        results_df=tables["results"],
        qualifying_df=tables["qualifying"],
        sprint_df=tables["sprint"],
        weather_df=weather_df,
        rolling_windows=tuple(cfg["features"]["rolling_windows"]),
        circuit_history_window=int(cfg["features"]["circuit_history_window"]),
        elo_initial=float(cfg["features"]["elo_initial"]),
        elo_k_factor=float(cfg["features"]["elo_k_factor"]),
    )

    feature_cols = get_feature_columns(list(dataset.columns))
    leaked = set(feature_cols) & BANNED_LEAKAGE_COLS
    if leaked:
        raise ValueError(f"Leakage check failed! Banned columns in features: {leaked}")

    parquet_path = processed_dir / "f1_dataset_2014_2026.parquet"
    csv_path = processed_dir / "f1_dataset_2014_2026.csv"
    dataset.to_parquet(parquet_path, index=False)
    dataset.to_csv(csv_path, index=False)

    # Save metadata & data audit report
    race_level = dataset.groupby(["season", "round"], as_index=False)["weather_is_wet"].max()
    wet_by_season = race_level.groupby("season")["weather_is_wet"].sum().to_dict()
    seasons_summary = []
    for season, grp in dataset.groupby("season"):
        seasons_summary.append(
            {
                "season": int(season),
                "rounds": int(grp["round"].nunique()),
                "rows": int(len(grp)),
                "drivers": int(grp["driver_id"].nunique()),
                "wet_races": int(wet_by_season.get(season, 0)),
                "podium_rate": round(float(grp["is_podium"].mean()), 4),
            }
        )
    audit = {
        "rows": int(len(dataset)),
        "total_races": int(dataset.groupby(["season", "round"]).ngroups),
        "season_min": int(dataset["season"].min()),
        "season_max": int(dataset["season"].max()),
        "num_features": len(feature_cols),
        "feature_columns": feature_cols,
        "id_columns": [c for c in ID_COLS if c in dataset.columns],
        "target_columns": [c for c in TARGET_COLS if c in dataset.columns],
        "missing_values_in_features": {
            c: int(dataset[c].isna().sum()) for c in feature_cols if dataset[c].isna().any()
        },
        "class_balance": {
            "is_winner_rate": round(float(dataset["is_winner"].mean()), 4),
            "is_podium_rate": round(float(dataset["is_podium"].mean()), 4),
            "is_points_rate": round(float(dataset["is_points"].mean()), 4),
        },
        "grid_baseline": compute_grid_baseline_summary(dataset),
        "seasons": seasons_summary,
    }
    audit_path = reports_dir / "data_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "Saved %d rows (%d races, %d features) to %s",
        len(dataset),
        audit["total_races"],
        len(feature_cols),
        parquet_path,
    )
    return parquet_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-free F1 2014-2026 dataset.")
    parser.add_argument("--config", type=str, default=None, help="Path to experiment YAML config.")
    parser.add_argument(
        "--use-cached-raw",
        action="store_true",
        help="Rebuild features from already downloaded data/raw/*.parquet files.",
    )
    args = parser.parse_args()
    run_pipeline(config_path=args.config, use_cached_raw=args.use_cached_raw)


if __name__ == "__main__":
    main()
