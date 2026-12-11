"""CLI & library for race prediction: historical replay, live upcoming GP, and what-if simulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from f1_predictor.config import REPO_ROOT, load_config, resolve_path
from f1_predictor.data.jolpica_client import JolpicaClient
from f1_predictor.data.weather_client import OpenMeteoWeatherClient, _parse_race_hour_utc
from f1_predictor.features.engineering import build_features


def _per_race_softmax(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)
    return p / p.sum()


def fetch_forecast_or_archive_weather(
    lat: float, lon: float, race_date: str, race_time: str | None
) -> dict[str, Any]:
    """Fetch race-window weather from Open-Meteo Forecast API (or Archive API if past date)."""
    hour = _parse_race_hour_utc(race_time)
    race_ts = pd.Timestamp(race_date)
    today_ts = pd.Timestamp.utcnow().tz_localize(None).normalize()

    if race_ts < today_ts - pd.Timedelta(days=5):
        client = OpenMeteoWeatherClient()
        metrics = client._fetch_race_weather(lat, lon, race_date, hour)
    else:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": race_date,
            "end_date": race_date,
            "hourly": "temperature_2m,relative_humidity_2m,precipitation,rain,wind_speed_10m,cloud_cover",
            "timezone": "UTC",
        }
        try:
            resp = requests.get(url, params=params, timeout=20)
            resp.raise_for_status()
            hourly = resp.json().get("hourly", {})
            idxs = [hour, min(23, hour + 1)]

            def _mean(k: str) -> float | None:
                arr = hourly.get(k)
                if not arr or len(arr) <= idxs[-1]:
                    return None
                vals = [arr[i] for i in idxs if arr[i] is not None]
                return float(np.mean(vals)) if vals else None

            def _sum(k: str) -> float | None:
                arr = hourly.get(k)
                if not arr or len(arr) <= idxs[-1]:
                    return None
                vals = [arr[i] for i in idxs if arr[i] is not None]
                return float(np.sum(vals)) if vals else None

            metrics = {
                "weather_temp_c": _mean("temperature_2m"),
                "weather_humidity_pct": _mean("relative_humidity_2m"),
                "weather_precip_mm": _sum("precipitation"),
                "weather_rain_mm": _sum("rain"),
                "weather_wind_kmh": _mean("wind_speed_10m"),
                "weather_cloud_pct": _mean("cloud_cover"),
            }
        except requests.RequestException:
            metrics = {
                "weather_temp_c": 22.0,
                "weather_humidity_pct": 55.0,
                "weather_precip_mm": 0.0,
                "weather_rain_mm": 0.0,
                "weather_wind_kmh": 12.0,
                "weather_cloud_pct": 40.0,
            }

    precip = metrics.get("weather_precip_mm") or 0.0
    rain = metrics.get("weather_rain_mm") or 0.0
    temp = metrics.get("weather_temp_c")
    cloud = metrics.get("weather_cloud_pct")
    return {
        **metrics,
        "weather_is_wet": int(precip > 0.2 or rain > 0.1),
        "weather_is_warm": int(temp is not None and temp >= 26.0),
        "weather_is_cold": int(temp is not None and temp <= 15.0),
        "weather_is_cloudy": int(cloud is not None and cloud >= 60.0),
    }


def build_upcoming_race_features(
    season: int,
    rnd: int,
    force_wet: bool | None = None,
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    """Build strictly pre-race 90-feature rows for an upcoming/qualified Grand Prix.

    Fetches Saturday qualifying & race metadata from Jolpica API + Sunday weather
    forecast from Open-Meteo, appends as uncompleted race rows onto historical
    `data/raw/*.parquet`, and computes strictly prior rolling/Elo/standings features.
    """
    cfg = load_config()
    rdir = raw_dir or resolve_path(cfg["data"]["raw_dir"])

    hist_races = pd.read_parquet(rdir / "races.parquet")
    hist_results = pd.read_parquet(rdir / "results.parquet")
    hist_qual = pd.read_parquet(rdir / "qualifying.parquet")
    hist_sprint = pd.read_parquet(rdir / "sprint.parquet")
    hist_weather = pd.read_parquet(rdir / "weather.parquet")

    # Drop any existing record of target (season, rnd) so it is treated strictly as upcoming
    mask_keep_r = ~((hist_races["season"] == season) & (hist_races["round"] == rnd))
    mask_keep_res = ~((hist_results["season"] == season) & (hist_results["round"] == rnd))
    mask_keep_q = ~((hist_qual["season"] == season) & (hist_qual["round"] == rnd))
    mask_keep_w = ~((hist_weather["season"] == season) & (hist_weather["round"] == rnd))

    # Fetch live race metadata & qualifying from Jolpica API
    jolpica = JolpicaClient(base_url=cfg["data"]["jolpica_base_url"], request_delay_sec=0.25)
    season_races = jolpica.fetch_season_races(season)
    target_race = season_races[season_races["round"] == rnd].copy()
    if target_race.empty:
        raise ValueError(f"Race {season} Round {rnd} not found on Jolpica F1 API.")

    season_qual = jolpica.fetch_season_qualifying(season)
    target_qual = season_qual[season_qual["round"] == rnd].copy()
    if target_qual.empty:
        raise ValueError(
            f"Qualifying results for {season} Round {rnd} are not published on Jolpica yet."
        )

    # Fetch driver names/metadata from Jolpica qualifying raw endpoint or historical lookup
    driver_meta = (
        hist_results[["driver_id", "driver_code", "driver_name", "driver_nationality", "driver_dob"]]
        .drop_duplicates(subset=["driver_id"], keep="last")
        .set_index("driver_id")
        .to_dict(orient="index")
    )

    placeholder_results = []
    circuit_id = target_race["circuit_id"].iloc[0]
    for q in target_qual.itertuples(index=False):
        dm = driver_meta.get(q.driver_id, {})
        placeholder_results.append(
            {
                "season": int(season),
                "round": int(rnd),
                "circuit_id": circuit_id,
                "driver_id": q.driver_id,
                "driver_code": dm.get("driver_code", str(q.driver_id)[:3].upper()),
                "driver_name": dm.get("driver_name", str(q.driver_id).replace("_", " ").title()),
                "driver_nationality": dm.get("driver_nationality"),
                "driver_dob": dm.get("driver_dob"),
                "constructor_id": q.constructor_id_qual,
                "constructor_name": q.constructor_id_qual,
                "grid": int(q.qual_position) if pd.notna(q.qual_position) else 20,
                "finish_position": np.nan,  # Strictly unknown!
                "position_text": None,
                "points": 0.0,
                "laps": 0,
                "status": None,
                "fastest_lap_rank": None,
                "fastest_lap_sec": None,
            }
        )

    w_row = fetch_forecast_or_archive_weather(
        float(target_race["lat"].iloc[0]),
        float(target_race["long"].iloc[0]),
        str(target_race["race_date"].iloc[0]),
        target_race["race_time"].iloc[0],
    )
    if force_wet is True:
        w_row["weather_is_wet"] = 1
        w_row["weather_rain_mm"] = max(float(w_row.get("weather_rain_mm") or 0.0), 3.5)
        w_row["weather_precip_mm"] = max(float(w_row.get("weather_precip_mm") or 0.0), 3.5)
    elif force_wet is False:
        w_row["weather_is_wet"] = 0
        w_row["weather_rain_mm"] = 0.0
        w_row["weather_precip_mm"] = 0.0

    target_weather = pd.DataFrame([{"season": int(season), "round": int(rnd), **w_row}])

    # Keep only strictly prior races + the target upcoming race
    all_races = pd.concat([hist_races[mask_keep_r], target_race], ignore_index=True)
    all_results = pd.concat(
        [hist_results[mask_keep_res], pd.DataFrame(placeholder_results)], ignore_index=True
    )
    all_qual = pd.concat([hist_qual[mask_keep_q], target_qual], ignore_index=True)
    all_weather = pd.concat([hist_weather[mask_keep_w], target_weather], ignore_index=True)

    # Filter strictly <= (season, rnd) so no future seasons ever influence features
    def _le_target(frame: pd.DataFrame) -> pd.DataFrame:
        return frame[
            (frame["season"] < season) | ((frame["season"] == season) & (frame["round"] <= rnd))
        ].reset_index(drop=True)

    feat_all = build_features(
        races_df=_le_target(all_races),
        results_df=_le_target(all_results),
        qualifying_df=_le_target(all_qual),
        sprint_df=_le_target(hist_sprint),
        weather_df=_le_target(all_weather),
        rolling_windows=tuple(cfg["features"]["rolling_windows"]),
        circuit_history_window=int(cfg["features"]["circuit_history_window"]),
        elo_initial=float(cfg["features"]["elo_initial"]),
        elo_k_factor=float(cfg["features"]["elo_k_factor"]),
    )
    return feat_all[(feat_all["season"] == season) & (feat_all["round"] == rnd)].reset_index(drop=True)


def predict_from_saved_models(
    race_features_df: pd.DataFrame,
    mode: str = "prod",
    models_dir: Path | None = None,
) -> pd.DataFrame:
    """Run saved CatBoost Podium + Winner Softmax + Conformal Prediction models on a race DataFrame."""
    try:
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise RuntimeError(
            "Live inference requires `catboost` (`pip install catboost` or run on Colab/Streamlit Cloud). "
            "For 2025-2026 out-of-sample race replays without catboost, omit `--live-model` / `--live-upcoming`."
        ) from exc

    mdir = models_dir or (REPO_ROOT / "models")
    meta = json.loads((mdir / "production_metadata.json").read_text(encoding="utf-8"))
    feat_cols: list[str] = meta["feature_columns"]
    cat_cols: list[str] = meta["categorical_columns"]

    suffix = "prod" if mode == "prod" else "eval2024"
    cal_key = "prod_models" if mode == "prod" else "eval_models"
    q90 = float(meta[cal_key]["conformal_q_hat_90"])
    q95 = float(meta[cal_key]["conformal_q_hat_95"])

    pod_model = CatBoostClassifier()
    pod_model.load_model(str(mdir / f"catboost_podium_{suffix}.cbm"))
    win_model = CatBoostClassifier()
    win_model.load_model(str(mdir / f"catboost_winner_{suffix}.cbm"))

    X = race_features_df[feat_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype(str)

    pod_prob = pod_model.predict_proba(X)[:, 1]
    win_prob = _per_race_softmax(win_model.predict_proba(X)[:, 1])

    out = race_features_df[
        [
            c
            for c in [
                "season", "round", "race_name", "driver_code", "driver_name",
                "constructor_lineage", "grid_position", "qual_gap_to_pole_pct",
                "driver_elo_pre", "weather_is_wet", "finish_position",
            ]
            if c in race_features_df.columns
        ]
    ].copy()
    out["pred_win_prob"] = np.round(win_prob, 4)
    out["pred_podium_prob"] = np.round(pod_prob, 4)
    out["conformal_90_podium"] = (pod_prob >= (1.0 - q90)).astype(int)
    out["conformal_95_podium"] = (pod_prob >= (1.0 - q95)).astype(int)
    return out.sort_values("pred_podium_prob", ascending=False).reset_index(drop=True)


def replay_test_race(season: int, rnd: int) -> pd.DataFrame:
    """Instant zero-dependency replay of any unseen 2025-2026 Grand Prix prediction."""
    preds_path = REPO_ROOT / "reports" / "test_2025_2026_race_predictions.parquet"
    if not preds_path.exists():
        raise FileNotFoundError(f"Precomputed predictions not found at {preds_path}")
    df = pd.read_parquet(preds_path)
    sub = df[(df["season"] == season) & (df["round"] == rnd)].copy()
    if sub.empty:
        avail = sorted(df[["season", "round"]].drop_duplicates().itertuples(index=False, name=None))
        raise ValueError(f"Race {season} R{rnd:02d} not found. Available test races: {avail[:5]} ... {avail[-5:]}")
    return sub.sort_values("pred_podium_prob", ascending=False).reset_index(drop=True)


def format_race_table(race_df: pd.DataFrame) -> str:
    race_title = f"{int(race_df['season'].iloc[0])} Round {int(race_df['round'].iloc[0]):02d}"
    if "race_name" in race_df.columns:
        race_title += f" — {race_df['race_name'].iloc[0]}"
    wet_str = "Wet" if int(race_df["weather_is_wet"].max()) == 1 else "Dry"

    lines = [
        f"\n=== {race_title} ({wet_str}) ===",
        f"{'Rank':<5} {'Driver':<22} {'Team':<14} {'Grid':>4} {'Win %':>7} {'Podium %':>9} {'Conf95':>7} {'Actual':>7}",
        "-" * 82,
    ]
    for idx, row in enumerate(race_df.itertuples(index=False), start=1):
        actual = (
            f"P{int(row.finish_position)}"
            if hasattr(row, "finish_position") and pd.notna(row.finish_position)
            else "—"
        )
        conf = "YES" if int(row.conformal_95_podium) == 1 else ""
        lines.append(
            f"{idx:<5} {str(row.driver_name)[:21]:<22} {str(row.constructor_lineage)[:13]:<14} "
            f"P{int(row.grid_position):>2}  {row.pred_win_prob*100:>6.1f}%  {row.pred_podium_prob*100:>7.1f}%  {conf:>6}  {actual:>6}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict or replay an F1 Grand Prix.")
    parser.add_argument("--season", type=int, required=True, help="Season year (e.g. 2026 or 2027)")
    parser.add_argument("--round", type=int, required=True, help="Round number (e.g. 1)")
    parser.add_argument(
        "--live-upcoming",
        action="store_true",
        help="Fetch live Saturday qualifying from Jolpica + Sunday weather from Open-Meteo and predict.",
    )
    parser.add_argument(
        "--force-weather",
        choices=["auto", "dry", "wet"],
        default="auto",
        help="Override weather scenario for What-If simulation with --live-upcoming.",
    )
    parser.add_argument(
        "--live-model",
        action="store_true",
        help="Run saved CatBoost .cbm models directly on processed dataset (requires catboost).",
    )
    parser.add_argument(
        "--mode",
        choices=["eval2024", "prod"],
        default="prod",
        help="Model artifact set to use with --live-model or --live-upcoming.",
    )
    args = parser.parse_args()

    if args.live_upcoming:
        fw = True if args.force_weather == "wet" else (False if args.force_weather == "dry" else None)
        race_rows = build_upcoming_race_features(args.season, args.round, force_wet=fw)
        out = predict_from_saved_models(race_rows, mode=args.mode)
    elif args.live_model:
        ds = pd.read_parquet(REPO_ROOT / "data" / "processed" / "f1_dataset_2014_2026.parquet")
        race_rows = ds[(ds["season"] == args.season) & (ds["round"] == args.round)].copy()
        if race_rows.empty:
            raise ValueError(f"No rows for {args.season} R{args.round:02d} in processed dataset.")
        out = predict_from_saved_models(race_rows, mode=args.mode)
    else:
        out = replay_test_race(args.season, args.round)

    print(format_race_table(out))


if __name__ == "__main__":
    main()
