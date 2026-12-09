"""Historical race-day weather fetcher via Open-Meteo Archive API (2014-2026)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)


def _parse_race_hour_utc(race_time: Any) -> int:
    """Extract integer UTC hour from strings like '14:00:00Z'; default to 13."""
    if not race_time or not isinstance(race_time, str):
        return 13
    try:
        hour = int(race_time.split(":")[0])
        return max(0, min(22, hour))
    except (ValueError, IndexError):
        return 13


class OpenMeteoWeatherClient:
    """Fetch exact race-window weather using circuit (lat, long) and race_date."""

    def __init__(
        self,
        archive_url: str = "https://archive-api.open-meteo.com/v1/archive",
        request_delay_sec: float = 0.25,
        timeout_sec: int = 25,
        max_retries: int = 4,
    ) -> None:
        self.archive_url = archive_url
        self.request_delay_sec = request_delay_sec
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "f1-predictor/0.1 (research)"})

    def _fetch_race_weather(
        self, lat: float, lon: float, race_date: str, race_hour_utc: int
    ) -> dict[str, float | None]:
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": race_date,
            "end_date": race_date,
            "hourly": (
                "temperature_2m,relative_humidity_2m,precipitation,rain,"
                "wind_speed_10m,cloud_cover"
            ),
            "timezone": "UTC",
        }
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.get(
                    self.archive_url, params=params, timeout=self.timeout_sec
                )
                if resp.status_code == 429:
                    wait = 2.0 * attempt
                    logger.warning("Open-Meteo 429 on %s; sleeping %.1fs", race_date, wait)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                time.sleep(self.request_delay_sec)
                hourly = resp.json().get("hourly", {})
                idxs = [race_hour_utc, min(23, race_hour_utc + 1)]

                def _window_mean(key: str) -> float | None:
                    arr = hourly.get(key)
                    if not arr or len(arr) <= idxs[-1]:
                        return None
                    vals = [arr[i] for i in idxs if arr[i] is not None]
                    return float(np.mean(vals)) if vals else None

                def _window_sum(key: str) -> float | None:
                    arr = hourly.get(key)
                    if not arr or len(arr) <= idxs[-1]:
                        return None
                    vals = [arr[i] for i in idxs if arr[i] is not None]
                    return float(np.sum(vals)) if vals else None

                return {
                    "weather_temp_c": _window_mean("temperature_2m"),
                    "weather_humidity_pct": _window_mean("relative_humidity_2m"),
                    "weather_precip_mm": _window_sum("precipitation"),
                    "weather_rain_mm": _window_sum("rain"),
                    "weather_wind_kmh": _window_mean("wind_speed_10m"),
                    "weather_cloud_pct": _window_mean("cloud_cover"),
                }
            except requests.RequestException as exc:
                if attempt == self.max_retries:
                    logger.warning("Weather fetch failed for %s: %s", race_date, exc)
                    return {
                        "weather_temp_c": None,
                        "weather_humidity_pct": None,
                        "weather_precip_mm": None,
                        "weather_rain_mm": None,
                        "weather_wind_kmh": None,
                        "weather_cloud_pct": None,
                    }
                time.sleep(1.5 * attempt)
        return {}

    def fetch_for_races(
        self, races_df: pd.DataFrame, cache_path: Path | None = None
    ) -> pd.DataFrame:
        """Fetch race-day weather for all rows in races_df, reusing cached rows."""
        existing = pd.DataFrame()
        cached_keys: set[tuple[int, int]] = set()
        if cache_path and cache_path.exists():
            existing = pd.read_parquet(cache_path)
            if not existing.empty:
                cached_keys = set(
                    zip(existing["season"].astype(int), existing["round"].astype(int))
                )

        new_rows: list[dict[str, Any]] = []
        unique_races = (
            races_df[["season", "round", "lat", "long", "race_date", "race_time"]]
            .drop_duplicates(subset=["season", "round"])
            .sort_values(["season", "round"])
        )

        to_fetch = [
            row
            for row in unique_races.itertuples(index=False)
            if (int(row.season), int(row.round)) not in cached_keys
        ]
        logger.info(
            "Weather fetch: %d cached, %d to fetch from Open-Meteo",
            len(cached_keys),
            len(to_fetch),
        )

        for idx, row in enumerate(to_fetch, start=1):
            if pd.isna(row.lat) or pd.isna(row.long) or not row.race_date:
                metrics = {
                    "weather_temp_c": None,
                    "weather_humidity_pct": None,
                    "weather_precip_mm": None,
                    "weather_rain_mm": None,
                    "weather_wind_kmh": None,
                    "weather_cloud_pct": None,
                }
            else:
                hour = _parse_race_hour_utc(row.race_time)
                metrics = self._fetch_race_weather(
                    float(row.lat), float(row.long), str(row.race_date), hour
                )

            precip = metrics.get("weather_precip_mm") or 0.0
            rain = metrics.get("weather_rain_mm") or 0.0
            temp = metrics.get("weather_temp_c")
            cloud = metrics.get("weather_cloud_pct")

            new_rows.append(
                {
                    "season": int(row.season),
                    "round": int(row.round),
                    **metrics,
                    "weather_is_wet": int(precip > 0.2 or rain > 0.1),
                    "weather_is_warm": int(temp is not None and temp >= 26.0),
                    "weather_is_cold": int(temp is not None and temp <= 15.0),
                    "weather_is_cloudy": int(cloud is not None and cloud >= 60.0),
                }
            )
            if idx % 50 == 0:
                logger.info("Fetched weather for %d / %d races...", idx, len(to_fetch))

        new_df = pd.DataFrame(new_rows)
        combined = (
            pd.concat([existing, new_df], ignore_index=True)
            if not existing.empty and not new_df.empty
            else (new_df if not new_df.empty else existing)
        )
        if not combined.empty:
            combined = combined.drop_duplicates(subset=["season", "round"]).sort_values(
                ["season", "round"]
            ).reset_index(drop=True)
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                combined.to_parquet(cache_path, index=False)
        return combined
