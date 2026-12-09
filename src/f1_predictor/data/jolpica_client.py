"""Jolpica F1 API (Ergast-compatible) client for 2014-2026 F1 data."""

from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger(__name__)


def parse_lap_time_to_seconds(time_str: str | None) -> float | None:
    """Parse lap time strings like '1:23.456' or '58.123' into float seconds."""
    if not time_str or not isinstance(time_str, str):
        return None
    s = time_str.strip()
    if not s:
        return None
    try:
        if ":" in s:
            minutes, seconds = s.split(":", 1)
            return int(minutes) * 60.0 + float(seconds)
        return float(s)
    except ValueError:
        return None


class JolpicaClient:
    """Resilient paginated client for the Jolpica F1 API."""

    def __init__(
        self,
        base_url: str = "https://api.jolpi.ca/ergast/f1",
        request_delay_sec: float = 0.35,
        timeout_sec: int = 30,
        max_retries: int = 5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.request_delay_sec = request_delay_sec
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "f1-predictor/0.1 (research)"})

    def _get_json(self, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        delay = self.request_delay_sec
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout_sec)
                if resp.status_code == 429:
                    wait = max(2.0 * attempt, float(resp.headers.get("Retry-After", 2.0 * attempt)))
                    logger.warning("Rate limited (429) on %s; sleeping %.1fs", url, wait)
                    time.sleep(wait)
                    continue
                if resp.status_code == 404:
                    return {}
                resp.raise_for_status()
                time.sleep(delay)
                return resp.json()
            except requests.RequestException as exc:
                if attempt == self.max_retries:
                    raise RuntimeError(f"Failed to fetch {url} after {self.max_retries} tries") from exc
                wait = 1.5 * (2 ** (attempt - 1))
                logger.warning("Request error on %s (%s); retrying in %.1fs", url, exc, wait)
                time.sleep(wait)
        return {}

    def _fetch_paginated_races(self, season: int, resource: str) -> list[dict[str, Any]]:
        """Fetch all paginated RaceTable entries for a given season and resource."""
        limit = 100
        offset = 0
        merged_by_round: dict[int, dict[str, Any]] = {}
        list_key_map = {
            "results": "Results",
            "qualifying": "QualifyingResults",
            "sprint": "SprintResults",
        }
        list_key = list_key_map.get(resource)

        while True:
            endpoint = f"{season}/{resource}.json" if resource else f"{season}.json"
            payload = self._get_json(endpoint, params={"limit": limit, "offset": offset})
            mrdata = payload.get("MRData")
            if not mrdata:
                break
            total = int(mrdata.get("total", 0))
            races = mrdata.get("RaceTable", {}).get("Races", [])
            if not races:
                break

            for race in races:
                rnd = int(race["round"])
                if rnd not in merged_by_round:
                    merged_by_round[rnd] = race
                elif list_key and list_key in race:
                    merged_by_round[rnd].setdefault(list_key, []).extend(race[list_key])

            offset += limit
            if offset >= total:
                break

        return [merged_by_round[r] for r in sorted(merged_by_round)]

    def fetch_season_races(self, season: int) -> pd.DataFrame:
        races = self._fetch_paginated_races(season, "")
        rows: list[dict[str, Any]] = []
        for race in races:
            circuit = race.get("Circuit", {})
            loc = circuit.get("Location", {})
            rows.append(
                {
                    "season": int(race["season"]),
                    "round": int(race["round"]),
                    "race_name": race.get("raceName"),
                    "circuit_id": circuit.get("circuitId"),
                    "circuit_name": circuit.get("circuitName"),
                    "locality": loc.get("locality"),
                    "country": loc.get("country"),
                    "lat": float(loc["lat"]) if loc.get("lat") is not None else None,
                    "long": float(loc["long"]) if loc.get("long") is not None else None,
                    "race_date": race.get("date"),
                    "race_time": race.get("time"),
                }
            )
        return pd.DataFrame(rows)

    def fetch_season_results(self, season: int) -> pd.DataFrame:
        races = self._fetch_paginated_races(season, "results")
        rows: list[dict[str, Any]] = []
        for race in races:
            rnd = int(race["round"])
            circuit_id = race.get("Circuit", {}).get("circuitId")
            for res in race.get("Results", []):
                driver = res.get("Driver", {})
                constructor = res.get("Constructor", {})
                fastest = res.get("FastestLap", {}) or {}
                rows.append(
                    {
                        "season": int(race["season"]),
                        "round": rnd,
                        "circuit_id": circuit_id,
                        "driver_id": driver.get("driverId"),
                        "driver_code": driver.get("code"),
                        "driver_name": f"{driver.get('givenName', '')} {driver.get('familyName', '')}".strip(),
                        "driver_nationality": driver.get("nationality"),
                        "driver_dob": driver.get("dateOfBirth"),
                        "constructor_id": constructor.get("constructorId"),
                        "constructor_name": constructor.get("name"),
                        "grid": int(res["grid"]) if res.get("grid") is not None else None,
                        "finish_position": int(res["position"]) if res.get("position") is not None else None,
                        "position_text": res.get("positionText"),
                        "points": float(res["points"]) if res.get("points") is not None else 0.0,
                        "laps": int(res["laps"]) if res.get("laps") is not None else 0,
                        "status": res.get("status"),
                        "fastest_lap_rank": (
                            int(fastest["rank"]) if fastest.get("rank") is not None else None
                        ),
                        "fastest_lap_sec": parse_lap_time_to_seconds(
                            (fastest.get("Time") or {}).get("time")
                        ),
                    }
                )
        return pd.DataFrame(rows)

    def fetch_season_qualifying(self, season: int) -> pd.DataFrame:
        races = self._fetch_paginated_races(season, "qualifying")
        rows: list[dict[str, Any]] = []
        for race in races:
            rnd = int(race["round"])
            for q in race.get("QualifyingResults", []):
                driver = q.get("Driver", {})
                constructor = q.get("Constructor", {})
                rows.append(
                    {
                        "season": int(race["season"]),
                        "round": rnd,
                        "driver_id": driver.get("driverId"),
                        "constructor_id_qual": constructor.get("constructorId"),
                        "qual_position": int(q["position"]) if q.get("position") is not None else None,
                        "q1_sec": parse_lap_time_to_seconds(q.get("Q1")),
                        "q2_sec": parse_lap_time_to_seconds(q.get("Q2")),
                        "q3_sec": parse_lap_time_to_seconds(q.get("Q3")),
                    }
                )
        return pd.DataFrame(rows)

    def fetch_season_sprint(self, season: int) -> pd.DataFrame:
        if season < 2021:
            return pd.DataFrame(
                columns=[
                    "season",
                    "round",
                    "driver_id",
                    "sprint_grid",
                    "sprint_position",
                    "sprint_points",
                ]
            )
        races = self._fetch_paginated_races(season, "sprint")
        rows: list[dict[str, Any]] = []
        for race in races:
            rnd = int(race["round"])
            for sp in race.get("SprintResults", []):
                driver = sp.get("Driver", {})
                rows.append(
                    {
                        "season": int(race["season"]),
                        "round": rnd,
                        "driver_id": driver.get("driverId"),
                        "sprint_grid": int(sp["grid"]) if sp.get("grid") is not None else None,
                        "sprint_position": int(sp["position"]) if sp.get("position") is not None else None,
                        "sprint_points": float(sp["points"]) if sp.get("points") is not None else 0.0,
                    }
                )
        return pd.DataFrame(rows)

    def fetch_all(
        self, start_season: int, end_season: int
    ) -> dict[str, pd.DataFrame]:
        """Fetch races, results, qualifying, and sprint tables across seasons."""
        races_list, results_list, qual_list, sprint_list = [], [], [], []
        for season in range(start_season, end_season + 1):
            logger.info("Fetching Jolpica data for season %d...", season)
            r_df = self.fetch_season_races(season)
            res_df = self.fetch_season_results(season)
            if res_df.empty:
                logger.info("No completed race results found for season %d; skipping.", season)
                continue
            q_df = self.fetch_season_qualifying(season)
            sp_df = self.fetch_season_sprint(season)

            races_list.append(r_df)
            results_list.append(res_df)
            if not q_df.empty:
                qual_list.append(q_df)
            if not sp_df.empty:
                sprint_list.append(sp_df)
            logger.info(
                "Season %d: %d rounds, %d result rows, %d qual rows, %d sprint rows",
                season,
                res_df["round"].nunique(),
                len(res_df),
                len(q_df),
                len(sp_df),
            )

        return {
            "races": pd.concat(races_list, ignore_index=True) if races_list else pd.DataFrame(),
            "results": pd.concat(results_list, ignore_index=True) if results_list else pd.DataFrame(),
            "qualifying": pd.concat(qual_list, ignore_index=True) if qual_list else pd.DataFrame(),
            "sprint": pd.concat(sprint_list, ignore_index=True) if sprint_list else pd.DataFrame(),
        }
