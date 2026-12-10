"""Leakage-free pre-race feature engineering for Formula 1 (2014-2026)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from f1_predictor.data.mappings import (
    get_circuit_length_km,
    is_dnf,
    is_mechanical_dnf,
    is_street_circuit,
    map_constructor_lineage,
)
from f1_predictor.features.elo import compute_pre_race_elo

# Driver nationality -> country name (matches Jolpica race country values)
NATIONALITY_TO_COUNTRY: dict[str, str] = {
    "British": "UK",
    "Dutch": "Netherlands",
    "Monegasque": "Monaco",
    "Spanish": "Spain",
    "Mexican": "Mexico",
    "Australian": "Australia",
    "German": "Germany",
    "French": "France",
    "Italian": "Italy",
    "Japanese": "Japan",
    "Canadian": "Canada",
    "Chinese": "China",
    "Brazilian": "Brazil",
    "American": "USA",
    "Russian": "Russia",
    "Austrian": "Austria",
    "Belgian": "Belgium",
    "Argentine": "Argentina",
}


def _reg_era(season: int) -> int:
    if season <= 2016:
        return 0
    if season <= 2021:
        return 1
    if season <= 2025:
        return 2
    return 3


def _build_base_table(
    races_df: pd.DataFrame,
    results_df: pd.DataFrame,
    qualifying_df: pd.DataFrame,
    sprint_df: pd.DataFrame,
    weather_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge raw tables strictly on (season, round[, driver_id]) keys."""
    race_cols = [
        "season",
        "round",
        "race_name",
        "circuit_id",
        "circuit_name",
        "locality",
        "country",
        "lat",
        "long",
        "race_date",
        "race_time",
    ]
    base = results_df.drop(columns=["circuit_id"], errors="ignore").merge(
        races_df[race_cols].drop_duplicates(subset=["season", "round"]),
        on=["season", "round"],
        how="left",
        validate="many_to_one",
    )

    if not qualifying_df.empty:
        q_clean = qualifying_df[
            ["season", "round", "driver_id", "qual_position", "q1_sec", "q2_sec", "q3_sec"]
        ].drop_duplicates(subset=["season", "round", "driver_id"])
        base = base.merge(
            q_clean,
            on=["season", "round", "driver_id"],
            how="left",
            validate="one_to_one",
        )
    else:
        for c in ["qual_position", "q1_sec", "q2_sec", "q3_sec"]:
            base[c] = np.nan

    if not sprint_df.empty:
        sp_clean = sprint_df[
            ["season", "round", "driver_id", "sprint_grid", "sprint_position", "sprint_points"]
        ].drop_duplicates(subset=["season", "round", "driver_id"])
        base = base.merge(
            sp_clean,
            on=["season", "round", "driver_id"],
            how="left",
            validate="one_to_one",
        )
    else:
        for c in ["sprint_grid", "sprint_position", "sprint_points"]:
            base[c] = np.nan

    if not weather_df.empty:
        w_clean = weather_df.drop_duplicates(subset=["season", "round"])
        base = base.merge(
            w_clean,
            on=["season", "round"],
            how="left",
            validate="many_to_one",
        )

    base = base.sort_values(["season", "round", "grid", "driver_id"]).reset_index(drop=True)
    return base


def build_features(
    races_df: pd.DataFrame,
    results_df: pd.DataFrame,
    qualifying_df: pd.DataFrame,
    sprint_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    rolling_windows: tuple[int, ...] = (3, 5, 10),
    circuit_history_window: int = 3,
    elo_initial: float = 1500.0,
    elo_k_factor: float = 24.0,
) -> pd.DataFrame:
    """Build the complete leakage-free, modeling-ready dataset."""
    df = _build_base_table(races_df, results_df, qualifying_df, sprint_df, weather_df)
    df["race_id"] = df["season"].astype(int).astype(str) + "_" + df["round"].astype(int).map(
        lambda r: f"{r:02d}"
    )
    df["constructor_lineage"] = df["constructor_id"].map(map_constructor_lineage)

    # ---- Helper post-race columns (ONLY used with shift(1) or as targets, NEVER kept as features) ----
    df["_is_dnf"] = df["status"].map(is_dnf).astype(float)
    df["_is_mech_dnf"] = df["status"].map(is_mechanical_dnf).astype(float)
    df["_is_podium"] = (df["finish_position"] <= 3).astype(float)
    df["_is_winner"] = (df["finish_position"] == 1).astype(float)
    df["_is_points"] = (df["finish_position"] <= 10).astype(float)
    df["_points"] = df["points"].fillna(0.0).astype(float)

    # ---- 1. Qualifying & Grid features (100% pre-race) ----
    race_max_grid = df.groupby(["season", "round"])["grid"].transform("max").fillna(20)
    df["started_from_pit_lane"] = (df["grid"].fillna(0) == 0).astype(int)
    df["grid_position"] = np.where(
        df["grid"].fillna(0) == 0, race_max_grid + 1, df["grid"]
    ).astype(float)
    df["qual_position"] = df["qual_position"].fillna(df["grid_position"]).astype(float)
    df["grid_penalty_delta"] = df["grid_position"] - df["qual_position"]

    df["q_best_sec"] = df[["q1_sec", "q2_sec", "q3_sec"]].min(axis=1)
    df["q_reached_q2"] = df["q2_sec"].notna().astype(int)
    df["q_reached_q3"] = df["q3_sec"].notna().astype(int)

    race_pole_sec = df.groupby(["season", "round"])["q_best_sec"].transform("min")
    df["qual_gap_to_pole_pct"] = (
        (df["q_best_sec"] - race_pole_sec) / race_pole_sec * 100.0
    )
    # Clip extreme outlier laps (e.g. wet/aborted qualifying laps > 15% off pole)
    df["qual_gap_to_pole_pct"] = df["qual_gap_to_pole_pct"].clip(lower=0.0, upper=15.0)
    # Fill missing qualifying times (e.g. DNS qualifying / no time set) with race worst + 0.5%
    race_worst_gap = df.groupby(["season", "round"])["qual_gap_to_pole_pct"].transform("max").fillna(5.0)
    df["qual_gap_to_pole_pct"] = df["qual_gap_to_pole_pct"].fillna(race_worst_gap + 0.5)

    # Teammate qualifying & grid context (known before race start!)
    team_race_grp = df.groupby(["season", "round", "constructor_id"])
    team_grid_sum = team_race_grp["grid_position"].transform("sum")
    team_grid_cnt = team_race_grp["grid_position"].transform("count")
    df["teammate_grid_position"] = np.where(
        team_grid_cnt > 1,
        (team_grid_sum - df["grid_position"]) / (team_grid_cnt - 1),
        df["grid_position"],
    )
    df["constructor_best_grid"] = team_race_grp["grid_position"].transform("min")

    team_q_sum = team_race_grp["q_best_sec"].transform("sum")
    team_q_cnt = team_race_grp["q_best_sec"].transform("count")
    teammate_q_best = np.where(
        (team_q_cnt > 1) & df["q_best_sec"].notna(),
        (team_q_sum - df["q_best_sec"]) / (team_q_cnt - 1),
        np.nan,
    )
    df["qual_gap_to_teammate_pct"] = (
        (df["q_best_sec"] - teammate_q_best) / teammate_q_best * 100.0
    ).clip(lower=-10.0, upper=10.0)
    df["qual_gap_to_teammate_pct"] = df["qual_gap_to_teammate_pct"].fillna(0.0)

    # Helper for prior racecraft (strictly shifted below)
    df["_pos_gained"] = df["grid_position"] - df["finish_position"].astype(float)

    # ---- 2. Sprint weekend features (Saturday sprint happens BEFORE Sunday GP) ----
    sprint_rounds = df.groupby(["season", "round"])["sprint_position"].transform(
        lambda s: int(s.notna().any())
    )
    df["is_sprint_weekend"] = sprint_rounds.astype(int)
    df["sprint_points_weekend"] = df["sprint_points"].fillna(0.0).astype(float)
    df["sprint_pos_delta_vs_grid"] = np.where(
        df["sprint_position"].notna(),
        df["grid_position"] - df["sprint_position"].astype(float),
        0.0,
    )

    # ---- 3. Circuit, Calendar, Era & Driver Demographics ----
    df["circuit_is_street"] = df["circuit_id"].map(is_street_circuit).astype(int)
    df["circuit_length_km"] = df["circuit_id"].map(get_circuit_length_km)
    df["circuit_length_km"] = df["circuit_length_km"].fillna(5.1)

    rounds_in_season = df.groupby("season")["round"].transform("max").clip(lower=1)
    df["round_progress"] = df["round"] / rounds_in_season
    df["reg_era"] = df["season"].map(_reg_era).astype(int)

    race_dt = pd.to_datetime(df["race_date"], errors="coerce")
    dob_dt = pd.to_datetime(df["driver_dob"], errors="coerce")
    df["driver_age_years"] = (race_dt - dob_dt).dt.days / 365.25
    df["driver_age_years"] = df["driver_age_years"].fillna(27.0)

    mapped_nat_country = df["driver_nationality"].map(NATIONALITY_TO_COUNTRY)
    df["is_home_race"] = (mapped_nat_country == df["country"]).astype(int)

    # ---- 4. Pre-race Championship Standings (strictly cumulative BEFORE Sunday GP) ----
    # Sort chronologically before cumulative & rolling ops
    df = df.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)

    # GP points from PRIOR rounds of the SAME season + Saturday sprint points of CURRENT round
    df["_driver_prior_gp_pts"] = (
        df.groupby(["season", "driver_id"])["_points"]
        .transform(lambda s: s.cumsum().shift(1).fillna(0.0))
    )
    df["_driver_cum_sprint_pts"] = (
        df.groupby(["season", "driver_id"])["sprint_points_weekend"].cumsum()
    )
    df["driver_champ_points_pre"] = df["_driver_prior_gp_pts"] + df["_driver_cum_sprint_pts"]

    # Championship rank strictly before Sunday GP
    race_leader_drv_pts = df.groupby(["season", "round"])["driver_champ_points_pre"].transform("max")
    df["driver_points_gap_to_leader_pre"] = race_leader_drv_pts - df["driver_champ_points_pre"]
    df["driver_champ_pos_pre"] = df.groupby(["season", "round"])["driver_champ_points_pre"].rank(
        ascending=False, method="average"
    )

    # Constructor pre-race standings aggregated at race level first (ZERO teammate leakage!)
    con_race = (
        df.groupby(["season", "round", "constructor_lineage"], as_index=False)
        .agg(
            con_gp_pts=("_points", "sum"),
            con_sprint_pts=("sprint_points_weekend", "sum"),
            con_avg_finish=("finish_position", "mean"),
            con_best_finish=("finish_position", "min"),
            con_podium_any=("_is_podium", "max"),
            con_mech_dnf_rate=("_is_mech_dnf", "mean"),
        )
        .sort_values(["constructor_lineage", "season", "round"])
        .reset_index(drop=True)
    )
    con_race["con_prior_gp_pts"] = (
        con_race.groupby(["season", "constructor_lineage"])["con_gp_pts"]
        .transform(lambda s: s.cumsum().shift(1).fillna(0.0))
    )
    con_race["con_cum_sprint_pts"] = (
        con_race.groupby(["season", "constructor_lineage"])["con_sprint_pts"].cumsum()
    )
    con_race["constructor_champ_points_pre"] = (
        con_race["con_prior_gp_pts"] + con_race["con_cum_sprint_pts"]
    )
    con_race["constructor_points_gap_to_leader_pre"] = (
        con_race.groupby(["season", "round"])["constructor_champ_points_pre"].transform("max")
        - con_race["constructor_champ_points_pre"]
    )
    con_race["constructor_champ_pos_pre"] = con_race.groupby(["season", "round"])[
        "constructor_champ_points_pre"
    ].rank(ascending=False, method="average")

    # ---- 5. Constructor Lineage Rolling Form (strict race-level shift(1)) ----
    con_grp = con_race.groupby("constructor_lineage")
    for w in rolling_windows:
        con_race[f"constructor_avg_finish_last_{w}"] = con_grp["con_avg_finish"].transform(
            lambda s, win=w: s.shift(1).rolling(win, min_periods=1).mean()
        )
        con_race[f"constructor_best_finish_last_{w}"] = con_grp["con_best_finish"].transform(
            lambda s, win=w: s.shift(1).rolling(win, min_periods=1).mean()
        )
        con_race[f"constructor_podium_rate_last_{w}"] = con_grp["con_podium_any"].transform(
            lambda s, win=w: s.shift(1).rolling(win, min_periods=1).mean()
        )
        con_race[f"constructor_points_avg_last_{w}"] = con_grp["con_gp_pts"].transform(
            lambda s, win=w: s.shift(1).rolling(win, min_periods=1).mean()
        )
        con_race[f"constructor_mech_dnf_rate_last_{w}"] = con_grp["con_mech_dnf_rate"].transform(
            lambda s, win=w: s.shift(1).rolling(win, min_periods=1).mean()
        )

    con_merge_cols = [
        "season",
        "round",
        "constructor_lineage",
        "constructor_champ_points_pre",
        "constructor_points_gap_to_leader_pre",
        "constructor_champ_pos_pre",
    ] + [
        c
        for c in con_race.columns
        if c.startswith("constructor_") and "_last_" in c
    ]
    df = df.merge(
        con_race[con_merge_cols],
        on=["season", "round", "constructor_lineage"],
        how="left",
        validate="many_to_one",
    )

    # ---- 6. Driver Rolling Form (strict chronological shift(1)) ----
    df = df.sort_values(["driver_id", "season", "round"]).reset_index(drop=True)
    drv_grp = df.groupby("driver_id")
    df["driver_experience_races"] = drv_grp.cumcount().astype(float)

    for w in rolling_windows:
        df[f"driver_avg_finish_last_{w}"] = drv_grp["finish_position"].transform(
            lambda s, win=w: s.shift(1).rolling(win, min_periods=1).mean()
        )
        df[f"driver_avg_grid_last_{w}"] = drv_grp["grid_position"].transform(
            lambda s, win=w: s.shift(1).rolling(win, min_periods=1).mean()
        )
        df[f"driver_avg_pos_gained_last_{w}"] = drv_grp["_pos_gained"].transform(
            lambda s, win=w: s.shift(1).rolling(win, min_periods=1).mean()
        )
        df[f"driver_podium_rate_last_{w}"] = drv_grp["_is_podium"].transform(
            lambda s, win=w: s.shift(1).rolling(win, min_periods=1).mean()
        )
        df[f"driver_win_rate_last_{w}"] = drv_grp["_is_winner"].transform(
            lambda s, win=w: s.shift(1).rolling(win, min_periods=1).mean()
        )
        df[f"driver_points_avg_last_{w}"] = drv_grp["_points"].transform(
            lambda s, win=w: s.shift(1).rolling(win, min_periods=1).mean()
        )
        df[f"driver_dnf_rate_last_{w}"] = drv_grp["_is_dnf"].transform(
            lambda s, win=w: s.shift(1).rolling(win, min_periods=1).mean()
        )

    # ---- 7. Circuit Affinity (strictly prior visits to same circuit) ----
    df = df.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)
    drv_circ_grp = df.groupby(["driver_id", "circuit_id"])
    df["driver_circuit_avg_finish_hist"] = drv_circ_grp["finish_position"].transform(
        lambda s: s.shift(1).rolling(circuit_history_window, min_periods=1).mean()
    )
    df["driver_circuit_podium_rate_hist"] = drv_circ_grp["_is_podium"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )

    con_circ = (
        df.groupby(["season", "round", "constructor_lineage", "circuit_id"], as_index=False)
        .agg(con_circ_finish=("finish_position", "mean"))
        .sort_values(["constructor_lineage", "circuit_id", "season", "round"])
    )
    con_circ["constructor_circuit_avg_finish_hist"] = con_circ.groupby(
        ["constructor_lineage", "circuit_id"]
    )["con_circ_finish"].transform(
        lambda s: s.shift(1).rolling(circuit_history_window, min_periods=1).mean()
    )
    df = df.merge(
        con_circ[
            ["season", "round", "constructor_lineage", "circuit_id", "constructor_circuit_avg_finish_hist"]
        ],
        on=["season", "round", "constructor_lineage", "circuit_id"],
        how="left",
        validate="many_to_one",
    )

    # ---- 8. Wet-Weather Historical Affinity (strictly prior wet races) ----
    if "weather_is_wet" in df.columns:
        df["_wet_finish_only"] = np.where(df["weather_is_wet"] == 1, df["finish_position"], np.nan)
        df["driver_wet_avg_finish_hist"] = df.groupby("driver_id")["_wet_finish_only"].transform(
            lambda s: s.shift(1).expanding(min_periods=1).mean()
        )
    else:
        df["driver_wet_avg_finish_hist"] = np.nan

    # ---- 9. Pre-Race Elo Ratings (strictly updated AFTER each race) ----
    df["driver_elo_pre"] = compute_pre_race_elo(
        df, "driver_id", initial_elo=elo_initial, k_factor=elo_k_factor
    )
    df["constructor_elo_pre"] = compute_pre_race_elo(
        df, "constructor_lineage", initial_elo=elo_initial, k_factor=elo_k_factor
    )
    race_mean_drv_elo = df.groupby(["season", "round"])["driver_elo_pre"].transform("mean")
    df["driver_elo_vs_field"] = df["driver_elo_pre"] - race_mean_drv_elo
    race_mean_con_elo = df.groupby(["season", "round"])["constructor_elo_pre"].transform("mean")
    df["constructor_elo_vs_field"] = df["constructor_elo_pre"] - race_mean_con_elo

    # ---- 10. Clean neutral imputation for cold-start rookies / first visits (NO future peeking!) ----
    # Use constant domain-neutral priors (NOT global dataset medians, to avoid temporal leakage)
    neutral_defaults: dict[str, float] = {
        "driver_circuit_avg_finish_hist": 11.5,
        "driver_circuit_podium_rate_hist": 0.0,
        "constructor_circuit_avg_finish_hist": 11.5,
        "driver_wet_avg_finish_hist": 11.5,
        "weather_temp_c": 22.0,
        "weather_humidity_pct": 55.0,
        "weather_precip_mm": 0.0,
        "weather_rain_mm": 0.0,
        "weather_wind_kmh": 12.0,
        "weather_cloud_pct": 40.0,
        "weather_is_wet": 0.0,
        "weather_is_warm": 0.0,
        "weather_is_cold": 0.0,
        "weather_is_cloudy": 0.0,
    }
    for w in rolling_windows:
        neutral_defaults[f"driver_avg_finish_last_{w}"] = 12.0
        neutral_defaults[f"driver_avg_grid_last_{w}"] = 12.0
        neutral_defaults[f"driver_avg_pos_gained_last_{w}"] = 0.0
        neutral_defaults[f"driver_podium_rate_last_{w}"] = 0.0
        neutral_defaults[f"driver_win_rate_last_{w}"] = 0.0
        neutral_defaults[f"driver_points_avg_last_{w}"] = 2.0
        neutral_defaults[f"driver_dnf_rate_last_{w}"] = 0.12
        neutral_defaults[f"constructor_avg_finish_last_{w}"] = 12.0
        neutral_defaults[f"constructor_best_finish_last_{w}"] = 10.0
        neutral_defaults[f"constructor_podium_rate_last_{w}"] = 0.0
        neutral_defaults[f"constructor_points_avg_last_{w}"] = 4.0
        neutral_defaults[f"constructor_mech_dnf_rate_last_{w}"] = 0.08

    for col, default_val in neutral_defaults.items():
        if col in df.columns:
            df[col] = df[col].fillna(default_val)

    # ---- 10b. Within-Race Relative Context Features (strictly from pre-race columns) ----
    df = df.copy()
    race_grp = df.groupby(["season", "round"])
    race_grid_max = race_grp["grid_position"].transform("max").clip(lower=1.0)
    df["grid_pct_rank"] = df["grid_position"] / race_grid_max

    def _safe_zscore(s: pd.Series) -> pd.Series:
        std = float(s.std(ddof=0))
        if std < 1e-9 or np.isnan(std):
            return pd.Series(0.0, index=s.index)
        return (s - float(s.mean())) / std

    df["qual_gap_to_pole_zscore"] = race_grp["qual_gap_to_pole_pct"].transform(_safe_zscore)
    df["driver_elo_race_rank"] = race_grp["driver_elo_pre"].rank(ascending=False, method="average")
    df["constructor_elo_race_rank"] = race_grp["constructor_elo_pre"].rank(
        ascending=False, method="average"
    )
    df["driver_form5_race_zscore"] = race_grp["driver_avg_finish_last_5"].transform(_safe_zscore)
    df["constructor_form5_race_zscore"] = race_grp["constructor_avg_finish_last_5"].transform(
        _safe_zscore
    )
    # Positive => elite driver starting lower than expected (recovery candidate)
    # Negative => slower car overqualified on 1-lap pace (regression risk in race)
    df["grid_vs_expected_elo_rank"] = df["grid_position"] - df["driver_elo_race_rank"]

    team_elo_grp = df.groupby(["season", "round", "constructor_id"])
    team_elo_sum = team_elo_grp["driver_elo_pre"].transform("sum")
    team_elo_cnt = team_elo_grp["driver_elo_pre"].transform("count")
    teammate_elo = np.where(
        team_elo_cnt > 1,
        (team_elo_sum - df["driver_elo_pre"]) / (team_elo_cnt - 1),
        df["driver_elo_pre"],
    )
    df["driver_vs_teammate_elo"] = df["driver_elo_pre"] - teammate_elo

    # ---- 11. Assemble final clean schema (drop ALL raw post-race helper columns) ----
    df = df.copy()
    df["is_winner"] = df["_is_winner"].astype(int)
    df["is_podium"] = df["_is_podium"].astype(int)
    df["is_points"] = df["_is_points"].astype(int)
    df["target_points"] = df["_points"].astype(float)

    drop_cols = [
        c for c in df.columns if c.startswith("_")
    ] + [
        "grid",
        "points",
        "laps",
        "status",
        "position_text",
        "fastest_lap_rank",
        "fastest_lap_sec",
        "q1_sec",
        "q2_sec",
        "q3_sec",
        "q_best_sec",
        "sprint_grid",
        "sprint_position",
        "sprint_points",
        "driver_nationality",
        "driver_dob",
        "constructor_name",
        "circuit_name",
        "locality",
        "lat",
        "long",
        "race_time",
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    df = df.sort_values(["season", "round", "grid_position", "driver_id"]).reset_index(drop=True)
    return df
