"""Automated tests proving zero post-race data leakage and dataset integrity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from f1_predictor.features.engineering import build_features
from f1_predictor.features.schema import BANNED_LEAKAGE_COLS, get_feature_columns


def _make_synthetic_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    races = pd.DataFrame(
        [
            {
                "season": 2024,
                "round": r,
                "race_name": f"GP {r}",
                "circuit_id": "bahrain" if r % 2 == 1 else "monaco",
                "circuit_name": "Circuit",
                "locality": "City",
                "country": "UK" if r == 1 else "Monaco",
                "lat": 26.0,
                "long": 50.5,
                "race_date": f"2024-0{r + 2}-10",
                "race_time": "14:00:00Z",
            }
            for r in (1, 2, 3)
        ]
    )

    drivers = [
        ("verstappen", "VER", "Max Verstappen", "Dutch", "1997-09-30", "red_bull"),
        ("perez", "PER", "Sergio Perez", "Mexican", "1990-01-26", "red_bull"),
        ("hamilton", "HAM", "Lewis Hamilton", "British", "1985-01-07", "mercedes"),
        ("russell", "RUS", "George Russell", "British", "1998-02-15", "mercedes"),
    ]
    res_rows = []
    qual_rows = []
    for r in (1, 2, 3):
        for idx, (did, code, name, nat, dob, cid) in enumerate(drivers, start=1):
            finish = idx if r != 2 else (5 - idx)
            pts = [25.0, 18.0, 15.0, 12.0][finish - 1]
            status = "Engine" if (r == 2 and did == "verstappen") else "Finished"
            res_rows.append(
                {
                    "season": 2024,
                    "round": r,
                    "circuit_id": "bahrain" if r % 2 == 1 else "monaco",
                    "driver_id": did,
                    "driver_code": code,
                    "driver_name": name,
                    "driver_nationality": nat,
                    "driver_dob": dob,
                    "constructor_id": cid,
                    "constructor_name": cid,
                    "grid": idx,
                    "finish_position": finish,
                    "position_text": str(finish),
                    "points": pts,
                    "laps": 57,
                    "status": status,
                    "fastest_lap_rank": 1 if finish == 1 else 2,
                    "fastest_lap_sec": 91.5 + idx * 0.2,
                }
            )
            qual_rows.append(
                {
                    "season": 2024,
                    "round": r,
                    "driver_id": did,
                    "constructor_id_qual": cid,
                    "qual_position": idx,
                    "q1_sec": 90.0 + idx * 0.3,
                    "q2_sec": 89.5 + idx * 0.25,
                    "q3_sec": 89.0 + idx * 0.2,
                }
            )

    weather = pd.DataFrame(
        [
            {
                "season": 2024,
                "round": r,
                "weather_temp_c": 24.0,
                "weather_humidity_pct": 50.0,
                "weather_precip_mm": 2.0 if r == 2 else 0.0,
                "weather_rain_mm": 2.0 if r == 2 else 0.0,
                "weather_wind_kmh": 10.0,
                "weather_cloud_pct": 80.0 if r == 2 else 10.0,
                "weather_is_wet": 1 if r == 2 else 0,
                "weather_is_warm": 0,
                "weather_is_cold": 0,
                "weather_is_cloudy": 1 if r == 2 else 0,
            }
            for r in (1, 2, 3)
        ]
    )
    sprint = pd.DataFrame(
        columns=["season", "round", "driver_id", "sprint_grid", "sprint_position", "sprint_points"]
    )
    return races, pd.DataFrame(res_rows), pd.DataFrame(qual_rows), sprint, weather


def test_zero_future_and_same_race_leakage() -> None:
    """Perturbing outcomes in round >= 2 must NOT change ANY feature in rounds 1 or 2."""
    races, results, qual, sprint, weather = _make_synthetic_tables()
    df_orig = build_features(races, results, qual, sprint, weather)
    feature_cols = get_feature_columns(list(df_orig.columns))

    # Assert no banned leakage columns exist in feature_cols
    assert not (set(feature_cols) & BANNED_LEAKAGE_COLS)

    # Scramble all post-race outcomes in rounds 2 and 3
    perturbed_results = results.copy()
    mask_r23 = perturbed_results["round"] >= 2
    perturbed_results.loc[mask_r23, "finish_position"] = 5 - perturbed_results.loc[mask_r23, "finish_position"]
    perturbed_results.loc[mask_r23, "points"] = 99.0
    perturbed_results.loc[mask_r23, "status"] = "Hydraulics"
    perturbed_results.loc[mask_r23, "laps"] = 1

    df_pert = build_features(races, perturbed_results, qual, sprint, weather)

    # Every single feature in rounds 1 and 2 must be IDENTICAL (zero leakage from round 2 or 3!)
    for rnd in (1, 2):
        sub_o = df_orig[df_orig["round"] == rnd].sort_values("driver_id").reset_index(drop=True)
        sub_p = df_pert[df_pert["round"] == rnd].sort_values("driver_id").reset_index(drop=True)
        for col in feature_cols:
            if pd.api.types.is_numeric_dtype(sub_o[col]):
                np.testing.assert_allclose(
                    sub_o[col].to_numpy(dtype=float),
                    sub_p[col].to_numpy(dtype=float),
                    err_msg=f"LEAKAGE DETECTED in feature '{col}' at round {rnd}!",
                )
            else:
                assert (sub_o[col] == sub_p[col]).all(), f"Leakage in categorical '{col}' at round {rnd}"

    # Verify round 3 DID update based on round 2's perturbed outcomes (sanity check)
    r3_o = df_orig[df_orig["round"] == 3].sort_values("driver_id").reset_index(drop=True)
    r3_p = df_pert[df_pert["round"] == 3].sort_values("driver_id").reset_index(drop=True)
    assert not np.allclose(r3_o["driver_champ_points_pre"], r3_p["driver_champ_points_pre"])


def test_constructor_features_identical_for_teammates() -> None:
    """Teammates must share identical pre-race constructor rolling stats and Elo."""
    races, results, qual, sprint, weather = _make_synthetic_tables()
    df = build_features(races, results, qual, sprint, weather)
    con_cols = [c for c in df.columns if c.startswith("constructor_") and c not in ("constructor_id", "constructor_lineage")]
    for (season, rnd, lineage), grp in df.groupby(["season", "round", "constructor_lineage"]):
        for col in con_cols:
            assert grp[col].nunique(dropna=False) == 1, (
                f"Teammates disagree on {col} in {season} R{rnd} ({lineage})"
            )


def test_processed_dataset_integrity_if_present() -> None:
    """Validate the real processed 2014-2026 parquet dataset once generated."""
    parquet_path = Path(__file__).resolve().parents[1] / "data" / "processed" / "f1_dataset_2014_2026.parquet"
    if not parquet_path.exists():
        pytest.skip("Processed dataset not built yet.")

    df = pd.read_parquet(parquet_path)
    feature_cols = get_feature_columns(list(df.columns))

    assert len(df) > 3500
    assert df["season"].min() == 2014
    assert not df.duplicated(subset=["season", "round", "driver_id"]).any()
    assert not (set(feature_cols) & BANNED_LEAKAGE_COLS)

    # No missing values in any engineered feature column
    missing = {c: int(df[c].isna().sum()) for c in feature_cols if df[c].isna().any()}
    assert not missing, f"Missing values in feature columns: {missing}"

    # Every completed race must have exactly 1 winner and 3 podium finishers
    winners_per_race = df.groupby(["season", "round"])["is_winner"].sum()
    podiums_per_race = df.groupby(["season", "round"])["is_podium"].sum()
    assert (winners_per_race == 1).all()
    assert (podiums_per_race == 3).all()


def test_prediction_cli_and_dashboard_artifacts() -> None:
    """Verify saved models, 2025-2026 race predictions, CLI replay, and Streamlit syntax."""
    root = Path(__file__).resolve().parents[1]
    preds_path = root / "reports" / "test_2025_2026_race_predictions.parquet"
    if not preds_path.exists():
        pytest.skip("Precomputed test predictions not generated yet.")

    from f1_predictor.predict_race import format_race_table, replay_test_race

    r1 = replay_test_race(2026, 1)
    assert len(r1) == 22
    assert abs(float(r1["pred_win_prob"].sum()) - 1.0) < 0.02
    assert "Australian Grand Prix" in format_race_table(r1)

    # Verify all 4 CatBoost model binaries & metadata exist
    for fname in [
        "catboost_podium_prod.cbm",
        "catboost_winner_prod.cbm",
        "catboost_podium_eval2024.cbm",
        "catboost_winner_eval2024.cbm",
        "production_metadata.json",
    ]:
        assert (root / "models" / fname).exists()

    # Verify Streamlit app compiles cleanly
    app_src = (root / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    compile(app_src, str(root / "app" / "streamlit_app.py"), "exec")
