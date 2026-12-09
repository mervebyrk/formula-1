"""Strict schema definitions separating identifiers, pre-race features, and targets."""

from __future__ import annotations

ID_COLS: list[str] = [
    "race_id",
    "season",
    "round",
    "race_date",
    "driver_id",
    "driver_name",
    "driver_code",
    "constructor_id",
    "constructor_lineage",
    "circuit_id",
    "race_name",
    "country",
]

TARGET_COLS: list[str] = [
    "finish_position",
    "is_winner",
    "is_podium",
    "is_points",
    "target_points",
]

# Post-race columns that MUST NEVER appear in model input features
BANNED_LEAKAGE_COLS: set[str] = {
    "finish_position",
    "position_text",
    "points",
    "target_points",
    "laps",
    "status",
    "fastest_lap_rank",
    "fastest_lap_sec",
    "filled_splits",
    "split_times",
    "is_winner",
    "is_podium",
    "is_points",
    "is_dnf",
    "is_mech_dnf",
    "positions_gained",
}

CATEGORICAL_FEATURE_COLS: list[str] = [
    "constructor_lineage",
    "circuit_id",
]


def get_feature_columns(columns: list[str]) -> list[str]:
    """Return ordered list of valid numeric + categorical pre-race feature columns."""
    excluded = set(ID_COLS) | set(TARGET_COLS) | BANNED_LEAKAGE_COLS
    numeric_feats = [c for c in columns if c not in excluded]
    return numeric_feats + [c for c in CATEGORICAL_FEATURE_COLS if c in columns and c not in numeric_feats]
