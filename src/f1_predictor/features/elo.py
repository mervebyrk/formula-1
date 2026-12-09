"""Chronological multiplayer Elo rating calculator (strictly pre-race)."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


def compute_pre_race_elo(
    df: pd.DataFrame,
    entity_col: str,
    initial_elo: float = 1500.0,
    k_factor: float = 24.0,
    season_regression: float = 0.20,
) -> pd.Series:
    """Compute strictly pre-race Elo ratings for drivers or constructors.

    Ratings are recorded BEFORE each race's results are processed, then updated
    using pairwise race-finish comparisons among participants in that race.
    Between seasons, ratings regress partially toward `initial_elo` to reflect
    off-season regulation/car changes.
    """
    ordered = df[["season", "round", entity_col, "finish_position"]].copy()
    ordered["orig_idx"] = df.index
    ordered = ordered.sort_values(["season", "round", "orig_idx"]).reset_index(drop=True)

    ratings: dict[str, float] = defaultdict(lambda: initial_elo)
    pre_elo_by_orig_idx: dict[int, float] = {}
    prev_season: int | None = None

    for (season, _rnd), grp in ordered.groupby(["season", "round"], sort=True):
        if prev_season is not None and season != prev_season:
            for entity in list(ratings.keys()):
                ratings[entity] = (
                    (1.0 - season_regression) * ratings[entity]
                    + season_regression * initial_elo
                )
        prev_season = int(season)

        # Record strictly pre-race Elo for every row in this race
        for row in grp.itertuples(index=False):
            pre_elo_by_orig_idx[row.orig_idx] = ratings[row[2]]

        # Aggregate to one finish rank per entity (for constructors with 2 cars, use mean finish)
        entity_finish = (
            grp.dropna(subset=["finish_position"])
            .groupby(entity_col, as_index=False)["finish_position"]
            .mean()
        )
        entities = entity_finish[entity_col].tolist()
        finishes = entity_finish["finish_position"].to_numpy(dtype=float)
        n = len(entities)
        if n < 2:
            continue

        cur_r = np.array([ratings[e] for e in entities], dtype=float)
        # Pairwise expected & actual scores
        diff = cur_r[None, :] - cur_r[:, None]  # R_j - R_i
        expected_mat = 1.0 / (1.0 + np.power(10.0, diff / 400.0))
        # Actual: 1 if finish_i < finish_j, 0.5 if tie, 0 if finish_i > finish_j
        actual_mat = (finishes[:, None] < finishes[None, :]).astype(float) + 0.5 * (
            finishes[:, None] == finishes[None, :]
        ).astype(float)

        np.fill_diagonal(expected_mat, 0.0)
        np.fill_diagonal(actual_mat, 0.0)

        delta = (k_factor / (n - 1)) * (actual_mat.sum(axis=1) - expected_mat.sum(axis=1))
        for e, d in zip(entities, delta):
            ratings[e] += float(d)

    return pd.Series(pre_elo_by_orig_idx, name=f"{entity_col}_elo_pre").reindex(df.index)
