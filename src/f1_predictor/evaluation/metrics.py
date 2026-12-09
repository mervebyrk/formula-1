"""Evaluation metrics tailored to Formula 1 race outcome prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def evaluate_race_predictions(
    df_meta: pd.DataFrame,
    y_score: np.ndarray,
    target_col: str = "is_podium",
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute both classification and race-grouped ranking/hit-rate metrics.

    Expects `df_meta` to contain columns: `season`, `round`, `is_winner`,
    `is_podium`, `finish_position`, and `target_col`.
    `y_score` can be predicted probabilities (0..1) or ranking scores (higher = better).
    """
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        f1_score,
        log_loss,
        roc_auc_score,
    )

    cols = list(dict.fromkeys(["season", "round", "is_winner", "is_podium", "finish_position", target_col]))
    eval_df = df_meta[cols].copy()
    eval_df["score"] = np.asarray(y_score, dtype=float)
    y_true = eval_df[target_col].to_numpy(dtype=int)

    # Check whether scores look like calibrated probabilities in [0, 1]
    is_prob = bool((eval_df["score"].min() >= 0.0) and (eval_df["score"].max() <= 1.0))

    metrics: dict[str, Any] = {
        "roc_auc": round(float(roc_auc_score(y_true, eval_df["score"])), 4),
        "pr_auc": round(float(average_precision_score(y_true, eval_df["score"])), 4),
    }

    if is_prob:
        clipped = np.clip(eval_df["score"].to_numpy(), 1e-6, 1.0 - 1e-6)
        preds = (eval_df["score"].to_numpy() >= threshold).astype(int)
        metrics["f1_pos"] = round(float(f1_score(y_true, preds, zero_division=0)), 4)
        metrics["log_loss"] = round(float(log_loss(y_true, clipped)), 4)
        metrics["brier_score"] = round(float(brier_score_loss(y_true, clipped)), 4)

    # Per-race metrics: pick highest-scored driver as winner, top-3 as podium
    winner_hits = 0
    podium_prec_list = []
    spearman_list = []
    n_races = 0

    for _, grp in eval_df.groupby(["season", "round"]):
        n_races += 1
        ranked = grp.sort_values("score", ascending=False)
        if int(ranked.iloc[0]["is_winner"]) == 1:
            winner_hits += 1
        podium_prec_list.append(int(ranked.iloc[:3]["is_podium"].sum()) / 3.0)

        if len(ranked) >= 3:
            pred_rank = np.arange(1, len(ranked) + 1)
            actual_pos = ranked["finish_position"].to_numpy(dtype=float)
            corr = pd.Series(pred_rank).corr(pd.Series(actual_pos), method="spearman")
            if pd.notna(corr):
                spearman_list.append(float(corr))

    metrics["races_evaluated"] = n_races
    metrics["winner_top1_hits"] = f"{winner_hits}/{n_races}"
    metrics["winner_top1_rate"] = round(winner_hits / max(1, n_races), 4)
    metrics["podium_precision_at_3"] = round(float(np.mean(podium_prec_list)), 4) if podium_prec_list else 0.0
    metrics["mean_spearman_rank_corr"] = round(float(np.mean(spearman_list)), 4) if spearman_list else 0.0
    return metrics
