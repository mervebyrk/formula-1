"""CLI for race outcome prediction (historical out-of-sample replay or live GP inference)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from f1_predictor.config import REPO_ROOT


def _per_race_softmax(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)
    return p / p.sum()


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
            "Live inference requires `catboost` (`pip install catboost` or run on Colab Pro). "
            "For 2025-2026 out-of-sample race replays without catboost, omit `--live-model`."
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
        actual = f"P{int(row.finish_position)}" if hasattr(row, "finish_position") and pd.notna(row.finish_position) else "—"
        conf = "YES" if int(row.conformal_95_podium) == 1 else ""
        lines.append(
            f"{idx:<5} {str(row.driver_name)[:21]:<22} {str(row.constructor_lineage)[:13]:<14} "
            f"P{int(row.grid_position):>2}  {row.pred_win_prob*100:>6.1f}%  {row.pred_podium_prob*100:>7.1f}%  {conf:>6}  {actual:>6}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict or replay an F1 Grand Prix.")
    parser.add_argument("--season", type=int, required=True, help="Season year (e.g. 2026)")
    parser.add_argument("--round", type=int, required=True, help="Round number (e.g. 1)")
    parser.add_argument(
        "--live-model",
        action="store_true",
        help="Run saved CatBoost .cbm models directly (requires catboost installed).",
    )
    parser.add_argument(
        "--mode",
        choices=["eval2024", "prod"],
        default="eval2024",
        help="Model artifact set to use with --live-model.",
    )
    args = parser.parse_args()

    if args.live_model:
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
