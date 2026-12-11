"""Train & export production CatBoost models + deep 2025-2026 race-by-race error analysis."""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

warnings.filterwarnings("ignore")

ID_COLS = {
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
}
TARGET_COLS = {"finish_position", "is_winner", "is_podium", "is_points", "target_points"}
BANNED_LEAKAGE_COLS = {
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
CAT_COLS = ["constructor_lineage", "circuit_id"]


def per_race_softmax_normalize(df_meta: pd.DataFrame, probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    out = np.zeros(len(df_meta), dtype=float)
    tmp = pd.DataFrame({"season": df_meta["season"].to_numpy(), "round": df_meta["round"].to_numpy()})
    for _, idx in tmp.groupby(["season", "round"]).groups.items():
        idxs = np.asarray(idx)
        p = np.clip(probs[idxs], eps, 1.0 - eps)
        out[idxs] = p / p.sum()
    return out


def compute_conformal_qhat(cal_probs: np.ndarray, cal_y: np.ndarray, alpha: float) -> float:
    p_true = np.where(cal_y == 1, cal_probs, 1.0 - cal_probs)
    scores = 1.0 - p_true
    n = len(scores)
    q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, q_level, method="higher"))


def prep_cb_df(frame: pd.DataFrame, feature_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    out = frame[feature_cols].copy()
    for c in cat_cols:
        out[c] = out[c].astype(str)
    return out


def main() -> None:
    if Path("/content").exists():
        root = Path("/content/formula-1")
        (root / "data" / "processed").mkdir(parents=True, exist_ok=True)
        (root / "models").mkdir(parents=True, exist_ok=True)
        (root / "reports").mkdir(parents=True, exist_ok=True)
        src_flat = Path("/content/f1_dataset_2014_2026.parquet")
        dst_nested = root / "data" / "processed" / "f1_dataset_2014_2026.parquet"
        if src_flat.exists():
            shutil.copy2(src_flat, dst_nested)
    else:
        root = Path(".")
        (root / "models").mkdir(parents=True, exist_ok=True)
        (root / "reports").mkdir(parents=True, exist_ok=True)

    data_path = root / "data" / "processed" / "f1_dataset_2014_2026.parquet"
    df = pd.read_parquet(data_path).sort_values(["season", "round", "driver_id"]).reset_index(drop=True)

    num_cols = [c for c in df.columns if c not in ID_COLS and c not in TARGET_COLS and c not in BANNED_LEAKAGE_COLS]
    cat_cols = [c for c in CAT_COLS if c in df.columns]
    feature_cols = num_cols + cat_cols
    assert not (set(feature_cols) & BANNED_LEAKAGE_COLS), "Leakage detected!"

    # ==========================================================================
    # PART 1: Strict Out-of-Sample Models (Train <=2023, Cal Val 2024, Test 2025-2026)
    # ==========================================================================
    train_df = df[df["season"] <= 2023].reset_index(drop=True)
    val_df = df[df["season"] == 2024].reset_index(drop=True)
    test_df = df[df["season"] >= 2025].reset_index(drop=True)

    X_tr = prep_cb_df(train_df, feature_cols, cat_cols)
    X_va = prep_cb_df(val_df, feature_cols, cat_cols)
    X_te = prep_cb_df(test_df, feature_cols, cat_cols)

    rec_w_2023 = np.exp(-0.14 * (2023 - train_df["season"].to_numpy(dtype=float)))

    cb_pod_eval = CatBoostClassifier(
        iterations=1000, learning_rate=0.025, depth=5, l2_leaf_reg=5.0,
        eval_metric="Logloss", random_seed=42, verbose=0,
    )
    cb_pod_eval.fit(
        Pool(X_tr, train_df["is_podium"].to_numpy(int), cat_features=cat_cols, weight=rec_w_2023),
        eval_set=Pool(X_va, val_df["is_podium"].to_numpy(int), cat_features=cat_cols),
        early_stopping_rounds=80,
    )

    cb_win_eval = CatBoostClassifier(
        iterations=1000, learning_rate=0.025, depth=4, l2_leaf_reg=8.0,
        eval_metric="Logloss", random_seed=42, verbose=0,
    )
    cb_win_eval.fit(
        Pool(X_tr, train_df["is_winner"].to_numpy(int), cat_features=cat_cols, weight=rec_w_2023),
        eval_set=Pool(X_va, val_df["is_winner"].to_numpy(int), cat_features=cat_cols),
        early_stopping_rounds=80,
    )

    # Calibrate split conformal thresholds strictly on Val 2024
    va_pod_probs = cb_pod_eval.predict_proba(X_va)[:, 1]
    q_hat_90_eval = compute_conformal_qhat(va_pod_probs, val_df["is_podium"].to_numpy(int), alpha=0.10)
    q_hat_95_eval = compute_conformal_qhat(va_pod_probs, val_df["is_podium"].to_numpy(int), alpha=0.05)

    te_pod_probs = cb_pod_eval.predict_proba(X_te)[:, 1]
    te_win_probs = per_race_softmax_normalize(test_df, cb_win_eval.predict_proba(X_te)[:, 1])

    # Build clean per-driver prediction table for ALL 47 unseen Test 2025-2026 races
    pred_cols = [
        "race_id", "season", "round", "race_date", "race_name", "circuit_id", "country",
        "driver_id", "driver_name", "driver_code", "constructor_id", "constructor_lineage",
        "grid_position", "qual_position", "grid_penalty_delta", "qual_gap_to_pole_pct",
        "driver_elo_pre", "constructor_elo_pre", "circuit_is_street",
        "weather_temp_c", "weather_rain_mm", "weather_is_wet",
        "finish_position", "is_winner", "is_podium", "target_points",
    ]
    preds_df = test_df[pred_cols].copy()
    preds_df["pred_podium_prob"] = np.round(te_pod_probs, 4)
    preds_df["pred_win_prob"] = np.round(te_win_probs, 4)
    preds_df["conformal_90_podium"] = (te_pod_probs >= (1.0 - q_hat_90_eval)).astype(int)
    preds_df["conformal_95_podium"] = (te_pod_probs >= (1.0 - q_hat_95_eval)).astype(int)
    preds_df["pred_podium_rank"] = (
        preds_df.groupby(["season", "round"])["pred_podium_prob"]
        .rank(ascending=False, method="first")
        .astype(int)
    )
    preds_df["pred_win_rank"] = (
        preds_df.groupby(["season", "round"])["pred_win_prob"]
        .rank(ascending=False, method="first")
        .astype(int)
    )

    preds_path = root / "reports" / "test_2025_2026_race_predictions.parquet"
    preds_df.to_parquet(preds_path, index=False)
    print(f"Saved 2025-2026 out-of-sample race predictions ({len(preds_df)} rows) to {preds_path}", flush=True)

    # ==========================================================================
    # PART 2: Race-by-Race Error & Upset Analysis (2025-2026)
    # ==========================================================================
    race_records: list[dict[str, Any]] = []
    for (season, rnd), grp in preds_df.groupby(["season", "round"], sort=True):
        by_pod = grp.sort_values("pred_podium_prob", ascending=False)
        by_win = grp.sort_values("pred_win_prob", ascending=False)
        by_act = grp.sort_values("finish_position", ascending=True)
        by_grid = grp.sort_values("grid_position", ascending=True)

        pred_top3 = by_pod.iloc[:3]["driver_code"].fillna(by_pod.iloc[:3]["driver_id"]).tolist()
        act_top3 = by_act.iloc[:3]["driver_code"].fillna(by_act.iloc[:3]["driver_id"]).tolist()
        podium_hits = int(by_pod.iloc[:3]["is_podium"].sum())
        grid_podium_hits = int(by_grid.iloc[:3]["is_podium"].sum())
        winner_hit = int(by_win.iloc[0]["is_winner"] == 1)
        grid_winner_hit = int(by_grid.iloc[0]["is_winner"] == 1)
        conf95_cnt = int(grp["conformal_95_podium"].sum())
        conf95_caught = int(((grp["is_podium"] == 1) & (grp["conformal_95_podium"] == 1)).sum())
        act_podium_avg_grid = float(by_act.iloc[:3]["grid_position"].mean())
        winner_grid = float(by_act.iloc[0]["grid_position"])
        is_wet = int(grp["weather_is_wet"].max())
        is_street = int(grp["circuit_is_street"].max())

        race_records.append(
            {
                "race_id": f"{season}_{rnd:02d}",
                "season": int(season),
                "round": int(rnd),
                "race_name": str(grp["race_name"].iloc[0]),
                "circuit_id": str(grp["circuit_id"].iloc[0]),
                "is_wet": is_wet,
                "is_street": is_street,
                "pred_winner": str(by_win.iloc[0]["driver_name"]),
                "pred_winner_prob": float(by_win.iloc[0]["pred_win_prob"]),
                "actual_winner": str(by_act.iloc[0]["driver_name"]),
                "actual_winner_grid": int(winner_grid),
                "winner_hit": winner_hit,
                "grid_winner_hit": grid_winner_hit,
                "pred_top3": ", ".join(pred_top3),
                "actual_top3": ", ".join(act_top3),
                "podium_hits": podium_hits,
                "podium_p3": round(podium_hits / 3.0, 4),
                "grid_podium_p3": round(grid_podium_hits / 3.0, 4),
                "conf95_shortlist_size": conf95_cnt,
                "conf95_podium_caught": conf95_caught,
                "actual_podium_avg_grid": round(act_podium_avg_grid, 2),
            }
        )

    race_df = pd.DataFrame(race_records)

    # Condition breakdown
    def grp_stats(sub: pd.DataFrame) -> dict[str, Any]:
        return {
            "races": int(len(sub)),
            "model_podium_p3": round(float(sub["podium_p3"].mean()), 4),
            "grid_podium_p3": round(float(sub["grid_podium_p3"].mean()), 4),
            "model_winner_rate": round(float(sub["winner_hit"].mean()), 4),
            "grid_winner_rate": round(float(sub["grid_winner_hit"].mean()), 4),
            "conf95_podium_recall": round(float(sub["conf95_podium_caught"].sum() / (3 * max(1, len(sub)))), 4),
        }

    breakdown = {
        "All_2025_2026": grp_stats(race_df),
        "Season_2025": grp_stats(race_df[race_df["season"] == 2025]),
        "Season_2026": grp_stats(race_df[race_df["season"] == 2026]),
        "Dry_Races": grp_stats(race_df[race_df["is_wet"] == 0]),
        "Wet_Races": grp_stats(race_df[race_df["is_wet"] == 1]),
        "Permanent_Circuits": grp_stats(race_df[race_df["is_street"] == 0]),
        "Street_Circuits": grp_stats(race_df[race_df["is_street"] == 1]),
    }

    # Generate Error Analysis Chart
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))

    # Panel A: Per-race podium hits across all 47 races (colored by Wet vs Dry)
    x_idx = np.arange(len(race_df))
    bar_colors = ["#1f77b4" if w == 1 else "#5cb85c" if h >= 2 else "#d9534f" for w, h in zip(race_df["is_wet"], race_df["podium_hits"])]
    axes[0].bar(x_idx, race_df["podium_hits"], color=bar_colors, width=0.8)
    axes[0].axvline(23.5, color="black", linestyle="--", alpha=0.6)
    axes[0].text(11, 3.12, "2025 Season (24 races)", ha="center", fontsize=9, fontweight="bold")
    axes[0].text(35, 3.12, "2026 Season (23 races)", ha="center", fontsize=9, fontweight="bold")
    axes[0].set_ylim(0, 3.4)
    axes[0].set_yticks([0, 1, 2, 3])
    axes[0].set_ylabel("Correctly Predicted Podium Drivers (out of 3)")
    axes[0].set_xlabel("Chronological Test Race Index (Blue = Wet, Green = >=2/3 Dry, Red = <=1/3 Dry)")
    axes[0].set_title("Per-Race Podium Accuracy Across All 47 Test Races (2025–2026)")
    axes[0].grid(axis="y", alpha=0.3)

    # Panel B: Condition breakdown (Model vs Grid Baseline Podium P@3)
    cond_keys = ["Season_2025", "Season_2026", "Dry_Races", "Wet_Races", "Permanent_Circuits", "Street_Circuits"]
    cond_labels = ["2025", "2026\n(New Reg)", "Dry\nRaces", "Wet\nRaces", "Permanent\nCircuits", "Street\nCircuits"]
    m_vals = [breakdown[k]["model_podium_p3"] * 100 for k in cond_keys]
    g_vals = [breakdown[k]["grid_podium_p3"] * 100 for k in cond_keys]
    cx = np.arange(len(cond_keys))
    axes[1].bar(cx - 0.18, g_vals, 0.35, label="Grid Baseline", color="#d9534f", alpha=0.85)
    axes[1].bar(cx + 0.18, m_vals, 0.35, label="CatBoost Model", color="#1f77b4")
    axes[1].set_xticks(cx)
    axes[1].set_xticklabels(cond_labels)
    axes[1].set_ylim(40, 85)
    axes[1].set_ylabel("Podium Precision@3 (%)")
    axes[1].set_title("Podium Precision@3 by Race Condition (Model vs Grid Baseline)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(root / "reports" / "error_analysis_chart.png", dpi=160, bbox_inches="tight")
    plt.close()

    # Build Markdown Error Analysis Report
    upsets = race_df.sort_values(["podium_hits", "actual_podium_avg_grid"], ascending=[True, False]).head(10)
    perfect = race_df[(race_df["podium_hits"] == 3) & (race_df["winner_hit"] == 1)]

    md_lines = [
        "# 2025–2026 Yarış Bazlı Hata Analizi (Error Analysis)",
        "",
        "Bu rapor, **2014–2023** verisiyle eğitilip **2024** ile Conformal kalibrasyonu yapılan modellerin hiç görmediği **47 test yarışındaki (2025 & 2026)** performansını koşul ve sürpriz yarış bazında inceler.",
        "",
        "## 1. Yarış Koşullarına Göre Başarı Özeti",
        "",
        "| Segment | Yarış Sayısı | Model Podyum P@3 | Grid Baseline P@3 | Model Galip İsabeti | Grid Galip İsabeti | %95 Conformal Podyum Recall |",
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: |",
    ]
    label_tr = {
        "All_2025_2026": "Tüm Test (2025–2026)",
        "Season_2025": "2025 Sezonu",
        "Season_2026": "2026 Sezonu (Yeni Kurallar)",
        "Dry_Races": "Kuru Yarışlar",
        "Wet_Races": "Yağmurlu Yarışlar",
        "Permanent_Circuits": "Kalıcı Pistler",
        "Street_Circuits": "Sokak Pistleri",
    }
    for k, lbl in label_tr.items():
        b = breakdown[k]
        md_lines.append(
            f"| **{lbl}** | {b['races']} | %{b['model_podium_p3']*100:.1f} | %{b['grid_podium_p3']*100:.1f} | "
            f"%{b['model_winner_rate']*100:.1f} | %{b['grid_winner_rate']*100:.1f} | %{b['conf95_podium_recall']*100:.1f} |"
        )

    md_lines += [
        "",
        f"- **Kusursuz Tahmin (3/3 Podyum + Doğru Galip):** Toplam **{len(perfect)} / 47** yarışta model hem yarış galibini hem de podyumdaki 3 pilotun tamamını eksiksiz bildi.",
        f"- **En az 2/3 Podyum İsabeti:** Toplam **{int((race_df['podium_hits'] >= 2).sum())} / 47 (%{100*(race_df['podium_hits'] >= 2).mean():.1f})** yarışta podyumun en az 2 pilotu doğru tahmin edildi.",
        "",
        "![Yarış Bazlı Hata Analizi](error_analysis_chart.png)",
        "",
        "## 2. Modelin En Çok Zorlandığı 10 Sürpriz Yarış (Upsets)",
        "",
        "Modelin yanıldığı yarışlar incelendiğinde ortak desen net biçimde görülür: **gerçek podyuma çıkan pilotların ortalama grid başlangıç sırası çok geridedir** (kazalar, güvenlik aracı zamanlaması, ani yağmur veya ön sıradaki araçların mekanik DNF'leri).",
        "",
        "| Yarış | Hava | Tahmin Edilen İlk 3 | Gerçek İlk 3 | İsabet | Gerçek Podyum Ort. Grid | Gerçek Galip (Grid) | %95 Conformal Yakalanan |",
        "| :--- | :-: | :--- | :--- | :-: | :-: | :--- | :-: |",
    ]
    for r in upsets.itertuples(index=False):
        hava = "Yağmurlu" if r.is_wet else "Kuru"
        md_lines.append(
            f"| {r.season} R{r.round:02d} {r.race_name} | {hava} | {r.pred_top3} | {r.actual_top3} | "
            f"{r.podium_hits}/3 | P{r.actual_podium_avg_grid:.1f} | {r.actual_winner} (P{r.actual_winner_grid}) | "
            f"{r.conf95_podium_caught}/3 ({r.conf95_shortlist_size} aday) |"
        )

    (root / "reports" / "error_analysis_2025_2026.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (root / "reports" / "error_analysis_summary.json").write_text(
        json.dumps({"breakdown": breakdown, "perfect_races": len(perfect), "at_least_2_of_3": int((race_df["podium_hits"] >= 2).sum())}, indent=2),
        encoding="utf-8",
    )

    # ==========================================================================
    # PART 3: Export Final Production Models (2014-2025 Train + 2026 Conformal Cal)
    # ==========================================================================
    prod_train = df[df["season"] <= 2025].reset_index(drop=True)
    prod_cal = df[df["season"] == 2026].reset_index(drop=True)
    X_ptr = prep_cb_df(prod_train, feature_cols, cat_cols)
    X_pcal = prep_cb_df(prod_cal, feature_cols, cat_cols)
    rec_w_prod = np.exp(-0.14 * (2025 - prod_train["season"].to_numpy(dtype=float)))

    cb_pod_prod = CatBoostClassifier(
        iterations=1000, learning_rate=0.025, depth=5, l2_leaf_reg=5.0,
        eval_metric="Logloss", random_seed=42, verbose=0,
    )
    cb_pod_prod.fit(
        Pool(X_ptr, prod_train["is_podium"].to_numpy(int), cat_features=cat_cols, weight=rec_w_prod),
        eval_set=Pool(X_pcal, prod_cal["is_podium"].to_numpy(int), cat_features=cat_cols),
        early_stopping_rounds=80,
    )

    cb_win_prod = CatBoostClassifier(
        iterations=1000, learning_rate=0.025, depth=4, l2_leaf_reg=8.0,
        eval_metric="Logloss", random_seed=42, verbose=0,
    )
    cb_win_prod.fit(
        Pool(X_ptr, prod_train["is_winner"].to_numpy(int), cat_features=cat_cols, weight=rec_w_prod),
        eval_set=Pool(X_pcal, prod_cal["is_winner"].to_numpy(int), cat_features=cat_cols),
        early_stopping_rounds=80,
    )

    pcal_probs = cb_pod_prod.predict_proba(X_pcal)[:, 1]
    q_hat_90_prod = compute_conformal_qhat(pcal_probs, prod_cal["is_podium"].to_numpy(int), alpha=0.10)
    q_hat_95_prod = compute_conformal_qhat(pcal_probs, prod_cal["is_podium"].to_numpy(int), alpha=0.05)

    models_dir = root / "models"
    cb_pod_eval.save_model(str(models_dir / "catboost_podium_eval2024.cbm"))
    cb_win_eval.save_model(str(models_dir / "catboost_winner_eval2024.cbm"))
    cb_pod_prod.save_model(str(models_dir / "catboost_podium_prod.cbm"))
    cb_win_prod.save_model(str(models_dir / "catboost_winner_prod.cbm"))

    meta = {
        "feature_columns": feature_cols,
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "eval_models": {
            "train_seasons": "2014-2023",
            "calibration_season": 2024,
            "conformal_q_hat_90": round(q_hat_90_eval, 5),
            "conformal_q_hat_95": round(q_hat_95_eval, 5),
        },
        "prod_models": {
            "train_seasons": "2014-2025",
            "calibration_season": 2026,
            "conformal_q_hat_90": round(q_hat_90_prod, 5),
            "conformal_q_hat_95": round(q_hat_95_prod, 5),
        },
    }
    (models_dir / "production_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Exported all 4 CatBoost .cbm models + metadata + error analysis cleanly!", flush=True)
    print("Breakdown summary:", json.dumps(breakdown, indent=2), flush=True)


if __name__ == "__main__":
    main()
