"""Experiment 3 (Colab Pro T4 GPU): 6-Season Expanding-Window Temporal CV (2021-2026, 137 Races).

Evaluates 10 model families + Rolling Split Conformal Prediction across every test season
S in {2021, 2022, 2023, 2024, 2025, 2026} (strictly trained on 2014..S-1), computing:
  - Per-season ROC-AUC, PR-AUC, Podium P@3, Winner Top-1 Hit Rate, Brier Score, Spearman
  - 6-season Mean ± Std
  - Paired two-sided Wilcoxon signed-rank test p-values (vs. Grid Baseline across all 137 races)
  - Rolling Split Conformal empirical coverage across all 6 seasons (including 2022 & 2026 reg shifts)
"""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, Pool
from scipy.stats import wilcoxon
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ID_COLS = {
    "race_id", "season", "round", "race_date", "driver_id", "driver_name", "driver_code",
    "constructor_id", "constructor_lineage", "circuit_id", "race_name", "country",
}
TARGET_COLS = {"finish_position", "is_winner", "is_podium", "is_points", "target_points"}
BANNED_LEAKAGE_COLS = {
    "finish_position", "position_text", "points", "target_points", "laps", "status",
    "fastest_lap_rank", "fastest_lap_sec", "filled_splits", "split_times",
    "is_winner", "is_podium", "is_points", "is_dnf", "is_mech_dnf", "positions_gained",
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


def evaluate_fold(
    df_meta: pd.DataFrame,
    y_score: np.ndarray,
    target_col: str = "is_podium",
) -> tuple[dict[str, Any], list[dict[str, float]]]:
    cols = list(dict.fromkeys(["season", "round", "is_winner", "is_podium", "finish_position", target_col]))
    eval_df = df_meta[cols].copy()
    eval_df["score"] = np.asarray(y_score, dtype=float)
    y_true = eval_df[target_col].to_numpy(dtype=int)
    is_prob = bool((eval_df["score"].min() >= 0.0) and (eval_df["score"].max() <= 1.0))

    metrics: dict[str, Any] = {
        "roc_auc": round(float(roc_auc_score(y_true, eval_df["score"])), 4),
        "pr_auc": round(float(average_precision_score(y_true, eval_df["score"])), 4),
    }
    if is_prob:
        clipped = np.clip(eval_df["score"].to_numpy(), 1e-6, 1.0 - 1e-6)
        preds = (eval_df["score"].to_numpy() >= 0.5).astype(int)
        metrics["f1_pos"] = round(float(f1_score(y_true, preds, zero_division=0)), 4)
        metrics["log_loss"] = round(float(log_loss(y_true, clipped)), 4)
        metrics["brier_score"] = round(float(brier_score_loss(y_true, clipped)), 4)

    per_race_rows: list[dict[str, float]] = []
    winner_hits = 0
    for (s, r), grp in eval_df.groupby(["season", "round"], sort=True):
        ranked = grp.sort_values("score", ascending=False)
        w_hit = int(ranked.iloc[0]["is_winner"] == 1)
        winner_hits += w_hit
        p3 = float(ranked.iloc[:3]["is_podium"].sum()) / 3.0
        r_auc = float(roc_auc_score(grp["is_podium"].to_numpy(int), grp["score"].to_numpy(float)))
        corr = pd.Series(np.arange(1, len(ranked) + 1)).corr(
            pd.Series(ranked["finish_position"].to_numpy(float)), method="spearman"
        )
        per_race_rows.append(
            {
                "season": float(s),
                "round": float(r),
                "race_auc": r_auc,
                "podium_p3": p3,
                "winner_hit": float(w_hit),
                "spearman": float(corr) if pd.notna(corr) else 0.0,
            }
        )

    n_races = len(per_race_rows)
    metrics["races"] = n_races
    metrics["winner_top1_rate"] = round(winner_hits / max(1, n_races), 4)
    metrics["podium_p3"] = round(float(np.mean([x["podium_p3"] for x in per_race_rows])), 4)
    metrics["spearman"] = round(float(np.mean([x["spearman"] for x in per_race_rows])), 4)
    return metrics, per_race_rows


def make_relevance(pos_series: pd.Series) -> np.ndarray:
    return np.select(
        [pos_series == 1, pos_series == 2, pos_series == 3, pos_series <= 5, pos_series <= 10],
        [5, 4, 3, 2, 1],
        default=0,
    )


def compute_conformal_fold(
    cal_probs: np.ndarray, cal_y: np.ndarray, test_probs: np.ndarray, test_y: np.ndarray, test_meta: pd.DataFrame
) -> dict[str, Any]:
    cal_p_true = np.where(cal_y == 1, cal_probs, 1.0 - cal_probs)
    cal_scores = 1.0 - cal_p_true
    n_cal = len(cal_scores)
    out = {}
    for alpha in (0.10, 0.05):
        q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
        q_hat = float(np.quantile(cal_scores, q_level, method="higher"))
        in0 = (1.0 - test_probs) >= (1.0 - q_hat)
        in1 = test_probs >= (1.0 - q_hat)
        cov = float(np.where(test_y == 1, in1, in0).mean())
        tmp = test_meta[["season", "round", "is_podium"]].copy()
        tmp["c1"] = in1.astype(int)
        shortlists = [int(g["c1"].sum()) for _, g in tmp.groupby(["season", "round"])]
        recalls = [int(((g["is_podium"] == 1) & (g["c1"] == 1)).sum()) / 3.0 for _, g in tmp.groupby(["season", "round"])]
        out[f"target_{int((1 - alpha) * 100)}pct"] = {
            "coverage": round(cov, 4),
            "avg_shortlist": round(float(np.mean(shortlists)), 2),
            "podium_recall": round(float(np.mean(recalls)), 4),
        }
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Experiment 3: 6-Season Expanding-Window CV (2021-2026) on {device} ===", flush=True)

    if Path("/content").exists():
        root = Path("/content/formula-1")
        (root / "data" / "processed").mkdir(parents=True, exist_ok=True)
        (root / "reports").mkdir(parents=True, exist_ok=True)
        src_flat = Path("/content/f1_dataset_2014_2026.parquet")
        dst_nested = root / "data" / "processed" / "f1_dataset_2014_2026.parquet"
        if src_flat.exists():
            shutil.copy2(src_flat, dst_nested)
    else:
        root = Path(".")
        (root / "reports").mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(root / "data" / "processed" / "f1_dataset_2014_2026.parquet")
    df = df.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)

    num_cols = [c for c in df.columns if c not in ID_COLS and c not in TARGET_COLS and c not in BANNED_LEAKAGE_COLS]
    cat_cols = [c for c in CAT_COLS if c in df.columns]
    feature_cols = num_cols + cat_cols
    assert not (set(feature_cols) & BANNED_LEAKAGE_COLS), "Leakage detected!"

    from pytabkit import RealMLP_TD_Classifier
    from tabicl import TabICLClassifier

    test_seasons = [2021, 2022, 2023, 2024, 2025, 2026]
    per_season_results: dict[str, dict[str, Any]] = {}
    per_race_store: dict[str, list[dict[str, float]]] = {}
    conformal_by_season: dict[str, Any] = {}

    for test_s in test_seasons:
        tr_df = df[df["season"] < test_s].reset_index(drop=True)
        te_df = df[df["season"] == test_s].reset_index(drop=True)
        print(f"\n--- Fold Test={test_s} ({te_df['round'].nunique()} races) | Train=2014..{test_s-1} ({len(tr_df)} rows) ---", flush=True)

        y_tr = tr_df["is_podium"].to_numpy(int)
        y_tr_win = tr_df["is_winner"].to_numpy(int)
        rec_w = np.exp(-0.14 * ((test_s - 1) - tr_df["season"].to_numpy(float)))

        preproc = ColumnTransformer(
            [
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ]
        )
        X_tr_cb = tr_df[feature_cols].copy()
        X_te_cb = te_df[feature_cols].copy()
        for c in cat_cols:
            X_tr_cb[c] = X_tr_cb[c].astype(str)
            X_te_cb[c] = X_te_cb[c].astype(str)

        fold_metrics: dict[str, Any] = {}
        fold_probs: dict[str, np.ndarray] = {}

        def log_model(name: str, scores: np.ndarray, target_col: str = "is_podium") -> None:
            m, r_rows = evaluate_fold(te_df, scores, target_col=target_col)
            fold_metrics[name] = m
            per_race_store.setdefault(name, []).extend(r_rows)
            fold_probs[name] = scores
            print(
                f"  {name:25s} | AUC={m['roc_auc']:.4f} PR={m['pr_auc']:.4f} "
                f"P@3={m['podium_p3']:.4f} Win={m['winner_top1_rate']*100:5.1f}% Spr={m['spearman']:.4f}",
                flush=True,
            )

        # 1. Grid Baseline
        log_model("Grid_Baseline", -te_df["grid_position"].to_numpy(float))

        # 2. LogReg, RF, LightGBM
        for mname, pipe in [
            ("LogReg_Raw", Pipeline([("p", preproc), ("c", LogisticRegression(max_iter=1000, C=0.5, random_state=42))])),
            ("RandomForest_Raw", Pipeline([("p", preproc), ("c", RandomForestClassifier(n_estimators=350, max_depth=10, min_samples_leaf=8, random_state=42, n_jobs=-1))])),
            ("LightGBM", Pipeline([("p", preproc), ("c", lgb.LGBMClassifier(n_estimators=350, learning_rate=0.03, num_leaves=31, min_child_samples=25, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1))])),
        ]:
            pipe.fit(tr_df[feature_cols], y_tr)
            log_model(mname, pipe.predict_proba(te_df[feature_cols])[:, 1])

        # 3. CatBoost RecencyWeighted (NativeCat)
        cb = CatBoostClassifier(
            iterations=650, learning_rate=0.03, depth=5, l2_leaf_reg=5.0,
            eval_metric="Logloss", random_seed=42, verbose=0,
        )
        cb.fit(Pool(X_tr_cb, y_tr, cat_features=cat_cols, weight=rec_w))
        log_model("CatBoost_Recency", cb.predict_proba(X_te_cb)[:, 1])

        # 4. LGBMRanker
        prep_r = ColumnTransformer(
            [("num", StandardScaler(), num_cols), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)]
        )
        Xr_tr = prep_r.fit_transform(tr_df[feature_cols])
        Xr_te = prep_r.transform(te_df[feature_cols])
        grp_tr = tr_df.groupby(["season", "round"], sort=False).size().to_numpy()
        ranker = lgb.LGBMRanker(
            objective="lambdarank", n_estimators=350, learning_rate=0.03, num_leaves=31,
            min_child_samples=25, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1,
        )
        ranker.fit(Xr_tr, make_relevance(tr_df["finish_position"]), group=grp_tr)
        log_model("LGBMRanker", ranker.predict(Xr_te))

        # 5. TabICL v2 (Zero-Shot GPU Foundation Model)
        ticl = TabICLClassifier(device=str(device), n_estimators=8, random_state=42)
        ticl.fit(X_tr_cb, y_tr)
        log_model("TabICL_v2", ticl.predict_proba(X_te_cb)[:, 1])

        # 6. RealMLP (PyTabKit GPU — internal val split strictly within tr_df!)
        # Use last training season (test_s - 1) as RealMLP early-stopping val set, zero test leakage!
        rm_tr_mask = (tr_df["season"] < (test_s - 1)).to_numpy()
        rm_va_mask = (tr_df["season"] == (test_s - 1)).to_numpy()
        rmlp = RealMLP_TD_Classifier(device=str(device), random_state=42, verbosity=0)
        rmlp.fit(
            X_tr_cb.iloc[rm_tr_mask], y_tr[rm_tr_mask],
            X_val=X_tr_cb.iloc[rm_va_mask], y_val=y_tr[rm_va_mask],
            cat_col_names=cat_cols,
        )
        log_model("RealMLP_PyTabKit", rmlp.predict_proba(X_te_cb)[:, 1])

        # 7. Multi-Family SOTA Ensemble (Zero-tuning equal average of CatBoost + RealMLP + TabICL)
        ens_p = (fold_probs["CatBoost_Recency"] + fold_probs["RealMLP_PyTabKit"] + fold_probs["TabICL_v2"]) / 3.0
        log_model("SOTA_Ensemble_3Fam", ens_p)

        # 8. Dedicated CatBoost Winner Softmax
        cb_w = CatBoostClassifier(
            iterations=650, learning_rate=0.025, depth=4, l2_leaf_reg=8.0,
            eval_metric="Logloss", random_seed=42, verbose=0,
        )
        cb_w.fit(Pool(X_tr_cb, y_tr_win, cat_features=cat_cols, weight=rec_w))
        log_model("CatBoost_Winner_Softmax", per_race_softmax_normalize(te_df, cb_w.predict_proba(X_te_cb)[:, 1]), target_col="is_winner")

        # 9. Rolling Split Conformal Prediction (train <= test_s-2, calibrate on test_s-1, test on test_s)
        c_tr = tr_df[tr_df["season"] <= (test_s - 2)].reset_index(drop=True)
        c_cal = tr_df[tr_df["season"] == (test_s - 1)].reset_index(drop=True)
        Xc_tr = c_tr[feature_cols].copy()
        Xc_cal = c_cal[feature_cols].copy()
        for c in cat_cols:
            Xc_tr[c] = Xc_tr[c].astype(str)
            Xc_cal[c] = Xc_cal[c].astype(str)
        rec_wc = np.exp(-0.14 * ((test_s - 2) - c_tr["season"].to_numpy(float)))
        cb_conf = CatBoostClassifier(
            iterations=600, learning_rate=0.03, depth=5, l2_leaf_reg=5.0,
            eval_metric="Logloss", random_seed=42, verbose=0,
        )
        cb_conf.fit(Pool(Xc_tr, c_tr["is_podium"].to_numpy(int), cat_features=cat_cols, weight=rec_wc))
        conformal_by_season[str(test_s)] = compute_conformal_fold(
            cb_conf.predict_proba(Xc_cal)[:, 1],
            c_cal["is_podium"].to_numpy(int),
            cb_conf.predict_proba(X_te_cb)[:, 1],
            te_df["is_podium"].to_numpy(int),
            te_df,
        )
        c95 = conformal_by_season[str(test_s)]["target_95pct"]
        print(f"  [Conformal 95%] Season {test_s}: Coverage={c95['coverage']*100:.2f}% | Shortlist={c95['avg_shortlist']} | Recall={c95['podium_recall']*100:.1f}%", flush=True)

        per_season_results[str(test_s)] = fold_metrics

    # ==========================================================================
    # Aggregate 6-Season Mean ± Std & Wilcoxon Signed-Rank Tests vs Grid Baseline
    # ==========================================================================
    model_names = list(per_season_results["2021"].keys())
    base_races = pd.DataFrame(per_race_store["Grid_Baseline"])
    summary_mean_std: dict[str, dict[str, Any]] = {}

    print("\n=== 6-SEASON EXPANDING-WINDOW CV SUMMARY (2021–2026, 137 RACES) ===", flush=True)
    for mname in model_names:
        aucs = [per_season_results[str(s)][mname]["roc_auc"] for s in test_seasons]
        prs = [per_season_results[str(s)][mname]["pr_auc"] for s in test_seasons]
        p3s = [per_season_results[str(s)][mname]["podium_p3"] for s in test_seasons]
        wins = [per_season_results[str(s)][mname]["winner_top1_rate"] for s in test_seasons]
        sprs = [per_season_results[str(s)][mname]["spearman"] for s in test_seasons]
        briers = [per_season_results[str(s)][mname].get("brier_score") for s in test_seasons]
        briers_clean = [b for b in briers if b is not None]

        m_races = pd.DataFrame(per_race_store[mname])
        p_auc, p_p3, p_spr = None, None, None
        if mname != "Grid_Baseline":
            try:
                p_auc = round(float(wilcoxon(m_races["race_auc"], base_races["race_auc"]).pvalue), 5)
            except ValueError:
                p_auc = 1.0
            try:
                p_p3 = round(float(wilcoxon(m_races["podium_p3"], base_races["podium_p3"]).pvalue), 5)
            except ValueError:
                p_p3 = 1.0
            try:
                p_spr = round(float(wilcoxon(m_races["spearman"], base_races["spearman"]).pvalue), 5)
            except ValueError:
                p_spr = 1.0

        summary_mean_std[mname] = {
            "roc_auc_mean": round(float(np.mean(aucs)), 4),
            "roc_auc_std": round(float(np.std(aucs, ddof=1)), 4),
            "pr_auc_mean": round(float(np.mean(prs)), 4),
            "podium_p3_mean": round(float(np.mean(p3s)), 4),
            "podium_p3_std": round(float(np.std(p3s, ddof=1)), 4),
            "winner_top1_mean": round(float(np.mean(wins)), 4),
            "winner_top1_std": round(float(np.std(wins, ddof=1)), 4),
            "spearman_mean": round(float(np.mean(sprs)), 4),
            "spearman_std": round(float(np.std(sprs, ddof=1)), 4),
            "brier_mean": round(float(np.mean(briers_clean)), 4) if briers_clean else None,
            "wilcoxon_p_race_auc_vs_grid": p_auc,
            "wilcoxon_p_podium_p3_vs_grid": p_p3,
            "wilcoxon_p_spearman_vs_grid": p_spr,
        }
        s = summary_mean_std[mname]
        print(
            f"{mname:25s} | AUC={s['roc_auc_mean']:.4f}±{s['roc_auc_std']:.4f} (p={s['wilcoxon_p_race_auc_vs_grid']}) | "
            f"P@3={s['podium_p3_mean']*100:.2f}±{s['podium_p3_std']*100:.2f}% | "
            f"Win={s['winner_top1_mean']*100:.1f}% | Spr={s['spearman_mean']:.4f}",
            flush=True,
        )

    # Conformal 6-season summary
    conformal_summary = {}
    for lvl in ("target_90pct", "target_95pct"):
        covs = [conformal_by_season[str(s)][lvl]["coverage"] for s in test_seasons]
        sls = [conformal_by_season[str(s)][lvl]["avg_shortlist"] for s in test_seasons]
        recs = [conformal_by_season[str(s)][lvl]["podium_recall"] for s in test_seasons]
        conformal_summary[lvl] = {
            "coverage_mean": round(float(np.mean(covs)), 4),
            "coverage_std": round(float(np.std(covs, ddof=1)), 4),
            "avg_shortlist_mean": round(float(np.mean(sls)), 2),
            "podium_recall_mean": round(float(np.mean(recs)), 4),
        }

    # Publication-Grade 3-Panel Chart
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # Panel A: Season-by-season ROC-AUC trajectories
    for mname, style, color in [
        ("Grid_Baseline", "--o", "#d9534f"),
        ("CatBoost_Recency", "-s", "#1f77b4"),
        ("RealMLP_PyTabKit", "-^", "#ff7f0e"),
        ("TabICL_v2", "-d", "#2ca02c"),
        ("SOTA_Ensemble_3Fam", "-*", "#9467bd"),
    ]:
        vals = [per_season_results[str(s)][mname]["roc_auc"] for s in test_seasons]
        axes[0].plot(test_seasons, vals, style, label=mname, color=color, linewidth=2.0, markersize=7)
    axes[0].axvline(2022, color="gray", linestyle=":", alpha=0.6)
    axes[0].axvline(2026, color="gray", linestyle=":", alpha=0.6)
    axes[0].set_title("Expanding-Window ROC-AUC (2021–2026)")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_ylim(0.89, 0.965)
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # Panel B: 6-Season Mean ± Std Podium P@3
    podium_models = [m for m in model_names if m != "CatBoost_Winner_Softmax"]
    podium_models.sort(key=lambda m: summary_mean_std[m]["podium_p3_mean"])
    means = [summary_mean_std[m]["podium_p3_mean"] * 100 for m in podium_models]
    stds = [summary_mean_std[m]["podium_p3_std"] * 100 for m in podium_models]
    bcols = ["#d9534f" if m == "Grid_Baseline" else ("#9467bd" if "Ensemble" in m else "#1f77b4") for m in podium_models]
    axes[1].barh(podium_models, means, xerr=stds, color=bcols, capsize=3, alpha=0.9)
    axes[1].set_title("6-Season Mean ± Std Podium P@3 (%)")
    axes[1].set_xlim(55, 80)
    axes[1].grid(axis="x", alpha=0.3)

    # Panel C: Rolling Split Conformal Coverage across 6 seasons
    c90_vals = [conformal_by_season[str(s)]["target_90pct"]["coverage"] * 100 for s in test_seasons]
    c95_vals = [conformal_by_season[str(s)]["target_95pct"]["coverage"] * 100 for s in test_seasons]
    axes[2].plot(test_seasons, c90_vals, "-o", label="Empirical (Target 90%)", color="#1f77b4", linewidth=2)
    axes[2].plot(test_seasons, c95_vals, "-s", label="Empirical (Target 95%)", color="#2ca02c", linewidth=2)
    axes[2].axhline(90, color="#1f77b4", linestyle="--", alpha=0.5)
    axes[2].axhline(95, color="#2ca02c", linestyle="--", alpha=0.5)
    axes[2].set_title("Rolling Split Conformal Coverage (2021–2026)")
    axes[2].set_ylabel("Empirical Coverage (%)")
    axes[2].set_ylim(84, 100)
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(root / "reports" / "exp3_expanding_cv_2021_2026.png", dpi=160, bbox_inches="tight")
    plt.close()

    payload = {
        "experiment": "3_EXPANDING_WINDOW_CV_2021_2026",
        "test_seasons": test_seasons,
        "total_test_races": int(len(base_races)),
        "summary_mean_std": summary_mean_std,
        "per_season": per_season_results,
        "conformal_summary": conformal_summary,
        "conformal_by_season": conformal_by_season,
    }
    out_json = root / "reports" / "colab_exp3_expanding_cv.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Experiment 3 results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
