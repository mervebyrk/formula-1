"""Colab Pro tabular ML, Learning-to-Rank, SMOTE ablation & SHAP benchmark."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import lightgbm as lgb
from sklearn.calibration import CalibratedClassifierCV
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
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb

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


def evaluate_race_predictions(
    df_meta: pd.DataFrame,
    y_score: np.ndarray,
    target_col: str = "is_podium",
    threshold: float = 0.5,
) -> dict[str, Any]:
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
        preds = (eval_df["score"].to_numpy() >= threshold).astype(int)
        metrics["f1_pos"] = round(float(f1_score(y_true, preds, zero_division=0)), 4)
        metrics["log_loss"] = round(float(log_loss(y_true, clipped)), 4)
        metrics["brier_score"] = round(float(brier_score_loss(y_true, clipped)), 4)

    winner_hits = 0
    podium_precs = []
    spearman_vals = []
    n_races = 0
    for _, grp in eval_df.groupby(["season", "round"]):
        n_races += 1
        ranked = grp.sort_values("score", ascending=False)
        if int(ranked.iloc[0]["is_winner"]) == 1:
            winner_hits += 1
        podium_precs.append(int(ranked.iloc[:3]["is_podium"].sum()) / 3.0)
        if len(ranked) >= 3:
            corr = pd.Series(np.arange(1, len(ranked) + 1)).corr(
                pd.Series(ranked["finish_position"].to_numpy(dtype=float)),
                method="spearman",
            )
            if pd.notna(corr):
                spearman_vals.append(float(corr))

    metrics["races"] = n_races
    metrics["winner_top1_hits"] = f"{winner_hits}/{n_races}"
    metrics["winner_top1_rate"] = round(winner_hits / max(1, n_races), 4)
    metrics["podium_p3"] = round(float(np.mean(podium_precs)), 4) if podium_precs else 0.0
    metrics["spearman"] = round(float(np.mean(spearman_vals)), 4) if spearman_vals else 0.0
    return metrics


def make_relevance(pos_series: pd.Series) -> np.ndarray:
    return np.select(
        [pos_series == 1, pos_series == 2, pos_series == 3, pos_series <= 5, pos_series <= 10],
        [5, 4, 3, 2, 1],
        default=0,
    )


def main() -> None:
    if Path("/content").exists():
        import shutil
        remote_root = Path("/content/formula-1")
        (remote_root / "data" / "processed").mkdir(parents=True, exist_ok=True)
        (remote_root / "reports").mkdir(parents=True, exist_ok=True)
        src_flat = Path("/content/f1_dataset_2014_2026.parquet")
        dst_nested = remote_root / "data" / "processed" / "f1_dataset_2014_2026.parquet"
        if src_flat.exists() and not dst_nested.exists():
            shutil.copy2(src_flat, dst_nested)

    data_candidates = [
        Path("/content/formula-1/data/processed/f1_dataset_2014_2026.parquet"),
        Path("/content/f1_dataset_2014_2026.parquet"),
        Path("data/processed/f1_dataset_2014_2026.parquet"),
    ]
    data_path = next((p for p in data_candidates if p.exists()), None)
    if data_path is None:
        raise FileNotFoundError(f"Dataset not found in {data_candidates}")

    out_dir = (
        Path("/content/formula-1/reports")
        if Path("/content/formula-1").exists()
        else Path("reports")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_path)
    num_cols = [c for c in df.columns if c not in ID_COLS and c not in TARGET_COLS and c not in BANNED_LEAKAGE_COLS]
    cat_cols = [c for c in CAT_COLS if c in df.columns]
    feature_cols = num_cols + cat_cols
    assert not (set(feature_cols) & BANNED_LEAKAGE_COLS), "Leakage detected!"

    train_df = df[df["season"] <= 2023].copy()
    val_df = df[df["season"] == 2024].copy()
    test_df = df[df["season"] >= 2025].copy()
    test_2025 = df[df["season"] == 2025].copy()
    test_2026 = df[df["season"] == 2026].copy()

    print(
        f"Loaded {len(df)} rows | {len(feature_cols)} features | "
        f"Train={len(train_df)} (2014-2023), Val={len(val_df)} (2024), "
        f"Test={len(test_df)} (2025={len(test_2025)}, 2026={len(test_2026)})"
    )

    X_train, y_train = train_df[feature_cols], train_df["is_podium"].to_numpy()
    X_val = val_df[feature_cols]
    X_test = test_df[feature_cols]
    X_2025 = test_2025[feature_cols]
    X_2026 = test_2026[feature_cols]

    results: dict[str, dict[str, Any]] = {"val_2024": {}, "test_2025_2026": {}, "test_2025": {}, "test_2026": {}}

    # 1. Grid Position Baseline
    for key, sub in [
        ("val_2024", val_df),
        ("test_2025_2026", test_df),
        ("test_2025", test_2025),
        ("test_2026", test_2026),
    ]:
        results[key]["Grid_Baseline"] = evaluate_race_predictions(sub, -sub["grid_position"].to_numpy())

    preproc = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    models: dict[str, Any] = {
        "LogReg_Balanced": Pipeline(
            [("prep", preproc), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=42))]
        ),
        "LogReg_Raw": Pipeline(
            [("prep", preproc), ("clf", LogisticRegression(max_iter=1000, C=0.5, random_state=42))]
        ),
        "DecisionTree_Reg": Pipeline(
            [("prep", preproc), ("clf", DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=42))]
        ),
        "RandomForest_Raw": Pipeline(
            [("prep", preproc), ("clf", RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=8, random_state=42, n_jobs=-1))]
        ),
        "RandomForest_Balanced": Pipeline(
            [("prep", preproc), ("clf", RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=8, class_weight="balanced", random_state=42, n_jobs=-1))]
        ),
        "RandomForest_SMOTE": ImbPipeline(
            [("prep", preproc), ("smote", SMOTE(random_state=42)), ("clf", RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=8, random_state=42, n_jobs=-1))]
        ),
        "NaiveBayes": Pipeline([("prep", preproc), ("clf", GaussianNB())]),
        "SVM_RBF_Calibrated": Pipeline(
            [("prep", preproc), ("clf", CalibratedClassifierCV(SVC(C=1.0, kernel="rbf", class_weight="balanced", random_state=42), cv=3))]
        ),
        "LightGBM": Pipeline(
            [("prep", preproc), ("clf", lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=25, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1))]
        ),
        "LightGBM_Balanced": Pipeline(
            [("prep", preproc), ("clf", lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=25, subsample=0.8, colsample_bytree=0.8, class_weight="balanced", random_state=42, verbose=-1))]
        ),
        "LightGBM_SMOTE": ImbPipeline(
            [("prep", preproc), ("smote", SMOTE(random_state=42)), ("clf", lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=25, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1))]
        ),
        "XGBoost": Pipeline(
            [("prep", preproc), ("clf", xgb.XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=42, n_jobs=-1))]
        ),
        "CatBoost": Pipeline(
            [("prep", preproc), ("clf", CatBoostClassifier(iterations=500, learning_rate=0.03, depth=5, verbose=0, random_seed=42))]
        ),
    }

    fitted: dict[str, Any] = {}
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        for key, sub, X_sub in [
            ("val_2024", val_df, X_val),
            ("test_2025_2026", test_df, X_test),
            ("test_2025", test_2025, X_2025),
            ("test_2026", test_2026, X_2026),
        ]:
            proba = pipe.predict_proba(X_sub)[:, 1]
            results[key][name] = evaluate_race_predictions(sub, proba)
        t = results["test_2025_2026"][name]
        v = results["val_2024"][name]
        print(
            f"{name:22s} | Val24 AUC={v['roc_auc']:.4f} P@3={v['podium_p3']:.4f} Win={v['winner_top1_hits']:5s} | "
            f"Test25-26 AUC={t['roc_auc']:.4f} P@3={t['podium_p3']:.4f} Win={t['winner_top1_hits']:5s} Brier={t.get('brier_score', 0):.4f}"
        )

    # 2. Learning-to-Rank: LGBMRanker
    train_r = train_df.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)
    val_r = val_df.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)
    test_r = test_df.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)
    t25_r = test_2025.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)
    t26_r = test_2026.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)

    prep_rank = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    Xr_train = prep_rank.fit_transform(train_r[feature_cols])
    grp_train = train_r.groupby(["season", "round"], sort=False).size().to_numpy()
    grp_val = val_r.groupby(["season", "round"], sort=False).size().to_numpy()

    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=25,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
    ranker.fit(
        Xr_train,
        make_relevance(train_r["finish_position"]),
        group=grp_train,
        eval_set=[(prep_rank.transform(val_r[feature_cols]), make_relevance(val_r["finish_position"]))],
        eval_group=[grp_val],
    )
    for key, sub in [
        ("val_2024", val_r),
        ("test_2025_2026", test_r),
        ("test_2025", t25_r),
        ("test_2026", t26_r),
    ]:
        scores = ranker.predict(prep_rank.transform(sub[feature_cols]))
        results[key]["LGBMRanker"] = evaluate_race_predictions(sub, scores)
    t = results["test_2025_2026"]["LGBMRanker"]
    v = results["val_2024"]["LGBMRanker"]
    print(
        f"{'LGBMRanker':22s} | Val24 AUC={v['roc_auc']:.4f} P@3={v['podium_p3']:.4f} Win={v['winner_top1_hits']:5s} | "
        f"Test25-26 AUC={t['roc_auc']:.4f} P@3={t['podium_p3']:.4f} Win={t['winner_top1_hits']:5s}"
    )

    # 3. SHAP Top-20 Feature Importance (LightGBM on Val 2024 + Test 2025-2026)
    lgb_pipe = fitted["LightGBM"]
    feat_names = lgb_pipe.named_steps["prep"].get_feature_names_out()
    X_eval_t = lgb_pipe.named_steps["prep"].transform(X_test)
    explainer = shap.TreeExplainer(lgb_pipe.named_steps["clf"])
    shap_vals = explainer.shap_values(X_eval_t)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    mean_abs = np.abs(shap_vals).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:25]
    top_shap = [
        {"feature": str(feat_names[i]).replace("num__", "").replace("cat__", ""), "mean_abs_shap": round(float(mean_abs[i]), 5)}
        for i in top_idx
    ]

    # Plot 1: SHAP Summary Beeswarm
    clean_names = [str(n).replace("num__", "").replace("cat__", "") for n in feat_names]
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_vals, X_eval_t, feature_names=clean_names, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", dpi=160, bbox_inches="tight")
    plt.close()

    # Plot 2: Model Comparison (Test 2025-2026 ROC-AUC & Podium Precision@3)
    comp_df = pd.DataFrame(results["test_2025_2026"]).T.sort_values("podium_p3", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    colors = ["#d9534f" if idx == "Grid_Baseline" else "#1f77b4" for idx in comp_df.index]
    axes[0].barh(comp_df.index, comp_df["podium_p3"], color=colors)
    axes[0].set_title("Test (2025-2026) Podium Precision@3")
    axes[0].set_xlim(0.4, 0.85)
    axes[0].grid(axis="x", alpha=0.3)

    comp_auc = comp_df.sort_values("roc_auc", ascending=True)
    colors_auc = ["#d9534f" if idx == "Grid_Baseline" else "#2ca02c" for idx in comp_auc.index]
    axes[1].barh(comp_auc.index, comp_auc["roc_auc"], color=colors_auc)
    axes[1].set_title("Test (2025-2026) ROC-AUC")
    axes[1].set_xlim(0.7, 0.96)
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison.png", dpi=160, bbox_inches="tight")
    plt.close()

    payload = {
        "dataset_rows": int(len(df)),
        "seasons": [int(df["season"].min()), int(df["season"].max())],
        "num_features": len(feature_cols),
        "results": results,
        "top_25_shap_features_lgbm": top_shap,
    }
    json_path = out_dir / "colab_benchmark_results.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved benchmark results to {json_path}")


if __name__ == "__main__":
    main()
