"""Interactive Streamlit Dashboard for Formula 1 Race Prediction (2014-2026)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"

st.set_page_config(
    page_title="F1 Race Predictor (2014–2026)",
    page_icon="🏎️",
    layout="wide",
)

st.title("🏎️ Formula 1 Race Outcome Predictor (2014–2026 Hybrid Era)")
st.caption(
    "Strictly leakage-free pre-race ML & Deep Learning pipeline · "
    "Train: 2014–2023 (204 races) · Val/Conformal Cal: 2024 (24 races) · Test: 2025–2026 (47 races)"
)


@st.cache_data
def load_json(name: str) -> dict:
    p = REPORTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_data
def load_predictions() -> pd.DataFrame:
    p = REPORTS / "test_2025_2026_race_predictions.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


preds_df = load_predictions()
exp1 = load_json("colab_benchmark_results.json")
exp2a = load_json("colab_exp2a_sota_results.json")
exp2b = load_json("colab_exp2b_results.json")
err_sum = load_json("error_analysis_summary.json")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🏁 Race Explorer (2025–2026)",
        "📊 Model Benchmark Arena",
        "🔍 Error & Upset Analysis",
        "🎯 Conformal & SHAP Explainability",
    ]
)

# ------------------------------------------------------------------
# TAB 1: RACE EXPLORER
# ------------------------------------------------------------------
with tab1:
    if preds_df.empty:
        st.warning("Precomputed test predictions not found (`reports/test_2025_2026_race_predictions.parquet`).")
    else:
        col_s, col_r = st.columns([1, 2])
        with col_s:
            season = st.selectbox("Select Test Season", sorted(preds_df["season"].unique(), reverse=True))
        season_races = (
            preds_df[preds_df["season"] == season][["round", "race_name", "weather_is_wet"]]
            .drop_duplicates()
            .sort_values("round")
        )
        race_options = {
            f"R{int(r.round):02d} — {r.race_name} ({'🌧️ Wet' if r.weather_is_wet else '☀️ Dry'})": int(r.round)
            for r in season_races.itertuples(index=False)
        }
        with col_r:
            selected_label = st.selectbox("Select Grand Prix", list(race_options.keys()))
        rnd = race_options[selected_label]

        sub = preds_df[(preds_df["season"] == season) & (preds_df["round"] == rnd)].copy()
        by_pod = sub.sort_values("pred_podium_prob", ascending=False).reset_index(drop=True)
        by_win = sub.sort_values("pred_win_prob", ascending=False).reset_index(drop=True)
        by_act = sub.sort_values("finish_position", ascending=True).reset_index(drop=True)

        pred_win_name = by_win.iloc[0]["driver_name"]
        act_win_name = by_act.iloc[0]["driver_name"]
        win_ok = "✅ Correct" if pred_win_name == act_win_name else "❌ Miss"
        pod_hits = int(by_pod.iloc[:3]["is_podium"].sum())
        conf95_n = int(sub["conformal_95_podium"].sum())
        conf95_caught = int(((sub["is_podium"] == 1) & (sub["conformal_95_podium"] == 1)).sum())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Predicted Winner", pred_win_name, f"{by_win.iloc[0]['pred_win_prob']*100:.1f}% Win Prob ({win_ok})")
        k2.metric("Actual Winner", act_win_name, f"Started P{int(by_act.iloc[0]['grid_position'])}")
        k3.metric("Podium Precision@3", f"{pod_hits} / 3", f"{pod_hits/3*100:.1f}%")
        k4.metric("95% Conformal Shortlist", f"{conf95_n} drivers", f"Caught {conf95_caught}/3 actual podium")

        c_left, c_right = st.columns([1.3, 1])
        with c_left:
            st.subheader("Full Grid Predictions vs Actual Finish")
            disp = by_pod[
                [
                    "driver_name", "constructor_lineage", "grid_position",
                    "pred_win_prob", "pred_podium_prob", "conformal_95_podium", "finish_position",
                ]
            ].copy()
            disp.columns = ["Driver", "Team", "Grid", "Win Prob", "Podium Prob", "95% Contender", "Actual Finish"]
            disp["Grid"] = disp["Grid"].astype(int)
            disp["Actual Finish"] = disp["Actual Finish"].astype(int)
            disp["Win Prob"] = (disp["Win Prob"] * 100).round(1).astype(str) + "%"
            disp["Podium Prob"] = (disp["Podium Prob"] * 100).round(1).astype(str) + "%"
            disp["95% Contender"] = disp["95% Contender"].map({1: "✅ Yes", 0: ""})
            st.dataframe(disp, use_container_width=True, hide_index=True)

        with c_right:
            st.subheader("Top-10 Podium & Win Probabilities")
            chart_df = by_pod.head(10).set_index("driver_code")[["pred_podium_prob", "pred_win_prob"]] * 100
            chart_df.columns = ["Podium Prob (%)", "Win Prob (%)"]
            st.bar_chart(chart_df)

# ------------------------------------------------------------------
# TAB 2: MODEL BENCHMARK ARENA
# ------------------------------------------------------------------
with tab2:
    split_choice = st.radio(
        "Evaluation Split",
        ["test_2025_2026", "test_2026", "test_2025", "val_2024"],
        horizontal=True,
    )

    combined_rows = {}
    if exp1 and split_choice in exp1.get("results", {}):
        for k, v in exp1["results"][split_choice].items():
            combined_rows[f"[Exp1] {k}"] = v
    if exp2a and split_choice in exp2a.get("results", {}):
        for k, v in exp2a["results"][split_choice].items():
            if k != "Grid_Baseline":
                combined_rows[f"[Exp2A SOTA] {k}"] = v
    if exp2b:
        for k, v in exp2b.get("sequential_deep_learning", {}).items():
            if split_choice in v:
                combined_rows[f"[Exp2B SeqDL] {k}"] = v

    if combined_rows:
        bench_df = pd.DataFrame(combined_rows).T.sort_values("roc_auc", ascending=False)
        st.dataframe(bench_df, use_container_width=True)

    c1, c2 = st.columns(2)
    if (REPORTS / "exp2a_sota_comparison.png").exists():
        c1.image(str(REPORTS / "exp2a_sota_comparison.png"), caption="Experiment 2A — 2025–2026 SOTA Comparison")
    if (REPORTS / "exp2b_feature_selection.png").exists():
        c2.image(str(REPORTS / "exp2b_feature_selection.png"), caption="Experiment 2B — Feature Selection (OriginalSHIO vs SHAP)")

# ------------------------------------------------------------------
# TAB 3: ERROR & UPSET ANALYSIS
# ------------------------------------------------------------------
with tab3:
    if (REPORTS / "error_analysis_chart.png").exists():
        st.image(str(REPORTS / "error_analysis_chart.png"), use_container_width=True)
    err_md = REPORTS / "error_analysis_2025_2026.md"
    if err_md.exists():
        st.markdown(err_md.read_text(encoding="utf-8"))

# ------------------------------------------------------------------
# TAB 4: CONFORMAL & SHAP EXPLAINABILITY
# ------------------------------------------------------------------
with tab4:
    c_a, c_b = st.columns(2)
    with c_a:
        st.subheader("Split Conformal Prediction (Val 2024 → Test 2025–2026)")
        if exp2b and "conformal_prediction" in exp2b:
            st.dataframe(pd.DataFrame(exp2b["conformal_prediction"]).T, use_container_width=True)
        if (REPORTS / "exp2b_seq_and_conformal.png").exists():
            st.image(str(REPORTS / "exp2b_seq_and_conformal.png"), use_container_width=True)
    with c_b:
        st.subheader("Global SHAP Feature Importance (Top-20)")
        if (REPORTS / "shap_summary.png").exists():
            st.image(str(REPORTS / "shap_summary.png"), use_container_width=True)
        if exp1 and "top_25_shap_features_lgbm" in exp1:
            st.dataframe(pd.DataFrame(exp1["top_25_shap_features_lgbm"][:15]), use_container_width=True, hide_index=True)
