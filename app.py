"""Streamlit interactive prediction dashboard.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import sys
sys.path.insert(0, str(Path(__file__).parent))
from src.visualization.analysis import (
    plot_predicted_vs_actual,
    plot_metric_evolution,
    plot_metric_comparison,
    plot_dnf_rate_by_team,
    plot_quali_gap_distribution,
    plot_regulation_deltas,
    plot_wet_vs_dry_performance,
    TEAM_COLORS,
    F1_RED,
    F1_DARK,
    F1_SILVER,
)

from config import PROCESSED_DIR
PROCESSED = PROCESSED_DIR

st.set_page_config(
    page_title="F1 Race Predictor",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─── Styling ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .stApp { background-color: #15151E; }
    h1, h2, h3 { color: #E8002D !important; }
    .metric-card {
        background-color: #1E1E2E;
        border-left: 4px solid #E8002D;
        padding: 12px 16px;
        border-radius: 6px;
        margin-bottom: 8px;
    }
    .driver-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.85em;
        margin: 2px;
    }
</style>
""", unsafe_allow_html=True)


# ─── Data loading with fallback to synthetic ──────────────────────────────

@st.cache_data
def load_dataset() -> pd.DataFrame:
    path = PROCESSED / "features_v1.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


@st.cache_data
def load_eval_results() -> pd.DataFrame:
    path = PROCESSED / "evaluation_results.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


@st.cache_data
def load_deltas() -> pd.DataFrame:
    path = PROCESSED / "normalisation_deltas.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


# ─── Sidebar navigation ──────────────────────────────────────────────────

st.sidebar.markdown("## 🏎️ F1 Race Predictor")
page = st.sidebar.radio(
    "Navigate",
    ["Race Predictions", "Model Evaluation", "Feature Analysis", "Regulation Shift"],
)

dataset = load_dataset()
eval_df = load_eval_results()
deltas_df = load_deltas()

if dataset.empty:
    st.info("No real data available. Run `uv run python run_pipeline.py all` first.")
    st.stop()

# ─── Page: Race Predictions ──────────────────────────────────────────────

if page == "Race Predictions":
    st.title("🏁 Race Finish Predictions")

    prediction_path = PROCESSED / "predictions.parquet"
    if not prediction_path.exists():
        st.info("No saved predictions. Run `uv run python run_pipeline.py predict --help` for the source field and cutoff options.")
        st.stop()
    prediction_data = pd.read_parquet(prediction_path)
    seasons = sorted(prediction_data["season"].unique(), reverse=True)
    col1, col2 = st.columns([1, 2])
    with col1:
        season = st.selectbox("Season", seasons)
    rounds = sorted(prediction_data[prediction_data["season"] == season]["round"].unique())
    with col2:
        round_num = st.selectbox("Round", rounds, format_func=lambda r: f"Round {r}")

    race_df = prediction_data[(prediction_data["season"] == season) & (prediction_data["round"] == round_num)].copy()

    st.caption(f"Model: {race_df['model'].iloc[0]} · Cutoff: {race_df['prediction_cutoff'].iloc[0]}")
    st.caption(f"Weather: {race_df.get('weather_status', pd.Series(['unavailable'])).iloc[0]} — context only")
    predicted = race_df.sort_values("predicted_position")

    st.subheader(f"Predicted Finishing Order — {season} Round {round_num}")

    for _, row in predicted.iterrows():
        pos = int(row["predicted_position"])
        drv = row["driver_id"]
        team = row.get("team", "")
        dnf_prob = row.get("predicted_dnf_prob", np.nan)
        grid = int(row["grid_position"]) if pd.notna(row.get("grid_position")) else 0

        color = TEAM_COLORS.get(team, "#C8C8C8")
        delta_icon = "🔺" if pos < grid else ("🔻" if pos > grid else "➡️")
        dnf_bar = "Unavailable" if pd.isna(dnf_prob) else f"{dnf_prob:.0%}"

        st.markdown(
            f"<div class='metric-card'>"
            f"<b style='color:{color};font-size:1.1em;'>P{pos}</b>&nbsp;&nbsp;"
            f"<b>{drv}</b> <span style='color:{color};font-size:0.9em;'>({team})</span>&nbsp;&nbsp;"
            f"{delta_icon} from P{grid}&nbsp;&nbsp;&nbsp;"
            f"<span style='font-size:0.8em;color:#C8C8C8;'>DNF risk: {dnf_bar}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    if "finish_position" in race_df.columns:
        st.subheader("Predicted vs Actual")
        fig = plot_predicted_vs_actual(race_df, season, round_num)
        st.pyplot(fig)
        plt.close(fig)


# ─── Page: Model Evaluation ──────────────────────────────────────────────

elif page == "Model Evaluation":
    st.title("📊 Model Evaluation")

    if eval_df.empty:
        st.info("No measured evaluation results. Run `uv run python run_pipeline.py evaluate`.")
        st.stop()
    if "phase" in eval_df:
        eval_df = eval_df[eval_df.phase == "evaluation"]
    c1, c2, c3, c4 = st.columns(4)
    model_df = eval_df[eval_df["model"] == "two_stage"] if "model" in eval_df.columns else eval_df

    c1.metric("Avg Spearman ρ", f"{model_df['spearman_rho'].mean():.3f}")
    c2.metric("Avg NDCG@10", f"{model_df['ndcg_10'].mean():.3f}")
    c3.metric("Top-3 Hit Rate", f"{model_df['top3_hit_rate'].mean():.1%}")
    c4.metric("Avg MAE", f"{model_df['mae'].mean():.2f} pos")

    st.subheader("Metric Evolution Across Folds")
    metric = st.selectbox("Metric", ["spearman_rho", "kendall_tau", "ndcg_10", "top3_hit_rate", "mae"])
    if "fold" in eval_df.columns:
        fig = plot_metric_evolution(eval_df, metric=metric)
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Two-Stage vs Grid Baseline")
    fig = plot_metric_comparison(eval_df)
    st.pyplot(fig)
    plt.close(fig)

    if "rainfall" in eval_df.columns and "finish_position" in eval_df.columns:
        st.subheader("Wet vs Dry Performance")
        fig = plot_wet_vs_dry_performance(eval_df, dataset)
        st.pyplot(fig)
        plt.close(fig)


# ─── Page: Feature Analysis ──────────────────────────────────────────────

elif page == "Feature Analysis":
    st.title("🔍 Feature Analysis")

    st.subheader("DNF Rate by Team")
    fig = plot_dnf_rate_by_team(dataset)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Qualifying Gap to Pole — Distribution")
    top_n = st.slider("Top N Teams", 3, 10, 6)
    if "gap_to_pole_seconds" in dataset.columns:
        fig = plot_quali_gap_distribution(dataset, top_n_teams=top_n)
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("gap_to_pole_seconds not found — run the tabularize + features pipeline first.")

    st.subheader("Key Correlations with Finish Position")
    numeric_cols = [
        c for c in [
            "grid_position", "gap_to_pole_seconds", "best_lap_seconds",
            "sector_balance", "quali_consistency",
            "driver_rolling_finish_avg", "team_rolling_finish_avg",
        ]
        if c in dataset.columns
    ]
    if numeric_cols and "finish_position" in dataset.columns:
        corrs = dataset[numeric_cols + ["finish_position"]].corr()["finish_position"].drop("finish_position")
        corrs = corrs.sort_values()

        from src.visualization.analysis import _STYLE, F1_WHITE
        with plt.rc_context(_STYLE):
            fig, ax = plt.subplots(figsize=(8, max(3, len(corrs) * 0.4)))
            colors = [F1_RED if c > 0 else "#3671C6" for c in corrs]
            ax.barh(corrs.index, corrs.values, color=colors)
            ax.axvline(0, color=F1_SILVER, linewidth=0.8)
            ax.set_title("Feature Correlation with Finish Position", color=F1_WHITE, fontweight="bold")
            ax.set_xlabel("Pearson r", color=F1_SILVER)
            fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ─── Page: Regulation Shift ──────────────────────────────────────────────

elif page == "Regulation Shift":
    st.title("⚙️ 2025 → 2026 Regulation Shift")

    st.markdown("""
    The 2026 regulation change invalidates direct historical pace comparisons.
    The pipeline anchors on the **Australian GP** — comparing 2025 vs 2026 team pace
    indices to compute a per-team shift delta with Bayesian shrinkage.
    """)

    if not deltas_df.empty:
        st.subheader("Team Pace Deltas (2025 → 2026 AUS)")
        fig = plot_regulation_deltas(deltas_df)
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Confidence by Team")
        conf_df = deltas_df[["team", "norm_confidence", "shrunk_delta"]].sort_values(
            "norm_confidence", ascending=False
        )
        st.dataframe(
            conf_df.style
            .format({"norm_confidence": "{:.1%}", "shrunk_delta": "{:+.4f}"})
            .background_gradient(subset=["norm_confidence"], cmap="Greens"),
            use_container_width=True,
        )

    st.info("💡 Run `uv run python run_pipeline.py normalize` after the 2026 AUS GP to populate real deltas.")


