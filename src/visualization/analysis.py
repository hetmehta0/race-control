"""Matplotlib/seaborn analysis plots for model evaluation and feature understanding."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # headless-safe default; notebooks/streamlit override this
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

# F1-inspired palette
F1_RED = "#E8002D"
F1_DARK = "#15151E"
F1_SILVER = "#C8C8C8"
F1_WHITE = "#FFFFFF"

TEAM_COLORS = {
    "Red Bull":  "#3671C6",
    "Mercedes":  "#27F4D2",
    "Ferrari":   "#E8002D",
    "McLaren":   "#FF8000",
    "Aston Martin": "#229971",
    "Alpine":    "#FF87BC",
    "Williams":  "#64C4FF",
    "RB":        "#6692FF",
    "Kick Sauber": "#52E252",
    "Haas":      "#B6BABD",
}

_STYLE = {
    "figure.facecolor": F1_DARK,
    "axes.facecolor": "#1E1E2E",
    "axes.edgecolor": F1_SILVER,
    "axes.labelcolor": F1_WHITE,
    "text.color": F1_WHITE,
    "xtick.color": F1_SILVER,
    "ytick.color": F1_SILVER,
    "grid.color": "#2E2E3E",
    "grid.linestyle": "--",
    "grid.alpha": 0.6,
    "legend.facecolor": "#1E1E2E",
    "legend.edgecolor": F1_SILVER,
}


def f1_style():
    """Return the F1 dark theme rcParams dict."""
    return _STYLE


def _apply_style(ax: plt.Axes, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, color=F1_WHITE, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=F1_SILVER, fontsize=10)
    ax.set_ylabel(ylabel, color=F1_SILVER, fontsize=10)
    ax.grid(True)


# ─── Evaluation metrics ──────────────────────────────────────────────────────

def plot_metric_evolution(
    eval_df: pd.DataFrame,
    metric: str = "spearman_rho",
    title: str | None = None,
) -> plt.Figure:
    """Line chart of a ranking metric across walk-forward folds, split by model."""
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(10, 4))

        for model, grp in eval_df.groupby("model"):
            fold_avg = grp.groupby("fold")[metric].mean().reset_index()
            color = F1_RED if "two_stage" in model else F1_SILVER
            ax.plot(fold_avg["fold"], fold_avg[metric], marker="o", label=model,
                    color=color, linewidth=2)

        _apply_style(ax, title or f"{metric} across validation folds",
                     xlabel="Fold", ylabel=metric)
        ax.legend()
        fig.tight_layout()
    return fig


def plot_metric_comparison(
    eval_df: pd.DataFrame,
    metrics: list[str] | None = None,
) -> plt.Figure:
    """Bar chart comparing mean metrics between models."""
    metrics = metrics or ["spearman_rho", "kendall_tau", "ndcg_10", "top3_hit_rate", "mae"]
    with plt.rc_context(_STYLE):
        summary = eval_df.groupby("model")[metrics].mean()
        n_metrics = len(metrics)
        fig, axes = plt.subplots(1, n_metrics, figsize=(3.5 * n_metrics, 4))
        if n_metrics == 1:
            axes = [axes]

        colors = [F1_RED, F1_SILVER, "#3671C6", "#FF8000"]

        for ax, metric in zip(axes, metrics):
            bars = ax.bar(summary.index, summary[metric],
                          color=colors[:len(summary)])
            ax.bar_label(bars, fmt="%.3f", color=F1_WHITE, fontsize=8, padding=3)
            _apply_style(ax, metric.replace("_", " ").title(), ylabel=metric)
            ax.set_xticklabels(summary.index, rotation=15, ha="right", fontsize=8)

        fig.tight_layout()
    return fig


# ─── Prediction quality ───────────────────────────────────────────────────────

def plot_predicted_vs_actual(
    race_df: pd.DataFrame,
    season: int,
    round_num: int,
) -> plt.Figure:
    """Scatter of predicted vs actual positions for one race with driver labels."""
    race = race_df[(race_df["season"] == season) & (race_df["round"] == round_num)].copy()

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(7, 7))

        n = len(race)
        diag = list(range(1, n + 2))
        ax.plot(diag, diag, color=F1_SILVER, linestyle="--", alpha=0.4, linewidth=1)

        for _, row in race.iterrows():
            color = TEAM_COLORS.get(row.get("team", ""), F1_SILVER)
            ax.scatter(row["finish_position"], row["predicted_position"],
                       color=color, s=80, zorder=5)
            ax.annotate(row["driver_id"],
                        (row["finish_position"], row["predicted_position"]),
                        textcoords="offset points", xytext=(6, 4),
                        color=color, fontsize=8)

        _apply_style(ax,
                     f"Predicted vs Actual — {season} Round {round_num}",
                     xlabel="Actual Position",
                     ylabel="Predicted Position")
        ax.set_xlim(0, n + 1)
        ax.set_ylim(0, n + 1)
        fig.tight_layout()
    return fig


def plot_position_error_heatmap(
    eval_df: pd.DataFrame,
) -> plt.Figure:
    """Heatmap of mean absolute position error for each (actual, predicted) cell."""
    with plt.rc_context(_STYLE):
        eval_df = eval_df.copy()
        eval_df["actual_bin"] = eval_df["finish_position"].clip(1, 20).astype(int)
        eval_df["pred_bin"] = eval_df["predicted_position"].clip(1, 20).astype(int)

        pivot = eval_df.pivot_table(
            index="actual_bin", columns="pred_bin",
            values="driver_id", aggfunc="count", fill_value=0
        )

        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(pivot, ax=ax, cmap="YlOrRd", annot=True, fmt="d",
                    linewidths=0.3, cbar_kws={"label": "Count"},
                    annot_kws={"size": 7})
        _apply_style(ax, "Prediction Frequency: Actual vs Predicted Position",
                     xlabel="Predicted Position", ylabel="Actual Position")
        fig.tight_layout()
    return fig


# ─── Feature analysis ─────────────────────────────────────────────────────────

def plot_feature_importance(
    model,
    feature_names: list[str],
    top_n: int = 20,
) -> plt.Figure:
    """Horizontal bar chart of LightGBM feature importance (gain)."""
    importances = model.feature_importance(importance_type="gain")
    pairs = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:top_n]
    names, values = zip(*pairs)

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(8, top_n * 0.35 + 1.5))
        colors = [F1_RED if v == max(values) else "#3671C6" for v in values]
        ax.barh(names[::-1], values[::-1], color=colors[::-1])
        _apply_style(ax, f"Feature Importance (Gain) — Top {top_n}",
                     xlabel="Gain", ylabel="")
        ax.set_xlim(0, max(values) * 1.15)
        fig.tight_layout()
    return fig


def plot_dnf_rate_by_team(
    results_df: pd.DataFrame,
) -> plt.Figure:
    """Bar chart of DNF rate per team, sorted descending."""
    dnf_rate = (
        results_df.groupby("team")["is_dnf"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )
    dnf_rate.columns = ["team", "dnf_rate"]

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(10, 4))
        bar_colors = [TEAM_COLORS.get(t, F1_SILVER) for t in dnf_rate["team"]]
        ax.bar(dnf_rate["team"], dnf_rate["dnf_rate"] * 100, color=bar_colors)
        _apply_style(ax, "DNF Rate by Team",
                     xlabel="Team", ylabel="DNF Rate (%)")
        ax.set_xticklabels(dnf_rate["team"], rotation=30, ha="right", fontsize=9)
        fig.tight_layout()
    return fig


def plot_quali_gap_distribution(
    quali_driver_df: pd.DataFrame,
    top_n_teams: int = 6,
) -> plt.Figure:
    """KDE of gap-to-pole distribution per team for qualifying."""
    top_teams = (
        quali_driver_df.groupby("team")["gap_to_pole_seconds"]
        .median()
        .nsmallest(top_n_teams)
        .index
    )
    df = quali_driver_df[quali_driver_df["team"].isin(top_teams)].copy()

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(10, 5))
        for team in top_teams:
            team_data = df[df["team"] == team]["gap_to_pole_seconds"].dropna()
            if len(team_data) < 3:
                continue
            color = TEAM_COLORS.get(team, F1_SILVER)
            team_data.plot.kde(ax=ax, label=team, color=color, linewidth=2)

        _apply_style(ax, "Qualifying Gap to Pole — Distribution by Team",
                     xlabel="Gap to Pole (s)", ylabel="Density")
        ax.set_xlim(left=0)
        ax.legend()
        fig.tight_layout()
    return fig


# ─── 2026 normalisation ───────────────────────────────────────────────────────

def plot_regulation_deltas(
    deltas_df: pd.DataFrame,
) -> plt.Figure:
    """Bar chart of 2025→2026 pace deltas with confidence shading."""
    df = deltas_df.sort_values("shrunk_delta")

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(10, 4))
        bar_colors = [TEAM_COLORS.get(t, F1_SILVER) for t in df["team"]]
        bars = ax.bar(df["team"], df["shrunk_delta"], color=bar_colors, alpha=0.85)

        # confidence as error bars (1 - confidence -> uncertainty)
        err = (1 - df["norm_confidence"]) * df["shrunk_delta"].abs() * 0.5
        ax.errorbar(df["team"], df["shrunk_delta"], yerr=err,
                    fmt="none", color=F1_WHITE, capsize=4, linewidth=1.2)

        ax.axhline(0, color=F1_SILVER, linewidth=0.8, linestyle="--")
        _apply_style(ax, "2025 → 2026 Regulation Pace Delta (shrunk) per Team",
                     xlabel="Team", ylabel="Pace Index Delta")
        ax.set_xticklabels(df["team"], rotation=30, ha="right", fontsize=9)
        fig.tight_layout()
    return fig


def plot_wet_vs_dry_performance(
    eval_df: pd.DataFrame,
    dataset_df: pd.DataFrame,
) -> plt.Figure:
    """Box plots of Spearman ρ split by wet vs dry races."""
    race_conditions = (
        dataset_df.groupby(["season", "round"])["rainfall"]
        .first()
        .reset_index()
    )
    race_conditions["condition"] = race_conditions["rainfall"].map(
        {True: "Wet", False: "Dry", 1: "Wet", 0: "Dry"}
    )

    merged = eval_df.merge(race_conditions, on=["season", "round"], how="left")
    merged["condition"] = merged["condition"].fillna("Dry")

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(7, 5))
        conditions = merged["condition"].unique()
        data = [merged[merged["condition"] == c]["spearman_rho"].dropna() for c in conditions]
        bp = ax.boxplot(data, labels=conditions, patch_artist=True,
                        medianprops={"color": F1_RED, "linewidth": 2})
        for patch, color in zip(bp["boxes"], [F1_SILVER, "#3671C6"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        _apply_style(ax, "Prediction Quality: Wet vs Dry Races",
                     xlabel="Race Condition", ylabel="Spearman ρ")
        ax.axhline(0, color=F1_SILVER, linestyle="--", alpha=0.4)
        fig.tight_layout()
    return fig


def save_figure(fig: plt.Figure, path: str | Path) -> None:
    """Save a figure to disk at high DPI."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
