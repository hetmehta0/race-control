"""Ranking quality metrics for race finish order prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def evaluate_race(
    actual_positions: np.ndarray,
    predicted_positions: np.ndarray,
) -> dict[str, float]:
    """Compute all ranking metrics for a single race."""
    return {
        "spearman_rho": spearman_correlation(actual_positions, predicted_positions),
        "kendall_tau": kendall_tau(actual_positions, predicted_positions),
        "ndcg_10": ndcg_at_k(actual_positions, predicted_positions, k=10),
        "ndcg_5": ndcg_at_k(actual_positions, predicted_positions, k=5),
        "top3_hit_rate": top_k_hit_rate(actual_positions, predicted_positions, k=3),
        "top10_hit_rate": top_k_hit_rate(actual_positions, predicted_positions, k=10),
        "mae": mean_absolute_error(actual_positions, predicted_positions),
        "winner_accuracy": float(np.argmin(actual_positions) == np.argmin(predicted_positions)),
        "podium_overlap": top_k_hit_rate(actual_positions, predicted_positions, k=3),
    }


def evaluate_all_races(df: pd.DataFrame) -> pd.DataFrame:
    """Compute metrics for every race in the dataset.

    Expects columns: season, round, finish_position, predicted_position.
    """
    results = []
    from src.pipeline.contracts import validate_field
    validate_field(df)
    for (season, rnd), race in df.groupby(["season", "round"]):
        if race["finish_position"].isna().any() or (race["finish_position"] <= 0).any() or race["finish_position"].duplicated().any():
            raise ValueError("Invalid official outcome positions")
        if sorted(race["predicted_position"]) != list(range(1, len(race) + 1)):
            raise ValueError("Predictions must be a consecutive permutation per race")
        actual = race["finish_position"].values
        predicted = race["predicted_position"].values
        metrics = evaluate_race(actual, predicted)
        metrics["season"] = season
        metrics["round"] = rnd
        results.append(metrics)

    return pd.DataFrame(results)


def spearman_correlation(actual: np.ndarray, predicted: np.ndarray) -> float:
    if len(actual) < 3:
        return np.nan
    rho, _ = stats.spearmanr(actual, predicted)
    return float(rho)


def kendall_tau(actual: np.ndarray, predicted: np.ndarray) -> float:
    if len(actual) < 3:
        return np.nan
    tau, _ = stats.kendalltau(actual, predicted)
    return float(tau)


def ndcg_at_k(actual: np.ndarray, predicted: np.ndarray, k: int = 10) -> float:
    """NDCG@k treating top actual finishers as most relevant."""
    n = len(actual)
    if n == 0:
        return 0.0

    max_pos = actual.max()
    relevance = max_pos - actual + 1

    pred_order = np.argsort(predicted)
    actual_order = np.argsort(actual)

    dcg = _dcg(relevance[pred_order[:k]])
    ideal_dcg = _dcg(relevance[actual_order[:k]])

    if ideal_dcg == 0:
        return 0.0
    return float(dcg / ideal_dcg)


def top_k_hit_rate(actual: np.ndarray, predicted: np.ndarray, k: int = 3) -> float:
    """Fraction of actual top-k finishers that appear in predicted top-k."""
    actual_top_k = set(np.argsort(actual)[:k])
    predicted_top_k = set(np.argsort(predicted)[:k])
    return len(actual_top_k & predicted_top_k) / min(k, len(actual)) if len(actual) else np.nan


def mean_absolute_error(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def _dcg(relevances: np.ndarray) -> float:
    positions = np.arange(1, len(relevances) + 1)
    return float(np.sum((2**relevances - 1) / np.log2(positions + 1)))
