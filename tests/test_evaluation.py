"""Tests for src/evaluation/ modules."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.validation import walk_forward_splits, check_leakage
from src.evaluation.metrics import (
    evaluate_race,
    spearman_correlation,
    kendall_tau,
    ndcg_at_k,
    top_k_hit_rate,
    mean_absolute_error,
)


class TestWalkForwardSplits:
    def _make_multi_race_df(self, n_races=10, drivers_per=4):
        rows = []
        for rnd in range(1, n_races + 1):
            for i in range(drivers_per):
                rows.append({
                    "season": 2024, "round": rnd,
                    "driver_id": f"DRV{i}",
                    "grid_position": i + 1,
                    "finish_position": i + 1,
                    "is_classified": True, "is_dnf": False,
                })
        return pd.DataFrame(rows)

    def test_produces_splits(self):
        df = self._make_multi_race_df(n_races=15)
        splits = list(walk_forward_splits(df, min_train_races=8, val_window=3))
        assert len(splits) >= 1

    def test_no_temporal_overlap(self):
        df = self._make_multi_race_df(n_races=15)
        for train_df, val_df in walk_forward_splits(df, min_train_races=8, val_window=3):
            train_max = (train_df["season"] * 100 + train_df["round"]).max()
            val_min = (val_df["season"] * 100 + val_df["round"]).min()
            assert train_max < val_min

    def test_all_drivers_in_same_split(self):
        df = self._make_multi_race_df(n_races=15)
        for train_df, val_df in walk_forward_splits(df, min_train_races=8, val_window=3):
            train_races = set(zip(train_df["season"], train_df["round"]))
            val_races = set(zip(val_df["season"], val_df["round"]))
            assert len(train_races & val_races) == 0


class TestLeakageCheck:
    def test_clean_split_no_issues(self):
        train = pd.DataFrame({"season": [2024, 2024], "round": [1, 2]})
        val = pd.DataFrame({"season": [2024, 2024], "round": [3, 4]})
        assert check_leakage(train, val) == []

    def test_overlap_detected(self):
        train = pd.DataFrame({"season": [2024, 2024], "round": [1, 3]})
        val = pd.DataFrame({"season": [2024, 2024], "round": [3, 4]})
        issues = check_leakage(train, val)
        assert len(issues) > 0


class TestMetrics:
    def test_perfect_prediction(self):
        actual = np.array([1, 2, 3, 4, 5])
        predicted = np.array([1, 2, 3, 4, 5])
        assert spearman_correlation(actual, predicted) == pytest.approx(1.0)
        assert kendall_tau(actual, predicted) == pytest.approx(1.0)
        assert mean_absolute_error(actual, predicted) == pytest.approx(0.0)

    def test_reversed_prediction(self):
        actual = np.array([1, 2, 3, 4, 5])
        predicted = np.array([5, 4, 3, 2, 1])
        assert spearman_correlation(actual, predicted) == pytest.approx(-1.0)
        assert kendall_tau(actual, predicted) == pytest.approx(-1.0)

    def test_top_k_hit_rate_perfect(self):
        actual = np.array([1, 2, 3, 4, 5])
        predicted = np.array([1, 2, 3, 4, 5])
        assert top_k_hit_rate(actual, predicted, k=3) == pytest.approx(1.0)

    def test_ndcg_perfect(self):
        actual = np.array([1, 2, 3, 4, 5])
        predicted = np.array([1, 2, 3, 4, 5])
        assert ndcg_at_k(actual, predicted, k=5) == pytest.approx(1.0)

    def test_mae_calculation(self):
        actual = np.array([1, 2, 3])
        predicted = np.array([2, 3, 4])
        assert mean_absolute_error(actual, predicted) == pytest.approx(1.0)

    def test_evaluate_race_returns_all_metrics(self):
        actual = np.array([1, 2, 3, 4])
        predicted = np.array([1, 3, 2, 4])
        result = evaluate_race(actual, predicted)
        expected_keys = {"spearman_rho", "kendall_tau", "ndcg_10", "ndcg_5",
                         "top3_hit_rate", "top10_hit_rate", "mae", "winner_accuracy", "podium_overlap"}
        assert expected_keys == set(result.keys())
