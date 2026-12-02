"""Tests for src/features/ modules."""

import numpy as np
import pandas as pd
import pytest

from src.features.qualifying import add_qualifying_features
from src.features.historical import add_historical_features
from src.features.normalize_2026 import (
    compute_pace_index,
    compute_regulation_deltas,
    apply_normalisation,
)


class TestQualifyingFeatures:
    def test_adds_expected_columns(self, training_dataset):
        result = add_qualifying_features(training_dataset)
        expected = {
            "grid_position_inv", "sector_balance", "quali_consistency",
            "is_front_row", "is_top5", "is_top10", "compound_code",
            "wet_session", "temp_interaction",
        }
        assert expected.issubset(set(result.columns))

    def test_grid_inv_correct(self, training_dataset):
        result = add_qualifying_features(training_dataset)
        for _, row in result.iterrows():
            assert row["grid_position_inv"] == pytest.approx(1.0 / max(1, row["grid_position"]))

    def test_front_row_flags(self, training_dataset):
        result = add_qualifying_features(training_dataset)
        assert (result[result["grid_position"] <= 2]["is_front_row"] == 1).all()
        assert (result[result["grid_position"] > 2]["is_front_row"] == 0).all()

    def test_does_not_mutate_input(self, training_dataset):
        original_cols = set(training_dataset.columns)
        add_qualifying_features(training_dataset)
        assert set(training_dataset.columns) == original_cols


class TestHistoricalFeatures:
    def test_adds_rolling_columns(self, training_dataset, results_df):
        result = add_historical_features(training_dataset, results_df)
        assert "driver_rolling_finish_avg" in result.columns
        assert "team_rolling_dnf_rate" in result.columns
        assert "driver_prior_race_count" in result.columns

    def test_first_race_has_nan_history(self, training_dataset, results_df):
        result = add_historical_features(training_dataset, results_df)
        round1 = result[result["round"] == 1]
        assert round1["driver_rolling_finish_avg"].isna().all()

    def test_second_race_has_history(self, training_dataset, results_df):
        result = add_historical_features(training_dataset, results_df)
        round2 = result[result["round"] == 2]
        assert round2["driver_rolling_finish_avg"].notna().all()


class TestPaceNormalisation:
    def test_pace_index_values(self, race_laps_df):
        pace = compute_pace_index(race_laps_df, 2025, 1)
        assert len(pace) == 4
        assert "pace_index" in pace.columns
        fastest = pace.loc[pace["pace_index"].idxmin()]
        assert fastest["pace_index"] < 1.01

    def test_deltas_with_shrinkage(self, race_laps_df):
        pace_2025 = compute_pace_index(race_laps_df, 2025, 1)

        pace_2026 = pace_2025.copy()
        pace_2026["pace_index"] = pace_2026["pace_index"] + 0.01

        deltas = compute_regulation_deltas(pace_2025, pace_2026)
        assert "shrunk_delta" in deltas.columns
        assert "norm_confidence" in deltas.columns
        assert (deltas["raw_delta"].abs() > 0).all()

    def test_normalisation_preserves_2026_data(self, race_laps_df):
        pace_2025 = compute_pace_index(race_laps_df, 2025, 1)
        pace_2026 = pace_2025.copy()
        pace_2026["pace_index"] = pace_2026["pace_index"] + 0.01
        deltas = compute_regulation_deltas(pace_2025, pace_2026)

        df = pd.DataFrame({
            "season": [2026, 2026],
            "team": ["Red Bull", "Mercedes"],
            "best_lap_seconds": [80.0, 80.5],
        })

        result = apply_normalisation(df, deltas, pace_2025, pace_2026)
        assert (result["best_lap_seconds"] == df["best_lap_seconds"]).all()

    def test_normalisation_adjusts_pre2026(self, race_laps_df):
        pace_2025 = compute_pace_index(race_laps_df, 2025, 1)
        pace_2026 = pace_2025.copy()
        pace_2026["pace_index"] = pace_2026["pace_index"] + 0.02
        deltas = compute_regulation_deltas(pace_2025, pace_2026)

        df = pd.DataFrame({
            "season": [2024, 2024],
            "team": ["Red Bull", "Mercedes"],
            "best_lap_seconds": [80.0, 80.5],
        })
        original = df["best_lap_seconds"].copy()

        result = apply_normalisation(df, deltas, pace_2025, pace_2026)
        assert not (result["best_lap_seconds"] == original).all()
        assert "best_lap_seconds_raw" in result.columns
