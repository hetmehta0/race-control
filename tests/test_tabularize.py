"""Tests for src/pipeline/tabularize.py"""

import pandas as pd
import pytest
from src.pipeline.tabularize import (
    build_race_meta,
    build_quali_driver,
    build_race_result,
    build_training_dataset,
)


class TestBuildRaceMeta:
    def test_produces_one_row_per_race(self, quali_df):
        meta = build_race_meta(quali_df)
        assert len(meta) == 2
        assert set(meta.columns) >= {"season", "round", "pole_time", "num_drivers"}

    def test_pole_time_is_minimum(self, quali_df):
        meta = build_race_meta(quali_df)
        for _, row in meta.iterrows():
            race_q = quali_df[(quali_df["season"] == row["season"]) & (quali_df["round"] == row["round"])]
            assert row["pole_time"] == pytest.approx(race_q["best_lap_seconds"].min())

    def test_empty_input(self):
        assert build_race_meta(pd.DataFrame()).empty


class TestBuildQualiDriver:
    def test_adds_gap_columns(self, quali_df):
        meta = build_race_meta(quali_df)
        qd = build_quali_driver(quali_df, meta)
        assert "gap_to_pole_seconds" in qd.columns
        assert "gap_to_teammate_seconds" in qd.columns
        assert "pace_ratio_to_field" in qd.columns

    def test_pole_sitter_gap_is_zero(self, quali_df):
        meta = build_race_meta(quali_df)
        qd = build_quali_driver(quali_df, meta)
        pole_rows = qd[qd["grid_position"] == 1]
        assert (pole_rows["gap_to_pole_seconds"].abs() < 1e-9).all()

    def test_row_count_preserved(self, quali_df):
        meta = build_race_meta(quali_df)
        qd = build_quali_driver(quali_df, meta)
        assert len(qd) == len(quali_df)


class TestBuildRaceResult:
    def test_adds_classified_rank(self, results_df):
        rr = build_race_result(results_df)
        assert "classified_rank" in rr.columns
        classified = rr[rr["is_classified"]]
        assert classified["classified_rank"].notna().all()

    def test_dnf_gets_back_of_grid_rank(self, results_df):
        rr = build_race_result(results_df)
        dnf_rows = rr[rr["is_dnf"]]
        for _, row in dnf_rows.iterrows():
            race_count = len(rr[(rr["season"] == row["season"]) & (rr["round"] == row["round"])])
            assert row["classified_rank"] == race_count


class TestBuildTrainingDataset:
    def test_one_row_per_driver_race(self, training_dataset):
        dupes = training_dataset.duplicated(subset=["season", "round", "driver_id"]).sum()
        assert dupes == 0

    def test_has_features_and_labels(self, training_dataset):
        assert "grid_position" in training_dataset.columns
        assert "finish_position" in training_dataset.columns
        assert "is_dnf" in training_dataset.columns
        assert "classified_rank" in training_dataset.columns

    def test_sorted_by_race_and_grid(self, training_dataset):
        keys = training_dataset[["season", "round", "grid_position"]].values.tolist()
        assert keys == sorted(keys)
