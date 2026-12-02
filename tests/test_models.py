"""Tests for src/models/ modules."""

import numpy as np
import pandas as pd
import pytest

from src.models.baseline import GridOrderBaseline, MeanDeltaBaseline


class TestGridOrderBaseline:
    def test_predicts_grid_position(self, training_dataset):
        model = GridOrderBaseline()
        preds = model.predict(training_dataset)
        assert (preds == training_dataset["grid_position"]).all()


class TestMeanDeltaBaseline:
    def test_fit_and_predict(self, training_dataset):
        model = MeanDeltaBaseline()
        model.fit(training_dataset)
        preds = model.predict(training_dataset)
        assert len(preds) == len(training_dataset)
        assert (preds >= 1).all()

    def test_unseen_team_gets_zero_delta(self, training_dataset):
        model = MeanDeltaBaseline()
        model.fit(training_dataset)

        new_data = training_dataset.iloc[:1].copy()
        new_data["team"] = "NewTeam"
        preds = model.predict(new_data)
        assert preds.iloc[0] == new_data["grid_position"].iloc[0]
