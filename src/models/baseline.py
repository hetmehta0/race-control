"""Baseline predictors for benchmarking."""

from __future__ import annotations

import numpy as np
import pandas as pd


class GridOrderBaseline:
    """Predict race finish order = qualifying grid order."""

    def predict(self, df: pd.DataFrame) -> pd.Series:
        return df["grid_position"].copy()


class MeanDeltaBaseline:
    """Predict finish position as grid_position + historical mean delta per team."""

    def __init__(self):
        self._team_deltas: dict[str, float] = {}

    def fit(self, df: pd.DataFrame) -> "MeanDeltaBaseline":
        df = df.copy()
        df["delta"] = df["finish_position"] - df["grid_position"]
        self._team_deltas = df.groupby("team")["delta"].mean().to_dict()
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        team_delta = df["team"].map(self._team_deltas).fillna(0.0)
        raw = df["grid_position"] + team_delta
        return raw.clip(lower=1)
