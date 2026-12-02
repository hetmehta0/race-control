"""Regularized all-field finish prediction aimed at position error.

The original LambdaMART optimizes top-of-field relevance and then applies a
hard DNF threshold. This candidate directly fits median normalized finishing
position, including retirements, using shallow trees and fixed settings. No
random validation split or inference race labels enter model fitting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from src.pipeline.contracts import rank_scores, validate_field


FEATURES = [
    "grid_position", "qualifying_pace_percent",
    "q1_gap_percent", "q2_gap_percent", "q3_gap_percent",
    "q1_teammate_gap_percent", "q2_teammate_gap_percent", "q3_teammate_gap_percent",
    "driver_rolling_finish_avg", "team_rolling_finish_avg",
    "driver_recent_finish_avg", "team_recent_finish_avg",
    "driver_current_season_finish_avg", "team_current_season_finish_avg",
    "driver_rolling_finish_fraction", "team_rolling_finish_fraction",
    "driver_circuit_finish_avg", "team_circuit_finish_avg",
    "driver_rolling_grid_gain", "team_rolling_grid_gain",
    "driver_rolling_dnf_rate", "team_rolling_dnf_rate",
    "driver_prior_race_count", "team_prior_race_count",
]


class RegularizedFinish:
    """Fixed prospective candidate, eligible only through calibration selection."""
    def __init__(self):
        self.feature_cols = FEATURES.copy()
        self.model = HistGradientBoostingRegressor(
            loss="absolute_error", learning_rate=.05, max_iter=150,
            max_leaf_nodes=7, min_samples_leaf=30, l2_regularization=5,
            early_stopping=False, random_state=42,
        )

    def _matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df.reindex(columns=self.feature_cols).astype(float).replace([np.inf, -np.inf], np.nan)
        n = df.groupby(["season", "round"])["driver_id"].transform("size").to_numpy()
        for col in self.feature_cols:
            if col == "grid_position" or col.endswith("finish_avg"):
                x[col] = x[col].where(x[col] > 0) / n
            elif col.endswith("grid_gain"):
                x[col] = x[col] / n
        return x

    def fit(self, df: pd.DataFrame) -> "RegularizedFinish":
        validate_field(df)
        self.feature_cols = FEATURES.copy()
        matrix = self._matrix(df)
        # All-unknown/constant columns carry no fitted value split. Drop them
        # using training rows only; this also avoids version-dependent histogram
        # binning of empty distinct-value arrays. Inference preserves this schema.
        self.feature_cols = [col for col in self.feature_cols if matrix[col].nunique(dropna=True) > 1]
        if not self.feature_cols:
            raise ValueError("No varying observed pre-race features available for training")
        n = df.groupby(["season", "round"])["driver_id"].transform("size")
        y = pd.to_numeric(df["finish_position"], errors="coerce").to_numpy() / n.to_numpy()
        if not np.isfinite(y).all() or (y <= 0).any():
            raise ValueError("Official finite positive outcomes are required for training")
        with threadpool_limits(limits=2):
            self.model.fit(matrix[self.feature_cols], y)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        with threadpool_limits(limits=2):
            scores = self.model.predict(self._matrix(df))
        return rank_scores(df, scores)
