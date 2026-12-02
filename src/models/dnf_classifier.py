"""Stage 1: Binary classifier for DNF probability."""

from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb


DNF_FEATURE_COLS = [
    "grid_position",
    "quali_consistency",
    "driver_rolling_dnf_rate",
    "team_rolling_dnf_rate",
    "driver_prior_race_count",
    "compound_code",
    "wet_session",
    "air_temp",
    "track_temp",
]


class DNFClassifier:
    """LightGBM binary classifier predicting whether a driver finishes the race."""

    def __init__(self, params: dict | None = None):
        self.params = params or {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 20,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
            "seed": 42,
            "num_threads": 2,
        }
        self.model: lgb.Booster | None = None
        self.feature_cols = DNF_FEATURE_COLS

    def fit(
        self,
        df: pd.DataFrame,
        num_boost_round: int = 300,
        early_stopping_rounds: int = 30,
    ) -> "DNFClassifier":
        available = [c for c in self.feature_cols if c in df.columns]
        self.feature_cols = available
        X = df.reindex(columns=available).astype(float).values
        y = df["is_dnf"].astype(int).values

        train_data = lgb.Dataset(X, label=y, feature_name=available)
        # Fixed rounds: no random future folds and no dropped training races.
        self.model = lgb.train(
            self.params,
            train_data,
            num_boost_round=num_boost_round,
            callbacks=[lgb.log_evaluation(0)],
        )

        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return P(DNF) for each driver."""
        X = df.reindex(columns=self.feature_cols).astype(float).values
        return self.model.predict(X)
