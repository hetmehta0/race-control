"""Stage 2: LambdaMART ranking model for classified finisher order."""

from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import RANDOM_SEED


RANK_FEATURE_COLS = [
    "grid_position",
    "grid_position_inv",
    "best_lap_seconds",
    "gap_to_pole_seconds",
    "gap_to_teammate_seconds",
    "sector1_best",
    "sector2_best",
    "sector3_best",
    "sector_balance",
    "quali_consistency",
    "lap_count",
    "compound_code",
    "wet_session",
    "air_temp",
    "track_temp",
    "temp_interaction",
    "pace_ratio_to_field",
    "driver_rolling_finish_avg",
    "team_rolling_finish_avg",
    "driver_rolling_dnf_rate",
    "driver_prior_race_count",
    "team_prior_race_count",
    "driver_circuit_finish_avg",
    "team_circuit_finish_avg",
    "team_rolling_dnf_rate",
    "norm_confidence",
]


class RankModel:
    """LightGBM LambdaMART ranker trained with race-level groups."""

    def __init__(self, params: dict | None = None):
        self.params = params or {
            "objective": "lambdarank",
            "metric": "ndcg",
            "eval_at": [5, 10],
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 10,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
            "seed": RANDOM_SEED,
            "num_threads": 2,
        }
        self.model: lgb.Booster | None = None
        self.feature_cols = RANK_FEATURE_COLS

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
        num_boost_round: int = 500,
        early_stopping_rounds: int = 50,
    ) -> "RankModel":
        available = [c for c in self.feature_cols if c in train_df.columns]
        self.feature_cols = available

        X_train, y_train, groups_train = self._prepare(train_df, available)
        params = self.params.copy()
        # Relevance gains cover the source field size rather than a fixed grid.
        params.setdefault("label_gain", list(range(int(y_train.max()) + 1)))
        train_data = lgb.Dataset(X_train, label=y_train, group=groups_train, feature_name=available)

        valid_sets = [train_data]
        if val_df is not None and not val_df.empty:
            X_val, y_val, groups_val = self._prepare(val_df, available)
            val_data = lgb.Dataset(X_val, label=y_val, group=groups_val, reference=train_data)
            valid_sets.append(val_data)

        callbacks = [lgb.log_evaluation(0)]
        if val_df is not None and not val_df.empty:
            from src.evaluation.validation import check_leakage
            if check_leakage(train_df, val_df):
                raise ValueError("Rank tuning data must follow training races")
            callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=False))

        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=num_boost_round,
            valid_sets=valid_sets,
            callbacks=callbacks,
        )

        return self

    def predict_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Return raw relevance scores (higher = better predicted finish)."""
        X = df.reindex(columns=self.feature_cols).astype(float).values
        return self.model.predict(X)

    def _prepare(self, df: pd.DataFrame, feature_cols: list[str]):
        """Extract feature matrix, relevance labels, and group sizes for LambdaMART."""
        target = "finish_position" if "finish_position" in df else "classified_rank"
        df = df.sort_values(["season", "round", "driver_id"])

        X = df.reindex(columns=feature_cols).astype(float).values

        max_pos = df.groupby(["season", "round"])[target].transform("max")
        y = (max_pos - df[target]).clip(lower=0).astype(int).values

        groups = df.groupby(["season", "round"]).size().tolist()

        return X, y, groups
