"""Small ridge candidate with preprocessing learned exclusively from training rows."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.pipeline.contracts import rank_scores, validate_field

FEATURES = ["grid_position", "gap_to_pole_seconds", "pace_ratio_to_field",
            "driver_rolling_finish_avg", "team_rolling_finish_avg",
            "driver_circuit_finish_avg", "team_circuit_finish_avg",
            "driver_rolling_dnf_rate", "team_rolling_dnf_rate",
            "driver_prior_race_count", "team_prior_race_count"]


class FormRidge:
    def __init__(self):
        self.feature_cols = FEATURES.copy()
        self.model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                   StandardScaler(), Ridge(alpha=20.0))

    def fit(self, df):
        validate_field(df)
        n = df.groupby(["season", "round"])["driver_id"].transform("size")
        self.model.fit(self._matrix(df, n), df["finish_position"].to_numpy() / n.to_numpy())
        return self

    def _matrix(self, df, n=None):
        x = df.reindex(columns=self.feature_cols).astype(float).replace([np.inf, -np.inf], np.nan)
        n = n if n is not None else df.groupby(["season", "round"])["driver_id"].transform("size")
        for col in ["grid_position", "driver_rolling_finish_avg", "team_rolling_finish_avg",
                    "driver_circuit_finish_avg", "team_circuit_finish_avg"]:
            x[col] = x[col].where(x[col] > 0) / n.to_numpy()
        return x

    def predict(self, df):
        return rank_scores(df, self.model.predict(self._matrix(df)))


def baseline_prediction(df, name):
    field_size = df.groupby(["season", "round"])["driver_id"].transform("size")
    grid = pd.to_numeric(df["grid_position"], errors="coerce").where(lambda x: x > 0).fillna(field_size + 1)
    if name == "recent_form":
        score = df["driver_rolling_finish_avg"].fillna(df["team_rolling_finish_avg"]).fillna(grid)
    elif name == "grid_baseline":
        score = grid
    else:
        raise ValueError(f"Unknown baseline {name}")
    return rank_scores(df, score.to_numpy())
