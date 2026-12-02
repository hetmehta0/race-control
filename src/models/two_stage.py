"""Two-stage predictor: DNF probability + LambdaMART ranking merged into full order."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.dnf_classifier import DNFClassifier
from src.models.rank_model import RankModel
from src.pipeline.contracts import validate_field


class TwoStagePredictor:
    """Combines DNF probability with finish-position ranking into a single predicted order."""

    def __init__(
        self,
        dnf_model: DNFClassifier | None = None,
        rank_model: RankModel | None = None,
        dnf_threshold: float = 0.5,
    ):
        self.dnf_model = dnf_model or DNFClassifier()
        self.rank_model = rank_model or RankModel()
        self.dnf_threshold = dnf_threshold

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> "TwoStagePredictor":
        validate_field(train_df)
        self.dnf_model.fit(train_df)
        # Official positions cover the whole field, including classified retirees.
        self.rank_model.fit(train_df, val_df)

        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Produce a full finishing order prediction for each race in df.

        Returns df with added columns: predicted_dnf_prob, rank_score, predicted_position.
        """
        validate_field(df)
        df = df.copy()

        df["predicted_dnf_prob"] = self.dnf_model.predict_proba(df)

        df["rank_score"] = self.rank_model.predict_scores(df)

        results = []
        for (season, rnd), race_group in df.groupby(["season", "round"]):
            race = race_group.copy()
            results.append(_merge_predictions(race, self.dnf_threshold))

        return pd.concat(results, ignore_index=True)


def _merge_predictions(race_df: pd.DataFrame, dnf_threshold: float) -> pd.DataFrame:
    """Assign predicted positions: rank classified drivers first, then predicted DNFs."""
    predicted_finish = race_df["predicted_dnf_prob"] < dnf_threshold

    if not np.isfinite(race_df[["rank_score", "predicted_dnf_prob"]].to_numpy()).all():
        raise ValueError("Non-finite prediction scores")
    classified = race_df[predicted_finish].sort_values(["rank_score", "driver_id"], ascending=[False, True], kind="stable")
    dnf = race_df[~predicted_finish].sort_values(["predicted_dnf_prob", "rank_score", "driver_id"], ascending=[True, False, True], kind="stable")

    classified = classified.copy()
    dnf = dnf.copy()

    classified["predicted_position"] = range(1, len(classified) + 1)
    dnf["predicted_position"] = range(len(classified) + 1, len(classified) + len(dnf) + 1)

    return pd.concat([classified, dnf], ignore_index=True)
