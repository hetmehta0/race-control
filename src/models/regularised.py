"""L1 / Elastic Net / tuned-L2 versions of FormRidge, for a side-by-side experiment.

Same features, target (finish position / field size) and preprocessing as
FormRidge. The penalty strength is chosen by time-ordered cross-validation
*inside the training window only*: each inner fold fits on earlier races and
scores the next block of races, so nothing later than the training cutoff is
ever seen. The fixed-α FormRidge stays untouched as the production candidate.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.models.simple import FEATURES, FormRidge
from src.pipeline.contracts import race_order, rank_scores, validate_field

PENALTIES = ("l1", "elasticnet", "l2_cv")
# Ridge's α=20 is on the summed squared loss; Lasso/ElasticNet use the mean,
# so their grids are on a different scale and are searched separately.
SPARSE_ALPHAS = np.logspace(-5, -1, 25)
RIDGE_ALPHAS = np.logspace(-1, 3, 25)
L1_RATIOS = (0.2, 0.5, 0.8)


def forward_race_folds(df: pd.DataFrame, folds: int = 4, min_train_fraction: float = 0.5):
    """Expanding-window folds over whole races: train on earlier, score the next block."""
    keys = race_order(df)
    position = {key: i for i, key in enumerate(keys)}
    race_index = np.array([position[key] for key in zip(df.season, df["round"])])
    start = max(1, int(len(keys) * min_train_fraction))
    edges = np.linspace(start, len(keys), folds + 1).astype(int)
    splits = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        train, test = np.flatnonzero(race_index < lo), np.flatnonzero((race_index >= lo) & (race_index < hi))
        if len(train) and len(test):
            splits.append((train, test))
    if not splits:
        raise ValueError("Not enough races for time-ordered cross-validation")
    return splits


class FormLinear(FormRidge):
    """FormRidge's inputs with an L1, Elastic Net or CV-tuned L2 penalty."""

    def __init__(self, penalty: str = "l1", folds: int = 4):
        super().__init__()
        if penalty not in PENALTIES:
            raise ValueError(f"penalty must be one of {PENALTIES}")
        self.penalty, self.folds = penalty, folds

    def _estimator(self, cv):
        if self.penalty == "l1":
            return LassoCV(alphas=SPARSE_ALPHAS, cv=cv, max_iter=20000)
        if self.penalty == "elasticnet":
            return ElasticNetCV(alphas=SPARSE_ALPHAS, l1_ratio=list(L1_RATIOS), cv=cv, max_iter=20000)
        return RidgeCV(alphas=RIDGE_ALPHAS, cv=cv)

    def fit(self, df):
        validate_field(df)
        df = df.reset_index(drop=True)
        n = df.groupby(["season", "round"])["driver_id"].transform("size")
        cv = forward_race_folds(df, self.folds)
        self.model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                   StandardScaler(), self._estimator(cv))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.model.fit(self._matrix(df, n), df["finish_position"].to_numpy() / n.to_numpy())
        return self

    @property
    def alpha(self) -> float:
        return float(self.model[-1].alpha_)

    @property
    def l1_ratio(self) -> float | None:
        return float(self.model[-1].l1_ratio_) if self.penalty == "elasticnet" else None

    def coefficients(self) -> pd.Series:
        """Standardised coefficients by input name (missing-value flags included)."""
        names = list(self.model[0].get_feature_names_out(self.feature_cols))
        return pd.Series(self.model[-1].coef_, index=[str(n) for n in names])

    def predict(self, df):
        return rank_scores(df, self.model.predict(self._matrix(df)))


def ridge_coefficients(model: FormRidge) -> pd.Series:
    names = list(model.model[0].get_feature_names_out(model.feature_cols))
    return pd.Series(model.model[-1].coef_, index=[str(n) for n in names])


__all__ = ["FEATURES", "FormLinear", "PENALTIES", "forward_race_folds", "ridge_coefficients"]
