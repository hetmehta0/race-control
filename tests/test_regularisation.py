"""L1 / Elastic Net experiment: no look-ahead in tuning, real sparsity, field preserved."""
import numpy as np
import pandas as pd
import pytest

from src.models.regularised import FormLinear, forward_race_folds
from src.models.simple import FEATURES, FormRidge

SIGNAL = ["grid_position", "driver_rolling_finish_avg"]


def synthetic(races=36, drivers=12, seed=0):
    """Finish order driven by grid + form; every other input is pure noise."""
    rng = np.random.default_rng(seed)
    skill = rng.normal(size=drivers)
    rows = []
    start = pd.Timestamp("2024-03-01T15:00:00Z")
    for race in range(races):
        grid = rng.permutation(drivers) + 1
        latent = 0.6 * grid / drivers + 0.4 * (skill - skill.min()) / np.ptp(skill) + rng.normal(0, .08, drivers)
        finish = latent.argsort().argsort() + 1
        for d in range(drivers):
            row = {"season": 2024 + race // 18, "round": race % 18 + 1, "driver_id": f"d{d}",
                   "race_start": start + pd.Timedelta(days=14 * race),
                   "finish_position": int(finish[d]), "grid_position": float(grid[d]),
                   "driver_rolling_finish_avg": float(1 + (skill[d] - skill.min()) / np.ptp(skill) * (drivers - 1))}
            for feature in FEATURES:
                row.setdefault(feature, float(rng.normal()))
            rows.append(row)
    return pd.DataFrame(rows)


def test_inner_folds_only_ever_look_forward_over_whole_races():
    df = synthetic(races=20)
    race_of = df.season * 100 + df["round"]
    folds = forward_race_folds(df, folds=4)
    assert len(folds) == 4
    for train, test in folds:
        assert race_of.iloc[train].max() < race_of.iloc[test].min()          # never trains on the future
        assert not set(race_of.iloc[train]) & set(race_of.iloc[test])         # races never split across folds


def test_lasso_switches_off_noise_inputs_but_keeps_the_signal():
    df = synthetic()
    model = FormLinear("l1").fit(df)
    coefs = model.coefficients()
    assert all(abs(coefs[f]) > 1e-6 for f in SIGNAL)
    noise = [f for f in FEATURES if f not in SIGNAL]
    assert sum(abs(coefs[f]) < 1e-10 for f in noise) >= len(noise) - 2     # most noise dropped exactly
    assert (np.abs(FormRidge().fit(df).model[-1].coef_) > 1e-10).all()     # ridge shrinks but never zeroes


@pytest.mark.parametrize("penalty", ["l1", "elasticnet", "l2_cv"])
def test_predictions_keep_the_driver_field_and_rank_it(penalty):
    df = synthetic()
    train, test = df[df.race_start < df.race_start.max()], df[df.race_start == df.race_start.max()]
    pred = FormLinear(penalty).fit(train).predict(test)
    assert set(pred.driver_id) == set(test.driver_id)
    assert sorted(pred.predicted_position) == list(range(1, len(test) + 1))


def test_unknown_penalty_rejected():
    with pytest.raises(ValueError, match="penalty"):
        FormLinear("l3")
