"""Prediction validity checks independent of benchmark outcome scores."""
import numpy as np
import pandas as pd
import pytest

from src.models.finish_regressor import RegularizedFinish
from src.evaluation.backtest import MODELS, choose_model, paired_evaluation_comparisons
from src.evaluation.validation import check_leakage, walk_forward_splits


def frame():
    rows = []
    for rnd in range(1, 16):
        for pos in range(1, 11):
            rows.append(dict(season=2023, round=rnd, driver_id=str(pos), grid_position=pos,
                             finish_position=pos, q1_gap_percent=(pos - 1) * .2,
                             driver_rolling_finish_avg=pos + .2, is_dnf=False))
    return pd.DataFrame(rows)


def test_finish_model_uses_fixed_training_rounds_and_never_test_outcomes():
    data = frame()
    model = RegularizedFinish().fit(data[data["round"] < 15])
    test = data[data["round"] == 15].copy()
    expected = model.predict(test).set_index("driver_id").predicted_position.sort_index()
    changed = model.predict(test.assign(finish_position=999, is_dnf=True, points=1000)).set_index("driver_id").predicted_position.sort_index()
    pd.testing.assert_series_equal(expected, changed)
    assert model.model.early_stopping is False
    assert model.model.n_iter_ == 150
    assert sorted(expected) == list(range(1, 11))


def test_finish_model_handles_unknown_inference_features_and_variable_fields():
    model = RegularizedFinish().fit(frame())
    test = pd.DataFrame({"season": [2024] * 7, "round": [1] * 7, "driver_id": list("abcdefg")})
    prediction = model.predict(test)
    assert set(prediction.driver_id) == set(test.driver_id)
    assert sorted(prediction.predicted_position) == list(range(1, 8))


def test_finish_model_invalid_training_target_fails_explicitly():
    with pytest.raises(ValueError, match="Official finite"):
        RegularizedFinish().fit(frame().assign(finish_position=np.nan))


def test_model_selection_uses_paired_complete_calibration_races():
    metrics = pd.DataFrame([dict(season=2023, round=rnd, model=model, mae=4 if model != "regularized_finish" else 3,
                                 spearman_rho=.5 if model != "regularized_finish" else .7)
                            for rnd in range(1, 21) for model in MODELS])
    chosen, evidence = choose_model(metrics)
    assert chosen == "regularized_finish"
    assert evidence[chosen]["credible_on_calibration"]
    with pytest.raises(ValueError, match="same calibration races"):
        choose_model(metrics.iloc[1:])
    chosen, _ = choose_model(metrics[metrics["round"] < 5])
    assert chosen == "grid_baseline"  # insufficient evidence cannot promote a model


def test_walk_forward_obeys_postponed_race_start_not_round_number():
    d = pd.DataFrame({"season": [2026] * 3, "round": [1, 2, 3],
                      "race_start": pd.to_datetime(["2026-04-01T00:00Z", "2026-01-01T00:00Z", "2026-02-01T00:00Z"], utc=True)})
    train, val = next(walk_forward_splits(d, min_train_races=2, val_window=1))
    assert set(train["round"]) == {2, 3}
    assert list(val["round"]) == [1]
    assert check_leakage(train, val) == []


def test_paired_block_bootstrap_uses_dates_after_round_rescheduling():
    rows = []
    for rnd in range(1, 21):
        for model in MODELS:
            rows.append(dict(season=2023, round=rnd,
                             race_start=pd.Timestamp("2023-01-01", tz="UTC") + pd.Timedelta(days=7 * rnd),
                             model=model, mae=4 + (0 if model == "grid_baseline" else (rnd % 7 - 4) / 10),
                             spearman_rho=.6))
    metrics = pd.DataFrame(rows)
    expected = choose_model(metrics)
    # A postponed calendar can assign arbitrary round numbers to the same dates.
    permutation = np.random.default_rng(72).permutation(np.arange(1, 21))
    changed = metrics.assign(round=metrics["round"].map(dict(enumerate(permutation, 1))))
    assert choose_model(changed.sample(frac=1, random_state=13)) == expected


def test_holdout_comparison_is_paired_and_reproducible():
    metrics = pd.DataFrame([dict(season=2024, round=rnd, model=name, mae=rnd / 10 + offset)
                            for rnd in range(1, 13)
                            for name, offset in [("grid_baseline", 1), ("existing_two_stage", 2), ("regularized_finish", .5)]])
    evidence = paired_evaluation_comparisons(metrics, "regularized_finish")
    assert evidence == paired_evaluation_comparisons(metrics, "regularized_finish")
    assert evidence["grid_baseline"]["mean_mae_delta"] == pytest.approx(-.5)
    assert evidence["grid_baseline"]["mae_delta_interval_95"] == pytest.approx([-.5, -.5])
    assert evidence["existing_two_stage"]["races"] == 12
