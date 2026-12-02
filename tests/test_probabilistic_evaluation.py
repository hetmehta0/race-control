"""Probability diagnostics must score the right race without future labels."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.evaluation.forecast import (
    calibration_bins, prepare_race_comparison, run_forecast_backtest,
)


def forecast():
    return pd.DataFrame({
        "season": [2024] * 4, "round": [3] * 4,
        "race_start": ["2024-03-01T15:00:00Z"] * 4,
        "driver_id": ["a", "b", "c", "d"],
        "predicted_position": [2, 1, 3, 4],
        "grid_benchmark_position": [1, 2, 3, 4],
        "expected_finish": [2.2, 1.5, 2.8, 3.5],
        "finish_p10": [1, 1, 2, 3], "finish_p90": [3, 3, 4, 4],
        "win_probability": [.2, .6, .15, .05],
        "podium_probability": [.85, .95, .8, .4],
        "predicted_dnf_prob": [.1, .05, .2, .3],
        "dnf_baseline_probability": [.15] * 4,
        "forecast_kind": ["saved_pre_race"] * 4,
    })


def actual():
    results = forecast()[["season", "round", "race_start", "driver_id"]].copy()
    results["finish_position"] = [2, 1, 4, 3]
    results["is_dnf"] = [False, False, True, False]
    return results


def history():
    rows = []
    # Round 2 took place after round 3; numeric ordering must not govern folds.
    for offset, rnd in enumerate((1, 3, 2, 4)):
        start = pd.Timestamp("2024-01-01T15:00:00Z") + pd.Timedelta(offset * 7, unit="D")
        for i, driver in enumerate("abcd"):
            rows.append({
                "season": 2024, "round": rnd, "driver_id": driver,
                "team": "team" + str(i // 2), "circuit_id": "test",
                "race_start": start, "prediction_cutoff": start - pd.Timedelta(1, unit="h"),
                "available_at": start - pd.Timedelta(1, unit="D"),
                "result_available_at": start + pd.Timedelta(4, unit="h"),
                "finish_position": i + 1, "grid_position": i + 1,
                "is_dnf": i == 3, "is_classified": i != 3,
                "finish_status": "Retired" if i == 3 else "Lapped" if i == 2 else "Finished",
                "rainfall": True, "air_temp": 30.,
            })
    return pd.DataFrame(rows)


def test_comparison_scores_identity_join_probabilities_and_grid():
    pred, observed = forecast(), actual().sample(frac=1, random_state=1)
    original = pred.copy(deep=True)
    rows, scores = prepare_race_comparison(pred, observed)
    assert scores["status"] == "complete"
    assert scores["forecast_kind"] == "saved_pre_race"
    assert scores["mae"] == .5
    assert scores["grid_mae"] == 1
    assert scores["expected_finish_mae"] == pytest.approx(.6)
    assert scores["winner_brier"] == pytest.approx(.2**2 + .4**2 + .15**2 + .05**2)
    assert scores["winner_log_loss"] == pytest.approx(-np.log(.6))
    assert scores["dnf_brier"] == pytest.approx((.1**2 + .05**2 + .8**2 + .3**2) / 4)
    assert scores["coverage_80"] == 1
    assert rows.set_index("driver_id").loc["a", "prediction_error"] == 0
    pd.testing.assert_frame_equal(pred, original)


def test_missing_results_do_not_read_labels_carried_by_forecast():
    pred = forecast()
    pred["finish_position"] = [1, 2, 3, 4]
    pred["is_dnf"] = False
    rows, scores = prepare_race_comparison(pred)
    assert scores["status"] == "awaiting_results"
    assert scores["mae"] is None
    assert rows.actual_position.isna().all()
    assert "finish_position" not in rows
    assert rows.prediction_error.isna().all()


def test_partial_classification_shows_unknown_but_does_not_score():
    observed = actual()
    observed.loc[1, "finish_position"] = np.nan
    rows, scores = prepare_race_comparison(forecast(), observed)
    assert scores["status"] == "incomplete_results"
    assert scores["mae"] is None
    assert rows.actual_position.isna().sum() == 1


@pytest.mark.parametrize("problem", ["field", "date", "missing_date", "duplicate", "invalid_position"])
def test_comparison_rejects_wrong_race_or_inconsistent_fields(problem):
    observed = actual()
    if problem == "field":
        observed = observed.iloc[:-1]
    elif problem == "date":
        observed["race_start"] = "2024-03-02T15:00:00Z"
    elif problem == "missing_date":
        observed = observed.drop(columns="race_start")
    elif problem == "duplicate":
        observed.loc[0, "driver_id"] = "b"
    elif problem == "invalid_position":
        observed.loc[0, "finish_position"] = 0
    with pytest.raises(ValueError):
        prepare_race_comparison(forecast(), observed)


@pytest.mark.parametrize("column,values", [
    ("win_probability", [.4] * 4),
    ("podium_probability", [.1] * 4),
    ("predicted_dnf_prob", [-.1, .2, .3, .4]),
    ("finish_p10", [4] * 4),
    ("predicted_position", [1, 1, 3, 4]),
])
def test_invalid_forecasts_cannot_receive_misleading_scores(column, values):
    pred = forecast()
    pred[column] = values
    with pytest.raises(ValueError):
        prepare_race_comparison(pred, actual())


def test_calibration_zero_and_one_endpoints_and_empty_bins():
    bins = calibration_bins(np.array([0, .05, 1]), np.array([0, 1, 1]))
    assert bins[0]["count"] == 2
    assert bins[0]["observed_frequency"] == .5
    assert bins[-1]["count"] == 1
    assert bins[2]["mean_probability"] is None


@pytest.fixture
def recording_model(monkeypatch):
    calls = []

    class RecordingModel:
        def __init__(self, simulations, seed):
            self.simulations, self.seed = simulations, seed

        def fit(self, train):
            self.train = train.copy()
            return self

        def predict(self, test, weather):
            calls.append((self.train, test.copy(), weather.copy()))
            out = test.copy()
            n = len(out)
            out["predicted_position"] = out.grid_position
            out["grid_benchmark_position"] = out.grid_position
            out["expected_finish"] = out.grid_position.astype(float)
            out["win_probability"] = 1 / n
            out["podium_probability"] = min(3, n) / n
            out["predicted_dnf_prob"] = .25
            out["finish_p10"], out["finish_p90"] = 1, n
            return out

    monkeypatch.setitem(sys.modules, "src.models.probabilistic", SimpleNamespace(ProbabilisticRaceModel=RecordingModel))
    return calls


def test_walk_forward_uses_cutoffs_and_never_exposes_actual_labels_or_weather(recording_model):
    metrics, predictions, report = run_forecast_backtest(history(), last_races=2, min_train_races=1, simulations=100)
    assert metrics["round"].tolist() == [2, 4]
    assert len(recording_model) == 2
    first_train, inputs, weather = recording_model[0]
    assert set(first_train["round"]) == {1, 3}
    assert not {"finish_position", "is_dnf", "result_available_at", "rainfall", "air_temp"} & set(inputs)
    assert weather == {"dry": 1., "mixed": 0., "wet": 0., "source": "historical_reference_no_archived_forecast"}
    assert inputs.driver_prior_race_count.eq(2).all()
    assert predictions.forecast_kind.eq("retrospective_walk_forward").all()
    assert report["evaluation_races"] == 2
    assert len(report["folds"]) == 2
    assert report["metrics"]["mae"] == 0
    assert sum(row["count"] for row in report["calibration"]["dnf"]) == 8
    assert metrics.dnf_baseline_brier.notna().all()


def test_late_race_results_withheld_from_entire_training_field(recording_model):
    data = history()
    # Publication of one driver's result happens after the round-2 cutoff.
    data.loc[(data["round"] == 3) & (data.driver_id == "a"), "result_available_at"] = "2024-01-16T15:00:00Z"
    run_forecast_backtest(data, min_train_races=1, last_races=2)
    train, inputs, _ = recording_model[0]
    assert set(train["round"]) == {1}
    assert inputs.driver_prior_race_count.eq(1).all()


def test_future_results_do_not_change_earlier_forecasts_or_features(recording_model):
    data = history()
    run_forecast_backtest(data, min_train_races=1)
    first_inputs = recording_model[0][1].copy()
    recording_model.clear()
    data.loc[data["round"] == 4, "finish_position"] = [4, 3, 2, 1]
    data.loc[data["round"] == 4, "is_dnf"] = False
    run_forecast_backtest(data, min_train_races=1)
    pd.testing.assert_frame_equal(first_inputs, recording_model[0][1])


def test_unavailable_qualifying_and_insufficient_history_fail(recording_model):
    data = history()
    with pytest.raises(ValueError, match="No eligible races"):
        run_forecast_backtest(data, min_train_races=10)
    data.loc[0, "available_at"] = data.loc[0, "race_start"]
    with pytest.raises(ValueError, match="not available"):
        run_forecast_backtest(data, min_train_races=1)


def test_stale_lapped_as_dnf_artifact_rejected(recording_model):
    data = history()
    assert data.loc[data.finish_status == "Lapped", "is_dnf"].eq(False).all()
    data.loc[data.finish_status == "Lapped", "is_dnf"] = True
    with pytest.raises(ValueError, match="lapped drivers marked DNF"):
        run_forecast_backtest(data, min_train_races=1)


def test_one_unknown_cutoff_cannot_bypass_whole_race_guard(recording_model):
    data = history()
    data.loc[0, "prediction_cutoff"] = pd.NaT
    with pytest.raises(ValueError, match="Timestamp"):
        run_forecast_backtest(data, min_train_races=1)


def test_real_model_evaluation_is_reproducible_and_serializable():
    import json
    first = run_forecast_backtest(history(), last_races=1, min_train_races=1, simulations=100)
    second = run_forecast_backtest(history(), last_races=1, min_train_races=1, simulations=100)
    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])
    assert first[2] == second[2]
    assert first[2]["folds"][0]["model_metadata"]["seed"] == 42
    json.dumps(first[2], allow_nan=False)
