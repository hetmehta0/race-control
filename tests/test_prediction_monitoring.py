"""Dated monitoring may alter later forecasts, never historical selection."""
from copy import deepcopy

import pandas as pd
import pytest

from src.evaluation.backtest import monitoring_guards, prediction_model
from src.pipeline.contracts import PREDICTION_SCHEMA_VERSION


def assessment_predictions(races=14, selected="form_ridge", worse=True):
    rows = []
    for index in range(races):
        start = pd.Timestamp("2026-01-04T15:00:00Z") + pd.Timedelta(index * 7, unit="d")
        for model in ("grid_baseline", "existing_two_stage", selected):
            for position, driver in enumerate(("a", "b", "c", "d"), 1):
                prediction = 5 - position if model == selected and worse else position
                rows.append(dict(season=2026, round=index + 1, driver_id=driver,
                                 race_start=start, result_available_at=start + pd.Timedelta(1, unit="d"),
                                 phase="evaluation", model=model,
                                 finish_position=position, predicted_position=prediction))
    return pd.DataFrame(rows)


def report_with_guards(guards):
    return {"prediction_schema": PREDICTION_SCHEMA_VERSION,
            "selected_model": "form_ridge",
            "selection_available_at": "2024-12-09T15:00:00Z",
            "selection_race_start": "2024-12-08T15:00:00Z",
            "monitoring_guards": guards}


def future_target(guard):
    start = pd.Timestamp(guard["last_race_start"]) + pd.Timedelta(7, unit="d")
    return dict(season=2026, round=15, race_start=start, prediction_cutoff=start - pd.Timedelta(1, unit="h"))


def guard():
    return monitoring_guards(assessment_predictions(), "form_ridge")[0]


def test_guard_refuses_to_use_assessment_before_every_outcome_is_available():
    evidence = guard()
    report = report_with_guards([evidence])
    target = future_target(evidence)
    target["prediction_cutoff"] = pd.Timestamp(evidence["available_at"]) - pd.Timedelta(1, unit="s")
    assert prediction_model(report, target)[0] == "form_ridge"
    target["prediction_cutoff"] = pd.Timestamp(evidence["available_at"])
    assert prediction_model(report, target)[0] == "grid_baseline"


def test_guard_applies_only_to_same_season_and_assessed_model():
    evidence = guard()
    target = future_target(evidence)
    target["season"] = 2027
    assert prediction_model(report_with_guards([evidence]), target)[0] == "form_ridge"
    target["season"] = 2026
    evidence["assessed_model"] = "regularized_finish"
    assert prediction_model(report_with_guards([evidence]), target)[0] == "form_ridge"


@pytest.mark.parametrize("change", ["too_few", "small_difference", "interval_crosses_zero", "no_guards"])
def test_no_sufficient_positive_evidence_preserves_frozen_model(change):
    evidence = guard()
    target = future_target(evidence)
    if change == "too_few":
        evidence["races"] = 9
    elif change == "small_difference":
        evidence["comparison"]["mean_mae_delta"] = .1
    elif change == "interval_crosses_zero":
        evidence["comparison"]["mae_delta_interval_95"] = [-.1, .5]
    report = report_with_guards([] if change == "no_guards" else [evidence])
    assert prediction_model(report, target)[0] == "form_ridge"


def test_guard_cannot_reselect_same_or_earlier_assessment_race():
    evidence = guard()
    target = future_target(evidence)
    evidence["last_race_start"] = target["race_start"].isoformat()
    assert prediction_model(report_with_guards([evidence]), target)[0] == "form_ridge"
    evidence["last_race_start"] = (target["race_start"] + pd.Timedelta(1, unit="d")).isoformat()
    assert prediction_model(report_with_guards([evidence]), target)[0] == "form_ridge"


def test_guard_build_uses_latest_whole_field_publication_in_all_assessment_races():
    predictions = assessment_predictions()
    selected = predictions.model == "form_ridge"
    # Even a delayed non-leading driver in an early race postpones the guard.
    late = pd.Timestamp("2026-05-01T19:00:00Z")
    predictions.loc[selected & (predictions["round"] == 1) & (predictions.driver_id == "d"), "result_available_at"] = late
    evidence = monitoring_guards(predictions, "form_ridge")[0]
    assert evidence["available_at"] == late.isoformat()
    assert evidence["races"] == 14
    assert evidence["last_race_start"] == predictions.race_start.max().isoformat()
    predictions.loc[selected & (predictions["round"] == 2) & (predictions.driver_id == "b"), "result_available_at"] = pd.NaT
    assert monitoring_guards(predictions, "form_ridge") == []


def test_guard_builder_ignores_calibration_and_insufficient_or_nonworse_assessments():
    assert monitoring_guards(assessment_predictions(races=9), "form_ridge") == []
    assert monitoring_guards(assessment_predictions(worse=False), "form_ridge") == []
    assert monitoring_guards(assessment_predictions().assign(phase="calibration"), "form_ridge") == []
    assert monitoring_guards(assessment_predictions(), "grid_baseline") == []


def test_monitoring_preserves_frozen_report_and_historical_prediction_scores():
    predictions = assessment_predictions()
    unchanged = predictions.copy(deep=True)
    evidence = monitoring_guards(predictions, "form_ridge")
    report = report_with_guards(evidence)
    original = deepcopy(report)
    assert prediction_model(report, future_target(evidence[0]))[0] == "grid_baseline"
    assert report == original and report["selected_model"] == "form_ridge"
    pd.testing.assert_frame_equal(predictions, unchanged)


def test_guard_does_not_override_missing_or_incompatible_calibration_provenance():
    evidence = guard()
    target = future_target(evidence)
    assert prediction_model(None, target)[0] == "grid_baseline"
    report = report_with_guards([evidence])
    report["prediction_schema"] = PREDICTION_SCHEMA_VERSION - 1
    assert prediction_model(report, target)[1].startswith("No compatible calibration evidence")
