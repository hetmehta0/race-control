"""Probabilistic contracts independent of any selected race's actual result."""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src.models.probabilistic import ProbabilisticRaceModel


def history(races=16, size=10, *, all_dnf=None):
    rows = []
    for rnd in range(1, races + 1):
        retired = {size - 1} if rnd % 3 == 0 else set()
        if all_dnf is not None:
            retired = set(range(size)) if all_dnf else set()
        order = list(range(size))
        if rnd % 2:
            order[0], order[1] = order[1], order[0]
        order = [i for i in order if i not in retired] + list(retired)
        for i in range(size):
            start = datetime(2023, 1, 1, 12, tzinfo=timezone.utc) + timedelta(days=rnd * 7)
            rows.append(dict(season=2023, round=rnd, driver_id=f"driver{i}", team_key=f"team{i // 2}",
                             grid_position=i + 1, finish_position=order.index(i) + 1, is_dnf=i in retired,
                             race_start=start, result_available_at=start + timedelta(hours=4),
                             prediction_cutoff=start - timedelta(hours=1), qualifying_pace_percent=i / 8))
    return pd.DataFrame(rows)


def entries(size=10):
    return pd.DataFrame(dict(season=[2024] * size, round=[1] * size,
                             driver_id=[f"driver{i}" for i in range(size)],
                             team_key=[f"team{i // 2}" for i in range(size)],
                             grid_position=np.arange(1, size + 1), qualifying_pace_percent=np.arange(size) / 8,
                             race_start=["2024-01-01T12:00Z"] * size,
                             prediction_cutoff=["2024-01-01T11:00Z"] * size))


def test_full_field_probabilities_are_coherent_and_seeded():
    model = ProbabilisticRaceModel(simulations=2000, seed=100).fit(history())
    weather = {"dry": .5, "mixed": .3, "wet": .2, "source": "manual sensitivity"}
    prediction = model.predict(entries(), weather=weather)
    pd.testing.assert_frame_equal(prediction, model.predict(entries().sample(frac=1, random_state=20), weather=weather))
    assert prediction.win_probability.sum() == pytest.approx(1)
    assert prediction.podium_probability.sum() == pytest.approx(3)
    assert prediction.expected_finish.sum() == pytest.approx(55)
    assert prediction.prediction_order.eq('likelihood').all()
    assert prediction.sort_values('mean_predicted_position').expected_finish.is_monotonic_increasing
    assert set(prediction.predicted_position) == set(range(1, 11))
    assert set(prediction.grid_benchmark_position) == set(range(1, 11))
    for column in ["win_probability", "podium_probability", "predicted_dnf_prob"]:
        assert prediction[column].between(0, 1).all()
    assert (prediction.podium_probability >= prediction.win_probability).all()
    assert prediction.finish_p10.between(1, 10).all()
    assert prediction.finish_p90.between(1, 10).all()
    assert (prediction.finish_p10 <= prediction.finish_p90).all()
    assert (prediction.finish_p90 > prediction.finish_p10).any()
    for output, suffix in [("expected_finish", "expected_finish"), ("predicted_dnf_prob", "dnf_probability"),
                           ("win_probability", "win_probability"), ("podium_probability", "podium_probability")]:
        expected = sum(weather[scenario] * prediction[f"{scenario}_{suffix}"] for scenario in ("dry", "mixed", "wet"))
        np.testing.assert_allclose(prediction[output], expected)
    assert model.metadata["dispersion_samples"] > 0
    json.dumps(model.metadata, allow_nan=False)


def test_weather_stress_changes_retirement_risk_without_inventing_rain_skill():
    model = ProbabilisticRaceModel(simulations=3000).fit(history())
    dry = model.predict(entries(), weather={"dry": 1})
    wet = model.predict(entries(), weather={"wet": 1})
    dry, wet = dry.set_index("driver_id"), wet.set_index("driver_id")
    assert (wet.predicted_dnf_prob >= dry.predicted_dnf_prob).all()
    assert wet.predicted_dnf_prob.mean() > dry.predicted_dnf_prob.mean()
    assert wet.expected_finish.iloc[0] != dry.expected_finish.iloc[0]
    assert any("pooled historical" in item for item in model.metadata["assumptions"])
    assert any("not learned rain skill" in item for item in model.metadata["assumptions"])


def test_future_target_results_weather_and_form_cannot_change_prediction():
    model = ProbabilisticRaceModel(simulations=500).fit(history())
    observed = model.predict(entries()).set_index("driver_id")
    poisoned = entries().assign(finish_position=1, is_dnf=True, classified_rank=1, points=1000,
                                rainfall=True, track_temp=99, wet_session=1,
                                driver_rolling_finish_avg=1, driver_rolling_dnf_rate=1,
                                team_rolling_finish_avg=1, team_rolling_dnf_rate=1)
    changed = model.predict(poisoned).set_index("driver_id")
    for col in ("predicted_position", "expected_finish", "finish_p10", "finish_p90",
                "win_probability", "podium_probability", "predicted_dnf_prob"):
        pd.testing.assert_series_equal(observed[col], changed[col])


def test_prior_form_excludes_positions_gained_only_through_retirements():
    data = history(2, size=6)
    # Qualifying P1 retires and everyone behind it gains one official place,
    # but nobody changes order among the five surviving drivers.
    data["is_dnf"] = data.grid_position.eq(1)
    data["finish_position"] = np.where(data.grid_position.eq(1), 6, data.grid_position - 1)
    model = ProbabilisticRaceModel(simulations=300).fit(data)
    assert model.history.loc[model.history._dnf.eq(0), "_finisher_gain"].abs().max() == 0
    assert model.history.loc[model.history._dnf.eq(1), "_finisher_gain"].isna().all()
    assert model.metadata["finisher_pace_samples"] == 10


@pytest.mark.parametrize("all_dnf", [False, True])
def test_sparse_one_class_history_has_nonzero_pooled_risk_and_unknown_fallback(all_dnf):
    model = ProbabilisticRaceModel(simulations=1000).fit(history(1, size=5, all_dnf=all_dnf))
    target = entries(7).assign(driver_id=[f"rookie{i}" for i in range(7)], team_key=None, grid_position=np.nan)
    prediction = model.predict(target)
    assert len(prediction) == 7
    assert np.isfinite(prediction.expected_finish).all()
    assert prediction.predicted_dnf_prob.between(0, 1, inclusive="neither").all()
    assert model.metadata["unknown_driver_history_count"] == 7
    assert model.metadata["unknown_qualifying_count"] == 7
    assert "insufficient" in model.metadata["dispersion_method"]
    assert prediction.win_probability.sum() == pytest.approx(1)
    assert prediction.podium_probability.sum() == pytest.approx(3)
    assert prediction.driver_reliability_effective_samples.eq(0).all()
    assert prediction.team_reliability_effective_samples.eq(0).all()


@pytest.mark.parametrize("size", [1, 2, 22])
def test_variable_field_size_including_one_driver(size):
    prediction = ProbabilisticRaceModel(simulations=300).fit(history()).predict(entries(size))
    assert len(prediction) == size
    assert prediction.expected_finish.sum() == pytest.approx(size * (size + 1) / 2)
    assert prediction.win_probability.sum() == pytest.approx(1)
    assert prediction.podium_probability.sum() == pytest.approx(min(3, size))


def test_future_or_unpublished_training_results_fail_explicitly():
    data = history()
    model = ProbabilisticRaceModel(simulations=300).fit(data)
    with pytest.raises(ValueError, match="unavailable before"):
        model.predict(entries().assign(prediction_cutoff="2023-01-01T00:00Z"))
    data.loc[data["round"].eq(16), "result_available_at"] = pd.Timestamp("2025-01-01T00:00Z")
    with pytest.raises(ValueError, match="unavailable before"):
        ProbabilisticRaceModel(simulations=300).fit(data).predict(entries())


@pytest.mark.parametrize("weather", [{"dry": .5}, {"dry": -1, "wet": 2}, {"wet": float("nan")}, {"dry": "rain"}])
def test_invalid_weather_is_rejected(weather):
    with pytest.raises(ValueError, match="Weather"):
        ProbabilisticRaceModel(simulations=100).fit(history(2)).predict(entries(), weather=weather)


def test_unknown_reliability_is_not_treated_as_observed_finishing():
    data = history(2).assign(is_dnf=np.nan)
    model = ProbabilisticRaceModel(simulations=300).fit(data)
    prediction = model.predict(entries())
    assert model.metadata["reliability_samples"] == 0
    assert model.metadata["finisher_pace_samples"] == 0
    assert prediction.predicted_dnf_prob.gt(0).all()


def test_disqualified_results_are_censored_from_pace_and_reliability():
    data = history(2)
    data["is_dsq"] = data.driver_id.eq("driver0")
    model = ProbabilisticRaceModel(simulations=300).fit(data)
    assert model.history.loc[model.history._censored_dsq, "_finisher_gain"].isna().all()
    assert model.history.loc[model.history._censored_dsq, "_dnf"].isna().all()
    assert model.metadata["reliability_censored_dsq_samples"] == 2
    assert model.metadata["reliability_samples"] == 18
    assert model.metadata["finisher_pace_samples"] == 18
    assert model.predict(entries()).set_index("driver_id").loc["driver0", "driver_reliability_effective_samples"] == 0


@pytest.mark.parametrize("status", ["Lapped", "+1 Lap", "+2 Laps", "Finished"])
def test_stale_finished_as_dnf_source_labels_fail_explicitly(status):
    data = history(2).assign(finish_status="Finished")
    data.loc[0, ["is_dnf", "finish_status"]] = [True, status]
    with pytest.raises(ValueError, match="incorrectly labeled DNF"):
        ProbabilisticRaceModel(simulations=300).fit(data)


def test_fit_and_input_validation():
    with pytest.raises(ValueError, match="Fit"):
        ProbabilisticRaceModel().predict(entries())
    with pytest.raises(ValueError, match="simulations"):
        ProbabilisticRaceModel(simulations=0)
    with pytest.raises(ValueError, match="seed"):
        ProbabilisticRaceModel(seed=-1)
    with pytest.raises(ValueError, match="finite official"):
        ProbabilisticRaceModel().fit(history().assign(finish_position=np.nan))


@pytest.mark.parametrize('column', ['race_start', 'prediction_cutoff'])
@pytest.mark.parametrize('value', [None, '2024-01-02T12:00:00Z'])
def test_every_entrant_requires_consistent_prediction_time(column, value):
    model = ProbabilisticRaceModel(simulations=100).fit(history(2))
    target = entries()
    target.loc[1, column] = value
    with pytest.raises(ValueError, match='consistent'):
        model.predict(target)


def test_missing_qualifying_pace_uses_prior_median_not_pole_gap():
    model = ProbabilisticRaceModel(simulations=100).fit(history(4))
    target = entries()
    target.loc[0, 'qualifying_pace_percent'] = np.nan
    matrix = model._matrix(target, model.history)
    assert matrix[0, 3] == pytest.approx(model.history.qualifying_pace_percent.median())
    assert matrix[0, 3] > 0
    assert pd.isna(target.loc[0, 'qualifying_pace_percent'])


def test_starting_grid_affects_simulation_while_qualifying_remains_benchmark():
    model = ProbabilisticRaceModel(simulations=2000, seed=7).fit(history(4))
    target = entries()
    original = model.predict(target).set_index('driver_id')
    target['qualifying_position'] = target.grid_position
    target['grid_position'] = [10, *range(1, 10)]
    result = model.predict(target).set_index('driver_id')
    assert result.loc['driver0', 'grid_position'] == 10
    assert result.loc['driver0', 'grid_benchmark_position'] == 1
    assert result.loc['driver0', 'expected_finish'] > original.loc['driver0', 'expected_finish']
    pd.testing.assert_series_equal(result.qualifying_pace_percent.sort_index(), original.qualifying_pace_percent.sort_index())
    pd.testing.assert_series_equal(result.predicted_dnf_prob.sort_index(), original.predicted_dnf_prob.sort_index())


def test_future_starting_grid_cannot_enter_direct_model_prediction():
    model = ProbabilisticRaceModel(simulations=100).fit(history(4))
    target = entries().assign(grid_available_at='2024-01-01T11:01:00Z')
    with pytest.raises(ValueError, match='Starting grid was not available'):
        model.predict(target)


def test_car_reliability_uses_observed_team_results_not_team_name_penalty():
    data=history(16,size=10)
    data['is_dnf']=data.driver_id.isin(['driver8','driver9'])
    data['finish_position']=data.grid_position
    target=entries().assign(season=2023,round=99)
    model=ProbabilisticRaceModel(simulations=2000).fit(data)
    result=model.predict(target).set_index('driver_id')
    assert result.loc['driver8','predicted_dnf_prob'] > result.loc['driver0','predicted_dnf_prob']
    assert result.loc['driver8','team_season_dnfs']==32
    assert result.loc['driver8','team_season_starts']==32
    aliases={'team4':'cadillac','team3':'aston_martin'}
    data['team_key']=data.team_key.replace(aliases)
    target['team_key']=target.team_key.replace(aliases)
    renamed=ProbabilisticRaceModel(simulations=2000).fit(data).predict(target).set_index('driver_id')
    # Team-code renaming can reorder shared random draws; compare the fitted
    # risk estimate, which must remain identical, rather than random noise.
    pd.testing.assert_series_equal(result.team_reference_dnf_probability.sort_index(),renamed.team_reference_dnf_probability.sort_index())
