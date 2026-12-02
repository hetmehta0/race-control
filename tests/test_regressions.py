"""Regressions for observed bugs; external services are mocked."""
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pandas as pd
import pytest
import requests

from src.pipeline.contracts import rank_scores, guard_cutoff, validate_field
from src.pipeline.tabularize import build_race_meta, build_quali_driver, build_race_result, build_training_dataset
from src.features.historical import add_historical_features
from src.features.qualifying import add_qualifying_features
from src.ingest.fastf1_loader import load_qualifying, classify_status, _extract_weather
from src.ingest.weather import WeatherClient, VARIABLES
from src.models.two_stage import TwoStagePredictor
from src.models.rank_model import RankModel
from src.models.simple import FormRidge
from src.evaluation.backtest import run_backtest
from src.evaluation.validation import walk_forward_splits


def test_identity_alignment_noncontiguous_index():
    df = pd.DataFrame({"season": [2025]*3, "round": [2]*3, "driver_id": ["c", "a", "b"]}, index=[99, 7, 99])
    ranked = rank_scores(df, [3, 1, 2])
    assert list(ranked.driver_id) == ["a", "b", "c"]
    assert list(ranked.predicted_position) == [1, 2, 3]
    assert ranked.set_index("driver_id").loc["c", "prediction_score"] == 3


def test_ties_and_direction():
    df = pd.DataFrame({"season": [2025]*3, "round": [2]*3, "driver_id": ["c", "a", "b"]})
    assert list(rank_scores(df, [1, 2, 2], higher_is_better=True).driver_id) == ["a", "b", "c"]
    assert list(rank_scores(df.sample(frac=1, random_state=1), [0, 0, 0]).driver_id) == ["a", "b", "c"]


@pytest.mark.parametrize("scores", [[1], [np.nan, 1], [np.inf, 2]])
def test_invalid_scores_rejected(scores):
    df = pd.DataFrame({"season": [2025]*2, "round": [2]*2, "driver_id": ["a", "b"]})
    with pytest.raises(ValueError):
        rank_scores(df, scores)


def test_duplicates_rejected(quali_df, results_df):
    with pytest.raises(ValueError, match="Duplicate"):
        build_race_meta(pd.concat([quali_df, quali_df.iloc[[0]]]))
    with pytest.raises(ValueError, match="Duplicate"):
        build_race_result(pd.concat([results_df, results_df.iloc[[0]]]))


def test_join_retains_driver_missing_qualifying(quali_df, results_df):
    q = quali_df[quali_df.driver_id != "NOR"]
    joined = build_training_dataset(build_quali_driver(q, build_race_meta(q)), build_race_result(results_df))
    assert len(joined) == len(results_df)
    assert joined[joined.driver_id == "NOR"].best_lap_seconds.isna().all()
    assert joined[joined.driver_id == "NOR"].team.notna().all()


def test_joins_are_season_scoped(quali_df, results_df):
    other_q = quali_df.assign(season=2025)
    other_r = results_df.assign(season=2025, finish_position=lambda d: 5-d.finish_position)
    q = pd.concat([quali_df, other_q])
    r = pd.concat([results_df, other_r])
    out = build_training_dataset(build_quali_driver(q, build_race_meta(q)), build_race_result(r))
    assert out[(out.season == 2025) & (out.driver_id == "VER")].finish_position.eq(4).all()
    assert out[(out.season == 2024) & (out.driver_id == "VER")].finish_position.eq(1).all()


def test_upcoming_race_history_and_future_invariance(training_dataset, results_df):
    upcoming = training_dataset[training_dataset["round"] == 2].assign(round=3)
    first = add_historical_features(upcoming, results_df)
    future = results_df[results_df["round"] == 2].assign(round=4, finish_position=99)
    second = add_historical_features(upcoming, pd.concat([results_df, future]))
    assert first.driver_prior_race_count.eq(2).all()
    assert first.driver_rolling_finish_avg.notna().all()
    pd.testing.assert_frame_equal(first, second)


def test_history_excludes_target_and_later_results(training_dataset, results_df):
    a = add_historical_features(training_dataset, results_df)
    altered = results_df.copy()
    altered.loc[altered["round"] == 2, "finish_position"] = 99
    b = add_historical_features(training_dataset, altered)
    pd.testing.assert_frame_equal(a, b)


def test_history_respects_outcome_publication_cutoff(training_dataset, results_df):
    result = results_df.assign(result_available_at="2024-03-01T16:00:00Z")
    target = training_dataset[training_dataset["round"] == 2].assign(prediction_cutoff="2024-03-01T15:00:00Z")
    out = add_historical_features(target, result)
    assert out.driver_prior_race_count.eq(0).all()


def test_circuit_sparse_fallback(training_dataset, results_df):
    out = add_historical_features(training_dataset.assign(circuit_id="new-track"), results_df.assign(circuit_id="old-track"))
    r = out[out["round"] == 2]
    assert r.driver_circuit_race_count.eq(0).all()
    np.testing.assert_equal(r.driver_circuit_finish_avg.to_numpy(), r.driver_rolling_finish_avg.to_numpy())


def test_teammates_aggregated_before_decay(training_dataset, results_df):
    result = results_df.assign(team="same-team")
    target = training_dataset.assign(team="same-team", round=3).drop_duplicates(["season", "round", "driver_id"])
    a = add_historical_features(target, result)
    b = add_historical_features(target, result.sample(frac=1, random_state=4))
    pd.testing.assert_frame_equal(a, b)
    assert a.team_prior_race_count.eq(2).all()


def test_compound_encoding_and_missing_rain(training_dataset):
    out = add_qualifying_features(training_dataset.assign(compound="SOFT", rainfall=np.nan, grid_position=0))
    assert out.compound_code.eq(3).all()
    assert out.wet_session.isna().all()
    assert out.grid_position.isna().all()


@pytest.mark.parametrize("status,position,expected", [
    ("Finished", "1", (False, False, True)),
    ("+1 Lap", "12", (False, False, True)),
    ("+3 Laps", "15", (False, False, True)),
    ("Oil leak", "R", (True, False, False)),
    ("Retired", "17", (True, False, True)),
    ("Disqualified", "D", (False, True, False)),
])
def test_classification_is_not_dnf_inverse(status, position, expected):
    assert classify_status(status, position) == expected


def test_qualifying_position_distinct_phases_and_no_lap_driver(monkeypatch):
    results = pd.DataFrame([
        {"Abbreviation": "AAA", "DriverId": "driver-a", "TeamName": "team", "GridPosition": 0,
         "Position": 2, "Q1": pd.Timedelta(seconds=81), "Q2": pd.Timedelta(seconds=80), "Q3": pd.NaT},
        {"Abbreviation": "BBB", "DriverId": "driver-b", "TeamName": "team", "GridPosition": 0,
         "Position": 1, "Q1": pd.NaT, "Q2": pd.NaT, "Q3": pd.NaT}])
    laps = pd.DataFrame({"Driver": ["AAA"], "LapTime": [pd.Timedelta(seconds=80)], "Compound": ["SOFT"]})
    event = Mock()
    event.get_session_date.return_value = pd.Timestamp("2025-03-02T15:00:00Z")
    event.__getitem__ = Mock(return_value="circuit")
    session = SimpleNamespace(load=Mock(), laps=laps, results=results, event=event, weather_data=pd.DataFrame(),
                              t0_date=pd.Timestamp("2025-03-01T12:00:00Z"),
                              session_status=pd.DataFrame({"Time": [pd.Timedelta(hours=1)]}))
    monkeypatch.setattr("src.ingest.fastf1_loader.fastf1.get_session", lambda *args: session)
    out = load_qualifying(2025, 1).set_index("driver_id")
    assert len(out) == 2
    assert out.loc["driver-a", "grid_position"] == 2
    assert out.loc["driver-a", "q1_best_seconds"] == 81
    assert out.loc["driver-a", "q2_best_seconds"] == 80
    assert pd.isna(out.loc["driver-a", "q3_best_seconds"])
    assert pd.isna(out.loc["driver-b", "best_lap_seconds"])


def test_weather_observation_missing_is_unknown():
    assert pd.isna(_extract_weather(SimpleNamespace(weather_data=pd.DataFrame()))["rainfall"])


def test_cutoff_guard():
    df = pd.DataFrame({"available_at": ["2025-03-02T10:00:00Z"]})
    with pytest.raises(ValueError, match="not available"):
        guard_cutoff(df, "2025-03-02T09:00:00Z", "2025-03-02T15:00:00Z")
    with pytest.raises(ValueError, match="before scheduled"):
        guard_cutoff(df, "2025-03-02T16:00:00Z", "2025-03-02T15:00:00Z")
    assert guard_cutoff(df, "2025-03-02T14:00:00Z", "2025-03-02T15:00:00Z").hour == 14


def test_two_stage_scores_stay_with_driver():
    df = pd.DataFrame({"season": [2025]*3, "round": [2]*3, "driver_id": ["c", "a", "b"]}, index=[9, 4, 2])
    dnf, rank = Mock(), Mock()
    dnf.predict_proba.return_value = np.array([0.8, 0.1, 0.1])
    rank.predict_scores.return_value = np.array([100, 3, 2])
    out = TwoStagePredictor(dnf, rank).predict(df)
    assert list(out.driver_id) == ["a", "b", "c"]
    assert out.set_index("driver_id").loc["c", "rank_score"] == 100
    with pytest.raises(ValueError, match="Duplicate"):
        TwoStagePredictor(dnf, rank).predict(pd.concat([df, df.iloc[[0]]]))


def test_rank_matrix_feature_label_alignment():
    df = pd.DataFrame({"season": [2025, 2024, 2025, 2024], "round": [1]*4,
                       "driver_id": ["b", "a", "a", "b"], "grid_position": [4, 1, 3, 2],
                       "finish_position": [2, 1, 1, 2]})
    x, y, groups = RankModel()._prepare(df, ["grid_position"])
    assert groups == [2, 2]
    assert x[:, 0].tolist() == [1, 2, 3, 4]
    assert y.tolist() == [1, 0, 1, 0]


def _http_weather():
    http = Mock()
    response = http.get.return_value
    response.json.return_value = {"hourly": {"time": ["2025-03-03T15:00"],
        **{v: [None if v == "precipitation_probability" else 7] for v in VARIABLES}}}
    return http


def test_forecast_uses_circuit_and_session_hour_and_cache(tmp_path):
    http = _http_weather()
    client = WeatherClient(tmp_path, http=http)
    a = client.forecast(-37.85, 144.97, "2025-03-03T15:00:00Z", now="2025-03-02T15:00:00Z")
    b = client.forecast(-37.85, 144.97, "2025-03-03T15:00:00Z", now="2025-03-02T15:20:00Z")
    assert a["weather_status"] == b["weather_status"] == "available"
    assert pd.isna(a["forecast_precipitation_probability"])
    assert http.get.call_count == 1
    kwargs = http.get.call_args.kwargs
    assert kwargs["params"]["latitude"] == -37.85
    assert kwargs["params"]["start_date"] == "2025-03-03"
    assert "forecast_days" not in kwargs["params"]  # Mutually exclusive with explicit dates.
    assert kwargs["timeout"] == 8


@pytest.mark.parametrize("failure", [requests.Timeout, requests.ConnectionError, ValueError])
def test_optional_weather_failures_do_not_crash_or_become_dry(tmp_path, failure):
    http = _http_weather()
    http.get.side_effect = failure("failed")
    out = WeatherClient(tmp_path, http).forecast(1, 2, "2025-03-03T15:00:00Z", now="2025-03-02T15:00:00Z")
    assert out["weather_status"] == "unavailable"
    assert pd.isna(out["forecast_precipitation"])


def test_outside_horizon_no_network(tmp_path):
    http = _http_weather()
    out = WeatherClient(tmp_path, http).forecast(1, 2, "2025-04-03T15:00:00Z", now="2025-03-02T15:00:00Z")
    assert out["weather_reason"] == "outside_forecast_horizon"
    http.get.assert_not_called()


def test_late_cached_forecast_never_used_for_earlier_cutoff(tmp_path):
    http = _http_weather()
    client = WeatherClient(tmp_path, http)
    client.forecast(1, 2, "2025-03-03T15:00:00Z", now="2025-03-02T15:00:00Z")
    out = client.forecast(1, 2, "2025-03-03T15:00:00Z", cutoff="2025-03-02T14:00:00Z", now="2025-03-04T15:00:00Z")
    assert out["weather_status"] == "unavailable"
    assert http.get.call_count == 1
    valid = client.forecast(1, 2, "2025-03-03T15:00:00Z", cutoff="2025-03-02T16:00:00Z", now="2025-03-04T15:00:00Z")
    assert valid["weather_status"] == "available"


def chronological_data(n=8):
    rows = []
    for rnd in range(1, n+1):
        start = pd.Timestamp("2025-01-01T15:00:00Z") + pd.Timedelta(days=7*rnd)
        for i, drv in enumerate(["a", "b", "c", "d"]):
            rows.append(dict(season=2025, round=rnd, driver_id=drv, team=str(i//2), circuit_id="track",
                grid_position=i+1, finish_position=i+1, is_dnf=False, is_classified=True,
                available_at=start-pd.Timedelta(days=1), race_start=start,
                prediction_cutoff=start-pd.Timedelta(hours=1), result_available_at=start+pd.Timedelta(hours=4)))
    return pd.DataFrame(rows)


def test_walk_forward_keeps_partial_final_window():
    splits = list(walk_forward_splits(chronological_data(), min_train_races=3, val_window=3))
    assert len(splits) == 2
    assert splits[-1][1]["round"].nunique() == 2


def test_ridge_imputer_trained_only_on_training_data():
    train = add_historical_features(chronological_data(3), chronological_data(3))
    model = FormRidge().fit(train)
    before = model.model[0].statistics_.copy()
    test = train.iloc[:4].assign(grid_position=999, driver_rolling_finish_avg=999)
    out = model.predict(test)
    np.testing.assert_equal(before, model.model[0].statistics_)
    assert sorted(out.predicted_position) == [1, 2, 3, 4]


def test_backtest_never_passes_evaluation_rows_to_fit(monkeypatch):
    import src.evaluation.backtest as module
    from src.models.simple import baseline_prediction
    seen = []
    def fake_predict(name, train, test):
        assert train["round"].max() < test["round"].min()
        assert pd.to_datetime(train.result_available_at, utc=True).max() <= test.prediction_cutoff.iloc[0]
        seen.append((name, test["round"].iloc[0]))
        return baseline_prediction(test, "grid_baseline")
    monkeypatch.setattr(module, "fit_predict", fake_predict)
    metrics, predictions, report = run_backtest(chronological_data(), min_train_races=3, tuning_races=2)
    assert report["calibration_races"] == 2
    assert report["evaluation_races"] == 3
    assert report["selected_model"] == "grid_baseline"
    assert report["date_start"] != report["date_end"]
    assert len(seen) == 5 * len(module.MODELS)
    for (_, _, model), race in predictions.groupby(["season", "round", "model"]):
        assert set(race.driver_id) == {"a", "b", "c", "d"}
        assert sorted(race.predicted_position) == [1, 2, 3, 4]


def test_real_lightgbm_pipeline_small_field():
    data = chronological_data(6)
    train = add_historical_features(data[data["round"] < 6], data)
    test = add_historical_features(data[data["round"] == 6], data)
    predictor = TwoStagePredictor().fit(train)
    out = predictor.predict(test)
    assert set(out.driver_id) == set(test.driver_id)
    assert sorted(out.predicted_position) == [1, 2, 3, 4]
    # Missing inference feature still preserves the fitted matrix schema.
    out2 = predictor.predict(test.drop(columns=["grid_position"]))
    assert len(out2) == len(test)


def test_circuit_lookup_is_race_scoped_and_cached(tmp_path):
    http = Mock()
    http.get.return_value.json.return_value = {"MRData": {"CircuitTable": {"Circuits": [
        {"Location": {"lat": "-37.85", "long": "144.97"}}]}}}
    client = WeatherClient(tmp_path, http)
    assert client.circuit_coordinates(2025, 1) == (-37.85, 144.97)
    assert client.circuit_coordinates(2025, 1) == (-37.85, 144.97)
    assert http.get.call_count == 1
    assert "/2025/1/circuits/" in http.get.call_args.args[0]


def test_circuit_failure_is_optional(tmp_path):
    http = Mock()
    http.get.side_effect = requests.Timeout("failed")
    lat, lon = WeatherClient(tmp_path, http).circuit_coordinates(2025, 1)
    assert np.isnan(lat) and np.isnan(lon)


def test_cached_weather_corruption_and_partial_response(tmp_path):
    http = _http_weather()
    client = WeatherClient(tmp_path, http)
    client.forecast(1, 2, "2025-03-03T15:00:00Z", now="2025-03-02T15:00:00Z")
    for file in tmp_path.glob("*.json"):
        file.write_text("corrupt")
    out = client.forecast(1, 2, "2025-03-03T15:00:00Z", now="2025-03-02T15:20:00Z")
    assert out["weather_status"] == "available"
    assert http.get.call_count == 2


def test_empty_source_never_invents_entries():
    with pytest.raises(ValueError, match="No source entry"):
        validate_field(pd.DataFrame())


def test_partial_cached_weather_object_is_ignored(tmp_path):
    import json
    http = _http_weather()
    client = WeatherClient(tmp_path, http)
    client.forecast(1, 2, "2025-03-03T15:00:00Z", now="2025-03-02T15:00:00Z")
    for file in tmp_path.glob("*.json"):
        file.write_text(json.dumps({"fetched_at": "2025-03-02T15:00:00Z"}))
    out = client.forecast(1, 2, "2025-03-03T15:00:00Z", now="2025-03-02T15:20:00Z")
    assert out["weather_status"] == "available"
    assert http.get.call_count == 2


def test_unknown_observations_do_not_become_perfect_qualifying(training_dataset):
    out = add_qualifying_features(training_dataset.assign(lap_time_std=np.nan, sector1_best=np.nan,
                                                         sector2_best=np.nan, sector3_best=np.nan))
    assert out.quali_consistency.isna().all()
    assert out.sector_balance.isna().all()
    with pytest.raises(ValueError, match="status unavailable"):
        classify_status("")


def test_late_outcome_keeps_entire_training_race_out(monkeypatch):
    import src.evaluation.backtest as module
    from src.models.simple import baseline_prediction
    df = chronological_data()
    future = df[df["round"] == 8].prediction_cutoff.iloc[0]
    df.loc[(df["round"] == 1) & (df.driver_id == "a"), "result_available_at"] = future
    def fake(name, train, test):
        for _, race in train.groupby(["season", "round"]):
            assert len(race) == 4
        if test["round"].iloc[0] < 8:
            assert 1 not in set(train["round"])
        return baseline_prediction(test, "grid_baseline")
    monkeypatch.setattr(module, "fit_predict", fake)
    run_backtest(df, min_train_races=3, tuning_races=2)
