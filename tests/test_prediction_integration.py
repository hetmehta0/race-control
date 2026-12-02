"""Exercise prediction source/cutoff selection without network or model training."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

import run_pipeline
from src.models.simple import baseline_prediction
from src.pipeline.contracts import PREDICTION_SCHEMA_VERSION


def frames():
    history = []
    for rnd, day in ((2, 1), (3, 8), (4, 29)):
        start = pd.Timestamp(f"2025-06-{day:02}T15:00:00Z")
        for number, driver in enumerate(("a", "b"), 1):
            history.append(dict(season=2025, round=rnd, driver_id=driver, team="Team",
                                grid_position=number, finish_position=number, is_dnf=False,
                                available_at=start - pd.Timedelta(1, unit="d"), race_start=start,
                                prediction_cutoff=start - pd.Timedelta(1, unit="h"),
                                result_available_at=start + pd.Timedelta(4, unit="h"),
                                driver_rolling_finish_avg=-999, team_rolling_finish_avg=-999))
    entries = pd.DataFrame([dict(season=2025, round=1, driver_id=driver, team="Team", grid_position=number,
                                 available_at="2025-06-21T16:00:00Z", race_start="2025-06-22T15:00:00Z")
                            for number, driver in enumerate(("a", "b"), 1)])
    return pd.DataFrame(history), entries


def prepare(monkeypatch, tmp_path, *, report=None, history_change=None):
    history, entries = frames()
    if history_change:
        history_change(history)
    path = tmp_path / "entries.csv"
    entries.to_csv(path, index=False)
    monkeypatch.setattr(run_pipeline, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(run_pipeline, "load_features", lambda: history.copy())
    class OfflineWeather:
        def __init__(self, *args):
            pass
        def forecast(self, *args, **kwargs):
            return {"weather_status": "unavailable", "weather_reason": "offline test"}
    monkeypatch.setattr(run_pipeline, "WeatherClient", OfflineWeather)
    seen = []
    def predict(name, train, test):
        seen.append((name, train.copy(), test.copy()))
        return baseline_prediction(test, "grid_baseline")
    monkeypatch.setattr(run_pipeline, "fit_predict", predict)
    if report is not None:
        (tmp_path / "evaluation_report.json").write_text(json.dumps(report))
    args = SimpleNamespace(entries=path, season=None, round=None, race_start=None,
                           cutoff="2025-06-22T14:00:00Z", latitude=1.0, longitude=2.0,
                           prediction_model="selected")
    return args, seen


def test_prediction_uses_completed_higher_round_and_rebuilds_stale_history(monkeypatch, tmp_path):
    args, seen = prepare(monkeypatch, tmp_path)
    out = run_pipeline.step_predict(args)
    name, train, target = seen[0]
    assert set(train["round"]) == {2, 3}
    assert name == "grid_baseline"
    assert not train.driver_rolling_finish_avg.eq(-999).any()
    assert train.loc[train["round"] == 2, "driver_rolling_finish_avg"].isna().all()
    assert target.driver_prior_race_count.eq(2).all()
    assert out.training_races.eq(2).all()
    assert out.prediction_schema.eq(PREDICTION_SCHEMA_VERSION).all()
    assert (tmp_path / "predictions.csv").exists()


def test_prediction_withholds_entire_race_if_one_outcome_is_late(monkeypatch, tmp_path):
    def delay(history):
        history.loc[(history["round"] == 3) & (history.driver_id == "b"), "result_available_at"] = pd.Timestamp("2025-06-22T14:00:01Z")
    args, seen = prepare(monkeypatch, tmp_path, history_change=delay)
    run_pipeline.step_predict(args)
    assert set(seen[0][1]["round"]) == {2}
    assert seen[0][2].driver_prior_race_count.eq(1).all()


def test_old_model_selection_report_falls_back_without_reusing_old_semantics(monkeypatch, tmp_path):
    args, seen = prepare(monkeypatch, tmp_path, report={
        "selected_model": "two_stage", "selection_last_race": [2024, 24],
        "selection_available_at": "2024-12-01T18:00:00Z"})
    run_pipeline.step_predict(args)
    assert seen[0][0] == "grid_baseline"


def test_current_report_selection_uses_time_not_numeric_round(monkeypatch, tmp_path):
    args, seen = prepare(monkeypatch, tmp_path, report={
        "prediction_schema": PREDICTION_SCHEMA_VERSION, "selected_model": "recent_form",
        "selection_last_race": [2025, 99], "selection_race_start": "2025-06-08T15:00:00Z",
        "selection_available_at": "2025-06-08T19:00:00Z"})
    run_pipeline.step_predict(args)
    assert seen[0][0] == "recent_form"


@pytest.mark.parametrize("field,value", [
    ("selection_available_at", "2025-06-22T14:00:01Z"),
    ("selection_race_start", "2025-06-29T15:00:00Z"),
])
def test_future_calibration_cannot_select_model(monkeypatch, tmp_path, field, value):
    report = {"prediction_schema": PREDICTION_SCHEMA_VERSION, "selected_model": "recent_form",
              "selection_race_start": "2025-06-08T15:00:00Z", "selection_available_at": "2025-06-08T19:00:00Z"}
    report[field] = value
    args, seen = prepare(monkeypatch, tmp_path, report=report)
    run_pipeline.step_predict(args)
    assert seen[0][0] == "grid_baseline"


def test_tui_season_report_excludes_calibration_metrics(monkeypatch, tmp_path):
    from src.race_control import tools
    monkeypatch.setattr(tools, "PROCESSED_DIR", tmp_path)
    pd.DataFrame([
        dict(season=2025, round=1, phase="calibration", model="grid_baseline", mae=999.0),
        dict(season=2025, round=2, phase="evaluation", model="grid_baseline", mae=2.0),
        dict(season=2024, round=24, phase="evaluation", model="grid_baseline", mae=7.0),
    ]).to_parquet(tmp_path / "evaluation_results.parquet", index=False)
    report = tools.season_summary(2025)
    assert "1 evaluation races" in report
    assert "999" not in report
    assert "2.0" in report
    assert "No untouched evaluation races" in tools.season_summary(2023)


def test_tui_season_with_only_calibration_does_not_claim_evaluation(monkeypatch, tmp_path):
    from src.race_control import tools
    monkeypatch.setattr(tools, "PROCESSED_DIR", tmp_path)
    pd.DataFrame([dict(season=2025, round=1, phase="calibration", model="grid_baseline", mae=1.0)]).to_parquet(
        tmp_path / "evaluation_results.parquet", index=False)
    assert "No untouched evaluation races for 2025" in tools.season_summary(2025)


def raw_field(rnd, date, value, source=None):
    records = [dict(season=2025, round=rnd, driver_id=driver, team="Team",
                    race_start=pd.Timestamp(date + "T15:00:00Z"), marker=value)
               for driver in ("a", "b")]
    if source:
        for record in records:
            record["summary_source"] = source
    return pd.DataFrame(records)


def test_summary_import_preserves_matching_detailed_race_and_unrelated_data(monkeypatch, tmp_path):
    monkeypatch.setattr(run_pipeline, "PROCESSED_DIR", tmp_path)
    detailed = pd.concat([raw_field(2, "2025-06-01", 11), raw_field(3, "2025-06-08", 33)], ignore_index=True)
    run_pipeline._save_raw_tables(detailed, detailed)
    incoming = pd.concat([raw_field(2, "2025-06-01", 99, "summary"), raw_field(4, "2025-06-29", 44, "summary")], ignore_index=True)
    quali, results = run_pipeline._save_raw_tables(incoming, incoming, prefer_detailed=True)
    for frame in (quali, results):
        assert set(frame["round"]) == {2, 3, 4}
        assert frame.loc[frame["round"] == 2, "marker"].eq(11).all()
        assert frame.loc[frame["round"] == 3, "marker"].eq(33).all()
        assert frame.loc[frame["round"] == 4, "marker"].eq(44).all()


def test_summary_import_does_not_protect_different_event_under_old_round(monkeypatch, tmp_path):
    monkeypatch.setattr(run_pipeline, "PROCESSED_DIR", tmp_path)
    old = raw_field(2, "2025-06-01", 11)
    run_pipeline._save_raw_tables(old, old)
    changed = raw_field(2, "2025-06-22", 99, "summary")
    quali, results = run_pipeline._save_raw_tables(changed, changed, prefer_detailed=True)
    for frame in (quali, results):
        assert frame.marker.eq(99).all()
        assert frame.race_start.eq(pd.Timestamp("2025-06-22T15:00:00Z")).all()


def test_calibration_block_bootstrap_uses_dates_not_round_label_order():
    from src.evaluation.backtest import MODELS, choose_model
    rows = []
    deltas = [-1.5] * 4 + [.8] * 4 + [-.7] * 4
    for index, delta in enumerate(deltas):
        for model in MODELS:
            rows.append(dict(season=2025, round=index + 1, model=model,
                             race_start=pd.Timestamp("2025-01-01T15:00:00Z") + pd.Timedelta(index * 7, unit="d"),
                             mae=4 + (delta if model == "regularized_finish" else 0 if model == "grid_baseline" else .3),
                             spearman_rho=.8))
    original = pd.DataFrame(rows)
    changed = original.copy()
    permutation = {old: new for old, new in enumerate([6, 1, 9, 3, 12, 2, 10, 5, 8, 4, 11, 7], 1)}
    changed["round"] = changed["round"].map(permutation)
    assert choose_model(original) == choose_model(changed.sample(frac=1, random_state=8))


@pytest.mark.parametrize("missing", [None, 0, -1, "UNKNOWN", "column_absent"])
def test_unknown_qualifying_order_refuses_prediction_before_weather_or_fit(monkeypatch, tmp_path, missing):
    args, seen = prepare(monkeypatch, tmp_path)
    entries = pd.read_csv(args.entries)
    if missing == "column_absent":
        entries = entries.drop(columns="grid_position")
    else:
        entries["grid_position"] = missing
    entries.to_csv(args.entries, index=False)
    def forbidden(*args, **kwargs):
        raise AssertionError("Unknown classification must be rejected before weather or training reads")
    monkeypatch.setattr(run_pipeline, "WeatherClient", forbidden)
    monkeypatch.setattr(run_pipeline, "load_features", forbidden)
    with pytest.raises(ValueError, match="Qualifying classification is unavailable"):
        run_pipeline.step_predict(args)
    assert seen == []
    assert not (tmp_path / "predictions.parquet").exists()
    assert not (tmp_path / "predictions.csv").exists()


def test_partial_qualifying_order_preserves_unknown_and_entire_entry_field(monkeypatch, tmp_path):
    args, seen = prepare(monkeypatch, tmp_path)
    entries = pd.read_csv(args.entries)
    entries.loc[entries.driver_id == "a", "grid_position"] = float("nan")
    entries.loc[entries.driver_id == "b", "grid_position"] = 1
    entries.to_csv(args.entries, index=False)
    result = run_pipeline.step_predict(args)
    assert result.driver_id.tolist() == ["b", "a"]
    assert set(seen[0][2].driver_id) == {"a", "b"}
    assert pd.isna(result.set_index("driver_id").loc["a", "grid_position"])


def test_refreshed_summary_season_removes_disappeared_summary_but_keeps_rich_and_other_year(monkeypatch, tmp_path):
    monkeypatch.setattr(run_pipeline, "PROCESSED_DIR", tmp_path)
    rich = raw_field(2, "2025-06-01", 11)
    invalid_old_summary = raw_field(3, "2025-06-08", 33, "summary")
    other_year = raw_field(5, "2024-06-15", 55, "summary").assign(season=2024)
    existing = pd.concat([rich, invalid_old_summary, other_year], ignore_index=True)
    run_pipeline._save_raw_tables(existing, existing)
    incoming = pd.concat([raw_field(2, "2025-06-01", 99, "summary"),
                          raw_field(4, "2025-06-29", 44, "summary")], ignore_index=True)
    quali, results = run_pipeline._save_raw_tables(incoming, incoming, prefer_detailed=True,
                                                  replace_summary_seasons=[2025])
    for frame in (quali, results):
        assert set(zip(frame.season, frame["round"])) == {(2024, 5), (2025, 2), (2025, 4)}
        assert frame.loc[(frame.season == 2025) & (frame["round"] == 2), "marker"].eq(11).all()
        assert frame.loc[frame.season == 2024, "marker"].eq(55).all()
        assert frame.loc[(frame.season == 2025) & (frame["round"] == 4), "marker"].eq(44).all()
