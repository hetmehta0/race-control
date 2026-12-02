"""Exercise the real probabilistic prediction path, saved snapshots and CLI."""
from types import SimpleNamespace
import json
import subprocess
import sys

import pandas as pd
import pytest

import run_pipeline


def inputs():
    history = []
    for rnd in range(1, 5):
        start = pd.Timestamp('2025-01-01T15:00:00Z') + pd.Timedelta(rnd * 7, unit='D')
        for pos, driver in enumerate(['a', 'b', 'c', 'd'], 1):
            history.append(dict(season=2025, round=rnd, driver_id=driver, team=f'team{pos//2}',
                grid_position=pos, finish_position=pos, is_dnf=pos == 4 and rnd % 2 == 0,
                available_at=start-pd.Timedelta(1, unit='D'), race_start=start,
                result_available_at=start+pd.Timedelta(1, unit='D'), prediction_cutoff=start-pd.Timedelta(1, unit='h')))
    entries=pd.DataFrame([dict(season=2025, round=5, driver_id=driver, team=f'team{pos//2}',grid_position=pos,
        available_at='2025-06-21T15:00:00Z', race_start='2025-06-22T15:00:00Z')
        for pos,driver in enumerate(['a','b','c','d'],1)])
    return pd.DataFrame(history),entries


def test_default_predict_generates_probabilities_and_preserves_snapshots(monkeypatch, tmp_path):
    history, entries = inputs()
    path=tmp_path/'entries.csv'
    entries.to_csv(path,index=False)
    monkeypatch.setattr(run_pipeline, 'PROCESSED_DIR', tmp_path)
    monkeypatch.setattr(run_pipeline, 'load_features', lambda: history)
    def forbidden(*a, **kw):
        raise AssertionError('Manual weather must not make a network call or use point-only fallback')
    monkeypatch.setattr(run_pipeline, 'WeatherClient', forbidden)
    monkeypatch.setattr(run_pipeline, 'fit_predict', forbidden)
    args=SimpleNamespace(entries=path, season=None, round=None, race_start=None,
        cutoff='2025-06-22T14:00:00Z',latitude=None,longitude=None,
        weather='wet', simulations=1000, seed=7)
    result=run_pipeline.step_predict(args)
    assert result.model.eq('probabilistic_v1').all()
    assert result.predicted_dnf_prob.between(0,1).all()
    assert result.win_probability.sum()==pytest.approx(1)
    assert result.podium_probability.sum()==pytest.approx(3)
    assert result.weather_scenario_source.eq('manual wet scenario').all()
    assert result.forecast_kind.eq('retrospective_forecast').all()
    assert set(result.grid_benchmark_position)=={1,2,3,4}
    metadata=json.loads(next((tmp_path/'forecasts').glob('*.json')).read_text())
    assert metadata['seed']==7 and metadata['weather_scenarios']['wet']==1
    second=run_pipeline.step_predict(args)
    assert len(list((tmp_path/'forecasts').glob('*.parquet')))==2
    pd.testing.assert_series_equal(result.expected_finish,second.expected_finish)
    assert 'finish_position' not in pd.read_parquet(tmp_path/'predictions.parquet')


def test_help_exposes_forecast_and_comparison_commands():
    run=subprocess.run([sys.executable,'run_pipeline.py','--help'],capture_output=True,text=True,check=True)
    for option in ['forecast-backtest','--prediction-model','--weather','--rain-probability','--simulations', '--grid-penalty', '--starting-grid']:
        assert option in run.stdout


def test_bad_probability_is_inline_cli_error_without_network():
    run=subprocess.run([sys.executable,'run_pipeline.py','predict','--weather','wet','--rain-probability','.3'],capture_output=True,text=True)
    assert run.returncode==2 and 'auto only' in run.stderr
    assert 'Traceback' not in run.stderr


def test_grid_penalty_changes_forecast_preserves_qualifying_and_saved_original(monkeypatch, tmp_path):
    history, entries = inputs()
    path = tmp_path / 'entries.csv'
    entries.to_csv(path, index=False)
    monkeypatch.setattr(run_pipeline, 'PROCESSED_DIR', tmp_path)
    monkeypatch.setattr(run_pipeline, 'load_features', lambda: history)
    args = SimpleNamespace(entries=path, season=None, round=None, race_start=None,
        cutoff='2025-06-22T14:00:00Z', latitude=None, longitude=None,
        weather='reference', simulations=2000, seed=7)
    original = run_pipeline.step_predict(args).set_index('driver_id')
    saved_path = tmp_path / 'forecasts' / f"{original.forecast_id.iloc[0]}.parquet"
    saved_bytes = saved_path.read_bytes()
    args.grid_penalty = ['a=back', 'b=pit']
    amended = run_pipeline.step_predict(args).set_index('driver_id')
    assert amended.loc['a', 'qualifying_position'] == 1
    assert amended.loc['a', 'grid_benchmark_position'] == 1
    assert amended.loc['a', 'grid_position'] == 3
    assert amended.loc['b', 'grid_position'] == 4
    assert amended.loc['b', 'pit_lane_start']
    assert amended.loc['a', 'expected_finish'] > original.loc['a', 'expected_finish']
    assert saved_path.read_bytes() == saved_bytes
    saved = pd.read_parquet(tmp_path / 'predictions.parquet').set_index('driver_id')
    assert saved.loc['a', 'grid_penalty']
    assert saved.loc['b', 'pit_lane_start']


def test_predict_automatically_uses_eligible_saved_starting_grid(monkeypatch, tmp_path):
    history, entries = inputs()
    path = tmp_path / 'entries.csv'
    entries.to_csv(path, index=False)
    monkeypatch.setattr(run_pipeline, 'PROCESSED_DIR', tmp_path)
    monkeypatch.setattr(run_pipeline, 'load_features', lambda: history)
    directory = tmp_path / 'starting_grids'
    directory.mkdir()
    snapshot = dict(season=2025, round=5, race_start='2025-06-22T15:00:00Z',
        available_at='2025-06-22T13:00:00Z', source='https://example.org/official-grid',
        drivers=[dict(driver_id=driver, grid_position=pos, pit_lane_start=False,
                      reason='Grid penalty' if driver == 'a' else '')
                 for pos, driver in enumerate(['b', 'c', 'd', 'a'], 1)])
    (directory / 'grid.json').write_text(json.dumps(snapshot))
    args = SimpleNamespace(entries=path, season=None, round=None, race_start=None,
        cutoff='2025-06-22T14:00:00Z', latitude=None, longitude=None,
        weather='reference', simulations=100, seed=7)
    amended = run_pipeline.step_predict(args).set_index('driver_id')
    assert amended.loc['a', 'qualifying_position'] == 1
    assert amended.loc['a', 'grid_position'] == 4
    assert amended.grid_source.eq(snapshot['source']).all()
    args.cutoff = '2025-06-22T12:00:00Z'
    earlier = run_pipeline.step_predict(args).set_index('driver_id')
    assert earlier.loc['a', 'grid_position'] == 1
    assert earlier.grid_source.eq('qualifying_order').all()
