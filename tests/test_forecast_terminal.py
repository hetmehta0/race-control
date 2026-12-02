"""Offline interaction and data-identity checks for forecast/result inspection."""
import asyncio

import pandas as pd
import pytest
from textual.widgets import DataTable, Input, Select, Static

from src.race_control.forecast_data import load_forecast_catalogue
from src.race_control.forecast_ui import ForecastScreen
from src.race_control.ui import HomeScreen, RaceControlApp, ToolsScreen


def cached_forecast(directory, *, actual=True):
    count = 22
    predictions = pd.DataFrame({
        'season': [2026] * count, 'round': [9] * count,
        'race_start': ['2026-06-15T13:00:00Z'] * count,
        'prediction_cutoff': ['2026-06-15T12:00:00Z'] * count,
        'driver_id': [f'driver_{i}' for i in range(count)],
        'event_name': ['Fixture Grand Prix'] * count,
        'predicted_position': list(range(1, count + 1)),
        'grid_benchmark_position': [2, 1, *range(3, count + 1)],
        'expected_finish': [i + .25 if i < count else float(i) for i in range(1, count + 1)],
        'finish_p10': list(range(1, count + 1)),
        'finish_p90': [min(count, i + 2) for i in range(1, count + 1)],
        'win_probability': [1 / count] * count,
        'podium_probability': [3 / count] * count,
        'predicted_dnf_prob': [.1] * count,
        'dry_expected_finish': [5.] * count,
        'mixed_expected_finish': [6.] * count,
        'wet_expected_finish': [7.] * count,
        'weather_source': ['user scenario'] * count,
        'weather_scenario_source': ['historical reference; race weather unknown, not observed dry'] * count,
        'forecast_kind': ['retrospective_walk_forward'] * count,
        'model': ['probabilistic_v1'] * count,
    })
    predictions.to_parquet(directory / 'probabilistic_backtest_predictions.parquet', index=False)
    if actual:
        result = predictions[['season', 'round', 'driver_id', 'race_start']].copy()
        result['finish_position'] = [2, 1, *range(3, count + 1)]
        result['is_dnf'] = [False] * (count - 1) + [True]
        result.to_parquet(directory / 'features_v1.parquet', index=False)
    return predictions


def test_catalogue_joins_full_race_and_withholds_reused_round(tmp_path):
    cached_forecast(tmp_path)
    races, warnings = load_forecast_catalogue(tmp_path)
    assert not warnings
    assert races[0].summary['status'] == 'complete'
    assert races[0].summary['grid_mae'] == 0
    assert races[0].summary['mae'] > 0
    actual = pd.read_parquet(tmp_path / 'features_v1.parquet')
    actual['race_start'] = '2026-07-10T13:00:00Z'
    actual.to_parquet(tmp_path / 'features_v1.parquet', index=False)
    races, warnings = load_forecast_catalogue(tmp_path)
    assert not warnings
    assert 'different race dates' in races[0].notice
    assert races[0].rows.actual_position.isna().all()
    assert races[0].summary['mae'] is None


def test_catalogue_never_uses_embedded_labels_as_actual_results(tmp_path):
    predictions = cached_forecast(tmp_path, actual=False)
    predictions['actual_position'] = predictions.predicted_position
    predictions['finish_position'] = predictions.predicted_position
    predictions.to_parquet(tmp_path / 'probabilistic_backtest_predictions.parquet', index=False)
    races, _ = load_forecast_catalogue(tmp_path)
    assert races[0].summary['status'] == 'awaiting_results'
    assert races[0].rows.actual_position.isna().all()


def test_catalogue_deduplicates_current_snapshot_and_reports_bad_files(tmp_path):
    predictions = cached_forecast(tmp_path, actual=False)
    predictions['forecast_kind'] = 'saved_pre_race'
    (tmp_path / 'forecasts').mkdir()
    predictions.to_parquet(tmp_path / 'forecasts' / 'saved.parquet', index=False)
    predictions.to_parquet(tmp_path / 'predictions.parquet', index=False)
    (tmp_path / 'forecasts' / 'broken.parquet').write_text('not parquet')
    races, warnings = load_forecast_catalogue(tmp_path)
    assert len(races) == 2  # One recorded forecast plus one historical reconstruction.
    assert sum(race.source == 'SAVED FORECAST' for race in races) == 1
    assert 'broken.parquet' in warnings[0]


async def loaded(pilot, screen):
    for _ in range(100):
        if not screen.loading_forecasts:
            break
        await pilot.pause(.02)
    assert not screen.loading_forecasts
    await pilot.pause()


@pytest.mark.parametrize('size', [(120, 36), (80, 24)])
def test_forecast_results_navigation_and_readable_layout(tmp_path, size):
    cached_forecast(tmp_path)

    async def check():
        app = RaceControlApp()
        async with app.run_test(size=size) as pilot:
            app.push_screen(ForecastScreen(tmp_path))
            screen = app.screen
            await loaded(pilot, screen)
            await pilot.press('a')  # Retain precise table mode alongside ASCII.
            table = screen.query_one('#forecast-table', DataTable)
            assert table.row_count == 22
            assert 'HISTORICAL SIMULATION' in str(screen.query_one('#forecast-source').render())
            assert 'Model' in str(screen.query_one('#forecast-summary').render())
            assert 'DRY 5.0' in str(screen.query_one('#forecast-driver').render())
            assert 'UNKNOWN / historical reference' in str(screen.query_one('#forecast-driver').render())
            assert table.region.height >= 6
            assert table.region.right <= size[0]
            assert screen.query_one('#forecast-driver').region.bottom <= size[1] - 1
            assert table.virtual_size.width <= table.scrollable_content_region.width
            await pilot.press('v', 'down')
            assert screen.results_view
            assert table.cursor_row == 1
            assert 'RACE OUTCOME' in str(screen.query_one('#forecast-driver').render())
            assert table.virtual_size.width <= table.scrollable_content_region.width
            await pilot.press('ctrl+end')
            assert table.cursor_row == 21
            screen.query_one('#forecast-race', Select).focus()
            await pilot.press('enter', 'enter')
            await pilot.pause()
            app.save_screenshot(f'forecast-results-{size[0]}.svg', path=str(tmp_path))
            assert 'FORECAST' in (tmp_path / f'forecast-results-{size[0]}.svg').read_text()
            await pilot.press('escape')
            assert isinstance(app.screen, HomeScreen)
            await pilot.press('q')
    asyncio.run(check())


def test_missing_forecasts_are_actionable_and_shortcuts_preserve_input(tmp_path, monkeypatch):
    monkeypatch.setattr('src.race_control.forecast_data.PROCESSED_DIR', tmp_path)

    async def check():
        app = RaceControlApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.press('f')
            assert isinstance(app.screen, ForecastScreen)
            await loaded(pilot, app.screen)
            assert 'forecast-backtest --season YEAR' in str(app.screen.query_one('#forecast-summary', Static).render())
            await pilot.press('escape')
            app.push_screen(ToolsScreen())
            await pilot.pause()
            field = app.screen.query_one('#tool-race', Input)
            field.focus()
            field.value = ''
            await pilot.press('f')
            assert field.value == 'f'
            assert isinstance(app.screen, ToolsScreen)
            assert app.screen.query_one('#tool-weather', Select).value == 'auto'
    asyncio.run(check())
