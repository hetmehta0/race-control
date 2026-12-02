"""Grid adjustments remain distinct from qualifying throughout the terminal."""
import asyncio

import pandas as pd
import pytest
from textual.widgets import DataTable, Input, OptionList, Static

from src.race_control.forecast_art import grid_label, qualifying_label, race_card
from src.race_control.forecast_ui import ForecastScreen
from src.race_control.ui import RaceControlApp, ToolsScreen


@pytest.mark.parametrize('penalties,expected', [
    ('', ()),
    (' RUS=back, HAD=pit, NOR=5 ', ('--grid-penalty', 'RUS=back', '--grid-penalty', 'HAD=pit', '--grid-penalty', 'NOR=5')),
])
def test_tools_passes_optional_penalties_and_keeps_input_visible(monkeypatch, penalties, expected):
    calls = []

    class Process:
        returncode = 0

        def __init__(self):
            self.stdout = self

        async def readline(self):
            return b''

        async def wait(self):
            return 0

    async def create(*args, **kwargs):
        calls.append(args)
        return Process()

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', create)

    async def check():
        app = RaceControlApp()
        async with app.run_test(size=(80, 24)) as pilot:
            screen = ToolsScreen()
            app.push_screen(screen)
            await pilot.pause()
            field = screen.query_one('#tool-grid-penalties', Input)
            assert field.region.width >= 40
            assert field.region.bottom <= 23
            field.focus()
            await pilot.press('p', 'i', 't')
            assert field.value == 'pit'
            field.value = penalties
            await screen.execute_tool('predict', 2026, 'Singapore').wait()
            output = screen.query_one('#tool-output-scroll')
            assert output.region.height >= 6
            assert output.region.bottom <= 23
            await screen.execute_tool('progress', 2026, 'Singapore').wait()

    asyncio.run(check())
    assert calls[0][2:] == ('predict', '--season', '2026', '--race', 'Singapore', '--cutoff', 'now', '--weather', 'auto', *expected)
    assert calls[1][2:] == ('ingest-status',)


@pytest.mark.parametrize('size', [(80, 24), (120, 36)])
def test_forecast_shows_original_qualifying_adjusted_grid_and_penalty_source(tmp_path, size):
    pd.DataFrame({
        'season': [2026, 2026], 'round': [18, 18],
        'race_start': ['2026-10-11T12:00:00Z'] * 2,
        'driver_id': ['russell', 'hadjar'], 'driver_abbreviation': ['RUS', 'HAD'],
        'predicted_position': [1, 2], 'expected_finish': [1.4, 1.6],
        'grid_benchmark_position': [1, 2], 'qualifying_position': [1, 2],
        'grid_position': [2, 3], 'pit_lane_start': [False, True],
        'grid_penalty': ['Back of grid', 'Pit lane start'],
        'grid_source': ['User grid override'] * 2,
        'win_probability': [.6, .4], 'podium_probability': [1., 1.],
        'predicted_dnf_prob': [.1, .1], 'finish_p10': [1, 1], 'finish_p90': [2, 2],
    }).to_parquet(tmp_path / 'predictions.parquet', index=False)

    async def check():
        app = RaceControlApp()
        async with app.run_test(size=size) as pilot:
            screen = ForecastScreen(tmp_path)
            app.push_screen(screen)
            for _ in range(100):
                if not screen.loading_forecasts:
                    break
                await pilot.pause(.02)
            await pilot.pause()
            assert not screen.loading_forecasts
            art = screen.query_one('#forecast-art', OptionList)
            assert 'QUAL 1 > GRID 2' in art.get_option_at_index(0).prompt.plain
            details = screen.query_one('#forecast-driver', Static)
            assert 'Grid change: Back of grid' in str(details.render())
            assert 'Grid basis: User grid override' in str(details.render())
            assert details.region.bottom <= size[1] - 1
            await pilot.press('down')
            assert 'QUAL 2 > GRID PIT' in str(details.render())
            assert 'Grid change: Pit lane start' in str(details.render())
            await pilot.press('a')
            table = screen.query_one('#forecast-table', DataTable)
            assert table.get_row('russell')[1:3] == ['1', '2']
            assert table.get_row('hadjar')[1:3] == ['2', 'PIT']
            assert table.virtual_size.width <= table.scrollable_content_region.width

    asyncio.run(check())


def test_old_forecasts_fall_back_to_qualifying_without_inventing_pit_start():
    row = pd.Series({'grid_benchmark_position': 5, 'pit_lane_start': float('nan'),
                     'predicted_position': 3, 'actual_position': None})
    assert qualifying_label(row) == '5'
    assert grid_label(row) == '5'
    assert 'QUAL 5 > GRID 5' in race_card(row, 22, 80, 'RUS').plain


def test_explicit_unknown_qualifying_is_not_replaced_with_benchmark_rank():
    row = pd.Series({'qualifying_position': float('nan'), 'grid_position': float('nan'),
                     'grid_benchmark_position': 22})
    assert qualifying_label(row) == '--'
    assert grid_label(row) == '--'
