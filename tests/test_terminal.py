"""Offline headless interaction tests; network access is never part of this suite."""
import asyncio
from pathlib import Path
from unittest.mock import Mock

import pytest
from textual.widgets import Input, DataTable, Static, Select

from src.race_control.demo import demo_session
from src.race_control.ui import RaceControlApp, WallScreen, HomeScreen, SessionScreen, PlannerScreen, CircuitMap


def run(coro):
    return asyncio.run(coro)


async def wait_until(pilot, predicate, seconds=8):
    for _ in range(int(seconds / .05)):
        if predicate():
            return
        await pilot.pause(.05)
    assert predicate(), 'worker did not complete'


def test_default_home_no_download(monkeypatch):
    import requests
    monkeypatch.setattr(requests.Session, 'request', Mock(side_effect=AssertionError('Unexpected network')))
    async def check():
        app = RaceControlApp()
        async with app.run_test(size=(120, 36)) as pilot:
            assert isinstance(app.screen, HomeScreen)
            assert app._repository is None
            await pilot.press('down', 'down', 'down', 'enter')
            assert isinstance(app.screen, WallScreen)
            assert app.screen.mode == 'DEMO'
            await pilot.press('escape')
            assert isinstance(app.screen, HomeScreen)
            await pilot.press('q')
            assert app.return_value is None
    run(check())


@pytest.mark.parametrize('size', [(120, 36), (80, 24)])
def test_demo_moving_map_navigation_and_layout(size, tmp_path):
    async def check():
        app = RaceControlApp(demo=True)
        async with app.run_test(size=size) as pilot:
            wall = app.screen
            wall.paused = True
            first = wall.selected
            before = wall.query_one(CircuitMap).render().plain
            wall.jump('seek', 17)
            after = wall.query_one(CircuitMap).render().plain
            assert before != after
            assert wall.state.drivers[first].lap == 0
            assert wall.state.drivers[first].position == 1
            await pilot.press('down', 'enter')
            assert wall.selected != first
            assert wall.query_one('#tower').region.right <= size[0]
            assert wall.query_one('#circuit-map').region.right <= size[0]
            assert wall.query_one('#playback-hint').region.bottom < size[1]
            if size[0] == 80:
                assert wall.has_class('compact')
                assert not wall.query_one('#analysis-row').display
                await pilot.press('v')
                assert wall.query_one('#analysis-row').display
                assert not wall.query_one('#race-row').display
                await pilot.press('v')
            app.save_screenshot(f'demo-{size[0]}.svg', path=str(tmp_path))
            assert 'ESTIMATED' in (tmp_path / f'demo-{size[0]}.svg').read_text()
            await pilot.press('space')
            assert not wall.paused
            await pilot.press('space', 'home')
            assert wall.replay.time == 0
    run(check())


def test_replay_pit_stale_seek_and_baseline_immutable():
    async def check():
        app = RaceControlApp(demo=True)
        async with app.run_test(size=(120, 36)) as pilot:
            wall = app.screen
            wall.paused = True
            await wait_until(pilot, lambda: bool(wall.baselines))
            original = wall.baselines[wall.selected]
            wall.jump('seek', 31)
            assert any(d.in_pit for d in wall.state.drivers.values())
            assert 'BEN' in wall.query_one(CircuitMap).render().plain
            wall.jump('seek', 50)
            assert not wall.state.drivers[wall.selected].in_pit
            wall.jump('seek', 630)
            assert wall.state.feed_status == 'STALE'
            wall.jump('seek', 170)
            assert wall.state.track_status == 'VSC'
            assert not wall.state.drivers['88'].retired
            wall.jump('seek', 450)
            assert wall.state.track_status == 'RED'
            assert wall.baselines[wall.selected] is original
            wall.jump('restart')
            assert wall.state.track_status == 'GREEN'
    run(check())


def test_season_is_separate_from_menu_and_shortcuts_do_not_capture_input():
    async def check():
        app = RaceControlApp()
        app._repository = Mock()
        app._repository.schedules.return_value = []
        async with app.run_test() as pilot:
            await pilot.press('p')
            assert isinstance(app.screen, SessionScreen)
            await pilot.pause(.1)
            field = app.screen.query_one('#season', Input)
            field.focus()
            field.value = ''
            await pilot.press('p', 'l', 'r', 'd', 'q')
            assert field.value == 'plrdq'
            assert isinstance(app.screen, SessionScreen)
            await pilot.click('#fetch-schedule')
            assert 'Invalid season' in str(app.screen.query_one('#session-status').render())
            app._repository.schedules.assert_called_once()
            await pilot.press('escape')
            assert isinstance(app.screen, HomeScreen)
    run(check())


def test_planner_invalid_input_comparison_and_save(tmp_path, monkeypatch):
    import src.race_control.ui as ui
    monkeypatch.setattr(ui, 'DATA_DIR', tmp_path)
    async def check():
        app = RaceControlApp()
        async with app.run_test(size=(120,36)) as pilot:
            app.open_demo(planner=True)
            await pilot.pause(.1)
            planner = app.screen
            assert isinstance(planner, PlannerScreen)
            planner.query_one('#laps', Input).value = 'oops'
            await pilot.click('#calculate-plan')
            assert 'Input:' in str(planner.query_one('#plan-status').render())
            planner.query_one('#laps', Input).value = '12'
            await pilot.pause(.35)  # Textual's button activation debounce.
            await pilot.click('#calculate-plan')
            await wait_until(pilot, lambda: planner.result is not None)
            assert planner.result.settings.total_laps == 12
            await pilot.click('#save-plan')
            assert list(tmp_path.rglob('*.json'))
            assert len(app.saved_plans) == 1
            planner.query_one('#pace', Input).value = '65'
            await pilot.pause()
            assert planner.result is None
            await pilot.pause(.35)
            await pilot.click('#save-plan')
            assert 'Compare strategies' in str(planner.query_one('#plan-status').render())
    run(check())


def test_live_does_not_show_demo_on_access_failure(monkeypatch):
    from src.race_control.state import Event
    from src.race_control.live import LiveAdapter
    def blocked(self, callback, stop):
        callback(Event('denied', 0, 'feed', data={'status':'ACCESS UNAVAILABLE','text':'Source denied anonymous access'}, source='F1'))
    monkeypatch.setattr(LiveAdapter, 'run', blocked)
    async def check():
        app = RaceControlApp()
        async with app.run_test() as pilot:
            await pilot.press('l')
            await pilot.pause(.1)
            wall = app.screen
            assert wall.mode == 'LIVE'
            assert wall.state.feed_status == 'ACCESS UNAVAILABLE'
            assert wall.state.drivers == {}
            assert wall.session is None
            await pilot.press('escape')
            assert wall.live_stop.is_set()
    run(check())


def test_resize_and_ascii_export(tmp_path):
    async def check():
        app = RaceControlApp(demo=True, ascii_mode=True)
        async with app.run_test(size=(120,36)) as pilot:
            app.screen.paused = True
            assert not app.screen.has_class('compact')
            await pilot.resize_terminal(80,24)
            assert app.screen.has_class('compact')
            assert '·' not in app.screen.query_one(CircuitMap).render().plain
            app.save_screenshot('ascii.svg', path=str(tmp_path))
            await pilot.resize_terminal(120,36)
            assert not app.screen.has_class('compact')
            await pilot.press('ctrl+c')
    run(check())


def test_launcher_uses_tui_by_default_and_demo(monkeypatch):
    import run_pipeline
    import src.race_control.ui as ui
    launch = Mock()
    monkeypatch.setattr(ui, 'launch', launch)
    monkeypatch.setattr('sys.argv', ['run_pipeline.py'])
    run_pipeline.main()
    launch.assert_called_with(demo=False, ascii_mode=False, fps=10)
    monkeypatch.setattr('sys.argv', ['run_pipeline.py','--demo','--ascii','--fps','8'])
    run_pipeline.main()
    launch.assert_called_with(demo=True, ascii_mode=True, fps=8)


def test_legacy_menu_eof_restores_exit(monkeypatch, capsys):
    from argparse import Namespace
    import run_pipeline
    monkeypatch.setattr('builtins.input', Mock(side_effect=EOFError))
    run_pipeline._retro_terminal(Namespace())
    assert 'Session closed' in capsys.readouterr().out


def test_worker_results_cannot_cross_seek_or_changed_inputs():
    async def check():
        app = RaceControlApp(demo=True)
        async with app.run_test(size=(120,36)) as pilot:
            wall = app.screen
            wall.paused = True
            old_generation = wall.strategy_generation
            wall.jump('seek', 100)
            wall.jump('seek', 10)
            wall.strategy_ready(wall.selected, old_generation, None, None, object(), None)
            assert wall.recommendation is None
            assert wall.state.clock == 10
            app.open_demo(planner=True)
            await pilot.pause(.1)
            planner = app.screen
            old_revision = planner.input_revision
            planner.query_one('#laps', Input).value = '20'
            await pilot.pause()
            planner.solved(object(), None, old_revision, '')
            assert planner.result is None
            assert 'Inputs changed during' in str(planner.query_one('#plan-status').render())
    run(check())


def test_replaced_race_list_highlights_first_entry_and_opens_cache():
    async def check():
        app = RaceControlApp()
        repository = Mock()
        repository.schedules.return_value = [{'season':2025,'round_number':1,'name':'Published race','date':'2025-03-01'}]
        repository.cached_sessions.return_value = [{'season':2023,'round_number':4,'name':'Cached race'}]
        repository.load_replay.return_value = demo_session()
        app._repository = repository
        async with app.run_test(size=(80,24)) as pilot:
            await pilot.press('r')
            await pilot.pause(.1)
            await pilot.click('#saved-replays')
            await pilot.pause(.1)
            await pilot.press('enter')
            await wait_until(pilot, lambda:isinstance(app.screen, WallScreen))
            assert app.screen.mode == 'REPLAY'
            repository.load_replay.assert_called_once_with(2023,4,download=False)
    run(check())


def test_redirected_stdin_exits_without_starting_ui(monkeypatch, capsys):
    import src.race_control.ui as ui
    monkeypatch.setattr('sys.stdin.isatty', lambda: False)
    app = Mock()
    monkeypatch.setattr(ui, 'RaceControlApp', app)
    ui.launch()
    app.assert_not_called()
    assert 'interactive terminal' in capsys.readouterr().out


@pytest.mark.parametrize('size', [(120, 36), (80, 24)])
def test_prediction_tools_keeps_scrollable_results_visible(size):
    from src.race_control.ui import ToolsScreen
    from textual.widgets import Static
    async def check():
        app = RaceControlApp()
        async with app.run_test(size=size) as pilot:
            app.push_screen(ToolsScreen())
            await pilot.pause()
            screen = app.screen
            screen.query_one('#tool-output', Static).update('\n'.join(f'{i:2} DRIVER {i}' for i in range(1, 23)))
            await pilot.pause()
            results = screen.query_one('#tool-output-scroll')
            assert results.region.height >= 6
            assert results.region.bottom <= size[1] - 1
            results.focus()
            await pilot.press('end')
            await pilot.pause()
            assert results.scroll_y > 0
    run(check())
