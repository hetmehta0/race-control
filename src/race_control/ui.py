"""Keyboard-first local race-control workstation. All I/O runs in workers."""
from __future__ import annotations

import asyncio
import copy
from dataclasses import replace
from datetime import datetime
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

from rich.text import Text
from rich.segment import Segment
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen, ModalScreen
from textual.filter import LineFilter, Monochrome
from textual.widgets import Button, DataTable, Footer, Input, Label, OptionList, Select, Static
from textual.widgets.option_list import Option

from config import DATA_DIR, PROJECT_ROOT, PROCESSED_DIR
from .demo import demo_session
from .position import estimate_position
from .replay import Replay, ReplaySession
from .state import RaceState

AMBER = '#e7b55c'
GREEN = '#91c995'
CYAN = '#79d7df'
MUTED = '#869394'


def shown(value: Any, digits: int = 1) -> str:
    if value is None:
        return '--'
    return f'{value:.{digits}f}' if isinstance(value, float) else str(value)


def span(text: str, style: str = '') -> Text:
    return Text(text, style=style)


def event_text(event: Any) -> str:
    """Translate source events into an operator log, without protocol dumps."""
    stamp = f'{int(event.event_time)//60:02}:{int(event.event_time)%60:02}'
    data = event.data
    detail = data.get('text') or data.get('message') or data.get('status')
    if not detail:
        fields = ['in_pit', 'compound', 'retired', 'lap', 'position'] if event.kind == 'driver' else list(data)
        detail = ' / '.join(f'{key.replace("_", " ")} {shown(data[key])}' for key in fields if key in data)
    return f'{stamp}  {event.driver_id or event.kind.upper()}  {detail}'


class ASCIIFilter(LineFilter):
    def apply(self, segments: list[Segment], background: Any) -> list[Segment]:
        translations = str.maketrans({'—':'-', '–':'-', '→':'>', '←':'<', '↑':'^', '↓':'v', '·':'.', '•':'*', '×':'x', '±':'+', '…':'.'})
        return [Segment(s.text.translate(translations).encode('ascii', 'replace').decode(), s.style, s.control) for s in segments]


def plan_text(result: Any, compact: bool = False) -> Text:
    if result is None:
        return Text('Computing candidate strategies…', style=MUTED)
    best = result.best
    out = Text()
    out.append(' > '.join(best.compounds), f'bold {CYAN}')
    windows = ', '.join(f'L{a}-{b}' for a, b in best.pit_windows) or 'No stop'
    out.append(f'\nPit windows  {windows}\n', GREEN)
    out.append(f'Model spread ±{best.uncertainty_seconds:.1f}s  |  {result.evaluated} candidates\n', MUTED)
    if not compact:
        for alt in result.alternatives[:3]:
            out.append(f"+{alt.delta_seconds:5.1f}s  {' > '.join(alt.compounds)}  {','.join(map(str, alt.pit_laps))}\n")
        out.append('\nBest found in evaluated model; counterfactual estimate.\n', MUTED)
        for assumption in result.assumptions:
            out.append(f'• {assumption}\n', MUTED)
    return out


class Panel(Static):
    def __init__(self, title: str, content: Any = '', **kwargs: Any):
        super().__init__(content, **kwargs)
        self.border_title = title


class HelpScreen(ModalScreen):
    BINDINGS = [('escape', 'dismiss', 'Close'), ('question_mark', 'dismiss', 'Close')]

    def __init__(self, title: str = 'OPERATOR REFERENCE', text: str | None = None):
        super().__init__()
        self.heading = title
        self.body = text or (
            'P  Pre-race planner    L  Live pit wall    R  Historical replay\n'
            'D  Deterministic DEMO  F  Forecast/results Q  Quit    Esc  Back / home\n\n'
            'Timing tower: Up/Down selects a driver. Enter locks selection.\n'
            'Space pauses replay. + / - changes speed (0.25× to 64×).\n'
            'N steps one event. J steps to the next lap. Home restarts.\n'
            'Left/Right seeks 30 seconds; state is rebuilt as of that time.\n'
            'V toggles timing/map and strategy at compact sizes. E opens events.\n'
            'S saves the original plan and settings. Ctrl+S exports an SVG screen.\n'
            'Tab moves between controls; shortcuts do not consume text input.\n\n'
            'Tower = confirmed timing. Dots = estimates; NEVER GPS.\n'
            '@ = selected car; 1–9 then A–Z = tower positions; x = stale.\n'
            'PIT is a schematic strip, not measured pit-lane geometry.\n'
            'Unknown values are --. Red flags suspend normal animation.\n'
            'LIVE never falls back to demo. Replay timestamps are reconstructed.\n\n'
            'Planner: manual assumptions are editable; inventory is assumed.\n'
            'The objective is expected remaining race time within the model.\n'
            'Original plan stays fixed while recommendations respond to timing.'
        )

    def compose(self) -> ComposeResult:
        with Vertical(id='help-box'):
            yield Label(self.heading, classes='heading')
            with VerticalScroll():
                yield Static(self.body, markup=False)
            yield Button('Return [Esc]', id='close-help')

    @on(Button.Pressed, '#close-help')
    def close_help(self) -> None:
        self.dismiss()


class HomeScreen(Screen):
    def compose(self) -> ComposeResult:
        with Vertical(id='home-shell'):
            yield Static('R A C E   C O N T R O L', id='home-title')
            yield Static('LOCAL STRATEGY WORKSTATION  /  TIMING · REPLAY · DECISIONS', id='home-subtitle')
            with Horizontal(id='home-body'):
                yield OptionList(
                    Option('01   PRE-RACE STRATEGY', id='plan'),
                    Option('02   LIVE PIT WALL', id='live'),
                    Option('03   RACE REPLAY', id='replay'),
                    Option('04   OFFLINE DEMO', id='demo'),
                    Option('05   PREDICTION / DATA TOOLS', id='tools'),
                    Option('06   DATA STATUS / SETTINGS', id='settings'),
                    Option('07   FORECAST / RESULTS', id='forecasts'),
                    Option('00   EXIT', id='quit'), id='home-menu')
                yield Panel('WORKSTATION STATUS', Text(
                    'LOCAL ENGINE     READY\nSUBSCRIPTIONS    NONE\nNETWORK          ON REQUEST\n\n'
                    'Plan tyre sequences and pit windows.\nTrack confirmed timing. Explore race\nchanges with the same strategy engine.\n\n'
                    'Start with OFFLINE DEMO.\nReal races remain separate from fixtures.', style=GREEN), id='home-status')
            yield Static('↑ ↓ SELECT    ENTER OPEN    ? OPERATOR REFERENCE', classes='hint')
        yield Footer()

    def on_mount(self) -> None:
        self.query_one('#home-menu').focus()

    @on(OptionList.OptionSelected, '#home-menu')
    def choose(self, event: OptionList.OptionSelected) -> None:
        self.app.open_mode(event.option.id)


class SessionScreen(Screen):
    """A season input is deliberately separate from the action menu."""
    def __init__(self, mode: str):
        super().__init__()
        self.mode = mode
        self.rows: list[dict] = []
        self.busy = False

    def compose(self) -> ComposeResult:
        yield Static(f'RACE CONTROL  /  {self.mode.upper()}  /  SESSION DIRECTORY', classes='masthead')
        with Horizontal(classes='form-row'):
            yield Label('Season', classes='field-label')
            yield Input(str(datetime.now().year), placeholder='YYYY', id='season')
            yield Button('Cached', id='cached-schedule')
            yield Button('Fetch schedule', id='fetch-schedule')
            yield Button('Saved replays', id='saved-replays')
        yield Static('Select a published session. Downloads happen only when requested.', id='session-status', classes='hint')
        yield OptionList(id='race-list')
        with Horizontal(classes='button-row'):
            yield Button('Open cached', id='open-cached', variant='primary')
            yield Button('Download / open', id='download-race')
            yield Button('Offline demo', id='open-demo')
        yield Footer()

    def on_mount(self) -> None:
        self.load_schedule(False)

    def season(self) -> int | None:
        try:
            value = int(self.query_one('#season', Input).value)
            if not 1950 <= value <= datetime.now().year + 1:
                raise ValueError
            return value
        except ValueError:
            self.query_one('#session-status', Static).update('Invalid season. Enter a year from 1950 to next year, then choose Fetch schedule.')
            return None

    @on(Button.Pressed)
    def button(self, event: Button.Pressed) -> None:
        identifier = event.button.id
        if identifier == 'open-demo':
            self.app.open_demo(planner=self.mode == 'plan')
        elif identifier in ('cached-schedule', 'fetch-schedule'):
            self.load_schedule(identifier == 'fetch-schedule')
        elif identifier == 'saved-replays':
            self.fetch_saved()
        elif identifier in ('open-cached', 'download-race'):
            self.open_selected(identifier == 'download-race')

    @on(Input.Submitted, '#season')
    def season_submit(self) -> None:
        self.load_schedule(False)

    @on(OptionList.OptionSelected, '#race-list')
    def chosen(self) -> None:
        self.open_selected(False)

    def load_schedule(self, refresh: bool) -> None:
        year = self.season()
        if year is None or self.busy:
            return
        self.busy = True
        self.query_one('#session-status', Static).update(f'{year} / {"Fetching published schedule" if refresh else "Reading local directory"}…')
        self.fetch_directory(year, refresh)

    @work(thread=True, exclusive=True, group='directory')
    def fetch_directory(self, year: int, refresh: bool) -> None:
        try:
            rows = self.app.repository.schedules(year, refresh=refresh)
            self.app.call_from_thread(self.directory_ready, rows, year, None)
        except Exception as exc:
            self.app.call_from_thread(self.directory_ready, [], year, str(exc))

    @work(thread=True, exclusive=True, group='directory')
    def fetch_saved(self) -> None:
        try:
            rows = self.app.repository.cached_sessions()
            year = rows[0]['season'] if rows else datetime.now().year
            self.app.call_from_thread(self.directory_ready, rows, year, None if rows else 'No saved replay yet. Choose a schedule and Download / open.')
        except Exception as exc:
            self.app.call_from_thread(self.directory_ready, [], datetime.now().year, str(exc))

    def directory_ready(self, rows: list[dict], year: int, error: str | None) -> None:
        if not self.is_mounted:
            return
        self.busy = False
        self.rows = rows
        options = self.query_one('#race-list', OptionList)
        options.clear_options()
        from src.ingest.identity import venue_identity
        for i, row in enumerate(rows):
            venue = venue_identity(row.get('location', row.get('host_location')), row.get('country'))
            place = (venue.get('circuit_key') or '').replace('_', ' ').title()
            name = row.get('name', row.get('event_name', 'Race'))
            label = (f"{row.get('season', year)} {row.get('round', row.get('round_number', 0)):>2}  "
                     f"{name:<28.28} {place:<16.16} {str(row.get('date', ''))[:10]} "
                     f"{'CACHE' if row.get('cached') else ''}")
            options.add_option(Option(label, id=str(i)))
        self.query_one('#session-status', Static).update(error or f'{year} / {len(rows)} published races. Enter opens cache; Download / open fetches timing or entries.')
        if rows:
            options.highlighted = 0
            options.focus()

    def open_selected(self, download: bool) -> None:
        options = self.query_one('#race-list', OptionList)
        if self.busy:
            return
        if options.highlighted is None or not self.rows:
            self.query_one('#session-status', Static).update('No race selected. Fetch a schedule, or open the offline demo.')
            return
        year = self.season()
        if year is None:
            return
        row = self.rows[options.highlighted]
        year = row.get('season', year)
        self.busy = True
        self.query_one('#session-status', Static).update('Loading selected session in background…')
        self.fetch_session(year, row, download)

    @work(thread=True, exclusive=True, group='session')
    def fetch_session(self, year: int, row: dict, download: bool) -> None:
        try:
            rnd = int(row.get('round', row.get('round_number')))
            if self.mode == 'plan':
                entries = self.app.repository.entries(year, rnd, refresh=download)
                payload = (year, row, entries)
            else:
                payload = self.app.repository.load_replay(year, rnd, download=download)
            self.app.call_from_thread(self.session_ready, payload, None)
        except Exception as exc:
            self.app.call_from_thread(self.session_ready, None, str(exc))

    def session_ready(self, payload: Any, error: str | None) -> None:
        if not self.is_mounted:
            return
        self.busy = False
        if error:
            self.query_one('#session-status', Static).update(error)
        elif self.mode == 'plan':
            year, row, entries = payload
            self.app.push_screen(PlannerScreen(year, row, entries))
        else:
            self.app.push_screen(WallScreen(payload, 'REPLAY'))


class CircuitMap(Static):
    """Low-cost character rendering; visual progress is never race order."""
    def __init__(self, wall: WallScreen):
        super().__init__(id='circuit-map')
        self.wall = wall
        self.border_title = 'ESTIMATED POSITIONS — NOT GPS'

    def render(self) -> Text:
        wall = self.wall
        state = wall.state
        width = max(12, self.size.width - 4)
        height = max(3, self.size.height - 5)
        cells = [[' ' for _ in range(width)] for _ in range(height)]
        styles: dict[tuple[int, int], str] = {}
        geometry = wall.session.geometry if wall.session else None
        points = None
        if geometry is not None:
            points = lambda progress: geometry.project_point(progress, width, height)
            for x, y in geometry.project(width, height):
                cells[y][x] = '.' if self.app.ascii else '·'
            x, y = points(0)
            cells[y][x] = 'S'
            styles[x, y] = AMBER
        else:
            for x in range(1, width - 1):
                cells[height // 2][x] = '-'
            cells[height // 2][1] = 'S'
        drivers = list(state.drivers.values())
        drivers.sort(key=lambda d: d.driver_id == wall.selected)
        pits = []
        for driver in drivers:
            if driver.in_pit:
                pits.append(('@' if driver.driver_id == wall.selected else '') + (driver.abbreviation or driver.driver_id))
                continue
            estimate = estimate_position(driver, state, geometry=geometry)
            if estimate.progress is None:
                continue
            if points:
                x, y = points(estimate.progress)
            else:
                x, y = 1 + round(estimate.progress * (width - 3)), height // 2
            selected = driver.driver_id == wall.selected
            symbols = '123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
            position_marker = symbols[driver.position-1] if driver.position and 0 < driver.position <= len(symbols) else '?'
            marker = '@' if selected else ('x' if estimate.stale else position_marker)
            cells[y][x] = marker
            styles[x, y] = f'bold {CYAN}' if selected else (MUTED if estimate.stale or driver.retired else GREEN)
        output = Text()
        for y, row in enumerate(cells):
            for x, c in enumerate(row):
                output.append(c, styles.get((x, y), '#455d61'))
            output.append('\n')
        label = getattr(geometry, 'label', 'SCHEMATIC PROGRESS / outline unavailable') if geometry else 'SCHEMATIC PROGRESS / outline unavailable'
        output.append(str(label)[:width] + '\n', MUTED)
        output.append('PIT [schematic]  ' + (', '.join(pits) or '--'), AMBER)
        return output


class WallScreen(Screen):
    BINDINGS = [
        Binding('space', 'pause', 'Pause', show=False), Binding('plus,equal', 'faster', 'Faster', show=False), Binding('minus', 'slower', 'Slower', show=False),
        Binding('n', 'step', 'Event', show=False), Binding('j', 'lap', 'Lap', show=False), Binding('home', 'restart', 'Restart', show=False, priority=True),
        Binding('left', 'rewind', '−30s', show=False, priority=True), Binding('right', 'forward', '+30s', show=False, priority=True), Binding('v', 'details', 'Details', show=False),
        Binding('e', 'events', 'Events', show=False), Binding('s', 'save', 'Save plan', show=False),
    ]

    def __init__(self, session: ReplaySession | None, mode: str = 'DEMO'):
        super().__init__()
        self.session = session
        self.mode = mode
        self.replay = Replay(session) if session else None
        self.state = self.replay.state if self.replay else RaceState()
        self.selected: str | None = None
        self.paused = mode == 'LIVE'
        self.speed = 4.0 if mode == 'DEMO' else 1.0
        self.last_tick = time.monotonic()
        self.baselines: dict[str, Any] = {}
        self.recommenders: dict[str, Any] = {}
        self.recommendation = None
        self.strategy_busy = False
        self.last_signature = None
        self.last_strategy = 0.0
        self.strategy_generation = 0
        self.seeking = False
        self.row_ids: list[str] = []
        self.live_stop = threading.Event()
        self.live_started = time.monotonic()

    def compose(self) -> ComposeResult:
        yield Static('', id='race-header', classes='masthead')
        yield Static('', id='race-meta', classes='hint')
        with Horizontal(id='race-row'):
            yield DataTable(id='tower', cursor_type='row', zebra_stripes=True)
            yield CircuitMap(self)
        with Horizontal(id='analysis-row'):
            yield Panel('SELECTED DRIVER / CONFIRMED TIMING', id='driver-panel')
            with VerticalScroll(id='strategy-scroll'):
                yield Panel('STRATEGY / ORIGINAL → LATEST', id='strategy-panel')
        yield Panel('RACE CONTROL / SOURCE STATUS', id='race-events')
        yield Static('SPACE pause   +/- speed   N event   J lap   ← → seek   V strategy   E events', id='playback-hint', classes='hint')
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one('#tower', DataTable)
        table.border_title = 'TIMING TOWER / CONFIRMED'
        table.add_columns(('P', 'pos'), ('DRIVER', 'driver'), ('GAP', 'gap'), ('TYRE', 'tyre'), ('LAP', 'lap'))
        table.focus()
        self.set_class(self.size.width < 100 or self.size.height < 30, 'compact')
        self.set_interval(1 / self.app.fps, self.tick)
        self.refresh_panels()
        if self.mode == 'LIVE':
            self.connect_live()

    def on_resize(self) -> None:
        self.set_class(self.size.width < 100 or self.size.height < 30, 'compact')

    def on_unmount(self) -> None:
        self.live_stop.set()

    @work(thread=True, group='live')
    def connect_live(self) -> None:
        from .live import LiveAdapter
        try:
            adapter = LiveAdapter()
            adapter.run(lambda event: self.app.call_from_thread(self.accept_live, event), self.live_stop)
        except Exception as exc:
            self.app.call_from_thread(self.live_failed, str(exc))

    def live_failed(self, reason: str) -> None:
        if self.is_mounted:
            self.state.feed_status = 'ACCESS UNAVAILABLE'
            self.query_one('#race-events', Static).update('ACCESS UNAVAILABLE / ' + reason)

    def accept_live(self, event: Any) -> None:
        if self.is_mounted:
            if event.kind == 'session' and event.data.get('reset'):
                self.strategy_generation += 1
                self.baselines.clear()
                self.recommenders.clear()
                self.recommendation = None
                self.last_signature = None
                self.selected = None
            self.state.advance(event.available_at)
            self.state.apply(event)
            self.refresh_panels()

    def tick(self) -> None:
        now = time.monotonic()
        dt = min(now - self.last_tick, 1.0)
        self.last_tick = now
        if self.app.screen is not self:
            return
        if self.seeking:
            return
        if self.replay and not self.paused:
            self.replay.advance(dt * self.speed)
            self.state = self.replay.state
            if self.replay.time >= self.replay.duration:
                self.paused = True
        elif self.mode == 'LIVE':
            self.state.advance(self.state.clock + dt)
        self.refresh_panels()

    def refresh_panels(self) -> None:
        state = self.state
        ordered = sorted(state.drivers.values(), key=lambda d: (d.position is None, d.position or 999, d.driver_id))
        if self.selected not in state.drivers:
            self.selected = ordered[0].driver_id if ordered else None
        lap = max((d.lap for d in ordered if d.lap is not None), default=None)
        clock = f'{int(state.clock) // 60:02}:{int(state.clock) % 60:02}'
        run = 'PAUSED' if self.paused and self.mode != 'LIVE' else ('RUNNING' if self.mode != 'LIVE' else state.feed_status)
        self.query_one('#race-header', Static).update(Text(f' RACE CONTROL  /  {self.mode}  /  LAP {shown(lap)}/{shown(state.total_laps)}  /  {state.track_status}  /  CLK {clock}', style=f'bold {AMBER}'))
        session_label = self.session.name if self.session else (state.session_name or 'Waiting for identified session')
        season = str(self.session.season) if self.session and self.session.season else '--'
        provenance = 'SYNTHETIC FIXTURE' if self.mode == 'DEMO' else ('RECONSTRUCTED EVENT TIMES' if self.mode == 'REPLAY' else 'FREE SOURCE / NO SYNTHETIC FALLBACK')
        self.query_one('#race-meta', Static).update(f'{season}  {session_label}  |  {run}  {self.speed:g}x  |  {provenance}')
        ids = [d.driver_id for d in ordered]
        table = self.query_one('#tower', DataTable)
        if ids != self.row_ids:
            table.clear()
            for driver in ordered:
                table.add_row(*self.tower_row(driver), key=driver.driver_id)
            self.row_ids = ids
            if self.selected in ids:
                table.move_cursor(row=ids.index(self.selected), scroll=False)
        else:
            for driver in ordered:
                for key, value in zip(('pos', 'driver', 'gap', 'tyre', 'lap'), self.tower_row(driver)):
                    if table.get_cell(driver.driver_id, key) != value:
                        table.update_cell(driver.driver_id, key, value)
        self.query_one('#circuit-map').refresh()
        driver = state.drivers.get(self.selected)
        if driver:
            self.render_driver(driver, ordered)
            signature = (driver.driver_id, driver.lap, driver.compound, driver.tyre_age, driver.last_lap, driver.in_pit, state.track_status,
                         state.feed_status, state.total_laps, tuple((d.driver_id, d.stops, d.in_pit, d.retired) for d in ordered), str(state.weather))
            now = time.monotonic()
            if signature != self.last_signature and not self.strategy_busy and now - self.last_strategy > 0.5:
                self.last_signature = signature
                self.last_strategy = now
                self.strategy_busy = True
                self.recommendation = None
                self.compute_strategy(driver.driver_id, self.strategy_generation, copy.deepcopy(state))
        notes = list(getattr(state, 'control_events', state.events))[-1:]
        text = '\n'.join(event_text(note) for note in notes)
        self.query_one('#race-events', Static).update(Text(f'{state.feed_status}  /  {state.source or self.mode}\n{text}', style=GREEN))

    def tower_row(self, d: Any) -> tuple:
        name = d.abbreviation or d.driver_id
        status = ' OUT' if d.retired else (' PIT' if d.in_pit else '')
        gap = f'+{d.lapped}L' if d.lapped else ('LEAD' if d.position == 1 else shown(d.gap))
        tyre = (str(d.compound)[:1] if d.compound else '?') + '/' + shown(d.tyre_age, 0)
        return shown(d.position), Text(name + status, style=f'bold {CYAN}' if d.driver_id == self.selected else ''), gap, tyre, shown(d.lap)

    def render_driver(self, driver: Any, ordered: list) -> None:
        idx = next(i for i, d in enumerate(ordered) if d.driver_id == driver.driver_id)
        ahead = ordered[idx - 1] if idx else None
        behind = ordered[idx + 1] if idx + 1 < len(ordered) else None
        out = Text()
        out.append(f'{driver.abbreviation or driver.driver_id}  {driver.name or ""}\n', f'bold {CYAN}')
        out.append(f'{driver.compound or "UNKNOWN"} / age {shown(driver.tyre_age)}  |  stint {shown(driver.stint)}\n')
        out.append(f'Last lap {shown(driver.last_lap, 3)}s  |  stops {shown(driver.stops)}\n')
        out.append(f'Ahead {ahead.abbreviation if ahead else "--"} / {shown(driver.interval if ahead else None)}s\n')
        out.append(f'Behind {behind.abbreviation if behind else "--"} / {shown(behind.interval if behind else None)}s\n')
        pace = list(getattr(driver, 'recent_laps', []))[-12:]
        if pace:
            values = [float(p) for p in pace if isinstance(p, (float, int))]
            if values:
                lo, hi = min(values), max(values)
                chars = '.:-=+*#' if self.app.ascii else '▁▂▃▄▅▆▇█'
                out.append('PACE ' + ''.join(chars[min(len(chars)-1, int((x-lo)/max(hi-lo, .01)*(len(chars)-1)))] for x in values), GREEN)
        weather = self.state.weather
        if weather:
            rain = weather.get('rainfall')
            out.append(f'\nOBSERVED {shown(weather.get("track_temp"))}° track / rain {shown(rain)}', MUTED)
        self.query_one('#driver-panel', Static).update(out)
        self.render_strategy()

    @on(DataTable.RowHighlighted, '#tower')
    def driver_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key.value in self.state.drivers:
            self.selected = event.row_key.value
            self.recommendation = None
            self.last_signature = None

    @work(thread=True, exclusive=True, group='strategy')
    def compute_strategy(self, driver_id: str, generation: int, state: RaceState) -> None:
        from .strategy import StrategySettings, plan_strategy, rules_for_event, LiveStrategy, load_plan, fit_cached_model
        try:
            baseline = self.baselines.get(driver_id)
            if baseline is None:
                settings = StrategySettings(total_laps=state.total_laps or 50, baseline_pace=60 if self.mode == 'DEMO' else 90)
                saved = self.app.saved_plans.get((self.session.season, self.session.round_number, driver_id)) if self.session else None
                if saved is None and self.session:
                    path = DATA_DIR / 'race_control' / 'plans' / f'{self.session.season or "demo"}-{self.session.round_number}-{driver_id}.json'
                    if path.exists():
                        try:
                            saved = load_plan(path)
                        except (ValueError, KeyError, TypeError):
                            pass
                pace = None
                if not saved and self.session and self.session.season:
                    pace, _ = fit_cached_model(self.app.repository, self.session.season, self.session.round_number, driver_id, settings)
                baseline = saved or plan_strategy(settings, rules_for_event(self.session.season if self.session else None, self.session.name if self.session else 'Unknown'), pace)
            engine = self.recommenders.get(driver_id) or LiveStrategy()
            recommendation = engine.update(state, driver_id, baseline)
            self.app.call_from_thread(self.strategy_ready, driver_id, generation, baseline, engine, recommendation, None)
        except Exception as exc:
            self.app.call_from_thread(self.strategy_ready, driver_id, generation, None, None, None, str(exc))

    def strategy_ready(self, driver_id: str, generation: int, baseline: Any, engine: Any, recommendation: Any, error: str | None) -> None:
        self.strategy_busy = False
        if not self.is_mounted:
            return
        if generation != self.strategy_generation:
            self.last_signature = None
            return
        if error:
            self.query_one('#strategy-panel', Static).update('Strategy unavailable: ' + error)
        else:
            self.baselines.setdefault(driver_id, baseline)
            self.recommenders[driver_id] = engine
            if self.selected == driver_id:
                self.recommendation = recommendation
                self.render_strategy()

    def render_strategy(self) -> None:
        baseline = self.baselines.get(self.selected)
        out = Text()
        out.append('ORIGINAL  ', AMBER)
        out.append_text(plan_text(baseline, compact=True))
        rec = self.recommendation
        if rec:
            out.append(f'\nNOW  {rec.action}  {rec.compound or ""}', f'bold {CYAN}')
            if rec.pit_window:
                out.append(f'  L{rec.pit_window[0]}-{rec.pit_window[1]}')
            out.append(f'  /  model advantage {shown(rec.advantage_seconds)}s\n')
            if rec.qualified:
                out.append('CONDITIONAL / assumptions or missing data\n', AMBER)
            if rec.rejoin:
                rejoin = rec.rejoin
                range_text = f'P{rejoin.low}–{rejoin.high}' if rejoin.low is not None else 'unknown / missing comparable gaps'
                out.append(f'Rejoin {range_text}  |  loss {rejoin.pit_loss:g} ±{rejoin.uncertainty:g}s\n', GREEN)
                out.append('Traffic ' + (', '.join(rejoin.nearby) or 'unknown / none close') + '\n', MUTED)
            out.append(rec.reason + '\n')
            if rec.rejoin:
                out.append(rec.rejoin.assumption, MUTED)
            if rec.options:
                minimum = min(value for _, value in rec.options)
                choices = dict(rec.options)
                out.append('\nMODEL COMPARISON / remaining time\n', AMBER)
                for action in ('STAY OUT', 'PIT NOW', 'PIT WITHIN A WINDOW'):
                    out.append(f'{action}: ' + (f'+{choices[action]-minimum:.1f}s' if action in choices else 'no feasible candidate') + '\n')
        self.query_one('#strategy-panel', Static).update(out)

    def action_pause(self) -> None:
        if self.replay:
            self.paused = not self.paused

    def action_faster(self) -> None:
        self.speed = min(64, self.speed * 2)

    def action_slower(self) -> None:
        self.speed = max(.25, self.speed / 2)

    def jump(self, method: str, value: float | None = None) -> None:
        if self.replay:
            self.strategy_generation += 1
            self.paused = True
            self.recommendation = None
            self.recommenders.clear()
            self.last_signature = None
            if len(self.replay.events) > 5000:
                target = value or 0.0
                if method == 'step_event':
                    target = next((e.available_at for e in self.replay.events if e.available_at > self.replay.time), self.replay.duration)
                elif method == 'step_lap':
                    lap = self.state.leader_lap or 0
                    target = next((e.available_at for e in self.replay.events if e.available_at > self.replay.time and e.kind == 'driver' and (e.data.get('lap') or 0) > lap), self.replay.duration)
                self.seeking = True
                self.query_one('#race-meta', Static).update('SEEKING / reconstructing timing and strategy as of the requested time…')
                self.seek_background(target, self.strategy_generation)
                return
            getattr(self.replay, method)(*(() if value is None else (value,)))
            self.state = self.replay.state
            self.refresh_panels()

    @work(thread=True, exclusive=True, group='seek')
    def seek_background(self, target: float, generation: int) -> None:
        replay = Replay(self.session)
        replay.seek(target)
        self.app.call_from_thread(self.seek_ready, replay, generation)

    def seek_ready(self, replay: Replay, generation: int) -> None:
        if self.is_mounted and generation == self.strategy_generation:
            self.replay, self.state = replay, replay.state
            self.seeking = False
            self.refresh_panels()

    def action_step(self) -> None:
        self.jump('step_event')

    def action_lap(self) -> None:
        self.jump('step_lap')

    def action_restart(self) -> None:
        self.jump('restart')

    def action_rewind(self) -> None:
        self.jump('seek', max(0, self.state.clock - 30))

    def action_forward(self) -> None:
        self.jump('seek', self.state.clock + 30)

    def action_details(self) -> None:
        self.toggle_class('details')

    def action_events(self) -> None:
        self.app.push_screen(HelpScreen('RACE CONTROL EVENTS / AS OF SESSION CLOCK', '\n'.join(event_text(x) for x in getattr(self.state, 'control_events', self.state.events))))

    def action_save(self) -> None:
        from .strategy import save_plan
        plan = self.baselines.get(self.selected)
        if plan:
            session_key = f'{self.session.season or "demo"}-{self.session.round_number}' if self.session else 'live'
            path = DATA_DIR / 'race_control' / 'plans' / f'{session_key}-{self.selected}.json'
            save_plan(plan, path)
            self.notify(f'Saved original plan: {path.name}')


class PlannerScreen(Screen):
    BINDINGS = [Binding('ctrl+enter', 'calculate', 'Compare', show=False)]
    def __init__(self, season: int | None, race: dict, entries: list[dict]):
        super().__init__()
        self.season = season
        self.race = race
        self.entries = entries
        self.result = None
        self.busy = False
        self.diagnostics = ''
        self.input_revision = 0

    def compose(self) -> ComposeResult:
        from .strategy import rules_for_event
        rules = rules_for_event(self.season, self.race.get('name', ''))
        yield Static(f'RACE CONTROL  /  PRE-RACE STRATEGY  /  {self.season or "DEMO"}', classes='masthead')
        yield Static(self.race.get('name', 'Synthetic engineering circuit'), classes='hint')
        with Horizontal(id='planner-body'):
            with VerticalScroll(id='planner-inputs'):
                yield Label('DRIVER / FROM SESSION ENTRIES', classes='heading')
                yield Select([(f"{e.get('abbreviation', e['driver_id'])}  {e.get('name', '')}", e['driver_id']) for e in self.entries], allow_blank=False, id='plan-driver')
                yield Label('PACE MODEL / source preference')
                yield Select([('Fit cached practice / manual fallback', 'fit'), ('Use manual pace and degradation', 'manual')], value='fit', allow_blank=False, id='pace-basis')
                for key, label, value in [
                    ('laps', 'Scheduled laps [manual]', str(self.race.get('total_laps') or 50)),
                    ('pace', 'Baseline pace seconds [manual]', '60' if self.season is None else '90'),
                    ('pit-loss', 'Green pit loss seconds [manual]', '22'),
                    ('sc-loss', 'SC pit loss seconds [manual]', '12'),
                    ('vsc-loss', 'VSC pit loss seconds [manual]', '16'),
                    ('inventory', 'Assumed sets: soft,medium,hard', '2,2,2'),
                    ('wet-inventory', 'Assumed sets: intermediate,wet', '3,2'),
                    ('degradation', 'Degradation s/lap: S,M,H [manual]', '.12,.065,.035'),
                    ('fuel', 'Fuel pace correction s/lap [manual]', '.045'),
                    ('traffic', 'Traffic penalty per stop s [manual]', '1.5'),
                    ('sc-probability', 'SC scenario probability [manual]', '.3'),
                    ('min-compounds', 'Minimum dry compounds [rule]', str(rules.min_dry_compounds)),
                    ('min-sets', 'Minimum tyre sets [rule]', str(rules.min_sets)),
                    ('max-tyre-laps', 'Event tyre age limit [blank = none]', str(rules.max_tyre_laps or '')),
                    ('seed', 'Monte Carlo seed', '2026'),
                ]:
                    yield Label(label, markup=False)
                    yield Input(value, id=key)
                yield Label('WEATHER / USER SCENARIO')
                yield Select([('Dry scenario', 'dry'), ('Wet scenario', 'wet'), ('Changeable scenario', 'changeable')], value='dry', allow_blank=False, id='plan-weather')
            with VerticalScroll(id='planner-results'):
                yield Panel('STRATEGY COMPARISON', 'Edit assumptions and compare tyre sequences.\n\nObjective: minimum expected race time within the evaluated model.\n\nInventory is assumed; no team stock data is available.\nDriver selection identifies the plan; manual pace is shared until edited.', id='plan-output')
        with Horizontal(classes='button-row'):
            yield Button('Compare strategies', id='calculate-plan', variant='primary')
            yield Button('Save original plan', id='save-plan')
        yield Static('All lap counts, losses and pace inputs above are explicit assumptions unless noted.', id='plan-status', classes='hint')
        yield Footer()

    @on(Button.Pressed, '#calculate-plan')
    def calculate(self) -> None:
        from .strategy import StrategySettings
        if self.busy:
            return
        try:
            laps = int(self.query_one('#laps', Input).value)
            pace = float(self.query_one('#pace', Input).value)
            loss = float(self.query_one('#pit-loss', Input).value)
            sc = float(self.query_one('#sc-loss', Input).value)
            vsc = float(self.query_one('#vsc-loss', Input).value)
            inventory = tuple(int(v.strip()) for v in self.query_one('#inventory', Input).value.split(','))
            wet_inventory = tuple(int(v.strip()) for v in self.query_one('#wet-inventory', Input).value.split(','))
            if not 3 <= laps <= 120 or not 30 <= pace <= 300 or not all(0 < x <= 90 for x in (loss, sc, vsc)):
                raise ValueError('Use 3–120 laps, 30–300s pace and pit losses between 0 and 90s.')
            if len(inventory) != 3 or any(v < 0 or v > 8 for v in inventory):
                raise ValueError('Available sets need three counts from 0 to 8, e.g. 2,2,2.')
            if len(wet_inventory) != 2 or any(v < 0 or v > 8 for v in wet_inventory):
                raise ValueError('Wet sets need two counts from 0 to 8, e.g. 3,2.')
            seed = int(self.query_one('#seed', Input).value)
            if not 0 <= seed <= 2**32 - 1:
                raise ValueError('Seed must be between 0 and 4294967295.')
            weather = str(self.query_one('#plan-weather', Select).value)
            degradation = tuple(float(v.strip()) for v in self.query_one('#degradation', Input).value.split(','))
            if len(degradation) != 3:
                raise ValueError('Enter three degradation values: soft, medium, hard.')
            settings = StrategySettings(total_laps=laps, baseline_pace=pace, green_pit_loss=loss, sc_pit_loss=sc, vsc_pit_loss=vsc,
                                        available_sets=tuple(zip(('SOFT','MEDIUM','HARD'), inventory)) + tuple(zip(('INTERMEDIATE','WET'), wet_inventory)), seed=seed,
                                        degradation=tuple(zip(('SOFT','MEDIUM','HARD'), degradation)) + (('INTERMEDIATE', .07), ('WET', .045)),
                                        fuel_correction=float(self.query_one('#fuel', Input).value), traffic_penalty=float(self.query_one('#traffic', Input).value),
                                        safety_car_probability=float(self.query_one('#sc-probability', Input).value),
                                        weather='wet' if weather == 'wet' else 'dry', rain_probability=.5 if weather == 'changeable' else 0)
            minimum = int(self.query_one('#min-compounds', Input).value)
            sets = int(self.query_one('#min-sets', Input).value)
            tyre_limit = self.query_one('#max-tyre-laps', Input).value.strip()
            tyre_limit = int(tyre_limit) if tyre_limit else None
            if not 1 <= minimum <= 3 or not 1 <= sets <= 4 or (tyre_limit is not None and not 1 <= tyre_limit <= 120):
                raise ValueError('Rules need 1–3 compounds, 1–4 sets, and a tyre limit of 1–120 or blank.')
            self.rule_overrides = dict(min_dry_compounds=1 if weather == 'wet' else minimum, min_sets=sets, max_tyre_laps=tyre_limit)
            self.plan_driver = str(self.query_one('#plan-driver', Select).value)
        except ValueError as exc:
            self.query_one('#plan-status', Static).update(f'Input: {exc}')
            return
        self.busy = True
        self.query_one('#plan-status', Static).update('Evaluating feasible sequences with shared seeded scenarios…')
        self.solve(settings, self.plan_driver, self.input_revision, dict(self.rule_overrides), self.query_one('#pace-basis', Select).value == 'fit')

    def action_calculate(self) -> None:
        self.calculate()

    @work(thread=True, exclusive=True)
    def solve(self, settings: Any, driver: str, revision: int, overrides: dict, fit_cached: bool) -> None:
        from .strategy import plan_strategy, rules_for_event, fit_cached_model
        try:
            rules = rules_for_event(self.season, self.race.get('name', ''), wet=settings.weather == 'wet')
            changes = {key: value for key, value in overrides.items() if value != getattr(rules, key)}
            rules = replace(rules, **overrides)
            if changes:
                rules = replace(rules, verified=False, description=rules.description + '; MANUAL OVERRIDE: ' + ', '.join(f'{k}={v}' for k,v in changes.items()))
            pace = None
            diagnostic = ''
            if self.season and fit_cached:
                pace, diagnostics = fit_cached_model(self.app.repository, self.season, self.race.get('round', self.race.get('round_number')), driver, settings)
                diagnostic = diagnostics['summary']
            result = plan_strategy(settings, rules, pace)
            self.app.call_from_thread(self.solved, result, None, revision, diagnostic)
        except Exception as exc:
            self.app.call_from_thread(self.solved, None, str(exc), revision, '')

    def solved(self, result: Any, error: str | None, revision: int, diagnostic: str) -> None:
        self.busy = False
        if not self.is_mounted:
            return
        if revision != self.input_revision:
            self.query_one('#plan-status', Static).update('Inputs changed during calculation. Compare again with the new values.')
            return
        self.result = result
        self.diagnostics = diagnostic
        output = plan_text(result) if result else Text('No feasible plan: ' + str(error))
        if result:
            output.append('\n' + self.diagnostics + '\n' + result.rules.description, MUTED)
        self.query_one('#plan-output', Static).update(output)
        self.query_one('#plan-status', Static).update('Comparison ready. Save to retain the original plan for this driver.' if result else str(error))

    @on(Button.Pressed, '#save-plan')
    def save(self) -> None:
        from .strategy import save_plan
        if self.result is None:
            self.query_one('#plan-status', Static).update('Compare strategies before saving a plan.')
            return
        driver = str(self.query_one('#plan-driver', Select).value)
        rnd = self.race.get('round', self.race.get('round_number', 0))
        key = (self.season, rnd, driver)
        self.app.saved_plans[key] = self.result
        path = DATA_DIR / 'race_control' / 'plans' / f'{self.season or "demo"}-{rnd}-{driver}.json'
        save_plan(self.result, path)
        self.query_one('#plan-status', Static).update(f'Original plan saved locally: {path.name}')

    @on(Input.Changed)
    @on(Select.Changed)
    def inputs_changed(self) -> None:
        self.input_revision += 1
        if self.result is not None:
            self.result = None
            self.query_one('#plan-status', Static).update('Inputs changed. Compare again before saving.')


class SettingsScreen(Screen):
    def compose(self) -> ComposeResult:
        yield Static('RACE CONTROL  /  DATA STATUS & DISPLAY', classes='masthead')
        with VerticalScroll(id='settings-body'):
            yield Panel('LOCAL DATA', f'Project: {PROJECT_ROOT}\nFastF1 cache: {DATA_DIR / "cache"}\nTiming replay: {DATA_DIR / "cache" / "race_control"}\nPlans / logs: {DATA_DIR / "race_control"}\n\nLaunch performs no download or model training.\nLive transport attempts are bounded. A connection is not proof of timing.\nThe offline fixture is always labelled DEMO.\nArchive feed timestamps approximate timing checkpoints; receipt times unknown.')
            yield Label('VISUAL UPDATES / independent of source update rate')
            yield Select([('8 fps', 8), ('10 fps', 10), ('12 fps', 12)], value=self.app.fps, allow_blank=False, id='fps')
            yield Button('Toggle ASCII drawing', id='toggle-ascii')
            yield Button('Toggle low colour', id='toggle-colour')
            yield Static('', id='settings-status', classes='hint')
        yield Footer()

    @on(Select.Changed, '#fps')
    def fps_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, int):
            self.app.fps = event.value

    @on(Button.Pressed)
    def change(self, event: Button.Pressed) -> None:
        if event.button.id == 'toggle-ascii':
            self.app.ascii = not self.app.ascii
            self.app.set_class(self.app.ascii, 'ascii-mode')
        else:
            self.app.low_colour = not self.app.low_colour
            self.app.set_class(self.app.low_colour, 'low-colour')
        self.query_one('#settings-status', Static).update(f'ASCII {self.app.ascii}  /  low colour {self.app.low_colour}')


class ToolsScreen(Screen):
    def compose(self) -> ComposeResult:
        yield Static('RACE CONTROL  /  EXISTING PREDICTOR & DATA PIPELINE', classes='masthead')
        with Horizontal(classes='form-row'):
            yield Label('Season', classes='field-label')
            yield Input(str(datetime.now().year), id='tool-season')
            yield Label('Race / round', classes='field-label')
            yield Input('next', id='tool-race')
            yield Select([('Weather: auto', 'auto'), ('Weather: reference', 'reference'), ('Weather: dry', 'dry'), ('Weather: mixed', 'mixed'), ('Weather: wet', 'wet')], value='auto', allow_blank=False, id='tool-weather')
        with Horizontal(classes='form-row'):
            yield Label('Grid penalties', classes='field-label')
            yield Input('', placeholder='Optional: RUS=back,HAD=back (or =pit, =5)', id='tool-grid-penalties')
        with Horizontal(classes='form-row'):
            yield Label('Backfill from', classes='field-label')
            yield Input('Australia', id='tool-from-race')
            yield Label('Through', classes='field-label')
            yield Input('Bahrain', id='tool-through-race')
        yield OptionList(
            Option('PREDICT / named race or next, cutoff now', id='predict'),
            Option('SEASON BACKTEST / preceding history retained', id='evaluate'),
            Option('REFRESH / selected season and race range; resume saved sessions', id='refresh'),
            Option('BACKFILL LOG / saved and pending sessions', id='progress'),
            Option('RACE DIRECTORY / discover published sessions', id='directory'),
            Option('QUICK HISTORY / selected season; qualifying and result summaries', id='summary'),
            Option('FORECAST BACKTEST / selected season; probabilities vs actual', id='forecast-evaluate'),
            Option('FORECAST / RESULTS / inspect saved forecasts and visual comparisons', id='forecasts'),
            id='tool-menu')
        yield Static('Select a tool and press Enter. First downloads and backtests may take several minutes.', classes='hint')
        yield Static('', id='tool-status', classes='hint')
        with VerticalScroll(id='tool-output-scroll'):
            yield Static('', id='tool-output', markup=False)
        yield Footer()

    def __init__(self):
        super().__init__()
        self.process = None
        self.busy = False

    def on_resize(self) -> None:
        self.set_class(self.size.width < 100 or self.size.height < 30, 'compact')

    def on_unmount(self) -> None:
        if self.process and self.process.returncode is None:
            self.process.terminate()

    @on(OptionList.OptionSelected, '#tool-menu')
    def run_tool(self, event: OptionList.OptionSelected) -> None:
        if self.busy:
            return
        if event.option.id == 'forecasts':
            self.app.open_mode('forecasts')
            return
        if event.option.id == 'directory':
            self.app.push_screen(SessionScreen('replay'))
            return
        try:
            year = int(self.query_one('#tool-season', Input).value)
            if not 1950 <= year <= datetime.now().year:
                raise ValueError
        except ValueError:
            self.query_one('#tool-status', Static).update('Enter a historical or current season in the Season field.')
            return
        self.busy = True
        self.execute_tool(str(event.option.id), year, self.query_one('#tool-race', Input).value.strip() or 'next')

    @work(exclusive=True)
    async def execute_tool(self, action: str, year: int, race: str) -> None:
        self.query_one('#tool-status', Static).update(f'{action.upper()} / running in separate process. Esc returns and stops the task.')
        weather = str(self.query_one('#tool-weather', Select).value)
        commands = [['predict', '--season', str(year), '--race', race, '--cutoff', 'now', '--weather', weather]]
        if action == 'predict':
            penalties = self.query_one('#tool-grid-penalties', Input).value
            for penalty in penalties.split(','):
                if penalty.strip():
                    commands[0].extend(['--grid-penalty', penalty.strip()])
        if action == 'evaluate':
            commands = [['evaluate']]
        elif action == 'forecast-evaluate':
            commands = [['forecast-backtest', '--season', str(year)]]
        elif action == 'refresh':
            first = self.query_one('#tool-from-race', Input).value.strip() or 'Australia'
            last = self.query_one('#tool-through-race', Input).value.strip() or 'Bahrain'
            commands = [['ingest', '--seasons', str(year), '--from-race', first, '--through-race', last], ['tabularize'], ['features']]
        elif action == 'progress':
            commands = [['ingest-status']]
        elif action == 'summary':
            commands = [['ingest-summary', '--seasons', str(year)], ['tabularize'], ['features']]
        lines: list[str] = []
        try:
            for args in commands:
                self.process = await asyncio.create_subprocess_exec(sys.executable, str(PROJECT_ROOT / 'run_pipeline.py'), *args,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, cwd=str(PROJECT_ROOT))
                while raw := await self.process.stdout.readline():
                    lines.append(raw.decode(errors='replace').rstrip())
                    lines = lines[-150:]
                    if self.is_mounted:
                        self.query_one('#tool-output', Static).update('\n'.join(lines))
                result = await self.process.wait()
                if result:
                    raise ValueError(f'Pipeline exited {result}; see output above.')
            if action == 'evaluate':
                from .tools import season_summary
                summary = await asyncio.to_thread(season_summary, year)
                self.query_one('#tool-output', Static).update(summary)
            elif action == 'predict':
                # Present the result above routine source logs once successful.
                # Keep the subprocess's exact output rather than rereading a
                # shared prediction file that another process might replace.
                first = next((i for i, line in enumerate(lines)
                              if line.startswith(('Selected:', 'History:'))), 0)
                self.query_one('#tool-output', Static).update('\n'.join(lines[first:]))
            self.query_one('#tool-status', Static).update('Complete. Existing pipeline output has been saved in data/processed.')
            output = self.query_one('#tool-output-scroll', VerticalScroll)
            output.scroll_home(animate=False)
            output.focus()
            if action == 'forecast-evaluate':
                self.app.open_mode('forecasts')
        except asyncio.CancelledError:
            if self.process and self.process.returncode is None:
                self.process.terminate()
            raise
        except Exception as exc:
            if self.is_mounted:
                self.query_one('#tool-status', Static).update(str(exc))
        finally:
            self.busy = False


class RaceControlApp(App):
    TITLE = 'RACE CONTROL'
    SUB_TITLE = 'Local strategy workstation'
    CSS_PATH = 'terminal.tcss'
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        Binding('p', 'plan', 'Plan'), Binding('l', 'live', 'Live'), Binding('r', 'replay', 'Replay'),
        Binding('f', 'forecasts', 'Forecast', show=False),
        Binding('d', 'demo', 'Demo', show=False), Binding('escape', 'back', 'Back'),
        Binding('question_mark', 'help', 'Help'), Binding('q', 'quit', 'Quit'),
        Binding('ctrl+c', 'quit', 'Quit', show=False, priority=True),
        Binding('ctrl+d', 'quit', 'Quit', show=False, priority=True),
        Binding('ctrl+s', 'screenshot', 'Export', show=False),
    ]

    def __init__(self, demo: bool = False, ascii_mode: bool = False, fps: int = 10):
        super().__init__()
        self.start_demo = demo
        self.ascii = ascii_mode or os.environ.get('TERM') == 'dumb'
        self.low_colour = 'NO_COLOR' in os.environ
        self.fps = fps
        self.saved_plans: dict = {}
        self._repository = None

    def get_line_filters(self):
        filters = list(super().get_line_filters())
        if getattr(self, 'low_colour', False):
            filters.append(Monochrome())
        if getattr(self, 'ascii', False):
            filters.append(ASCIIFilter())
        return filters

    @property
    def repository(self):
        if self._repository is None:
            from .data import RaceRepository
            self._repository = RaceRepository()
        return self._repository

    def on_mount(self) -> None:
        self.theme = 'textual-dark'
        self.set_class(self.low_colour, 'low-colour')
        self.set_class(self.ascii, 'ascii-mode')
        self.push_screen(HomeScreen())
        if self.start_demo:
            self.open_demo()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if isinstance(self.focused, Input) and action in {'plan','live','replay','demo','forecasts','quit','help'}:
            return False if action != 'quit' else True
        return True

    def open_mode(self, mode: str) -> None:
        if mode == 'demo':
            self.open_demo()
        elif mode == 'quit':
            self.exit()
        elif mode == 'live':
            self.push_screen(WallScreen(None, 'LIVE'))
        elif mode == 'settings':
            self.push_screen(SettingsScreen())
        elif mode == 'tools':
            self.push_screen(ToolsScreen())
        elif mode == 'forecasts':
            from .forecast_ui import ForecastScreen
            self.push_screen(ForecastScreen())
        else:
            self.push_screen(SessionScreen(mode))

    def open_demo(self, planner: bool = False) -> None:
        session = demo_session()
        if planner:
            replay = Replay(session)
            entries = [{'driver_id':d.driver_id, 'abbreviation':d.abbreviation, 'name':d.name} for d in replay.state.drivers.values()]
            self.push_screen(PlannerScreen(None, {'name':session.name, 'total_laps':session.total_laps, 'round':session.round_number}, entries))
        else:
            self.push_screen(WallScreen(session, 'DEMO'))

    def action_plan(self) -> None:
        self.open_mode('plan')

    def action_live(self) -> None:
        self.open_mode('live')

    def action_replay(self) -> None:
        self.open_mode('replay')

    def action_forecasts(self) -> None:
        self.open_mode('forecasts')

    def action_demo(self) -> None:
        self.open_demo()

    def action_back(self) -> None:
        if len(self.screen_stack) > 2:
            self.pop_screen()
        else:
            self.query_one('#home-menu', OptionList).focus()

    def action_help(self) -> None:
        self.push_screen(HelpScreen())

    def action_screenshot(self) -> None:
        target = PROJECT_ROOT / 'reports'
        target.mkdir(exist_ok=True)
        path = self.save_screenshot(path=str(target))
        self.notify(f'Exported {Path(path).name}')


def launch(*, demo: bool = False, ascii_mode: bool = False, fps: int = 10) -> None:
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print('RACE CONTROL needs an interactive terminal. Run uv run python run_pipeline.py in a terminal, or use --help for pipeline commands.')
        return
    log_dir = DATA_DIR / 'race_control'
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(log_dir / 'application.log', maxBytes=1_000_000, backupCount=2)
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s'))
    for name in ('', 'fastf1'):
        logger = logging.getLogger(name)
        logger.handlers = [handler]
    try:
        RaceControlApp(demo=demo, ascii_mode=ascii_mode, fps=fps).run()
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        handler.close()
