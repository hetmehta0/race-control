"""Probability forecasts and honest, visual race-by-race result comparisons."""
from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any

import pandas as pd
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.screen import Screen
from textual.widgets import Button, DataTable, Footer, Select, Static, OptionList
from textual.widgets.option_list import Option
from .forecast_art import grid_label, qualifying_label, race_card, retirement_watch
from src.models.forecast_order import ORDER_LABELS, order_forecast
from src.evaluation.forecast import prepare_race_comparison

from .forecast_data import ForecastRace, load_forecast_catalogue

AMBER, GREEN, CYAN, MUTED = '#e7b55c', '#91c995', '#79d7df', '#869394'


def number(value: Any, digits: int = 1) -> str:
    try:
        return f'{float(value):.{digits}f}' if math.isfinite(float(value)) else '--'
    except (ValueError, TypeError):
        return '--'


def percent(value: Any, digits: int = 1) -> str:
    try:
        return f'{float(value) * 100:.{digits}f}%' if math.isfinite(float(value)) else '--'
    except (ValueError, TypeError):
        return '--'


def driver_label(row: pd.Series) -> str:
    for field in ('abbreviation', 'driver_abbreviation', 'driver_code', 'driver_name', 'driver_id'):
        value = row.get(field)
        if value is not None and str(value).strip() and str(value).lower() != 'nan':
            return str(value).replace('_', ' ').upper()[:18]
    return '--'


def error_bar(value: Any) -> Text:
    """Signed error is forecast rank minus actual: positive = beat forecast."""
    if number(value) == '--':
        return Text('AWAITING', style=MUTED)
    error = int(round(float(value)))
    if not error:
        return Text('= EXACT', style=CYAN)
    direction, style = ('+', GREEN) if error > 0 else ('-', AMBER)
    return Text(f'{direction * min(abs(error), 6):6} {error:+d}', style=style)


class ForecastScreen(Screen):
    BINDINGS = [Binding('v', 'toggle_view', 'Results'), Binding('a', 'toggle_art', 'ASCII / Table'), Binding('f5', 'reload', 'Reload')]

    def __init__(self, directory: Path | None = None):
        super().__init__()
        self.directory = directory
        self.races: list[ForecastRace] = []
        self.current: ForecastRace | None = None
        self.results_view = False
        self.ascii_view = True
        self.display_rows = None
        self.loading_forecasts = True
        self.load_warnings: list[str] = []

    def compose(self) -> ComposeResult:
        yield Static('RACE CONTROL  /  FORECAST & RESULTS', classes='masthead')
        with Horizontal(id='forecast-controls'):
            yield Select([], prompt='Loading cached forecasts…', id='forecast-race')
            yield Button(Text('Results [V]'), id='forecast-toggle')
        with Horizontal(id='forecast-order-controls'):
            yield Select([('Saved prediction', 'saved'), *[(label, key) for key, label in ORDER_LABELS.items()]],
                         value='saved', allow_blank=False, id='forecast-order')
            yield Button(Text('Table [A]'), id='forecast-art-toggle')
        yield Static('Reading local forecasts and results…', id='forecast-source', markup=False)
        yield Static('', id='forecast-summary')
        yield DataTable(id='forecast-table', cursor_type='row', zebra_stripes=True)
        yield OptionList(id='forecast-art')
        details = Static('', id='forecast-driver', markup=False)
        details.can_focus = True
        yield details
        yield Static('UP/DOWN DRIVER  A ART/TABLE  V RESULTS  TAB ORDER  F5 RELOAD  ESC BACK', id='forecast-hint')
        yield Footer()

    def on_mount(self) -> None:
        self.on_resize()
        self.action_reload()

    def on_resize(self) -> None:
        self.set_class(self.size.width < 100 or self.size.height < 30, 'compact')
        if self.current is not None:
            self.render_table()

    def action_reload(self) -> None:
        self.load_forecasts()

    @work(exclusive=True)
    async def load_forecasts(self) -> None:
        self.loading_forecasts = True
        try:
            races, warnings = await asyncio.to_thread(load_forecast_catalogue, self.directory)
        except Exception as exc:
            races, warnings = [], [f'Could not read local forecasts: {exc}']
        if not self.is_mounted:
            return
        self.races = races
        self.load_warnings = warnings
        self.loading_forecasts = False
        selector = self.query_one('#forecast-race', Select)
        if not races:
            selector.set_options([])
            selector.prompt = 'No probabilistic forecasts saved'
            self.query_one('#forecast-source', Static).update('No cached probabilistic forecast yet. Existing ordinal predictions remain in Data Tools.')
            self.query_one('#forecast-summary', Static).update(
                'Generate: uv run python run_pipeline.py predict --season YEAR --race RACE\n'
                'Compare: uv run python run_pipeline.py forecast-backtest --season YEAR')
            self.query_one('#forecast-driver', Static).update('\n'.join(warnings[:2]) or 'Commands use cached qualifying/results. Nothing is downloaded by this screen.')
            return
        previous = self.current.key if self.current else None
        selector.set_options([(race.label, race.key) for race in races])
        selector.value = previous if any(r.key == previous for r in races) else races[0].key
        self.select_race(str(selector.value))
        self.query_one('#forecast-art' if self.ascii_view else '#forecast-table').focus()

    @on(Button.Pressed, '#forecast-art-toggle')
    def art_pressed(self) -> None:
        self.action_toggle_art()

    def action_toggle_art(self) -> None:
        self.ascii_view = not self.ascii_view
        self.render_table()
        self.query_one('#forecast-art' if self.ascii_view else '#forecast-table').focus()

    @on(Select.Changed, '#forecast-order')
    def order_changed(self) -> None:
        if self.current is not None:
            self.select_race(self.current.key)

    @on(OptionList.OptionHighlighted, '#forecast-art')
    def art_highlight(self, event: OptionList.OptionHighlighted) -> None:
        if self.display_rows is not None:
            match = self.display_rows.index[self.display_rows.driver_id.eq(event.option.id)].tolist()
            if match:
                self.query_one('#forecast-table', DataTable).move_cursor(row=match[0])
                self.update_driver()

    @on(Select.Changed, '#forecast-race')
    def race_changed(self, event: Select.Changed) -> None:
        if event.value is not Select.BLANK:
            self.select_race(str(event.value))

    def select_race(self, key: str) -> None:
        self.current = next((race for race in self.races if race.key == key), None)
        if self.current is None:
            return
        source = self.current.source
        if source == 'HISTORICAL SIMULATION':
            source += ' / walk-forward; reconstructed cutoff, not a forecast saved before this race'
        elif source == 'RETROSPECTIVE FORECAST':
            source += ' / generated after the prediction cutoff; not an original pre-race record'
        else:
            source += ' / forecast snapshot; results added separately when available'
        if self.load_warnings:
            source += f' / {len(self.load_warnings)} unreadable cache file(s) skipped'
        self.query_one('#forecast-source', Static).update(source)
        self.render_table()

    @on(Button.Pressed, '#forecast-toggle')
    def toggle_pressed(self) -> None:
        self.action_toggle_view()

    def action_toggle_view(self) -> None:
        self.results_view = not self.results_view
        self.query_one('#forecast-toggle', Button).label = Text('Forecast [V]' if self.results_view else 'Results [V]')
        self.render_table()

    def render_table(self) -> None:
        if self.current is None:
            return
        table = self.query_one('#forecast-table', DataTable)
        selected = table.cursor_row
        table.clear(columns=True)
        rows, summary = self.current.rows, self.current.summary
        ordering = str(self.query_one('#forecast-order', Select).value)
        if ordering != 'saved':
            try:
                rows = order_forecast(rows, ordering)
                actual = rows[['season', 'round', 'driver_id', 'race_start', 'actual_position', 'actual_dnf']].rename(columns={'actual_position':'finish_position', 'actual_dnf':'is_dnf'})
                rows, summary = prepare_race_comparison(rows, actual if rows.actual_position.notna().any() else None)
            except ValueError as exc:
                self.query_one('#forecast-source', Static).update(str(exc))
        self.display_rows = rows.sort_values('predicted_position', kind='stable').reset_index(drop=True)
        table.display = not self.ascii_view
        self.set_class(self.ascii_view, 'ascii-forecast')
        art = self.query_one('#forecast-art', OptionList)
        art.display = self.ascii_view
        self.query_one('#forecast-art-toggle', Button).label = Text('Table [A]' if self.ascii_view else 'ASCII [A]')
        compact = self.has_class('compact')
        columns = [('DRIVER', 10 if compact else 18), ('QUAL', 4), ('GRID', 4), ('PRED', 4)]
        if self.results_view:
            columns += [('ACT', 4), ('BEAT / MISS', 11), ('EXP', 4), ('80% RANGE', 9), ('DNF', 6)]
            if not compact:
                columns += [('WIN', 6), ('POD', 6)]
        else:
            columns += [('EXP', 4), ('80% RANGE', 9), ('DNF', 6), ('WIN', 6), ('POD', 6)]
            if not compact:
                columns += [('ACT', 4)]
        for name, width in columns:
            table.add_column(name, width=width)
        ordered = rows.sort_values('predicted_position', kind='stable')
        art_selected = art.highlighted or 0
        art.clear_options()
        art.add_options([Option(race_card(row, len(rows), self.size.width - 8, driver_label(row)), id=str(row.driver_id)) for _, row in ordered.iterrows()])
        art.highlighted = min(art_selected, max(0, len(rows) - 1))
        art.border_title = 'ASCII RACE DUEL / P forecast [o=o]  A actual [O=O] / left = P1'
        for _, row in ordered.iterrows():
            label = driver_label(row)
            values = [label, qualifying_label(row), grid_label(row), number(row.get('predicted_position'), 0)]
            common = [number(row.get('expected_finish')), f"{number(row.get('finish_p10'), 0)}–{number(row.get('finish_p90'), 0)}",
                      percent(row.get('predicted_dnf_prob')), percent(row.get('win_probability')), percent(row.get('podium_probability'))]
            if self.results_view:
                values += [number(row.get('actual_position'), 0), error_bar(row.get('prediction_error')), *(common[:3] if compact else common)]
            else:
                values += common
                if not compact:
                    values += [number(row.get('actual_position'), 0)]
            table.add_row(*values, key=str(row['driver_id']))
        table.border_title = 'ACTUAL vs FORECAST  /  + beat forecast; - finished worse' if self.results_view else 'RACE PROBABILITIES / QUAL = qualifying; GRID = start; PIT = pit lane'
        table.move_cursor(row=min(selected, max(0, table.row_count - 1)))
        status = summary.get('status', 'awaiting_results')
        text = Text()
        if status == 'complete' or summary.get('mae') is not None:
            text.append(f"ERROR (places)   Model {number(summary.get('mae'), 2)}  |  Qualifying {number(summary.get('grid_mae'), 2)}  |  Mean {number(summary.get('expected_finish_mae'), 2)}\n", GREEN)
            text.append(f"BRIER  Win {number(summary.get('winner_brier'), 3)}  Podium {number(summary.get('podium_brier'), 3)}  DNF {number(summary.get('dnf_brier'), 3)}  |  80% cover {percent(summary.get('coverage_80'))}\n", MUTED)
            text.append('Lower error / Brier is better. One race is a small sample.', MUTED)
        else:
            text.append('RESULTS PENDING  /  No complete matching classification available.\n', AMBER)
            basis = str(rows.prediction_order.iloc[0]) if 'prediction_order' in rows else 'mean (legacy saved forecast)'
            text.append(f'Order: {basis}. Expected finish and win odds are separate estimates.', MUTED)
        if self.current.notice:
            text = Text(self.current.notice, style=AMBER)
        if self.ascii_view:
            watch = retirement_watch(rows).splitlines()[1:]
            basis = str(rows.prediction_order.iloc[0]) if 'prediction_order' in rows else 'mean'
            headline = f"{ORDER_LABELS.get(basis, basis).upper()} | MAE {number(summary.get('mae'), 2)} / QUAL {number(summary.get('grid_mae'), 2)} | DNF WATCH"
            text = Text(headline + '\n' + '\n'.join(watch), style=AMBER)
        self.query_one('#forecast-summary', Static).update(text)
        self.update_driver()

    @on(DataTable.RowHighlighted, '#forecast-table')
    def highlight_driver(self) -> None:
        self.update_driver()

    def update_driver(self) -> None:
        if self.current is None:
            return
        table = self.query_one('#forecast-table', DataTable)
        rows = self.display_rows if self.display_rows is not None else self.current.rows.sort_values('predicted_position', kind='stable')
        if not len(rows) or table.cursor_row >= len(rows):
            return
        row = rows.iloc[table.cursor_row]
        text = Text()
        text.append(f"{driver_label(row)} | QUAL {qualifying_label(row)} > GRID {grid_label(row)} > FORECAST {number(row.get('predicted_position'), 0)} > ACTUAL {number(row.get('actual_position'), 0)}\n", f'bold {CYAN}')
        penalty = row.get('grid_penalty')
        if penalty is not None and pd.notna(penalty) and str(penalty).strip():
            text.append(f'Grid change: {penalty}\n', AMBER)
        source = row.get('grid_source')
        if source is None or pd.isna(source) or not str(source).strip() or source == 'qualifying_order':
            source = 'Qualifying assumed; starting grid unconfirmed in saved forecast'
        elif source == 'manual_penalties':
            source = 'Manual penalty scenario'
        text.append(f'Grid basis: {source}\n', MUTED)
        if self.results_view and number(row.get('prediction_error')) != '--':
            text.append('RACE OUTCOME  ')
            text.append_text(error_bar(row.get('prediction_error')))
            retired = row.get('actual_dnf')
            dnf = '--' if retired is None or pd.isna(retired) else 'YES' if bool(retired) else 'NO'
            text.append(f" places  |  Qual error {number(abs(row.get('grid_error', float('nan'))), 0)}  |  DNF {dnf}\n")
        else:
            text.append(f"DNF {percent(row.get('predicted_dnf_prob'))} | Win {percent(row.get('win_probability'))} | Podium {percent(row.get('podium_probability'))}")
            starts, dnfs = row.get('team_season_starts'), row.get('team_season_dnfs')
            if starts is not None and dnfs is not None and pd.notna(starts) and pd.notna(dnfs):
                text.append(f" | Team {int(dnfs)}/{int(starts)} DNF")
            text.append('\n')
        text.append('SCENARIO MEAN (assumed)  ')
        text.append('  /  '.join(f'{name.upper()} {number(row.get(name + "_expected_finish"))}' for name in ('dry', 'mixed', 'wet')), GREEN)
        weather_source = str(row.get('weather_scenario_source', row.get('weather_source', 'model scenario assumptions')))
        if 'weather unknown' in weather_source.lower() or 'no_archived_forecast' in weather_source.lower():
            weather_source = 'UNKNOWN / historical reference (not observed dry)'
        elif 'forecast-informed' in weather_source.lower() and 'open-meteo' in weather_source.lower():
            mix = '/'.join(name[0].upper() + percent(row.get('weather_weight_' + name), 0).removesuffix('%') for name in ('dry', 'mixed', 'wet'))
            weather_source = f"Open-Meteo start-hour rain {number(row.get('forecast_precipitation_probability'), 0)}%; {mix} (assumed)"
        text.append(f'\nWeather basis: {weather_source[:58]}.', MUTED)
        self.query_one('#forecast-driver', Static).update(text)
