"""Local forecast catalogue. Results are joined only after race identity checks."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import pandas as pd

from config import PROCESSED_DIR


@dataclass
class ForecastRace:
    key: str
    label: str
    source: str
    predictions: pd.DataFrame
    rows: pd.DataFrame = field(default_factory=pd.DataFrame)
    summary: dict = field(default_factory=dict)
    notice: str = ''


def _value(frame: pd.DataFrame, column: str, default: str = '') -> str:
    if column not in frame:
        return default
    values = frame[column].dropna()
    return str(values.iloc[0]) if len(values) else default


def load_forecast_catalogue(directory: Path | None = None) -> tuple[list[ForecastRace], list[str]]:
    """Read cached files only; called by a worker, never on the UI event loop.

    An amended result cannot be silently joined to a different event that
    reused its round number. The evaluation helper checks full fields and UTC
    race timestamps before displaying any scores.
    """
    from src.evaluation.forecast import prepare_race_comparison

    directory = directory or PROCESSED_DIR
    warnings: list[str] = []
    actual = pd.DataFrame()
    actual_path = directory / 'features_v1.parquet'
    if actual_path.exists():
        try:
            actual = pd.read_parquet(actual_path)
        except Exception as exc:
            warnings.append(f'Cached results unavailable: {exc}')
    files = [(path, 'SAVED FORECAST') for path in sorted((directory / 'forecasts').glob('*.parquet'), reverse=True)]
    files += [(directory / 'predictions.parquet', 'CURRENT FORECAST'),
              (directory / 'probabilistic_backtest_predictions.parquet', 'HISTORICAL SIMULATION')]
    races: list[ForecastRace] = []
    seen: set[tuple] = set()
    for path, source in files:
        if not path.exists():
            continue
        try:
            frame = pd.read_parquet(path)
            if not {'season', 'round', 'driver_id', 'expected_finish', 'win_probability'}.issubset(frame.columns):
                continue  # Legacy ordinal predictions are not probabilistic forecasts.
            grouping = ['season', 'round']
            for optional in ('race_start', 'forecast_id', 'model'):
                if optional in frame:
                    grouping.append(optional)
            for _, group in frame.groupby(grouping, dropna=False, sort=False):
                year, round_number = int(group['season'].iloc[0]), int(group['round'].iloc[0])
                kind = _value(group, 'forecast_kind', source)
                historical = kind == 'retrospective_walk_forward' or source == 'HISTORICAL SIMULATION'
                display_source = 'HISTORICAL SIMULATION' if historical else source
                if kind == 'retrospective_forecast':
                    display_source = 'RETROSPECTIVE FORECAST'
                signature = (year, round_number, _value(group, 'race_start'),
                             _value(group, 'forecast_id'), _value(group, 'model'),
                             _value(group, 'prediction_cutoff'), historical,
                             tuple(sorted(zip(group['driver_id'].astype(str), group['expected_finish'].round(6)))))
                if signature in seen:
                    continue
                seen.add(signature)
                event = _value(group, 'event_name', _value(group, 'race_name', _value(group, 'circuit_name', _value(group, 'circuit_id', 'Race'))))
                if event in ('nan', 'None'):
                    event = 'Race'
                label = f'{year} R{round_number:02} {event}  /  {display_source}'
                if not historical and _value(group, 'prediction_cutoff'):
                    label += '  /  ' + _value(group, 'prediction_cutoff')[:16]
                key = 'forecast-' + sha256(repr(signature).encode()).hexdigest()[:16]
                item = ForecastRace(key, label, display_source, group.copy())
                race_actual = pd.DataFrame()
                if {'season', 'round'}.issubset(actual.columns):
                    race_actual = actual[(actual['season'] == year) & (actual['round'] == round_number)]
                try:
                    item.rows, item.summary = prepare_race_comparison(group, race_actual)
                except (ValueError, KeyError) as exc:
                    # Keep the forecast inspectable but never display unmatched
                    # results or compute a convincing-looking partial-field score.
                    item.rows, item.summary = prepare_race_comparison(group, pd.DataFrame())
                    item.notice = f'Results withheld: {exc}'
                races.append(item)
        except Exception as exc:
            warnings.append(f'{path.name}: {exc}')
    races.sort(key=lambda item: (int(item.predictions['season'].iloc[0]),
                                _value(item.predictions, 'race_start'),
                                int(item.predictions['round'].iloc[0]),
                                item.source != 'HISTORICAL SIMULATION'), reverse=True)
    return races, warnings
