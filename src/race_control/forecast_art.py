"""ASCII race cards: positions on a shared ordinal axis, never track coordinates."""
from __future__ import annotations

import math
import pandas as pd
from rich.text import Text


def qualifying_label(row: pd.Series) -> str:
    """Read original qualifying, with support for older forecast snapshots."""
    for field in ('qualifying_position', 'grid_benchmark_position', 'grid_position'):
        if field not in row:
            continue
        value = row.get(field)
        if value is not None and pd.notna(value):
            try:
                return str(int(float(value))) if math.isfinite(float(value)) else '--'
            except (TypeError, ValueError):
                pass
        return '--'
    return '--'


def grid_label(row: pd.Series) -> str:
    pit = row.get('pit_lane_start')
    if pit is not None and pd.notna(pit) and bool(pit):
        return 'PIT'
    value = row.get('grid_position')
    if value is not None and pd.notna(value):
        try:
            return str(int(float(value))) if math.isfinite(float(value)) else '--'
        except (TypeError, ValueError):
            pass
    return '--' if 'grid_position' in row else qualifying_label(row)


def lane(position, count: int, width: int, *, observed: bool = False) -> str:
    width = max(16, width)
    try:
        value = float(position)
    except (TypeError, ValueError):
        value = float('nan')
    if not math.isfinite(value):
        return '|' + ' RESULTS PENDING '.center(width, '.') + '|'
    start = round((value - 1) / max(1, count - 1) * (width - 5))
    start = max(0, min(width - 5, start))
    car = '[O=O]' if observed else '[o=o]'
    return '|' + '.' * start + car + '.' * (width - start - 5) + '|'


def race_card(row: pd.Series, count: int, width: int, label: str) -> Text:
    width = max(16, min(80, width - 14))
    actual = row.get('actual_position')
    known = actual is not None and pd.notna(actual)
    error = int(row.predicted_position - actual) if known else None
    verdict = 'AWAITING RESULT' if not known else 'EXACT' if error == 0 else f'BEAT BY {error}' if error > 0 else f'MISSED BY {-error}'
    team = str(row.get('team', 'Unknown team'))
    risk = row.get('predicted_dnf_prob')
    risk_label = f' DNF {float(risk):.0%}' if risk is not None and pd.notna(risk) else ''
    text = Text(f'{label:<12} {team[:16]:16}  {verdict}{risk_label}\n', style='bold #79d7df')
    text.append(f'  QUAL {qualifying_label(row)} > GRID {grid_label(row)}\n', '#869394')
    text.append('  P ' + lane(row.predicted_position, count, width) + f' {int(row.predicted_position):02}\n', '#e7b55c')
    actual_lane = lane(actual, count, width, observed=True)
    retired = row.get('actual_dnf')
    if known and retired is not None and pd.notna(retired) and bool(retired):
        actual_lane = actual_lane.replace('[O=O]', '[x=x]')
    text.append('  A ' + actual_lane + (f' {int(actual):02}' if known else ' --'), '#91c995' if known else '#869394')
    return text


def retirement_watch(rows: pd.DataFrame) -> str:
    lines = ['RETIREMENT WATCH / highest estimated risks; not certain retirements']
    for _, row in rows.sort_values('predicted_dnf_prob', ascending=False).head(3).iterrows():
        driver = str(row.get('driver_abbreviation', row.driver_id)).upper()[:10]
        starts = row.get('team_season_starts')
        dnfs = row.get('team_season_dnfs')
        evidence = f' | team season {int(dnfs)}/{int(starts)} starts DNF' if pd.notna(starts) and pd.notna(dnfs) and starts > 0 else ' | no season sample; pooled history'
        lines.append(f'[o=o] {driver:<10} {str(row.get("team", "Unknown"))[:16]:16} {row.predicted_dnf_prob:5.1%}{evidence}')
    return '\n'.join(lines)
