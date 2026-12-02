"""Cutoff-safe starting grids, kept separate from qualifying performance.

Manual penalties are assumptions supplied at the prediction cutoff. A saved
grid instead records the source's publication time, so later corrections cannot
silently change an earlier prediction. No retrospective race results are read.
"""
from __future__ import annotations

import json
from numbers import Integral
from pathlib import Path
import re
from urllib.parse import urlparse

import pandas as pd

from src.pipeline.contracts import guard_cutoff, utc_time, validate_field


def _validate_race(entries, cutoff, race_start):
    validate_field(entries)
    if len(entries[["season", "round"]].drop_duplicates()) != 1:
        raise ValueError("Starting-grid adjustments require exactly one race")
    cutoff = guard_cutoff(entries, cutoff, race_start)
    start = utc_time(race_start)
    if "race_start" in entries and not entries["race_start"].map(utc_time).eq(start).all():
        raise ValueError("Entry race_start does not match the requested race")
    return cutoff, start


def _driver_lookup(entries):
    aliases = {}
    for row in entries.to_dict("records"):
        driver = row["driver_id"]
        for alias in (driver, row.get("driver_abbreviation")):
            if isinstance(alias, str) and alias.strip():
                aliases.setdefault(alias.strip().casefold(), set()).add(driver)
    return aliases


def _resolve_driver(value, aliases):
    candidates = aliases.get(str(value).strip().casefold(), set())
    if len(candidates) != 1:
        raise ValueError(f"Unknown or ambiguous grid driver: {value!r}")
    return next(iter(candidates))


def _parse_penalties(penalties, aliases):
    parsed = {}
    for penalty in penalties:
        if not isinstance(penalty, str) or penalty.count("=") != 1:
            raise ValueError("Grid penalties must use DRIVER=back, DRIVER=pit or DRIVER=5")
        name, value = (part.strip() for part in penalty.split("="))
        driver = _resolve_driver(name, aliases)
        if driver in parsed:
            raise ValueError(f"Duplicate grid penalty for {driver}; combine place penalties into one total")
        value = value.casefold()
        if value not in {"back", "pit"}:
            if not re.fullmatch(r"[0-9]+", value):
                raise ValueError("Grid penalty must be back, pit or a non-negative integer number of places")
            value = int(value)
        parsed[driver] = value
    return parsed


def _manual_order(entries, penalties):
    """Allocate FIA temporary slots, then fill gaps with unpenalised drivers.

    B2.5.4b: https://www.fia.com/system/files/documents/
    fia_2026_f1_regulations_-_section_b_sporting_-_iss_09_-_2026-10-01.pdf
    This path requires a complete classified qualifying order. Unclassified
    entrants and ambiguous secondary slot collisions need a published snapshot.
    """
    qualifying = pd.to_numeric(entries["qualifying_position"], errors="coerce")
    if qualifying.isna().any() or sorted(qualifying.tolist()) != list(range(1, len(entries) + 1)):
        raise ValueError("Manual penalties require a complete, unique qualifying order; use a starting-grid snapshot")
    times = ["best_lap_seconds", "q1_best_seconds", "q2_best_seconds", "q3_best_seconds"]
    if set(times).issubset(entries):
        timed = entries[times].apply(pd.to_numeric, errors="coerce").gt(0).any(axis=1)
        if not timed.all():
            # A source can number an untimed entrant (e.g. Hadjar in Singapore)
            # without classifying them. Their permission and position relative
            # to penalised classified drivers need the published starting grid.
            raise ValueError("Manual penalties with untimed qualifying entrants require a published starting-grid snapshot; leave penalties blank to use a saved grid or supply --starting-grid")
    ordered = entries.assign(_qualifying=qualifying).sort_values("_qualifying", kind="stable")
    back, pit, unpenalised, temporary = [], [], [], {}
    for row in ordered.to_dict("records"):
        driver = row["driver_id"]
        value = penalties.get(driver, 0)
        if value == "pit":
            pit.append(driver)
        elif value == "back" or (isinstance(value, int) and value > 15):
            back.append(driver)
        elif value:
            position = int(row["_qualifying"]) + value
            temporary.setdefault(position, []).append(driver)
        else:
            unpenalised.append(driver)
    slots = {}
    for position, drivers in sorted(temporary.items()):
        for slot, driver in zip(range(position - len(drivers) + 1, position + 1), drivers):
            if slot in slots:
                raise ValueError("Overlapping temporary penalty slots require a published starting-grid snapshot")
            slots[slot] = driver
    slot = 1
    for driver in unpenalised:
        while slot in slots:
            slot += 1
        slots[slot] = driver
        slot += 1
    # Sorting occupied slots closes any remaining gaps before appending the
    # back-of-grid and pit-lane groups in their qualifying order.
    grid = [slots[slot] for slot in sorted(slots)] + back + pit
    return {driver: position for position, driver in enumerate(grid, 1)}


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _snapshot_grid(snapshot, entries, cutoff, race_start):
    if not isinstance(snapshot, dict):
        raise ValueError("Starting-grid snapshot must be a JSON object")
    for field in ("season", "round"):
        if _integer(snapshot.get(field), f"Snapshot {field}", 1) != int(entries[field].iloc[0]):
            raise ValueError(f"Starting-grid snapshot {field} does not match the requested race")
    if utc_time(snapshot.get("race_start")) != race_start:
        raise ValueError("Starting-grid snapshot race_start does not match the requested race")
    available = utc_time(snapshot.get("available_at"))
    if available > cutoff:
        raise ValueError("Starting-grid snapshot was not available by prediction cutoff")
    source = snapshot.get("source")
    if not isinstance(source, str) or urlparse(source).scheme not in {"http", "https"} or not urlparse(source).netloc:
        raise ValueError("Starting-grid snapshot requires a source URL")
    drivers = snapshot.get("drivers")
    if not isinstance(drivers, list):
        raise ValueError("Starting-grid snapshot requires a complete drivers list")
    aliases, grid, positions = _driver_lookup(entries), {}, []
    for row in drivers:
        if not isinstance(row, dict):
            raise ValueError("Each starting-grid driver must be an object")
        identities = [row[key] for key in ("driver_id", "driver_abbreviation") if key in row]
        if not identities:
            raise ValueError("Starting-grid driver requires driver_id or driver_abbreviation")
        resolved = {_resolve_driver(identity, aliases) for identity in identities}
        if len(resolved) != 1:
            raise ValueError("Starting-grid driver identifiers disagree")
        driver = resolved.pop()
        if driver in grid:
            raise ValueError(f"Duplicate starting-grid driver: {driver}")
        position = _integer(row.get("grid_position"), "Snapshot grid_position")
        pit = row.get("pit_lane_start", position == 0)
        if not isinstance(pit, bool) or pit != (position == 0):
            raise ValueError("Pit-lane starts must have grid_position 0; numbered grid starts cannot be pit-lane starts")
        reason = row.get("reason", "Pit lane" if pit else "")
        if not isinstance(reason, str):
            raise ValueError("Starting-grid reason must be a string")
        grid[driver] = {"grid_position": position, "pit_lane_start": pit, "grid_penalty": reason}
        if not pit:
            positions.append(position)
    if set(grid) != set(entries["driver_id"]):
        raise ValueError("Starting-grid snapshot must match the complete entry field (no missing or extra drivers)")
    if sorted(positions) != list(range(1, len(positions) + 1)):
        raise ValueError("Starting-grid positions must be unique and consecutive from 1")
    # A numeric model needs unique effective positions for pit starters. Their
    # source-list order records their relative order after all numbered starters.
    pit_position = len(positions)
    for data in grid.values():
        if data["pit_lane_start"]:
            pit_position += 1
            data["grid_position"] = pit_position
    return grid, available, source


def prepare_starting_grid(entries, *, cutoff, race_start, penalties=(), snapshot=None):
    """Preserve qualifying pace and identity while assigning effective starts.

    ``penalties`` contains DRIVER=back, DRIVER=pit or DRIVER=5 strings. ``snapshot``
    is a complete source grid with publication time; the two inputs are exclusive.
    The returned frame preserves input row order and index, including duplicate
    dataframe indices. Pit starters retain a flag alongside an effective position.
    """
    cutoff, race_start = _validate_race(entries, cutoff, race_start)
    penalties = tuple(penalties)
    if penalties and snapshot is not None:
        raise ValueError("Use either manual grid penalties or a starting-grid snapshot, not both")
    out = entries.copy()
    if "qualifying_position" not in out:
        out["qualifying_position"] = out.get("grid_position", float("nan"))
    if "pit_lane_start" not in out:
        out["pit_lane_start"] = False
    if "grid_penalty" not in out:
        out["grid_penalty"] = ""
    if "grid_source" not in out:
        out["grid_source"] = "qualifying_order"
    if "grid_available_at" not in out:
        out["grid_available_at"] = out["available_at"].map(utc_time)
    if snapshot is not None:
        grid, available, source = _snapshot_grid(snapshot, out, cutoff, race_start)
        for field in ("grid_position", "pit_lane_start", "grid_penalty"):
            out[field] = out["driver_id"].map({driver: row[field] for driver, row in grid.items()})
        out["grid_source"] = source
        out["grid_available_at"] = available
    elif penalties:
        if not out["grid_source"].eq("qualifying_order").all() or out["pit_lane_start"].any():
            raise ValueError("Manual penalties require an unadjusted qualifying grid; reload qualifying entries first")
        parsed = _parse_penalties(penalties, _driver_lookup(out))
        positions = _manual_order(out, parsed)
        out["grid_position"] = out["driver_id"].map(positions)
        out["pit_lane_start"] = out["driver_id"].map(lambda driver: parsed.get(driver) == "pit")
        def reason(driver):
            value = parsed.get(driver)
            if value == "back":
                return "Back of grid"
            if value == "pit":
                return "Pit lane"
            if isinstance(value, int) and value:
                return f"+{value} places" + (" (back of grid)" if value > 15 else "")
            return ""
        out["grid_penalty"] = out["driver_id"].map(reason)
        out["grid_source"] = "manual_penalties"
        out["grid_available_at"] = cutoff
    available = out["available_at"].map(utc_time)
    grid_available = out["grid_available_at"].map(utc_time)
    if grid_available.gt(cutoff).any():
        raise ValueError("Starting-grid data was not available by prediction cutoff")
    out["available_at"] = available.where(available >= grid_available, grid_available)
    return out


def load_grid_snapshot(directory, entries, cutoff, race_start):
    """Load the latest matching local JSON published at or before cutoff.

    Other races and future snapshots are ignored. An eligible snapshot must be
    complete and valid; a broken correction never silently falls back to an old
    grid. A missing directory simply means qualifying order is still the fallback.
    """
    cutoff, race_start = _validate_race(entries, cutoff, race_start)
    candidates = []
    for path in sorted(Path(directory).glob("*.json")):
        try:
            snapshot = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise ValueError(f"Cannot read starting-grid snapshot {path.name}: {exc}") from exc
        if not isinstance(snapshot, dict):
            raise ValueError(f"Starting-grid snapshot {path.name} must be a JSON object")
        if any(snapshot.get(field) != int(entries[field].iloc[0]) for field in ("season", "round")):
            continue
        available = utc_time(snapshot.get("available_at"))
        if available <= cutoff:
            candidates.append((available, path.name, snapshot))
    if not candidates:
        return None
    snapshot = max(candidates, key=lambda candidate: candidate[:2])[2]
    _snapshot_grid(snapshot, entries, cutoff, race_start)
    return snapshot
