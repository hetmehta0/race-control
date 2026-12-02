"""Timing-anchored visual estimates. These never change confirmed race state."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from math import hypot, isfinite
from statistics import median

from .state import DriverState, RaceState


@dataclass
class CircuitGeometry:
    """Closed centreline beginning at start/finish in driving direction.

    ``profile`` pairs normalised elapsed lap time with normalised distance;
    sector fractions must be measured, not inferred from timing segment count.
    """
    points: list[tuple[float, float]]
    sector_fractions: tuple[float, ...] | None = None
    profile: list[tuple[float, float]] | None = None
    label: str = "Historical centreline"
    _distances: list[float] = field(default_factory=list, init=False, repr=False)
    _bounds: tuple[float, float, float, float] = field(default=(0, 0, 0, 0), init=False, repr=False)

    def __post_init__(self) -> None:
        self.points = [(float(x), float(y)) for x, y in self.points]
        if len(self.points) < 3 or any(not isfinite(v) for p in self.points for v in p):
            raise ValueError("Circuit centreline needs at least three finite points")
        xs, ys = zip(*self.points)
        self._bounds = (min(xs), max(xs), min(ys), max(ys))
        if self.points[-1] != self.points[0]:
            self.points.append(self.points[0])
        lengths = [0.0]
        for a, b in zip(self.points, self.points[1:]):
            lengths.append(lengths[-1] + hypot(b[0] - a[0], b[1] - a[1]))
        if not lengths[-1]:
            raise ValueError("Circuit centreline cannot have zero length")
        self._distances = [v / lengths[-1] for v in lengths]
        if self.sector_fractions is not None:
            self.sector_fractions = tuple(float(v) for v in self.sector_fractions)
            if len(self.sector_fractions) != 4 or self.sector_fractions[0] != 0 or self.sector_fractions[-1] != 1 or any(not isfinite(v) for v in self.sector_fractions) or any(a >= b for a, b in zip(self.sector_fractions, self.sector_fractions[1:])):
                raise ValueError("Measured sector fractions must increase from 0 through two sectors to 1")
        if self.profile:
            self.profile = [(float(t), float(d)) for t, d in self.profile]
            p = self.profile
            if any(not isfinite(v) for pair in p for v in pair) or p[0] != (0.0, 0.0) or p[-1] != (1.0, 1.0) or any(a[0] >= b[0] or a[1] >= b[1] for a, b in zip(p, p[1:])):
                raise ValueError("Time/distance profile must increase from (0,0) to (1,1)")

    def point_at(self, progress: float) -> tuple[float, float]:
        fraction = progress % 1.0
        index = min(len(self.points) - 2, bisect_right(self._distances, fraction) - 1)
        start, end = self._distances[index:index + 2]
        ratio = (fraction - start) / (end - start) if end > start else 0.0
        a, b = self.points[index:index + 2]
        return a[0] + ratio * (b[0] - a[0]), a[1] + ratio * (b[1] - a[1])

    def project(self, width: int, height: int) -> list[tuple[int, int]]:
        """Return a dense outline with terminal cells approximately 1:2 aspect."""
        return [self.project_point(i / max(1, (width + height) * 6), width, height)
                for i in range(max(1, (width + height) * 6))]

    def project_point(self, progress: float, width: int, height: int) -> tuple[int, int]:
        min_x, max_x, min_y, max_y = self._bounds
        dx, dy = max_x - min_x, max_y - min_y
        scale = min(max(0, width - 3) / max(dx, 1e-9), max(0, height - 3) * 2 / max(dy, 1e-9))
        x, y = self.point_at(progress)
        ox = (width - 1 - dx * scale) / 2
        oy = (height - 1 - dy * scale / 2) / 2
        return round(ox + (x - min_x) * scale), round(oy + (max_y - y) * scale / 2)


@dataclass(frozen=True)
class EstimatedPosition:
    progress: float | None
    stale: bool
    label: str
    absolute_progress: float | None = None


def _interpolate(points: list[tuple[float, float]], value: float) -> float:
    index = min(len(points) - 2, max(0, bisect_right([p[0] for p in points], value) - 1))
    a, b = points[index:index + 2]
    return a[1] + (value - a[0]) / (b[0] - a[0]) * (b[1] - a[1])


def estimate_position(driver: DriverState, state: RaceState, now: float | None = None,
                      geometry: CircuitGeometry | None = None) -> EstimatedPosition:
    """Bound extrapolation from each driver's own checkpoint and observed pace.

    A yellow/SC/VSC state only uses observed pace, with a conservatively slower
    fallback until a neutralised lap exists. It does not invent bunching.
    """
    timestamp = state.clock if now is None else now
    anchor = driver.checkpoint_progress
    lap = driver.checkpoint_lap if driver.checkpoint_lap is not None else driver.lap
    absolute = None if anchor is None else (lap or 0) + anchor
    if driver.in_pit:
        return EstimatedPosition(None, False, "PIT — schematic strip", absolute)
    if anchor is None or driver.checkpoint_time is None:
        return EstimatedPosition(None, True, "NO TIMING ANCHOR")
    if state.track_status == "UNKNOWN":
        return EstimatedPosition(anchor, True, "TRACK STATUS UNKNOWN", absolute)
    if driver.retired:
        return EstimatedPosition(anchor, False, "RETIRED", absolute)
    if state.finished or driver.finished:
        return EstimatedPosition(anchor, False, "FINISHED", absolute)
    recent = [v for v in driver.recent_laps[-5:] if v > 0]
    pace = median(recent) if recent else driver.last_lap
    pace_label = "TIMING ESTIMATE"
    if pace is None and geometry is not None and geometry.profile and geometry.sector_fractions and driver.sector_times:
        # An observed sector plus a prior-session profile can estimate lap pace
        # before the first whole-lap message. No official lap time is invented.
        sector = max(driver.sector_times, key=lambda s: driver._field_times.get(f"sector_{s}", float("-inf")))
        if sector in (1, 2, 3):
            inverse_profile = [(distance, time) for time, distance in geometry.profile]
            start_phase = _interpolate(inverse_profile, geometry.sector_fractions[sector - 1])
            end_phase = _interpolate(inverse_profile, geometry.sector_fractions[sector])
            estimate = driver.sector_times[sector] / (end_phase - start_phase)
            if 30 <= estimate <= 400:
                pace = estimate
                pace_label = "SECTOR PACE ESTIMATE"
    if pace is None or pace <= 0:
        return EstimatedPosition(anchor, True, "PACE UNKNOWN", absolute)
    if state.track_status in {"SC", "VSC"}:
        # Do not slow again when the latest observed lap already reflects it.
        latest = driver.last_lap or pace
        neutralised_observation = driver._field_times.get("last_lap", -1) > state._field_times.get("track_status", float("inf"))
        pace = latest if neutralised_observation else pace * (1.35 if state.track_status == "SC" else 1.2)
        pace_label = f"{state.track_status} — approximate pace"
    red_flag = state.track_status == "RED"
    motion_timestamp = min(timestamp, state.red_flag_started) if red_flag and state.red_flag_started is not None else timestamp
    elapsed = max(0.0, motion_timestamp - driver.checkpoint_time)
    for start, end in state.red_flag_intervals:
        elapsed -= max(0.0, min(motion_timestamp, end) - max(driver.checkpoint_time, start))
    elapsed = max(0.0, elapsed)
    horizon = min(120.0, max(30.0, pace * 1.1))
    stale = elapsed > horizon or state.feed_status in {"STALE", "DISCONNECTED", "ACCESS UNAVAILABLE"}
    if stale and state._feed_stale_since is not None:
        elapsed = min(elapsed, max(0.0, state._feed_stale_since - driver.checkpoint_time))
    if stale and state.last_received is not None:
        freshness_anchor = min(state.last_received, state.last_timing_time) if state.last_timing_time is not None else state.last_received
        elapsed = min(elapsed, max(0.0, freshness_anchor + state.stale_after - driver.checkpoint_time))
    elapsed = min(elapsed, horizon)
    if geometry is not None and geometry.profile:
        inverse = [(distance, time) for time, distance in geometry.profile]
        phase = _interpolate(inverse, anchor) + elapsed / pace
        wraps = int(phase)
        progress = _interpolate(geometry.profile, phase % 1)
        absolute = (lap or 0) + wraps + progress
    else:
        absolute = (lap or 0) + anchor + elapsed / pace
        progress = absolute % 1.0
    label = "RED FLAG — estimate suspended" if red_flag else "STALE — frozen estimate" if stale else pace_label
    return EstimatedPosition(progress, stale, label, absolute)
