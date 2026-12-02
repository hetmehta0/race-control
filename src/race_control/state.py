"""Small, timing-only race state shared by demo, replay and live adapters.

All timestamps use seconds on the session clock. ``received_at`` may be later
than the event time; adapters must convert wall-clock timestamps to this clock.
Omitted update keys preserve knowledge; explicit ``None`` means unknown.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

TRACK_STATUSES = {"UNKNOWN", "GREEN", "YELLOW", "SC", "VSC", "RED"}
FEED_STATUSES = {"CONNECTING", "WAITING FOR SESSION", "RECEIVING DATA", "STALE", "DISCONNECTED", "ACCESS UNAVAILABLE"}


@dataclass(frozen=True)
class Event:
    event_id: str
    event_time: float
    kind: str
    driver_id: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    source: str = "unknown"
    received_at: float | None = None

    @property
    def available_at(self) -> float:
        return max(self.event_time, self.received_at if self.received_at is not None else self.event_time)


@dataclass
class DriverState:
    driver_id: str
    abbreviation: str | None = None
    name: str | None = None
    team: str | None = None
    position: int | None = None
    lap: int | None = None  # Completed laps, never inferred from animation.
    gap: float | str | None = None
    interval: float | str | None = None
    lapped: int | None = None
    compound: str | None = None
    tyre_age: int | float | None = None
    stint: int | None = None
    in_pit: bool | None = None
    stops: int | None = None
    retired: bool | None = None
    finished: bool | None = None
    last_lap: float | None = None
    sector_times: dict[int, float] = field(default_factory=dict)
    checkpoint_time: float | None = None
    checkpoint_progress: float | None = None
    checkpoint_lap: int | None = None
    last_received: float | None = None
    last_update: float | None = None
    last_timing_time: float | None = None
    compounds_used: list[str] = field(default_factory=list)
    pit_entry_time: float | None = None
    pit_duration: float | None = None
    recent_laps: list[float] = field(default_factory=list)
    pace_observations: list[dict[str, Any]] = field(default_factory=list)
    _lap_unsuitable: bool = field(default=False, repr=False)
    _lap_pit_seen: bool = field(default=False, repr=False)
    _last_pace_lap: int = field(default=0, repr=False)
    _field_times: dict[str, float] = field(default_factory=dict, repr=False)


_DRIVER_FIELDS = {key for key in DriverState.__dataclass_fields__ if not key.startswith("_")} - {"driver_id", "last_received", "last_update", "last_timing_time", "pace_observations", "recent_laps", "compounds_used"}
_CHECKPOINT_FIELDS = {"checkpoint_time", "checkpoint_progress", "checkpoint_lap"}
_TIMING_FIELDS = {"position", "lap", "gap", "interval", "last_lap", "sector_times", "checkpoint_time", "in_pit"}


@dataclass
class RaceState:
    drivers: dict[str, DriverState] = field(default_factory=dict)
    clock: float = 0.0
    track_status: str = "UNKNOWN"
    feed_status: str = "WAITING FOR SESSION"
    source: str = "unknown"
    total_laps: int | None = None
    session_name: str = "No session selected"
    season: int | None = None
    weather: dict[str, Any] = field(default_factory=dict)
    finished: bool = False
    red_flag_started: float | None = None
    red_flag_intervals: list[tuple[float, float]] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    control_events: list[Event] = field(default_factory=list)
    last_timing_time: float | None = None
    last_received: float | None = None
    stale_after: float = 45.0
    disconnect_after: float = 150.0
    revision: int = 0
    _field_times: dict[str, float] = field(default_factory=dict, repr=False)
    _seen: set[str] = field(default_factory=set, repr=False)
    _seen_order: deque[str] = field(default_factory=deque, repr=False)
    _explicit_feed: bool = field(default=False, repr=False)
    _session_started_at: float | None = field(default=None, repr=False)
    _feed_stale_since: float | None = field(default=None, repr=False)

    @property
    def ordered_drivers(self) -> list[DriverState]:
        return sorted(self.drivers.values(), key=lambda d: (d.position is None, d.position or 999, d.driver_id))

    @property
    def leader_lap(self) -> int | None:
        return max((d.lap for d in self.drivers.values() if d.lap is not None), default=None)

    def _set(self, key: str, value: Any, timestamp: float) -> bool:
        if timestamp < self._field_times.get(key, float("-inf")):
            return False
        self._field_times[key] = timestamp
        setattr(self, key, value)
        return True

    def apply(self, event: Event) -> bool:
        """Merge one message without erasing omitted fields or accepting old values.

        A bounded duplicate cache covers recent messages; field timestamps still
        prevent older state from winning once an old ID leaves that cache.
        """
        if event.event_id in self._seen or not isfinite(event.event_time) or (self._session_started_at is not None and event.event_time < self._session_started_at):
            return False
        self._seen.add(event.event_id)
        self._seen_order.append(event.event_id)
        if len(self._seen_order) > 20_000:
            self._seen.discard(self._seen_order.popleft())
        accepted = False
        usable_timing = False
        control_data = None
        timestamp = event.event_time
        data = event.data
        if event.kind == "driver" and event.driver_id:
            driver = self.drivers.setdefault(event.driver_id, DriverState(event.driver_id))
            previous_pit = driver.in_pit
            previous_compound = driver.compound
            previous_retired = driver.retired
            lap_time_updated = False
            driver._lap_unsuitable |= self.track_status != "GREEN"
            checkpoint = {k: data[k] for k in _CHECKPOINT_FIELDS if k in data}
            if checkpoint and timestamp >= driver._field_times.get("checkpoint", float("-inf")):
                cp_time = checkpoint.get("checkpoint_time", timestamp)
                cp_progress = checkpoint.get("checkpoint_progress", driver.checkpoint_progress)
                valid = cp_time is None or (isinstance(cp_time, (int, float)) and isfinite(cp_time) and cp_time <= timestamp)
                valid &= cp_progress is None or (isinstance(cp_progress, (int, float)) and isfinite(cp_progress) and 0 <= cp_progress < 1)
                cp_lap = checkpoint.get("checkpoint_lap", driver.checkpoint_lap)
                valid &= cp_lap is None or (isinstance(cp_lap, (int, float)) and isfinite(cp_lap) and cp_lap >= 0 and int(cp_lap) == cp_lap)
                if valid:
                    for key, value in checkpoint.items():
                        setattr(driver, key, value)
                    if "checkpoint_time" not in checkpoint:
                        driver.checkpoint_time = timestamp
                    if "checkpoint_lap" not in checkpoint and "lap" in data:
                        driver.checkpoint_lap = data["lap"]
                    driver._field_times["checkpoint"] = timestamp
                    accepted = True
                    usable_timing = cp_time is not None and cp_progress is not None
            for key, value in data.items():
                if key not in _DRIVER_FIELDS or key in _CHECKPOINT_FIELDS:
                    continue
                if key != "sector_times" and timestamp < driver._field_times.get(key, float("-inf")):
                    continue
                if key == "lap" and value is not None:
                    if not isinstance(value, (int, float)) or not isfinite(value) or value < 0 or int(value) != value or (driver.lap is not None and value < driver.lap):
                        continue
                    value = int(value)
                if key == "position" and value is not None and (not isinstance(value, (int, float)) or not isfinite(value) or value < 1 or int(value) != value):
                    continue
                if key == "last_lap" and value is not None:
                    if not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                        continue
                    if timestamp > driver._field_times.get(key, float("-inf")):
                        driver.recent_laps.append(float(value))
                        driver.recent_laps[:] = driver.recent_laps[-12:]
                        lap_time_updated = True
                if key == "sector_times":
                    if not isinstance(value, dict):
                        continue
                    for sector, seconds in value.items():
                        if str(sector) not in {"1", "2", "3"}:
                            continue
                        if not isinstance(seconds, (int, float)) or not isfinite(seconds) or seconds <= 0:
                            continue
                        sector_key = f"sector_{sector}"
                        if timestamp >= driver._field_times.get(sector_key, float("-inf")):
                            driver.sector_times[int(sector)] = seconds
                            driver._field_times[sector_key] = timestamp
                            usable_timing = True
                else:
                    setattr(driver, key, value)
                driver._field_times[key] = max(timestamp, driver._field_times.get(key, float("-inf")))
                if key == "compound" and value and value != "UNKNOWN" and value not in driver.compounds_used:
                    driver.compounds_used.append(str(value))
                accepted = True
                usable_timing |= key in _TIMING_FIELDS and key != "sector_times" and value is not None
            if "in_pit" in data and driver._field_times.get("in_pit") == timestamp:
                if driver.in_pit and not previous_pit and "pit_entry_time" not in data:
                    driver.pit_entry_time = timestamp
                    driver.pit_duration = None
                elif driver.in_pit is False and previous_pit:
                    if "pit_duration" not in data and driver.pit_entry_time is not None and timestamp >= driver.pit_entry_time:
                        driver.pit_duration = timestamp - driver.pit_entry_time
                    # No invented exit coordinate: suppress a pre-entry anchor.
                    if not checkpoint:
                        driver.checkpoint_time = None
                        driver.checkpoint_progress = None
                        driver.checkpoint_lap = None
                        driver._field_times["checkpoint"] = timestamp
            driver._lap_pit_seen |= bool(driver.in_pit or (previous_pit and driver.in_pit is False))
            if previous_compound is not None and driver.compound != previous_compound:
                driver._lap_unsuitable = True
            if lap_time_updated and driver.lap is not None and driver.lap > driver._last_pace_lap:
                # Capture only knowledge present at this completed-lap update.
                # A whole lap is excluded if it intersects pits or neutralisation.
                if driver.compound and driver.tyre_age is not None:
                    driver.pace_observations.append({
                        "available_at": event.available_at, "lap_seconds": driver.last_lap,
                        "compound": driver.compound, "tyre_age": driver.tyre_age,
                        "lap_number": driver.lap, "pit": driver._lap_pit_seen,
                        "track_status": "NEUTRALISED" if driver._lap_unsuitable else self.track_status,
                    })
                    driver.pace_observations[:] = driver.pace_observations[-40:]
                driver._last_pace_lap = driver.lap
                driver._lap_unsuitable = self.track_status != "GREEN"
                driver._lap_pit_seen = bool(driver.in_pit)
            changed = {}
            if driver.in_pit != previous_pit and driver.in_pit is not None and (previous_pit is not None or driver.in_pit):
                changed["in_pit"] = driver.in_pit
                if driver.in_pit is False:
                    changed["pit_duration"] = driver.pit_duration
            if driver.retired and not previous_retired:
                changed["retired"] = True
            if previous_compound is not None and driver.compound != previous_compound:
                changed["compound"] = driver.compound
            control_data = changed or None
            receipt = event.available_at
            if accepted:
                driver.last_received = max(driver.last_received if driver.last_received is not None else receipt, receipt)
                driver.last_update = max(driver.last_update if driver.last_update is not None else timestamp, timestamp)
                if usable_timing:
                    driver.last_timing_time = max(driver.last_timing_time if driver.last_timing_time is not None else timestamp, timestamp)
        elif event.kind == "track":
            status = str(data.get("status", data.get("track_status", ""))).upper()
            if status in TRACK_STATUSES:
                previous_status = self.track_status
                accepted = self._set("track_status", status, timestamp)
                if accepted and status != "GREEN":
                    for driver in self.drivers.values():
                        driver._lap_unsuitable = True
                if accepted and status != previous_status:
                    control_data = data
                if accepted and status == "RED" and previous_status != "RED":
                    self.red_flag_started = timestamp
                elif accepted and status != "RED" and previous_status == "RED" and self.red_flag_started is not None:
                    self.red_flag_intervals.append((self.red_flag_started, timestamp))
                    self.red_flag_intervals[:] = self.red_flag_intervals[-12:]
                    self.red_flag_started = None
        elif event.kind == "weather":
            for key, value in data.items():
                field_key = f"weather.{key}"
                if timestamp >= self._field_times.get(field_key, float("-inf")):
                    if key not in self.weather or (key in {"rainfall", "Rainfall"} and self.weather[key] != value):
                        control_data = data
                    self.weather[key] = value
                    self._field_times[field_key] = timestamp
                    accepted = True
        elif event.kind == "session":
            if data.get("reset") is True:
                # Source has explicitly identified a different session. Keep
                # the connection clock/logs but discard every racing fact.
                self.drivers.clear()
                self.weather.clear()
                self.track_status = "UNKNOWN"
                self.finished = False
                self.total_laps = None
                self.session_name = "New source session"
                self.season = None
                self.red_flag_started = None
                self.red_flag_intervals.clear()
                self.last_received = None
                self.last_timing_time = None
                self._feed_stale_since = None
                self.feed_status = "WAITING FOR SESSION"
                self._explicit_feed = True
                self._session_started_at = timestamp
                self._field_times.clear()
                self._seen = {event.event_id}
                self._seen_order = deque([event.event_id])
                accepted = True
            for key in ("total_laps", "session_name", "season", "finished"):
                if key in data:
                    accepted |= self._set(key, data[key], timestamp)
        elif event.kind == "feed":
            status = str(data.get("status", data.get("feed_status", ""))).upper()
            if status in FEED_STATUSES:
                accepted = self._set("feed_status", status, timestamp)
                if accepted:
                    self._explicit_feed = status != "RECEIVING DATA"
                    if status in {"STALE", "DISCONNECTED", "ACCESS UNAVAILABLE"} and self._feed_stale_since is None:
                        self._feed_stale_since = timestamp
        elif event.kind == "message":
            accepted = True
        if accepted:
            self.revision += 1
            self.events.append(event)
            self.events[:] = self.events[-150:]
            if event.kind in {"message", "session", "feed"}:
                control_data = data
            if control_data:
                self.control_events.append(Event(event.event_id, event.event_time, event.kind,
                                                 event.driver_id, control_data, event.source, event.received_at))
                self.control_events[:] = self.control_events[-100:]
            if usable_timing:
                self.last_received = max(self.last_received if self.last_received is not None else event.available_at, event.available_at)
                self.last_timing_time = max(self.last_timing_time if self.last_timing_time is not None else timestamp, timestamp)
                self.source = event.source
                self._explicit_feed = False
                self._feed_stale_since = None
                self.feed_status = "RECEIVING DATA"
                self.advance(self.clock)
        return accepted

    def advance(self, clock: float) -> None:
        """Advance clock and assess freshness; never infer racing facts."""
        self.clock = max(self.clock, float(clock))
        if self._explicit_feed or self.last_received is None or self.finished:
            return
        age = max(0.0, self.clock - self.last_received, self.clock - self.last_timing_time if self.last_timing_time is not None else 0.0)
        self.feed_status = "DISCONNECTED" if age > self.disconnect_after else "STALE" if age > self.stale_after else "RECEIVING DATA"
