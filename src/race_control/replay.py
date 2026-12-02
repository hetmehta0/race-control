"""Deterministic replay based on when information became available."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Any

from .state import Event, RaceState


@dataclass
class ReplaySession:
    name: str
    season: int | None
    round_number: int | None
    events: list[Event]
    total_laps: int | None
    geometry: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


class Replay:
    """Seeking rebuilds from the prefix of available events, never future rows."""

    def __init__(self, session: ReplaySession):
        self.session = session
        self.events = sorted(session.events, key=lambda e: (e.available_at, e.event_time))
        self._times = [e.available_at for e in self.events]
        self.duration = max(self._times, default=0.0)
        self.time = 0.0
        self.state = self._new_state()
        self._index = 0
        self.seek(0.0)

    def _new_state(self) -> RaceState:
        return RaceState(session_name=self.session.name, season=self.session.season,
                         total_laps=self.session.total_laps,
                         source=str(self.session.metadata.get("source", "REPLAY")))

    @property
    def finished(self) -> bool:
        return self.time >= self.duration

    def seek(self, seconds: float) -> RaceState:
        target = min(self.duration, max(0.0, float(seconds)))
        self.state = self._new_state()
        self._index = 0
        self.time = 0.0
        return self.advance(target)

    def advance(self, seconds: float) -> RaceState:
        target = min(self.duration, max(0.0, self.time + float(seconds)))
        if target < self.time:
            return self.seek(target)
        end = bisect_right(self._times, target)
        for event in self.events[self._index:end]:
            self.state.advance(event.available_at)
            self.state.apply(event)
        self._index = end
        self.time = target
        self.state.advance(target)
        return self.state

    def step_event(self) -> RaceState:
        if self._index < len(self.events):
            return self.advance(self.events[self._index].available_at - self.time)
        return self.state

    def step_lap(self) -> RaceState:
        current_lap = self.state.leader_lap or 0
        for event in self.events[self._index:]:
            if event.kind == "driver" and (event.data.get("lap") or 0) > current_lap:
                return self.advance(event.available_at - self.time)
        return self.seek(self.duration)

    def restart(self) -> RaceState:
        return self.seek(0.0)
