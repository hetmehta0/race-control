"""Deterministic offline race reducer, replay and timing geometry contracts."""
from dataclasses import asdict

import pytest

from src.race_control.demo import demo_session
from src.race_control.position import CircuitGeometry, estimate_position
from src.race_control.replay import Replay, ReplaySession
from src.race_control.state import Event, RaceState


def driver_event(identifier="1", t=0, **data):
    return Event(str((identifier, t, data)), t, "driver", identifier, data, "test")


def running_state():
    state = RaceState(track_status="GREEN")
    state.apply(driver_event(position=1, lap=2, compound="MEDIUM", last_lap=60,
                             checkpoint_time=0, checkpoint_progress=.9, checkpoint_lap=2))
    return state


def test_partial_merge_duplicate_and_out_of_order():
    state = running_state()
    event = driver_event(t=5, gap=1.5)
    assert state.apply(event)
    assert not state.apply(event)
    state.apply(driver_event(t=10, compound="HARD", lap=3))
    state.apply(driver_event(t=8, compound="SOFT", position=2, lap=2))
    driver = state.drivers["1"]
    assert (driver.compound, driver.gap, driver.lap, driver.position) == ("HARD", 1.5, 3, 2)
    assert driver.compounds_used == ["MEDIUM", "HARD"]
    assert len(driver.recent_laps) == 1


def test_sectors_merge_independently():
    state = RaceState()
    state.apply(driver_event(t=10, sector_times={2: 30}))
    state.apply(driver_event(t=5, sector_times={1: 20, 2: 99}))
    assert state.drivers["1"].sector_times == {1: 20, 2: 30}


def test_wraparound_does_not_change_official_lap_or_order():
    state = running_state()
    estimate = estimate_position(state.drivers["1"], state, now=12)
    assert estimate.progress == pytest.approx(.1)
    assert estimate.absolute_progress == pytest.approx(3.1)
    assert (state.drivers["1"].lap, state.drivers["1"].position) == (2, 1)
    state.apply(driver_event(identifier="2", position=2, lap=1, lapped=1, last_lap=60,
                             checkpoint_time=0, checkpoint_progress=.99, checkpoint_lap=1))
    assert estimate_position(state.drivers["2"], state, now=12).absolute_progress < estimate.absolute_progress
    assert state.drivers["2"].lapped == 1


def test_pit_confirmation_and_unknown_exit_anchor():
    state = running_state()
    state.apply(driver_event(t=10, in_pit=True))
    assert estimate_position(state.drivers["1"], state).progress is None
    assert state.drivers["1"].pit_duration is None
    assert state.drivers["1"].compound == "MEDIUM"
    state.apply(driver_event(t=31, in_pit=False, compound="HARD", stint=2, tyre_age=0))
    assert state.drivers["1"].pit_duration == 21
    assert state.drivers["1"].compound == "HARD"
    assert estimate_position(state.drivers["1"], state).progress is None
    state.apply(driver_event(t=35, checkpoint_time=35, checkpoint_progress=.1, checkpoint_lap=3))
    assert estimate_position(state.drivers["1"], state, now=35).progress == pytest.approx(.1)


def test_sc_vsc_red_are_distinct_and_retirement_stops_motion():
    state = running_state()
    for status in ("SC", "VSC", "RED", "GREEN"):
        state.apply(Event(status, 10, "track", data={"status": status}))
        assert state.track_status == status
        if status == "RED":
            assert estimate_position(state.drivers["1"], state, now=30).progress == pytest.approx((.9 + 10 / 60) % 1)
    state.apply(driver_event(t=40, retired=True))
    assert estimate_position(state.drivers["1"], state, now=60).progress == .9


def test_freshness_and_bounded_estimation():
    state = running_state()
    state.advance(46)
    assert state.feed_status == "STALE"
    first = estimate_position(state.drivers["1"], state)
    state.advance(149)
    second = estimate_position(state.drivers["1"], state)
    assert first.stale and first.progress == second.progress
    state.advance(151)
    assert state.feed_status == "DISCONNECTED"
    state.apply(Event("denied", 152, "feed", data={"status": "ACCESS UNAVAILABLE"}))
    state.advance(1000)
    assert state.feed_status == "ACCESS UNAVAILABLE"


def test_replay_availability_seeking_and_no_future_fields():
    events = [driver_event(t=0, lap=0, position=2),
              Event("late-lap", 60, "driver", "1", {"lap": 1, "last_lap": 60}, received_at=65),
              driver_event(t=90, compound="HARD", stops=1)]
    replay = Replay(ReplaySession("test", 2024, 1, events, 10))
    replay.seek(64)
    assert replay.state.drivers["1"].lap == 0
    assert replay.state.drivers["1"].last_lap is None
    replay.step_event()
    assert replay.time == 65 and replay.state.drivers["1"].lap == 1
    replay.seek(90)
    assert replay.state.drivers["1"].compound == "HARD"
    replay.seek(30)
    assert replay.state.drivers["1"].compound is None
    assert replay.state.drivers["1"].stops is None
    replay.step_lap()
    assert replay.time == 65
    replay.restart()
    assert replay.time == 0 and replay.state.drivers["1"].lap == 0


def test_demo_is_deterministic_exercises_all_transitions():
    a, b = demo_session(), demo_session()
    assert [asdict(e) for e in a.events] == [asdict(e) for e in b.events]
    replay = Replay(a)
    assert len(replay.state.drivers) == 8
    first = estimate_position(replay.state.drivers["11"], replay.state).progress
    replay.advance(1)
    assert estimate_position(replay.state.drivers["11"], replay.state).progress != first
    replay.seek(40)
    assert replay.state.drivers["22"].in_pit
    replay.seek(50)
    assert replay.state.drivers["22"].stops == 1
    replay.seek(170)
    assert replay.state.track_status == "VSC"
    replay.seek(300)
    assert replay.state.track_status == "SC"
    replay.seek(450)
    assert replay.state.track_status == "RED"
    replay.seek(550)
    assert replay.state.drivers["77"].lapped == 1
    assert replay.state.drivers["88"].retired
    replay.seek(640)
    assert replay.state.feed_status == "STALE"
    replay.seek(720)
    assert replay.state.feed_status == "RECEIVING DATA"


def test_circuit_profile_and_character_aspect_projection():
    geometry = CircuitGeometry([(0, 0), (100, 0), (100, 100), (0, 100)],
                               profile=[(0, 0), (.5, .7), (1, 1)])
    assert geometry.point_at(0) == geometry.point_at(1)
    outline = geometry.project(80, 24)
    assert all(0 <= x < 80 and 0 <= y < 24 for x, y in outline)
    physical_width = max(x for x, _ in outline) - min(x for x, _ in outline)
    physical_height = 2 * (max(y for _, y in outline) - min(y for _, y in outline))
    assert abs(physical_width - physical_height) <= 2
    state = RaceState(track_status="GREEN")
    state.apply(driver_event(lap=0, checkpoint_time=0, checkpoint_progress=0,
                             checkpoint_lap=0, last_lap=60))
    assert estimate_position(state.drivers["1"], state, now=30, geometry=geometry).progress == pytest.approx(.7)


def test_histories_are_bounded():
    state = RaceState()
    for i in range(500):
        state.apply(driver_event(t=i, last_lap=60))
    assert len(state.events) == 150
    assert len(state.drivers["1"].recent_laps) == 12


def test_connection_metadata_is_not_usable_timing():
    state = RaceState()
    state.apply(Event("connecting", 0, "feed", data={"status": "CONNECTING"}))
    state.apply(driver_event(t=1, abbreviation="TST", name="Test Driver"))
    state.apply(Event("weather", 2, "weather", data={"air_temp": 20}))
    assert state.feed_status == "CONNECTING"
    assert state.last_received is None
    state.apply(driver_event(t=3, position=1, lap=0))
    assert state.feed_status == "RECEIVING DATA"


def test_invalid_sector_and_future_checkpoint_are_rejected():
    state = running_state()
    state.apply(driver_event(t=10, sector_times={"bad": 33, 1: -2, 2: float("nan")},
                             checkpoint_time=20, checkpoint_progress=.2))
    assert state.drivers["1"].checkpoint_time == 0
    assert state.drivers["1"].sector_times == {}


def test_red_flag_time_does_not_become_race_speed_after_restart():
    state = running_state()
    state.apply(Event("red", 10, "track", data={"status": "RED"}))
    stopped = estimate_position(state.drivers["1"], state, now=15).progress
    assert estimate_position(state.drivers["1"], state, now=30).progress == stopped
    state.apply(Event("restart", 30, "track", data={"status": "GREEN"}))
    assert estimate_position(state.drivers["1"], state, now=30).progress == stopped
    assert estimate_position(state.drivers["1"], state, now=31).progress == pytest.approx((stopped + 1 / 60) % 1)
