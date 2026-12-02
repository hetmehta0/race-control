"""Cross-module contracts: provenance, freshness and source interpretation."""
from dataclasses import asdict
import pytest

from src.race_control.data import TimingNormalizer
from src.race_control.position import CircuitGeometry, estimate_position
from src.race_control.replay import Replay, ReplaySession
from src.race_control.state import Event, RaceState
from src.race_control.strategy import LiveStrategy, StrategySettings, fit_pace, plan_strategy


def update(state, time, **data):
    event = Event(f"driver-{time}-{data}", time, "driver", "A", data)
    state.apply(event)
    state.advance(time)
    return event


def race_state():
    state = RaceState(track_status="GREEN", total_laps=24)
    update(state, 0, abbreviation="AAA", position=1, lap=0, gap=0, compound="MEDIUM",
           tyre_age=0, in_pit=False, stops=0, last_lap=60,
           checkpoint_time=0, checkpoint_progress=0, checkpoint_lap=0)
    return state


def test_late_receipt_and_identity_update_cannot_refresh_old_timing():
    state = race_state()
    state.advance(100)
    state.apply(Event("delayed", 10, "driver", "A", {"lap": 1}, received_at=100))
    assert state.last_received == 100
    assert state.last_timing_time == 10
    assert state.feed_status == "STALE"
    state.apply(Event("identity", 101, "driver", "A", {"name": "Newly decoded name"}))
    state.advance(101)
    assert state.drivers["A"].last_update == 101
    assert state.drivers["A"].last_timing_time == 10
    assert state.feed_status == "STALE"


def test_source_stale_threshold_is_preserved_and_marker_freezes():
    state = race_state()
    state.apply(Event("adapter-stale", 30, "feed", data={"status": "STALE"}))
    state.advance(31)
    first = estimate_position(state.drivers["A"], state)
    state.advance(40)
    second = estimate_position(state.drivers["A"], state)
    assert state.feed_status == "STALE" and first.stale
    assert first.progress == second.progress
    update(state, 41, checkpoint_time=41, checkpoint_progress=.6)
    assert state.feed_status == "RECEIVING DATA"
    assert not estimate_position(state.drivers["A"], state).stale


def test_meaningful_controls_survive_timing_tick_history_rotation():
    state = race_state()
    state.apply(Event("sc-start", 1, "track", data={"status": "SC"}))
    state.apply(Event("rain", 2, "weather", data={"rainfall": True, "air_temp": 20}))
    for i in range(3, 250):
        update(state, i, gap=float(i))
    assert len(state.events) == 150
    assert any(e.event_id == "sc-start" for e in state.control_events)
    assert any(e.event_id == "rain" for e in state.control_events)
    before = len(state.control_events)
    update(state, 250, in_pit=True)
    assert len(state.control_events) == before + 1
    assert state.control_events[-1].data == {"in_pit": True}


def test_completed_pace_observations_keep_cutoff_and_filter_whole_laps():
    state = race_state()
    update(state, 60, lap=1, last_lap=60, tyre_age=1)
    state.apply(Event("vsc", 80, "track", data={"status": "VSC"}))
    state.apply(Event("green", 90, "track", data={"status": "GREEN"}))
    update(state, 125, lap=2, last_lap=65, tyre_age=2)
    update(state, 130, in_pit=True)
    update(state, 150, in_pit=False, compound="HARD", tyre_age=0, stint=2)
    update(state, 205, lap=3, last_lap=80, tyre_age=1)
    update(state, 265, lap=4, last_lap=60, tyre_age=2)
    observations = state.drivers["A"].pace_observations
    assert len(observations) == 4
    assert observations[1]["track_status"] == "NEUTRALISED"
    assert observations[2]["pit"] is True
    assert observations[0]["compound"] == "MEDIUM"  # later tyres cannot rewrite history
    assert fit_pace(observations, cutoff=61).samples == 1
    assert fit_pace(observations, cutoff=266).samples == 2
    update(state, 270, last_lap=60)  # late repeat of same completed lap
    assert len(state.drivers["A"].pace_observations) == 4


def test_snapshot_pit_status_does_not_invent_observed_transit():
    normalizer = TimingNormalizer()
    state = RaceState()
    for event in normalizer.normalize("TimingData", {"Lines": {"A": {"InPit": True}}}, 100, snapshot=True):
        state.apply(event)
    assert state.drivers["A"].pit_entry_time is None
    for event in normalizer.normalize("TimingData", {"Lines": {"A": {"InPit": False}}}, 110):
        state.apply(event)
    assert state.drivers["A"].pit_duration is None


def test_source_rollover_clears_race_facts_and_rejects_previous_session():
    state = race_state()
    state.apply(Event("rain", 5, "weather", data={"rainfall": True}))
    reset = Event("new-session", 20, "session", data={"reset": True, "session_name": "Next race"})
    state.apply(reset)
    assert not state.drivers and not state.weather
    assert state.total_laps is None and state.track_status == "UNKNOWN"
    assert state.session_name == "Next race" and state.feed_status == "WAITING FOR SESSION"
    assert not state.apply(Event("old-session-late", 19, "driver", "A", {"lap": 15}, received_at=25))
    update(state, 21, position=1, lap=0)
    assert not state.apply(reset)  # duplicate reset cannot erase new knowledge
    assert state.drivers["A"].lap == 0


def test_replay_does_not_assume_eventual_race_distance():
    session = ReplaySession("Variable-distance race", 2026, 1,
        [Event("identity", 0, "driver", "A", {"name": "Driver"}),
         Event("scheduled", 10, "session", data={"total_laps": 50}),
         Event("shortened", 20, "session", data={"total_laps": 35})], None)
    replay = Replay(session)
    assert replay.state.total_laps is None
    replay.seek(15)
    assert replay.state.total_laps == 50
    replay.seek(20)
    assert replay.state.total_laps == 35
    replay.restart()
    assert replay.state.total_laps is None


def test_real_normalizer_uses_measured_sector_endpoint_not_start():
    normalizer = TimingNormalizer(sector_fractions=(0.0, .38, .72, 1.0))
    first = normalizer.normalize("TimingData", {"Lines": {"A": {"Sectors": {"0": {"Value": "20.123"}}}}}, 20)
    second = normalizer.normalize("TimingData", {"Lines": {"A": {"Sectors": {"1": {"Value": "25.123"}}}}}, 45)
    assert first[0].data["checkpoint_progress"] == .38
    assert second[0].data["checkpoint_progress"] == .72


def test_unknown_track_status_qualifies_strategy_and_stops_assumed_motion():
    state = race_state()
    state.track_status = "UNKNOWN"
    baseline = plan_strategy(StrategySettings(total_laps=24, simulations=8, grid_points=3))
    result = LiveStrategy().update(state, "A", baseline)
    assert result.qualified
    assert result.action in {"UNAVAILABLE", "HOLD"}
    estimate = estimate_position(state.drivers["A"], state, now=10)
    assert estimate.progress == 0 and estimate.stale


def test_strategy_does_not_mutate_as_of_race_observations():
    state = race_state()
    for lap in range(1, 7):
        update(state, lap * 60, lap=lap, last_lap=60 + .05 * lap, tyre_age=lap)
    baseline = plan_strategy(StrategySettings(total_laps=24, simulations=8, grid_points=3))
    before = asdict(state)
    result = LiveStrategy().update(state, "A", baseline)
    assert result.action != "UNAVAILABLE"
    assert asdict(state) == before


def test_prior_profile_and_observed_sector_can_animate_before_full_lap_time():
    geometry = CircuitGeometry([(0, 0), (100, 0), (100, 50), (0, 50)],
                               sector_fractions=(0, .4, .7, 1),
                               profile=[(0, 0), (1 / 3, .4), (2 / 3, .7), (1, 1)])
    state = RaceState(track_status="GREEN")
    update(state, 20, sector_times={1: 20}, checkpoint_time=20, checkpoint_progress=.4)
    first = estimate_position(state.drivers["A"], state, now=20, geometry=geometry)
    later = estimate_position(state.drivers["A"], state, now=25, geometry=geometry)
    assert later.progress > first.progress and later.label == "SECTOR PACE ESTIMATE"
    assert state.drivers["A"].last_lap is None
    assert state.drivers["A"].lap is None
