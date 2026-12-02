import json
from pathlib import Path

import pytest

from src.race_control.data import DataUnavailable, RaceRepository, TimingNormalizer, parse_stream
from src.race_control.replay import Replay
from src.race_control.state import RaceState


def test_raw_stream_asof_and_partial_fields():
    normalizer = TimingNormalizer()
    state = RaceState()
    records = parse_stream('00:00:01.200{"Lines":{"7":{"Position":"2","NumberOfLaps":4,"InPit":false}}}\n'
                           '00:00:02.300{"Lines":{"7":{"GapToLeader":"+1.2"}}}\n')
    for timestamp, payload in records:
        for event in normalizer.normalize("TimingData", payload, timestamp):
            state.apply(event)
    driver = state.drivers["7"]
    assert (driver.position, driver.lap, driver.gap) == (2, 4, 1.2)
    assert driver.checkpoint_time == 1.2
    assert driver.last_lap is None


def test_lapped_driver_and_no_equal_sector_geometry():
    normalizer = TimingNormalizer()
    events = normalizer.normalize("TimingData", {"Lines": {"7": {"GapToLeader": "+1 LAP", "Sectors": {"0": {"Value": "31.004"}}}}}, 100)
    assert events[0].data["lapped"] == 1
    assert events[0].data["sector_times"] == {1: 31.004}
    assert "checkpoint_progress" not in events[0].data


def test_measured_sector_fraction_not_equal_length():
    normalizer = TimingNormalizer(sector_fractions=(0, .21, .72, 1))
    events = normalizer.normalize("TimingData", {"Lines": {"7": {"Sectors": {"0": {"Value": "31.004"}}}}}, 100)
    assert events[0].data["checkpoint_progress"] == .21


def test_pit_updates_do_not_guess_tyres_and_old_stint_correction_ignored():
    normalizer = TimingNormalizer()
    state = RaceState()
    for event in normalizer.normalize("TimingData", {"Lines": {"7": {"InPit": True}}}, 50):
        state.apply(event)
    assert state.drivers["7"].in_pit
    assert state.drivers["7"].compound is None
    for event in normalizer.normalize("TimingAppData", {"Lines": {"7": {"Stints": {"1": {"Compound": "HARD", "TotalLaps": 0}}}}}, 52):
        state.apply(event)
    assert state.drivers["7"].compound == "HARD"
    assert normalizer.normalize("TimingAppData", {"Lines": {"7": {"Stints": {"0": {"Compound": "SOFT"}}}}}, 53) == []


def test_reconnect_snapshot_cannot_anchor_or_invent_pit_transit():
    event = TimingNormalizer().normalize("TimingData", {"Lines": {"7": {"NumberOfLaps": 20, "InPit": True}}}, 50, snapshot=True)[0]
    assert "checkpoint_time" not in event.data
    assert event.data["pit_entry_time"] is None
    assert event.data["pit_duration"] is None


def test_track_and_weather_common_schema():
    normalizer = TimingNormalizer()
    assert normalizer.normalize("TrackStatus", {"Status": "6"}, 1)[0].data == {"status": "VSC"}
    assert normalizer.normalize("TrackStatus", {"Status": "5"}, 2)[0].data == {"status": "RED"}
    assert normalizer.normalize("WeatherData", {"Rainfall": "0", "AirTemp": "25.2"}, 3)[0].data == {"rainfall": False, "air_temp": 25.2}


def test_repository_offline_replay_no_completed_lap_lookahead(tmp_path, monkeypatch):
    repository = RaceRepository(tmp_path)
    race = {"season": 2023, "round_number": 1, "name": "Example Grand Prix", "date": "2023-03-05", "total_laps": None}
    monkeypatch.setattr(repository, "_race", lambda *args: race)
    monkeypatch.setattr(repository, "prepare_geometry", lambda *args: None)
    monkeypatch.setattr(repository, "practice_observations", lambda *args: [])
    data = {
        "SessionStatus": '00:01:00.000{"Status":"Started"}',
        "TimingData": '00:01:00.000{"Lines":{"7":{"Position":"1","NumberOfLaps":0}}}\n00:02:30.000{"Lines":{"7":{"LastLapTime":{"Value":"1:30.000"},"NumberOfLaps":1}}}',
        "LapCount": '00:02:00.000{"TotalLaps":30}',
    }
    def get(url, download=False):
        assert not download
        return data.get(url.split("/")[-1].split(".")[0], "")
    monkeypatch.setattr(repository, "_get", get)
    session = repository.load_replay(2023, 1)
    assert session.total_laps is None  # total supplied at 60s must not leak at start
    replay = Replay(session)
    replay.seek(30)
    assert replay.state.drivers["7"].last_lap is None
    assert replay.state.total_laps is None
    replay.seek(91)
    assert replay.state.drivers["7"].last_lap == 90
    assert replay.state.total_laps == 30
    replay.seek(0)
    assert replay.state.drivers["7"].lap == 0
    assert replay.state.drivers["7"].last_lap is None
    loaded = repository.load_replay(2023, 1)
    assert loaded.events == session.events


def test_empty_cache_does_not_network(tmp_path, monkeypatch):
    import requests
    monkeypatch.setattr(requests.Session, "send", lambda *args, **kwargs: pytest.fail("Unexpected network"))
    repository = RaceRepository(tmp_path)
    assert repository.seasons() == []
    with pytest.raises(DataUnavailable, match="Not cached"):
        repository.schedules(2023)
    with pytest.raises(DataUnavailable, match="season"):
        repository.schedules(5)


def test_schedule_offset_is_preserved_and_old_cache_migrates_offline(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    repository = RaceRepository(tmp_path)
    repository.root.mkdir(parents=True)
    path = repository.root / "schedule_2023.json"
    path.write_text(json.dumps([{"season": 2023, "round_number": 1,
                                 "race_date": "2023-03-05T18:00:00"}]))
    raw = {"round_number": {"1": 1}, "event_name": {"1": "Bahrain Grand Prix"},
           "location": {"1": "Sakhir"}, "event_date": {"1": "2023-03-05T20:00:00"},
           "session5": {"1": "Race"}, "session5_date": {"1": "2023-03-05T18:00:00"},
           "gmt_offset": {"1": "+03:00"}}
    def get(url, download=False):
        assert not download, "Cache migration must remain offline"
        return json.dumps(raw)
    monkeypatch.setattr(repository, "_get", get)
    row = repository.schedules(2023)[0]
    assert row["race_date"] == "2023-03-05T18:00:00+03:00"
    assert datetime.fromisoformat(row["race_date"]).astimezone(timezone.utc).hour == 15
    assert json.loads(path.read_text())[0]["race_date"] == row["race_date"]
    monkeypatch.setattr(repository, "_get", lambda *args: pytest.fail("Migrated cache should be sufficient"))
    assert repository.schedules(2023)[0]["race_date"] == row["race_date"]


def test_missing_timezone_source_preserves_unknown_cache(tmp_path, monkeypatch):
    repository = RaceRepository(tmp_path)
    repository.root.mkdir(parents=True)
    old = [{"season": 2023, "round_number": 1, "race_date": "2023-03-05T18:00:00"}]
    (repository.root / "schedule_2023.json").write_text(json.dumps(old))
    def unavailable(*args):
        raise DataUnavailable("Not cached")
    monkeypatch.setattr(repository, "_get", unavailable)
    assert repository.schedules(2023) == old
