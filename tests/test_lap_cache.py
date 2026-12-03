"""No network: lap normalisation, per-session cache reuse, sprint gaps, rate-limit pause."""
import json
from unittest.mock import Mock

import pandas as pd
import pytest
from fastf1.exceptions import RateLimitExceededError

from src.ingest import laps as lapmod
from src.race_control.data import RaceRepository

NOW = pd.Timestamp("2026-10-11T00:00:00Z")
END = pd.Timestamp("2026-03-06T05:15:00Z")


def schedule():
    return pd.DataFrame([
        {"RoundNumber": rnd, "EventFormat": fmt, "EventName": name + " Grand Prix", "Country": name,
         "Location": location, "Session5": "Race", "Session5DateUtc": start}
        for rnd, fmt, name, location, start in [
            (1, "conventional", "Australia", "Melbourne", "2026-03-08T05:00:00Z"),
            (2, "sprint_qualifying", "China", "Shanghai", "2026-03-15T07:00:00Z"),
        ]
    ])


def fastf1_laps():
    """Shaped like FastF1's Laps: timedeltas, raw status strings, NaN gaps."""
    td = pd.to_timedelta
    return pd.DataFrame({
        "Driver": ["LEC", "LEC", "LEC", "SAI"],
        "DriverNumber": ["16", "16", "16", "55"],
        "Team": ["Ferrari", "Ferrari", "Ferrari", "Williams"],
        "LapNumber": [1.0, 2.0, 3.0, 1.0],
        "Stint": [1.0, 1.0, 1.0, 1.0],
        "Compound": ["MEDIUM", "MEDIUM", "MEDIUM", None],
        "TyreLife": [1.0, 2.0, 3.0, 4.0],
        "FreshTyre": [True, True, True, None],
        "LapTime": td(["0 days 00:01:40", "0 days 00:01:21.5", "0 days 00:01:22", None]),
        "Sector1Time": td(["00:00:30", "00:00:25", "00:00:25.1", None]),
        "Sector2Time": td(["00:00:40", "00:00:30", "00:00:30.2", None]),
        "Sector3Time": td(["00:00:30", "00:00:26.5", "00:00:26.7", None]),
        "PitOutTime": td(["00:10:00", None, None, None]),
        "PitInTime": pd.to_timedelta([None, None, None, None]),
        "TrackStatus": ["1", "1", "12", "1"],
        "IsAccurate": [False, True, True, None],
        "Deleted": [None, None, None, None],
        "Position": [None, None, None, None],
        "LapStartDate": pd.to_datetime(["2026-03-06 04:00:00", "2026-03-06 04:01:40",
                                        "2026-03-06 04:03:01", "2026-03-06 04:00:00"]),
    })


def cached_frame(season, rnd, code, race_start="2026-03-08T05:00:00+00:00"):
    return lapmod.normalize_laps(fastf1_laps(), season=season, round_num=rnd, session_code=code,
                                 available_at=END, event_name="Example", race_start=race_start)


def test_normalize_flags_clean_green_laps_only():
    frame = cached_frame(2026, 1, "FP2")
    lec = frame[frame.abbreviation == "LEC"].set_index("lap_number")
    assert lec.loc[1, "pit_out"] and not lec.loc[1, "clean"]           # out-lap
    assert lec.loc[2, "clean"] and lec.loc[2, "lap_seconds"] == 81.5   # timedelta -> seconds
    assert not lec.loc[3, "is_green"] and not lec.loc[3, "clean"]      # yellow during the lap
    sai = frame[frame.abbreviation == "SAI"].iloc[0]
    assert sai.compound == "UNKNOWN" and not sai.clean and not sai.is_accurate
    assert str(frame.available_at.dt.tz) == "UTC" and str(frame.lap_start_utc.dt.tz) == "UTC"
    assert list(frame.columns) == lapmod.COLUMNS


def setup(monkeypatch, tmp_path, side_effect=None):
    monkeypatch.setattr(lapmod.fastf1, "get_event_schedule", Mock(return_value=schedule()))
    monkeypatch.setattr(lapmod, "enable_cache", lambda: None)

    def default(season, rnd, code, **kwargs):
        if rnd == 2 and code in ("FP2", "FP3"):
            raise lapmod.SessionUnavailable("Sprint weekend: no FP2/FP3")
        return cached_frame(season, rnd, code, kwargs["race_start"])
    loader = Mock(side_effect=side_effect or default)
    return loader, tmp_path / "laps"


def test_sessions_are_cached_and_reused_without_requests(monkeypatch, tmp_path):
    loader, root = setup(monkeypatch, tmp_path)
    state = lapmod.ingest_laps([2026], as_of=NOW, root=root, loader=loader)
    assert state["status"] == "complete"
    assert (state["saved"], state["unavailable"], state["pending"]) == (6, 2, 0)
    assert lapmod.lap_cache_path(root, 2026, 1, "R").exists()
    assert (root / "2026-02-FP2.unavailable.json").exists()
    calls = loader.call_count

    again = lapmod.ingest_laps([2026], as_of=NOW, root=root, loader=loader)
    assert loader.call_count == calls  # cached sessions and sprint gaps not requested again
    assert again["saved"] == 6

    lapmod.ingest_laps([2026], as_of=NOW, root=root, loader=loader, retry_missing=True)
    assert loader.call_count == calls + 2  # only the two marked sessions are retried


def test_rate_limit_pauses_and_resume_keeps_saved_sessions(monkeypatch, tmp_path):
    calls = []

    def flaky(season, rnd, code, **kwargs):
        calls.append(code)
        if len(calls) == 2:
            raise RateLimitExceededError("500 calls/h")
        return cached_frame(season, rnd, code, kwargs["race_start"])
    loader, root = setup(monkeypatch, tmp_path, flaky)
    with pytest.raises(ValueError, match="STOPPED with 1 sessions cached"):
        lapmod.ingest_laps([2026], ["FP2", "R"], race="Australia", as_of=NOW, root=root, loader=loader)
    progress = json.loads((root / "progress.json").read_text())
    assert progress["status"] == "paused" and progress["pending"] == 1

    state = lapmod.ingest_laps([2026], ["FP2", "R"], race="Australia", as_of=NOW, root=root, loader=loader)
    assert state["status"] == "complete" and calls == ["FP2", "R", "R"]


def test_moved_round_is_rejected_not_silently_reused(tmp_path):
    root = tmp_path / "laps"
    lapmod._write_atomic(lapmod.lap_cache_path(root, 2026, 1, "FP2"),
                         frame=cached_frame(2026, 1, "FP2", "2026-03-08T05:00:00Z"))
    with pytest.raises(ValueError, match="differs from the current calendar"):
        lapmod.read_cached_laps(2026, 1, "FP2", root=root, race_start="2026-03-22T05:00:00Z")
    assert lapmod.read_cached_laps(2026, 1, "FP3", root=root) is None


def test_planner_reads_cached_practice_and_never_race_laps(tmp_path, monkeypatch):
    repository = RaceRepository(tmp_path)
    race = {"season": 2026, "round_number": 1, "name": "Example Grand Prix",
            "date": "2026-03-08", "race_date": "2026-03-08T16:00:00+11:00"}
    monkeypatch.setattr(repository, "_race", lambda *args: race)
    for code in ("FP1", "FP2", "R"):
        lapmod._write_atomic(lapmod.lap_cache_path(repository.laps_dir, 2026, 1, code),
                             frame=cached_frame(2026, 1, code))
    rows = repository.practice_observations(2026, 1)
    assert {row["session"] for row in rows} == {"FP2"}  # FP2 preferred, race laps excluded
    lap2 = next(r for r in rows if r["abbreviation"] == "LEC" and r["lap_number"] == 2)
    assert lap2["driver_id"] == "16" and lap2["track_status"] == "GREEN" and not lap2["pit"]
    assert lap2["available_at"] == pytest.approx(END.timestamp())


class FakeOpenF1:
    """Canned OpenF1 answers for one FP2 and one race; records every request."""

    def __init__(self):
        self.requests = []
        t = "2026-03-06T05:{:02d}:00+00:00"
        self.data = {
            "sessions": [
                {"session_key": 11228, "session_name": "Practice 2", "date_start": "2026-03-06T05:00:00+00:00",
                 "date_end": "2026-03-06T06:00:00+00:00"},
                {"session_key": 99999, "session_name": "Practice 2", "date_start": "2026-03-20T05:00:00+00:00",
                 "date_end": "2026-03-20T06:00:00+00:00"},  # next weekend: must not match
            ],
            "laps": [
                {"driver_number": 16, "lap_number": 1, "date_start": t.format(5), "lap_duration": 95.0,
                 "duration_sector_1": 30.0, "duration_sector_2": 35.0, "duration_sector_3": 30.0, "is_pit_out_lap": True},
                {"driver_number": 16, "lap_number": 2, "date_start": t.format(7), "lap_duration": 81.0,
                 "duration_sector_1": 25.0, "duration_sector_2": 30.0, "duration_sector_3": 26.0, "is_pit_out_lap": False},
                {"driver_number": 16, "lap_number": 3, "date_start": t.format(9), "lap_duration": 81.4,
                 "duration_sector_1": 25.1, "duration_sector_2": 30.1, "duration_sector_3": 26.2, "is_pit_out_lap": False},
                {"driver_number": 16, "lap_number": 4, "date_start": t.format(11), "lap_duration": 82.0,
                 "duration_sector_1": 25.3, "duration_sector_2": 30.3, "duration_sector_3": 26.4, "is_pit_out_lap": False},
                {"driver_number": 16, "lap_number": 5, "date_start": t.format(13), "lap_duration": 99.0,
                 "duration_sector_1": 30.0, "duration_sector_2": 39.0, "duration_sector_3": 30.0, "is_pit_out_lap": False},
            ],
            "stints": [{"driver_number": 16, "stint_number": 1, "lap_start": 1, "lap_end": 5,
                        "compound": "SOFT", "tyre_age_at_start": 0}],
            "pit": [],
            "race_control": [
                {"date": "2026-03-06T05:09:30+00:00", "category": "Flag", "flag": "DOUBLE YELLOW",
                 "scope": "Sector", "message": "DOUBLE YELLOW IN TRACK SECTOR 7"},
                {"date": "2026-03-06T05:30:00+00:00", "category": "Other", "flag": None, "scope": None,
                 "message": "CAR 16 (LEC) TIME 1:21.000 DELETED - TRACK LIMITS AT TURN 9 LAP 2 16:08:12"},
            ],
            "drivers": [{"driver_number": 16, "name_acronym": "LEC", "team_name": "Ferrari"}],
        }

    def get(self, endpoint, **params):
        self.requests.append(endpoint)
        return self.data.get(endpoint, [])

    find_session = lapmod.OpenF1Client.find_session


def test_openf1_laps_match_the_fastf1_schema():
    client = FakeOpenF1()
    frame = lapmod.openf1_session_laps(2026, 1, "FP2", race_start="2026-03-08T04:00:00Z", client=client)
    assert list(frame.columns) == lapmod.COLUMNS and set(frame.source) == {"openf1 session 11228"}
    lap = frame.set_index("lap_number")
    assert lap.loc[1, "pit_out"] and not lap.loc[1, "clean"]                 # out-lap
    assert lap.loc[2, "deleted"] and not lap.loc[2, "clean"]                 # track-limits deletion
    assert lap.loc[3, "track_status"] == "2" and not lap.loc[3, "clean"]     # yellow during the lap
    assert lap.loc[4, "clean"] and lap.loc[4, "tyre_age"] == 4 and lap.loc[4, "compound"] == "SOFT"
    assert lap.loc[5, "pit_in"] and not lap.loc[5, "clean"]                  # practice stint ends in the pits
    assert frame.available_at.iloc[0] == pd.Timestamp("2026-03-06T06:15:00Z")


def test_openf1_ignores_a_different_weekend_and_reports_missing_session():
    client = FakeOpenF1()
    with pytest.raises(lapmod.SessionUnavailable, match="no Practice 3"):
        lapmod.openf1_session_laps(2026, 1, "FP3", race_start="2026-03-08T04:00:00Z", client=client)
    assert client.requests == ["sessions"]


def test_fastf1_cache_is_tried_first_without_network(monkeypatch):
    order = []
    monkeypatch.setattr(lapmod, "fastf1_cached_laps",
                        Mock(side_effect=lambda *a, **k: order.append("fastf1") or (_ for _ in ()).throw(
                            lapmod.SessionUnavailable("not cached"))))
    monkeypatch.setattr(lapmod, "openf1_session_laps",
                        Mock(side_effect=lambda *a, **k: order.append("openf1") or "frame"))
    assert lapmod.load_session_laps(2026, 1, "FP2", race_start="2026-03-08T04:00:00Z") == "frame"
    assert order == ["fastf1", "openf1"]


class _Resp:
    def __init__(self, status, data=None):
        self.status_code, self._data, self.headers, self.from_cache = status, data, {}, False

    def json(self):
        return self._data


def test_openf1_timeouts_retry_then_pause_instead_of_failing(monkeypatch):
    import requests
    monkeypatch.setattr(lapmod.time, "sleep", lambda s: None)
    http = Mock()
    http.get.side_effect = [requests.exceptions.ReadTimeout("slow"), _Resp(503), _Resp(200, [{"x": 1}])]
    assert lapmod.OpenF1Client(http=http).get("laps", session_key=1) == [{"x": 1}]

    http.get.side_effect = requests.exceptions.ReadTimeout("down")
    with pytest.raises(lapmod.SourcePaused, match="unreachable after 4 tries"):
        lapmod.OpenF1Client(http=http).get("laps", session_key=1)


def test_outage_mid_backfill_pauses_and_resumes(monkeypatch, tmp_path):
    calls = []

    def outage(season, rnd, code, **kwargs):
        calls.append(code)
        if len(calls) == 2:
            raise lapmod.SourcePaused("OpenF1 /laps unreachable")
        return cached_frame(season, rnd, code, kwargs["race_start"])
    loader, root = setup(monkeypatch, tmp_path, outage)
    with pytest.raises(ValueError, match="paused the backfill"):
        lapmod.ingest_laps([2026], ["FP2", "R"], race="Australia", as_of=NOW, root=root, loader=loader)
    assert json.loads((root / "progress.json").read_text())["status"] == "paused"
    assert lapmod.ingest_laps([2026], ["FP2", "R"], race="Australia", as_of=NOW, root=root,
                              loader=loader)["status"] == "complete"
