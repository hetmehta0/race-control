"""Offline source-identity and moved-calendar regressions; no invented results."""
from unittest.mock import Mock
import json

import numpy as np
import pandas as pd
import pytest

from src.ingest import fastf1_loader as loader
from src.ingest.identity import driver_identity, venue_identity, event_search_fields, team_identity
from src.ingest.weather import WeatherClient
from src.race_control.data import RaceRepository
from tests.test_ingestion_telemetry import FakeSession


def test_text_nan_driver_ids_resolve_three_people_without_dedup(monkeypatch):
    session = FakeSession()
    rows = []
    for code, given, family in [("STR", "Lance", "Stroll"), ("VER", "Max", "Verstappen"), ("SAI", "Carlos", "Sainz")]:
        row = session.results.iloc[0].to_dict()
        row.update(Abbreviation=code, DriverId="nan", FirstName=given, LastName=family)
        rows.append(row)
    session.results = pd.DataFrame(rows)
    monkeypatch.setattr(loader.fastf1, "get_session", lambda *args: session)
    monkeypatch.setattr(loader, "cached_driver_aliases", lambda: {"lancestroll": "stroll", "maxverstappen": "max_verstappen", "carlossainz": "sainz"})
    monkeypatch.setattr(loader, "cached_team_aliases", lambda: {})
    result = loader.load_qualifying(2026, 1)
    assert result.driver_id.tolist() == ["stroll", "max_verstappen", "sainz"]
    assert result.driver_id.is_unique
    assert result.driver_id_source.eq("cached_source_identity").all()
    assert len(result) == 3


@pytest.mark.parametrize("missing", [None, float("nan"), "nan", "NaN", "null", "None", "<NA>", ""])
def test_invalid_source_id_never_becomes_shared_driver(missing):
    assert driver_identity({"DriverId": missing, "Abbreviation": "VER"}) == ("VER", "abbreviation_fallback")


def test_real_duplicate_source_identity_rejected_not_deduplicated(monkeypatch):
    session = FakeSession()
    session.results = pd.concat([session.results, session.results], ignore_index=True)
    monkeypatch.setattr(loader.fastf1, "get_session", lambda *args: session)
    monkeypatch.setattr(loader, "cached_team_aliases", lambda: {})
    with pytest.raises(ValueError, match="duplicate driver identities"):
        loader.load_qualifying(2026, 1)


def test_official_phase_time_and_clean_pace_exclude_deleted_and_pit_laps(monkeypatch):
    session = FakeSession()
    session.laps = pd.DataFrame({"Driver": ["AAA"] * 5, "LapTime": pd.to_timedelta([79, 80, 81, 180, 200], unit="s"),
        "Compound": ["SOFT"] * 5, "Deleted": [True, False, False, False, False],
        "PitInTime": [pd.NaT, pd.NaT, pd.NaT, pd.Timedelta(seconds=200), pd.NaT],
        "PitOutTime": [pd.NaT, pd.NaT, pd.NaT, pd.NaT, pd.Timedelta(seconds=220)],
        "IsAccurate": [True] * 5, "TrackStatus": ["1"] * 5})
    monkeypatch.setattr(loader.fastf1, "get_session", lambda *args: session)
    monkeypatch.setattr(loader, "cached_team_aliases", lambda: {})
    row = loader.load_qualifying(2026, 1).iloc[0]
    assert row.best_lap_seconds == 80
    assert row.qualifying_pace_samples == 2
    assert row.lap_time_std == pytest.approx(np.std([80, 81], ddof=1))
    assert row.lap_count == 5


def test_constructor_source_key_is_separate_from_display_team():
    assert team_identity({"TeamId": "red_bull", "TeamName": "Red Bull Racing"}) == ("red_bull", "source_constructor_id")
    assert team_identity({"TeamId": "nan", "TeamName": "Red Bull Racing"}, {"redbullracing": "red_bull"}) == ("red_bull", "cached_source_identity")
    assert team_identity({"TeamName": "New Team"}) == ("new_team", "team_name_fallback")


def test_bahrain_event_country_does_not_turn_sepang_into_sakhir():
    sepang = venue_identity("Kuala Lumpur", "Bahrain")
    assert sepang["circuit_key"] == "sepang"
    assert sepang["host_country"] == "Malaysia"
    assert venue_identity("Sakhir", "Bahrain")["circuit_key"] != sepang["circuit_key"]
    assert "Sepang International Circuit" in event_search_fields({"EventName": "Bahrain Grand Prix", "Location": "Kuala Lumpur", "Country": "Bahrain"})


def test_cancelled_april_event_excluded_and_host_names_resolve_october():
    schedule = pd.DataFrame([
        dict(RoundNumber=4, EventName="Bahrain Grand Prix", Location="Sakhir", Country="Bahrain", EventFormat="conventional", EventStatus="Cancelled", Session5="Race", Session5DateUtc="2026-04-12T15:00Z"),
        dict(RoundNumber=16, EventName="Bahrain Grand Prix", Location="Kuala Lumpur", Country="Bahrain", EventFormat="conventional", EventStatus="Confirmed", Session5="Race", Session5DateUtc="2026-10-04T07:00Z"),
    ])
    for name in ("Malaysia", "Sepang", "Bahrain"):
        selected = loader.select_races(schedule, race=name, as_of="2026-10-11T00:00Z")
        assert [row["round"] for row in selected] == [16]
        assert selected[0]["circuit_key"] == "sepang"


def test_renumbered_round_cannot_reuse_old_checkpoint():
    frame = pd.DataFrame({"season": [2026], "round": [4], "driver_id": ["a"], "team": ["team"],
        "circuit_id": ["Sakhir"], "race_start": ["2026-04-12T15:00Z"], "available_at": ["2026-04-11T15:00Z"]})
    with pytest.raises(ValueError, match="date differs from current calendar"):
        loader._validate_checkpoint(frame, 2026, 4, "Q", {"race_start": "2026-05-03T17:00Z", "circuit_key": "miami_gardens"})


def test_weather_rejects_wrong_venue_after_calendar_change(tmp_path):
    http = Mock()
    http.get.return_value.json.return_value = {"MRData": {"CircuitTable": {"Circuits": [
        {"circuitId": "bahrain", "circuitName": "Bahrain International Circuit", "Location": {"locality": "Sakhir", "country": "Bahrain", "lat": "26.03", "long": "50.51"}}]}}}
    lat, lon = WeatherClient(tmp_path, http).circuit_coordinates(2026, 16, expected_circuit_key="sepang", race_start="2026-10-04T07:00Z")
    assert np.isnan(lat) and np.isnan(lon)
    assert not (tmp_path / "circuit-2026-16.json").exists()


def test_verified_venue_weather_cache_keeps_event_start(tmp_path):
    http = Mock()
    http.get.return_value.json.return_value = {"MRData": {"CircuitTable": {"Circuits": [
        {"circuitId": "sepang", "circuitName": "Sepang International Circuit", "Location": {"locality": "Kuala Lumpur", "country": "Malaysia", "lat": "2.76", "long": "101.74"}}]}}}
    client = WeatherClient(tmp_path, http)
    args = dict(expected_circuit_key="sepang", race_start="2026-10-04T07:00Z")
    assert client.circuit_coordinates(2026, 16, **args) == (2.76, 101.74)
    assert client.circuit_coordinates(2026, 16, **args) == (2.76, 101.74)
    assert http.get.call_count == 1
    assert json.loads((tmp_path / "circuit-2026-16.json").read_text())["race_start"] == "2026-10-04T07:00:00+00:00"


def test_repository_preserves_event_label_and_physical_venue(tmp_path, monkeypatch):
    raw = {"round_number": {"0": 16}, "event_name": {"0": "Bahrain Grand Prix"}, "location": {"0": "Kuala Lumpur"}, "country": {"0": "Bahrain"}, "event_date": {"0": "2026-10-04T17:00:00"}, "gmt_offset": {"0": "+08:00"}, "session5": {"0": "Race"}, "session5_date": {"0": "2026-10-04T15:00:00"}}
    repo = RaceRepository(tmp_path)
    monkeypatch.setattr(repo, "_get", lambda *args: json.dumps(raw))
    row = repo.schedules(2026)[0]
    assert row["name"] == "Bahrain Grand Prix"
    assert row["country"] == "Bahrain"
    assert row["circuit_key"] == "sepang"
    assert row["host_country"] == "Malaysia"
    assert row["race_date"].endswith("+08:00")


def test_summary_identity_cache_matches_missing_fastf1_ids_and_rejects_ambiguous_alias(tmp_path):
    from src.ingest.identity import cached_driver_aliases, cached_team_aliases
    root = tmp_path / "jolpica_summary"
    root.mkdir()
    rows = [
        {"Driver": {"driverId": "max_verstappen", "givenName": "Max", "familyName": "Verstappen", "code": "VER"},
         "Constructor": {"constructorId": "red_bull", "name": "Red Bull Racing"}, "position": "1"},
        {"Driver": {"driverId": "someone_else", "givenName": "Another", "familyName": "Person", "code": "VER"},
         "Constructor": {"constructorId": "another_team", "name": "Another Team"}, "position": "2"}]
    (root / "2025_results_0.json").write_text(json.dumps({"MRData": {"RaceTable": {"Races": [{"Results": rows}]}}}))
    aliases = cached_driver_aliases(tmp_path)
    assert "ver" not in aliases  # conflicting abbreviations cannot silently conflate people
    assert driver_identity({"DriverId": "nan", "FirstName": "Max", "LastName": "Verstappen", "Abbreviation": "VER"}, aliases)[0] == "max_verstappen"
    assert team_identity({"TeamId": "nan", "TeamName": "Red Bull Racing"}, cached_team_aliases(tmp_path))[0] == "red_bull"
    assert not (tmp_path / "fastf1_http_cache.sqlite").exists()


@pytest.mark.parametrize("fastf1_location,jolpica_location", [
    ("Monaco", "Monte Carlo"), ("Spa-Francorchamps", "Spa"), ("Yas Island", "Abu Dhabi"),
    ("Yas Marina", "Abu Dhabi"), ("Miami Gardens", "Miami"), ("Barcelona", "Montmeló"),
])
def test_same_venue_names_match_between_source_stacks(fastf1_location, jolpica_location):
    assert venue_identity(fastf1_location)["circuit_key"] == venue_identity(jolpica_location)["circuit_key"]


def test_renumbered_round_replay_cache_cannot_override_current_event(tmp_path, monkeypatch):
    import gzip
    from src.race_control.data import DataUnavailable
    repo = RaceRepository(tmp_path)
    repo.root.mkdir(parents=True)
    cached = {"name": "Bahrain Grand Prix", "metadata": {"cache_schema": 2, "race_date": "2026-04-12", "circuit_key": "sakhir"}}
    with gzip.open(repo.root / "replay_2026_4.json.gz", "wt") as stream:
        json.dump(cached, stream)
    monkeypatch.setattr(repo, "_race", lambda *args: {"date": "2026-05-03", "name": "Miami Grand Prix", "circuit_key": "miami"})
    with pytest.raises(DataUnavailable, match="different event date or venue"):
        repo.load_replay(2026, 4)
    assert (repo.root / "replay_2026_4.json.gz").exists()


def test_auxiliary_cache_paths_include_event_identity(tmp_path):
    repo = RaceRepository(tmp_path)
    bahrain = {"date": "2026-04-12", "name": "Bahrain Grand Prix", "location": "Sakhir"}
    miami = {"date": "2026-05-03", "name": "Miami Grand Prix", "location": "Miami Gardens"}
    for kind in ("entries", "geometry", "practice"):
        assert repo._aux_cache_path(kind, 2026, 4, bahrain) != repo._aux_cache_path(kind, 2026, 4, miami)


def test_late_qualifying_deletion_message_delays_availability(monkeypatch):
    session = FakeSession()
    session.race_control_messages = pd.DataFrame({"Time": [pd.Timestamp("2025-03-01T13:20:00Z")], "Message": ["LAP TIME DELETED"]})
    monkeypatch.setattr(loader.fastf1, "get_session", lambda *args: session)
    monkeypatch.setattr(loader, "cached_team_aliases", lambda: {})
    frame = loader.load_qualifying(2025, 1)
    assert frame.available_at.iloc[0] == pd.Timestamp("2025-03-01T13:35:00Z")
    assert session.load_calls[0]["messages"] is True


def test_verified_team_aliases_survive_later_missing_results(tmp_path):
    from src.ingest.identity import remember_team_identities, cached_team_aliases
    previous = pd.DataFrame([{"TeamName": "Racing Bulls", "TeamId": "rb"}, {"TeamName": "Red Bull Racing", "TeamId": "red_bull"}])
    remember_team_identities(previous, 2026, 1, tmp_path)
    aliases = cached_team_aliases(tmp_path)
    assert team_identity({"TeamName": "Racing Bulls", "TeamId": "nan"}, aliases)[0] == "rb"
    assert team_identity({"TeamName": "Red Bull Racing", "TeamId": "nan"}, aliases)[0] == "red_bull"
    assert "FastF1 SessionResults.TeamId" in (tmp_path / "source_team_identities.json").read_text()
