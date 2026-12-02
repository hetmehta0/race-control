"""Small source-summary fixtures; tests perform no live requests."""
import json
import os
import time
from unittest.mock import Mock

import numpy as np
import pytest

from src.ingest.summary_loader import SummaryClient, SummaryUnavailable, load_summary_history


def race():
    return dict(season="2024", round="1", date="2024-03-02", time="15:00:00Z",
                Qualifying={"date": "2024-03-01", "time": "16:00:00Z"},
                Circuit={"circuitId": "bahrain", "circuitName": "Bahrain International Circuit", "Location": {"locality": "Sakhir", "country": "Bahrain"}})


def source(topic):
    item = race()
    constructor = {"constructorId": "red_bull", "name": "Red Bull"}
    if topic == "qualifying":
        item["QualifyingResults"] = [{"Driver": {"driverId": "driver_a", "code": "AAA"}, "Constructor": constructor, "position": "1", "Q1": "1:31.000"}, {"Driver": {"driverId": "driver_b", "code": "BBB"}, "Constructor": constructor, "position": "2"}]
    if topic == "results":
        item["Results"] = [{"Driver": {"driverId": driver}, "Constructor": constructor, "position": str(i), "positionText": str(i), "status": "Finished", "grid": str(3 - i)} for i, driver in enumerate(("driver_a", "driver_b"), 1)]
    return [item]


def test_summary_never_uses_final_race_grid_and_preserves_missing_qualifying(monkeypatch, tmp_path):
    monkeypatch.setattr(SummaryClient, "races", lambda self, year, topic="": source(topic))
    q, r, report = load_summary_history([2024], tmp_path)
    assert q.loc[q.driver_id == "driver_a", "grid_position"].iloc[0] == 1
    assert q.loc[q.driver_id == "driver_b", "grid_position"].iloc[0] == 2
    assert np.isnan(q.loc[q.driver_id == "driver_b", "best_lap_seconds"].iloc[0])
    assert q.team_key.eq("red_bull").all()
    assert q.team.eq("Red Bull").all()
    assert q.availability_source.eq("reconstructed_schedule").all()
    assert report["network_requests"] == 0 and len(r) == 2


@pytest.mark.parametrize("topic,key", [("qualifying", "QualifyingResults"), ("results", "Results")])
def test_incomplete_entry_fields_are_excluded(monkeypatch, tmp_path, topic, key):
    def fetch(self, year, source_topic=""):
        rows = source(source_topic)
        if source_topic == topic:
            rows[0][key].pop()
        return rows
    monkeypatch.setattr(SummaryClient, "races", fetch)
    q, r, report = load_summary_history([2024], tmp_path)
    assert q.empty and r.empty and report["skipped"]


def test_unknown_outcome_does_not_become_dnf(monkeypatch, tmp_path):
    def fetch(self, year, topic=""):
        rows = source(topic)
        if topic == "results":
            rows[0]["Results"][0]["status"] = "Unknown"
        return rows
    monkeypatch.setattr(SummaryClient, "races", fetch)
    q, r, report = load_summary_history([2024], tmp_path)
    assert q.empty and r.empty and "no DNF" in report["skipped"][0]["reason"]


def test_invalid_source_positions_fail_instead_of_training_labels(monkeypatch, tmp_path):
    def fetch(self, year, topic=""):
        rows = source(topic)
        if topic == "results":
            rows[0]["Results"][1]["position"] = "1"
        return rows
    monkeypatch.setattr(SummaryClient, "races", fetch)
    with pytest.raises(SummaryUnavailable, match="classification"):
        load_summary_history([2024], tmp_path)


def test_nonpositive_qualifying_time_is_unknown(monkeypatch, tmp_path):
    def fetch(self, year, topic=""):
        rows = source(topic)
        if topic == "qualifying":
            rows[0]["QualifyingResults"][0]["Q1"] = "0:00.000"
        return rows
    monkeypatch.setattr(SummaryClient, "races", fetch)
    q, _, _ = load_summary_history([2024], tmp_path)
    assert q.best_lap_seconds.isna().all()


def test_mismatched_schedule_round_not_silently_joined(monkeypatch, tmp_path):
    def fetch(self, year, topic=""):
        rows = source(topic)
        if topic == "results":
            rows[0]["date"] = "2024-03-09"
        return rows
    monkeypatch.setattr(SummaryClient, "races", fetch)
    q, r, report = load_summary_history([2024], tmp_path)
    assert q.empty and r.empty
    assert "mismatch" in report["skipped"][0]["reason"]


def test_unknown_same_day_qualifying_time_is_excluded(monkeypatch, tmp_path):
    def fetch(self, year, topic=""):
        rows = source(topic)
        rows[0]["Qualifying"] = {"date": "2024-03-02"}
        return rows
    monkeypatch.setattr(SummaryClient, "races", fetch)
    q, _, report = load_summary_history([2024], tmp_path)
    assert q.empty and "after prediction cutoff" in report["skipped"][0]["reason"]


def test_offline_client_never_attempts_network(tmp_path):
    client = SummaryClient(tmp_path)
    client.http.get = Mock(side_effect=AssertionError("network forbidden"))
    with pytest.raises(SummaryUnavailable, match="not cached"):
        client.fetch(2024, "results")
    assert not client.http.get.called


def test_current_season_cache_refresh_requires_explicit_download(tmp_path):
    import pandas as pd
    year = pd.Timestamp.now(tz="UTC").year
    root = tmp_path / "jolpica_summary"
    root.mkdir()
    path = root / f"{year}_results_0.json"
    old = {"MRData": {"total": "0"}}
    path.write_text(json.dumps(old))
    os.utime(path, (time.time() - 30_000, time.time() - 30_000))
    offline = SummaryClient(tmp_path)
    offline.http.get = Mock(side_effect=AssertionError("network forbidden"))
    assert offline.fetch(year, "results") == old
    online = SummaryClient(tmp_path, download=True)
    response = Mock(status_code=200)
    response.json.return_value = {"MRData": {"total": "20"}}
    online.http.get = Mock(return_value=response)
    assert online.fetch(year, "results")["MRData"]["total"] == "20"
    assert online.http.get.call_count == 1
