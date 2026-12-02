"""Regression: cutoff timestamps require loaded FastF1 telemetry."""
from types import SimpleNamespace
from unittest.mock import Mock
import logging
import pandas as pd
import pytest
from fastf1.exceptions import DataNotLoadedError
from src.ingest import fastf1_loader as loader


class FakeSession:
    def __init__(self):
        self.telemetry_loaded = False
        self.load_calls = []
        self.event = Mock()
        self.event.get_session_date.return_value = pd.Timestamp("2025-03-02T15:00:00Z")
        self.event.__getitem__ = Mock(return_value="Test circuit")
        self.session_status = pd.DataFrame({"Time": [pd.Timedelta(hours=1)]})
        self.weather_data = pd.DataFrame()
        self.laps = pd.DataFrame({
            "Driver": ["AAA"], "LapTime": [pd.Timedelta(seconds=80)],
            "Compound": ["SOFT"],
        })
        self.results = pd.DataFrame([{
            "Abbreviation": "AAA", "DriverId": "driver-a", "TeamName": "team",
            "Position": 1, "Status": "Finished", "ClassifiedPosition": "1",
            "Points": 25, "Q1": pd.Timedelta(seconds=81),
            "Q2": pd.Timedelta(seconds=80), "Q3": pd.NaT,
        }])

    def load(self, **kwargs):
        self.load_calls.append(kwargs)
        self.telemetry_loaded = kwargs.get("telemetry", True)

    @property
    def t0_date(self):
        if not self.telemetry_loaded:
            raise DataNotLoadedError("telemetry has not been loaded")
        return pd.Timestamp("2025-03-01T12:00:00Z")


@pytest.mark.parametrize("load_function,column,expected", [
    (loader.load_qualifying, "available_at", "2025-03-01T13:15:00Z"),
    (loader.load_race_result, "result_available_at", "2025-03-01T14:15:00Z"),
])
def test_timestamp_loads_required_telemetry(monkeypatch, load_function, column, expected):
    session = FakeSession()
    monkeypatch.setattr(loader.fastf1, "get_session", lambda *args: session)
    result = load_function(2025, 1)
    assert session.load_calls == [{"telemetry": True, "messages": load_function is loader.load_qualifying}]
    assert result.driver_id.tolist() == ["driver-a"]
    assert result[column].iloc[0] == pd.Timestamp(expected)


def test_unloaded_timestamp_reproduces_original_failure():
    session = FakeSession()
    session.load(telemetry=False, messages=False)
    with pytest.raises(DataNotLoadedError):
        loader._session_metadata(session)


def test_fastf1_logs_do_not_propagate_twice():
    import run_pipeline
    assert logging.getLogger("fastf1").propagate is False
