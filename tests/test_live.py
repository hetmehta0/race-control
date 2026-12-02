from datetime import datetime, timezone
import time
from threading import Event as StopEvent

from src.race_control.live import LiveAdapter, usable_timing


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def snapshot(status="Started"):
    return {"type": 3, "result": {"SessionStatus": {"Status": status}, "Heartbeat": {"Utc": timestamp()},
            "SessionInfo": {"Meeting": {"Name": "Example"}, "Name": "Race"},
            "TimingData": {"Lines": {"7": {"Position": "1", "NumberOfLaps": 2}}}}}


def test_snapshot_is_not_live_verification():
    adapter = LiveAdapter()
    events = []
    adapter._consume(snapshot(), events.append)
    assert adapter.status == "WAITING FOR SESSION"
    assert adapter.usable_messages == 0
    assert not usable_timing(events)


def test_finished_snapshot_cannot_be_live_even_with_new_messages():
    adapter = LiveAdapter()
    events = []
    adapter._consume(snapshot("Ends"), events.append)
    adapter._consume({"type": 1, "target": "feed", "arguments": ["TimingData", {"Lines": {"7": {"Position": "1"}}}, timestamp()]}, events.append)
    assert adapter.status == "WAITING FOR SESSION"
    assert adapter.usable_messages == 0


def test_new_timing_verifies_after_active_snapshot_then_stales():
    adapter = LiveAdapter(stale_after=1, disconnect_after=5)
    events = []
    adapter._consume(snapshot(), events.append)
    adapter._consume({"type": 1, "target": "feed", "arguments": ["TimingData", {"Lines": {"7": {"NumberOfLaps": 3}}}, timestamp()]}, events.append)
    assert adapter.status == "RECEIVING DATA"
    assert adapter.usable_messages == 1
    assert any(e.kind == "driver" and e.data.get("lap") == 3 for e in events)
    adapter._last_usable = adapter.clock - 2
    adapter.check_freshness(events.append)
    assert adapter.status == "STALE"


def test_delayed_or_untimestamped_timing_does_not_verify():
    adapter = LiveAdapter()
    events = []
    adapter._consume(snapshot(), events.append)
    for stamp in (None, "2020-01-01T00:00:00Z"):
        adapter._consume({"type": 1, "target": "feed", "arguments": ["TimingData", {"Lines": {"7": {"Position": "1"}}}, stamp]}, events.append)
    assert adapter.usable_messages == 0


def test_access_denial_stops_without_retries_or_auth(monkeypatch):
    import requests
    class Response:
        status_code = 403
    calls = []
    def post(self, url, **kwargs):
        calls.append((url, kwargs))
        return Response()
    monkeypatch.setattr(requests.Session, "post", post)
    adapter = LiveAdapter(attempts=3)
    events = []
    adapter.run(events.append, StopEvent())
    assert adapter.status == "ACCESS UNAVAILABLE"
    assert len(calls) == 1
    assert "timeout" in calls[0][1]
    assert not any("auth" in key for key in calls[0][1])


def test_pre_cancelled_connection_never_network(monkeypatch):
    import requests
    monkeypatch.setattr(requests.Session, "post", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Network")))
    stop = StopEvent(); stop.set()
    adapter = LiveAdapter()
    adapter.run(lambda event: None, stop)
    assert adapter.status == "DISCONNECTED"


def test_rollover_clears_session_and_same_session_reconnect_does_not():
    adapter = LiveAdapter()
    events = []
    first = snapshot(); first["result"]["SessionInfo"]["Key"] = 11
    adapter._consume(first, events.append)
    adapter._consume(first, events.append)
    assert not any(e.data.get("reset") for e in events)
    other = snapshot(); other["result"]["SessionInfo"]["Key"] = 12
    adapter._consume(other, events.append)
    assert sum(bool(e.data.get("reset")) for e in events) == 1
    assert adapter.status == "WAITING FOR SESSION"


def test_prolonged_stale_feed_requests_reconnection():
    import pytest
    adapter = LiveAdapter(stale_after=1, disconnect_after=3)
    adapter._last_usable = adapter.clock - 5
    with pytest.raises(ConnectionError, match="No usable timing"):
        adapter.check_freshness(lambda event: None)


def test_red_flag_stopped_session_still_consumes_track_status():
    adapter = LiveAdapter()
    events = []
    adapter._consume(snapshot(), events.append)
    adapter._consume({"type": 1, "target": "feed", "arguments": ["TimingData", {"Lines": {"7": {"NumberOfLaps": 3}}}, timestamp()]}, events.append)
    adapter._consume({"type": 1, "target": "feed", "arguments": ["SessionStatus", {"Status": "Aborted"}, timestamp()]}, events.append)
    adapter._consume({"type": 1, "target": "feed", "arguments": ["TrackStatus", {"Status": "5"}, timestamp()]}, events.append)
    assert any(e.kind == "track" and e.data["status"] == "RED" for e in events)
