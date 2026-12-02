"""Anonymous, timing-only SignalR Core adapter with bounded reconnects.

Uses the current endpoint used by FastF1, Microsoft hub protocol framing, and
verified TLS. No authentication token, subscription, telemetry or GPS needed.
Access is source-dependent. A retained snapshot is NOT a verified live stream.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import ssl
from threading import Event as StopEvent
import time
from typing import Callable
from urllib.parse import quote

from .data import TimingNormalizer, TOPICS
from .state import Event

NEGOTIATE_URL = "https://livetiming.formula1.com/signalrcore/negotiate"
SOCKET_URL = "wss://livetiming.formula1.com/signalrcore"


class AccessUnavailable(RuntimeError):
    pass


def utc_seconds(value) -> float | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError):
        return None


def usable_timing(events: list[Event]) -> bool:
    return any(e.kind == "driver" and any(key in e.data for key in
               ("position", "lap", "last_lap", "sector_times", "gap", "in_pit")) for e in events)


class LiveAdapter:
    """Call ``run(on_event, stop)`` in a worker; callbacks carry shared Events.

    Every reconnect requests a fresh full subscription snapshot. Snapshots are
    withheld until a subsequent timely TimingData message proves active flow.
    At most three connection attempts occur per run; the UI may explicitly retry.
    The source session identity, rather than a user-selected race, is displayed.
    """
    def __init__(self, *, attempts: int = 3, connect_timeout: float = 6,
                 stale_after: float = 30, disconnect_after: float = 90,
                 max_duration: float | None = None):
        self.attempts = max(1, min(3, attempts))
        self.connect_timeout = max(1, min(15, connect_timeout))
        self.stale_after = stale_after
        self.disconnect_after = disconnect_after
        self.max_duration = max_duration
        self.status = "DISCONNECTED"
        self.detail = "Not connected"
        self.usable_messages = 0
        self.snapshot_drivers = 0
        self._start = time.monotonic()
        self._wall_start = time.time()
        self._status_serial = 0
        self._normalizer = TimingNormalizer("F1 anonymous timing")
        self._snapshot = {}
        self._active = False
        self._verified = False
        self._last_usable = None
        self._session_key = None

    @property
    def clock(self) -> float:
        return time.monotonic() - self._start

    def _status(self, callback, status, detail):
        self.status, self.detail = status, detail
        self._status_serial += 1
        callback(Event(f"live-status-{self._status_serial}", self.clock, "feed",
                       data={"status": status, "text": detail}, source="F1 anonymous timing"))

    def _message(self, callback, detail):
        self._status_serial += 1
        callback(Event(f"live-message-{self._status_serial}", self.clock, "message",
                       data={"text": detail}, source="F1 anonymous timing"))

    def _session_identity(self, info: dict, callback, event_time=None):
        key = info.get("Key") or info.get("Path")
        if key is None:
            return
        if self._session_key is not None and key != self._session_key:
            self._status_serial += 1
            callback(Event(f"live-reset-{self._status_serial}", self.clock if event_time is None else event_time, "session",
                           data={"reset": True}, source="F1 anonymous timing"))
            self._normalizer = TimingNormalizer("F1 anonymous timing")
            self._snapshot = {}
            self._verified = False
            self._active = False
            self._last_usable = None
            self._status(callback, "WAITING FOR SESSION", "New source session; race state reset, awaiting fresh timing.")
        self._session_key = key

    def _consume(self, payload: dict, callback: Callable[[Event], None]):
        """Parse protocol messages; separate metadata/snapshot from active flow."""
        now = self.clock
        if payload.get("error"):
            raise AccessUnavailable("Source rejected anonymous subscription: " + str(payload["error"])[:160])
        if payload.get("type") == 3:
            snapshot = payload.get("result", {})
            if not isinstance(snapshot, dict):
                return
            self._session_identity(snapshot.get("SessionInfo", {}), callback)
            self._snapshot = snapshot
            self.snapshot_drivers = len(snapshot.get("TimingData", {}).get("Lines", {}))
            status = snapshot.get("SessionStatus", {}).get("Status")
            info = snapshot.get("SessionInfo", {})
            status = status or info.get("SessionStatus")
            heartbeat = utc_seconds(snapshot.get("Heartbeat", {}).get("Utc"))
            recent = heartbeat is not None and abs(time.time() - heartbeat) < self.stale_after
            self._active = status in {"Started", "Resumed", "Aborted"} and recent
            for event in self._normalizer.normalize("SessionInfo", info, now, now, snapshot=True):
                callback(event)
            self._status(callback, "WAITING FOR SESSION",
                         f"Anonymous snapshot received ({self.snapshot_drivers} drivers, status {status or 'unknown'}); waiting for fresh timing updates.")
            return
        if payload.get("type") == 7:
            raise ConnectionError(str(payload.get("error", "Source closed the connection")))
        if payload.get("type") != 1 or str(payload.get("target", "")).lower() != "feed":
            return
        args = payload.get("arguments", [])
        if len(args) < 2 or not isinstance(args[0], str):
            return
        topic, data = args[:2]
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except ValueError:
                return
        if not isinstance(data, dict):
            return
        stamp = utc_seconds(args[2]) if len(args) > 2 else None
        # No reliable timestamp -> cannot establish fresh live timing.
        if stamp is None or abs(time.time() - stamp) > self.stale_after:
            return
        event_time = stamp - self._wall_start
        if topic == "SessionInfo":
            self._session_identity(data, callback, event_time)
        if topic == "SessionStatus":
            status = data.get("Status")
            if status in {"Started", "Resumed", "Aborted"}:
                # Aborted is a stopped session, commonly a red flag. Keep
                # receiving timing/control updates; TrackStatus owns RED.
                self._active = True
            elif status in {"Finished", "Finalised", "Ends", "Inactive"}:
                self._active = False
                self._verified = False
                self._status(callback, "WAITING FOR SESSION", f"Source session {status}; timing is not live.")
        events = self._normalizer.normalize(topic, data, event_time, now)
        if topic == "TimingData" and self._active and usable_timing(events):
            if not self._verified:
                # Refresh known values from a current-session snapshot but NEVER
                # manufacture crossing timestamps from it. Subsequent timing
                # values overwrite the snapshot through field timestamps.
                for name in TOPICS:
                    if name in self._snapshot and name not in {"SessionStatus", "RaceControlMessages"}:
                        for event in self._normalizer.normalize(name, self._snapshot[name], event_time - 0.001, now, snapshot=True):
                            callback(event)
                self._verified = True
            self.usable_messages += 1
            self._last_usable = now
            for event in events:
                callback(event)
            if self.status != "RECEIVING DATA":
                self._status(callback, "RECEIVING DATA", "Fresh anonymous timing messages received; positions are timing estimates.")
        elif self._verified or topic in {"SessionInfo", "SessionStatus", "RaceControlMessages"}:
            for event in events:
                callback(event)

    def check_freshness(self, callback):
        if self._last_usable is None:
            return
        age = self.clock - self._last_usable
        if age > self.disconnect_after:
            raise ConnectionError("No usable timing before disconnect timeout")
        if age > self.stale_after and self.status != "STALE":
            self._status(callback, "STALE", "No fresh usable timing; strategy and map estimates are stale.")

    def run(self, on_event: Callable[[Event], None], stop: StopEvent) -> None:
        import requests
        from websockets.exceptions import InvalidStatus
        from websockets.sync.client import connect
        self._start, self._wall_start = time.monotonic(), time.time()
        self._last_usable = None
        for attempt in range(self.attempts):
            if stop.is_set():
                break
            self._status(on_event, "CONNECTING", f"Anonymous timing connection {attempt + 1}/{self.attempts}")
            self._verified = False
            self._active = False
            self._snapshot = {}
            self._normalizer = TimingNormalizer("F1 anonymous timing")
            self._last_usable = None
            try:
                with requests.Session() as http:
                    response = http.post(NEGOTIATE_URL, timeout=(self.connect_timeout, self.connect_timeout))
                    if response.status_code in {401, 403}:
                        raise AccessUnavailable(f"Anonymous source denied access (HTTP {response.status_code}).")
                    if response.status_code == 429:
                        raise AccessUnavailable("Source rate limit reached; reconnect stopped. Retry later.")
                    response.raise_for_status()
                    negotiation = response.json()
                    if negotiation.get("error"):
                        raise AccessUnavailable(str(negotiation["error"]))
                    token = negotiation.get("connectionToken", negotiation.get("connectionId"))
                    if not token:
                        raise ConnectionError("Source returned no connection identifier")
                    headers = {"Cookie": "; ".join(f"{k}={v}" for k, v in http.cookies.items())}
                    with connect(SOCKET_URL + "?id=" + quote(token), additional_headers=headers,
                                 ssl=ssl.create_default_context(cafile=requests.certs.where()),
                                 open_timeout=self.connect_timeout, close_timeout=1, ping_interval=15,
                                 ping_timeout=10, max_size=4 * 1024 * 1024, max_queue=16) as socket:
                        socket.send(json.dumps({"protocol": "json", "version": 1}) + "\x1e")
                        handshake = socket.recv(timeout=self.connect_timeout)
                        for part in handshake.split("\x1e"):
                            if part and json.loads(part).get("error"):
                                raise AccessUnavailable("Anonymous protocol handshake rejected")
                        socket.send(json.dumps({"type": 1, "invocationId": "1", "target": "Subscribe",
                                                "arguments": [list(TOPICS) + ["Heartbeat"]]}) + "\x1e")
                        self._status(on_event, "WAITING FOR SESSION", "Connected; waiting for usable timing, not just a handshake.")
                        ping_at = self.clock
                        while not stop.is_set():
                            if self.max_duration is not None and self.clock >= self.max_duration:
                                return
                            try:
                                raw = socket.recv(timeout=1)
                                if isinstance(raw, bytes):
                                    raw = raw.decode("utf-8")
                                for part in raw.split("\x1e"):
                                    if part:
                                        self._consume(json.loads(part), on_event)
                            except TimeoutError:
                                pass
                            if self.clock - ping_at >= 10:
                                socket.send('{"type":6}\x1e')
                                ping_at = self.clock
                            self.check_freshness(on_event)
            except AccessUnavailable as exc:
                self._status(on_event, "ACCESS UNAVAILABLE", str(exc))
                return
            except InvalidStatus as exc:
                status = exc.response.status_code
                if status in {401, 403, 429}:
                    self._status(on_event, "ACCESS UNAVAILABLE", f"Anonymous WebSocket access unavailable (HTTP {status}).")
                    return
                self._status(on_event, "DISCONNECTED", f"WebSocket HTTP {status}")
            except Exception as exc:
                self._status(on_event, "DISCONNECTED", f"{type(exc).__name__}: {str(exc)[:160]}")
            if attempt + 1 < self.attempts and not stop.is_set():
                delay = min(15, 2 ** (attempt + 1))
                self._message(on_event, f"Reconnect in {delay}s; resubscribe and wait for fresh timing.")
                stop.wait(delay)
        self._status(on_event, "DISCONNECTED", "Stopped" if stop.is_set() else "Connection attempts exhausted; retry explicitly.")


def probe_live(seconds: float = 12) -> dict:
    """Explicit bounded network diagnostic, never run by offline tests/startup."""
    adapter = LiveAdapter(attempts=1, max_duration=max(1, min(30, seconds)))
    adapter.run(lambda event: None, StopEvent())
    return {"checked_at": datetime.now(timezone.utc).isoformat(), "status": adapter.status,
            "detail": adapter.detail, "snapshot_drivers": adapter.snapshot_drivers,
            "usable_live_messages": adapter.usable_messages,
            "verified_live": adapter.usable_messages > 0}
