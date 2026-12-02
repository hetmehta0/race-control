"""Free archived timing and cached schedule adapter.

Replay uses original archived message timestamps, not completed lap rows. Data
remain local; importing this module and listing local caches never downloads.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from config import CACHE_DIR, LAPS_DIR
from src.ingest.identity import is_cancelled_event, venue_identity
from .position import CircuitGeometry
from .replay import ReplaySession
from .state import Event

TOPICS = ("DriverList", "TimingData", "TimingAppData", "TrackStatus", "WeatherData",
          "SessionStatus", "SessionInfo", "LapCount", "RaceControlMessages")
TRACK_CODES = {"1": "GREEN", "2": "YELLOW", "4": "SC", "5": "RED", "6": "VSC", "7": "VSC"}


class DataUnavailable(RuntimeError):
    """Expected missing cache or free-source availability error."""


def seconds(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        if isinstance(value, (int, float)):
            return float(value)
        parts = str(value).lstrip("+").split(":")
        return sum(float(p) * 60 ** i for i, p in enumerate(reversed(parts)))
    except (ValueError, TypeError):
        return None


def _integer(value: Any) -> int | None:
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _schedule_timestamp(value: str, offset: str | None) -> str:
    """Keep local schedule times tied to the source's explicit UTC offset."""
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if stamp.tzinfo is None and offset:
            stamp = datetime.fromisoformat(value + offset)
        return stamp.isoformat()
    except (TypeError, ValueError):
        return value  # Unknown timezone remains unknown; model fitting refuses it.


def _items(value):
    return value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else []


def parse_stream(text: str) -> list[tuple[float, dict]]:
    """Parse the source's HH:MM:SS.mmm JSON-stream without looking ahead."""
    rows = []
    for line in text.lstrip("\ufeff").splitlines():
        match = re.match(r"^(\d+:\d+:\d+(?:\.\d+)?)(\{.*)$", line)
        if match:
            try:
                rows.append((seconds(match[1]), json.loads(match[2])))
            except (ValueError, TypeError):
                continue
    return rows


class TimingNormalizer:
    """Partial feed messages -> shared state; mini-sector status is ignored.

    Sector values are shown as times only unless a prior-session measured sector
    fraction is supplied. Feed receipt timestamps are approximate checkpoints,
    never GPS. Reconnect snapshots deliberately do not invent crossing times.
    """
    def __init__(self, source: str = "F1 archived timing", sector_fractions=None):
        self.source = source
        self.sector_fractions = sector_fractions
        self.laps: dict[str, int] = {}
        self.last_times: dict[tuple, float] = {}
        self.stints: dict[str, int] = {}

    def normalize(self, topic: str, payload: dict, event_time: float,
                  received_at: float | None = None, snapshot: bool = False) -> list[Event]:
        if not isinstance(payload, dict):
            return []
        result: list[Event] = []
        def emit(kind, data, driver=None):
            if data:
                signature = json.dumps([topic, event_time, driver, data], sort_keys=True)
                key = hashlib.sha256(signature.encode()).hexdigest()[:24]
                result.append(Event(key, event_time, kind, driver, data, self.source, received_at))
        if topic == "DriverList":
            for driver, row in payload.items():
                if not isinstance(row, dict):
                    continue
                data = {target: row[key] for key, target in
                        (("Tla", "abbreviation"), ("FullName", "name"), ("TeamName", "team")) if key in row}
                if "name" not in data and row.get("LastName"):
                    data["name"] = (row.get("FirstName", "") + " " + row["LastName"]).strip()
                emit("driver", data, str(driver))
        elif topic == "TimingData":
            for driver, row in _items(payload.get("Lines", {})):
                if not isinstance(row, dict):
                    continue
                driver = str(driver)
                data = {}
                for key, target in (("Position", "position"), ("NumberOfPitStops", "stops")):
                    if key in row and (value := _integer(row[key])) is not None:
                        data[target] = value
                for key, target in (("InPit", "in_pit"), ("Retired", "retired")):
                    if key in row and isinstance(row[key], bool):
                        data[target] = row[key]
                if snapshot and "in_pit" in data:
                    data.update(pit_entry_time=None, pit_duration=None)
                for key, target in (("GapToLeader", "gap"), ("IntervalToPositionAhead", "interval")):
                    if key not in row:
                        continue
                    value = row[key]
                    if isinstance(value, dict):
                        value = value.get("Value")
                    if value is not None:
                        data[target] = seconds(value) if seconds(value) is not None else str(value) or None
                        if target == "gap":
                            match = re.search(r"\+?(\d+)\s*Laps?", str(value), re.I)
                            if match:
                                data["lapped"] = int(match[1])
                            elif seconds(value) is not None:
                                data["lapped"] = 0
                lap = _integer(row.get("NumberOfLaps"))
                if lap is not None and lap >= 0:
                    data["lap"] = lap
                    if event_time >= self.last_times.get((driver, "lap"), float("-inf")) and lap >= self.laps.get(driver, -1):
                        if not snapshot and lap > self.laps.get(driver, -1):
                            data.update(checkpoint_time=event_time, checkpoint_progress=0.0, checkpoint_lap=lap)
                        self.laps[driver] = lap
                        self.last_times[(driver, "lap")] = event_time
                if isinstance(row.get("LastLapTime"), dict):
                    value = seconds(row["LastLapTime"].get("Value"))
                    if value and value > 0:
                        data["last_lap"] = value
                sectors = {}
                for sector, details in _items(row.get("Sectors", {})):
                    if not isinstance(details, dict):
                        continue
                    index = _integer(sector)
                    value = seconds(details.get("Value"))
                    if index is not None and value is not None and value > 0:
                        sectors[index + 1] = value
                        if self.sector_fractions and index < 2 and not snapshot and "checkpoint_time" not in data:
                            data.update(checkpoint_time=event_time, checkpoint_progress=self.sector_fractions[index + 1],
                                        checkpoint_lap=self.laps.get(driver, 0))
                if sectors:
                    data["sector_times"] = sectors
                emit("driver", data, driver)
        elif topic == "TimingAppData":
            for driver, row in _items(payload.get("Lines", {})):
                driver = str(driver)
                if not isinstance(row, dict):
                    continue
                for stint_key, stint in _items(row.get("Stints", {})):
                    number = _integer(stint_key)
                    if number is None or not isinstance(stint, dict):
                        continue
                    if number < self.stints.get(driver, -1):
                        continue  # late corrections to an old stint cannot change current tyres
                    if event_time < self.last_times.get((driver, "stint"), float("-inf")):
                        continue
                    self.stints[driver] = number
                    self.last_times[(driver, "stint")] = event_time
                    data = {"stint": number + 1}
                    if "Compound" in stint:
                        data["compound"] = stint["Compound"] or None
                    if "TotalLaps" in stint:
                        data["tyre_age"] = _integer(stint["TotalLaps"])
                    emit("driver", data, driver)
        elif topic == "TrackStatus":
            status = TRACK_CODES.get(str(payload.get("Status")))
            if status:
                emit("track", {"status": status})
        elif topic == "WeatherData":
            weather = {}
            for key, target in (("AirTemp", "air_temp"), ("TrackTemp", "track_temp"), ("Humidity", "humidity"),
                                ("Rainfall", "rainfall"), ("WindSpeed", "wind_speed"),
                                ("WindDirection", "wind_direction"), ("Pressure", "pressure")):
                if key in payload:
                    value = payload[key]
                    weather[target] = str(value).lower() in {"1", "true"} if key == "Rainfall" else seconds(value)
            emit("weather", weather)
        elif topic == "LapCount":
            value = _integer(payload.get("TotalLaps"))
            if value and value > 0:
                emit("session", {"total_laps": value})
        elif topic == "SessionInfo":
            meeting = payload.get("Meeting", {})
            name = meeting.get("Name")
            if name:
                emit("session", {"session_name": name + " / " + payload.get("Name", "Session")})
        elif topic == "SessionStatus":
            status = payload.get("Status")
            if status in {"Finished", "Finalised", "Ends"}:
                emit("session", {"finished": True})
            elif status in {"Started", "Resumed"}:
                emit("session", {"finished": False})
            if status:
                emit("message", {"text": "SESSION: " + str(status)})
        elif topic == "RaceControlMessages":
            for _, row in _items(payload.get("Messages", {})):
                if isinstance(row, dict) and row.get("Message"):
                    emit("message", {"text": row["Message"]})
        return result


class RaceRepository:
    def __init__(self, cache_dir: Path | str = CACHE_DIR, laps_dir: Path | str | None = None):
        self.cache_dir = Path(cache_dir)
        self.root = self.cache_dir / "race_control"
        # Normalised lap cache from `run_pipeline.py ingest-laps`. A custom cache
        # directory (tests, other workspaces) never reads the project's laps.
        default_laps = LAPS_DIR if self.cache_dir == Path(CACHE_DIR) else self.cache_dir / "laps"
        self.laps_dir = Path(laps_dir) if laps_dir is not None else default_laps

    def _http(self):
        import requests_cache
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return requests_cache.CachedSession(str(self.cache_dir / "fastf1_http_cache"))

    def _get(self, url: str, download: bool = False) -> str:
        with self._http() as client:
            try:
                if not download:
                    import requests
                    response = client.cache.get_response(client.cache.create_key(requests.Request("GET", url).prepare()))
                    if response is None:
                        raise DataUnavailable("Not cached. Use Download explicitly while online.")
                else:
                    response = client.get(url, refresh=True, timeout=(5, 15))
                if response.status_code != 200:
                    raise DataUnavailable(f"{'Source unavailable' if download else 'Not cached'}: {response.status_code}. Use Download explicitly while online.")
                return response.text
            except DataUnavailable:
                raise
            except Exception as exc:
                raise DataUnavailable(f"Free timing source unavailable: {type(exc).__name__}") from exc

    def seasons(self) -> list[int]:
        """Discover cached schedules without assuming a season or grid size."""
        years = set()
        if (self.cache_dir / "fastf1_http_cache.sqlite").exists():
            with self._http() as client:
                for url in client.cache.urls():
                    match = re.search(r"schedule_(\d{4})\.json", url)
                    if match:
                        years.add(int(match[1]))
        for path in self.root.glob("schedule_*.json"):
            years.add(int(path.stem.split("_")[-1]))
        return sorted(years, reverse=True)

    def schedules(self, season: int, refresh: bool = False) -> list[dict]:
        if not 1950 <= int(season) <= datetime.now().year + 1:
            raise DataUnavailable("Enter a season from 1950 through next year.")
        path = self.root / f"schedule_{season}.json"
        cached = None
        if path.exists() and not refresh:
            cached = json.loads(path.read_text())
            if all(row.get("schedule_schema") == 3 for row in cached):
                return self._schedule_details(cached)
        try:
            # Old normalized schedules dropped timezone offsets. Re-read their
            # original cached response offline; migration never enables network.
            raw = json.loads(self._get(f"https://raw.githubusercontent.com/theOehrly/f1schedule/master/schedule_{season}.json", refresh))
        except DataUnavailable:
            if cached is not None:
                return self._schedule_details(cached)
            raise
        rows = []
        for key, round_num in raw.get("round_number", {}).items():
            if int(round_num) < 1:
                continue
            event_format = raw.get("event_format", {}).get(key)
            event_status = raw.get("event_status", {}).get(key)
            if is_cancelled_event({"EventFormat": event_format, "EventStatus": event_status}):
                continue
            if event_format and event_format not in {"conventional", "sprint", "sprint_shootout", "sprint_qualifying"}:
                continue
            offset = raw.get("gmt_offset", {}).get(key)
            row = {"season": int(season), "round_number": int(round_num), "schedule_schema": 3,
                   "name": raw["event_name"][key], "location": raw["location"][key],
                   "date": _schedule_timestamp(raw["event_date"][key], offset),
                   "gmt_offset": offset, "total_laps": None,
                   "country": raw.get("country", {}).get(key),
                   **venue_identity(raw["location"][key], raw.get("country", {}).get(key))}
            for i in range(1, 6):
                name = raw.get(f"session{i}", {}).get(key)
                date = raw.get(f"session{i}_date", {}).get(key)
                if name and date:
                    row[name.lower().replace(" ", "_") + "_date"] = _schedule_timestamp(date, offset)
            rows.append(row)
        self.root.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, indent=2))
        return self._schedule_details(rows)

    def _schedule_details(self, rows):
        known = {(r["season"], r["round_number"]): r for r in self.cached_sessions()}
        for row in rows:
            if row.get("location"):
                row.update(venue_identity(row["location"], row.get("country"), row.get("circuit_name")))
            cached = known.get((row["season"], row["round_number"]))
            if cached:
                row["total_laps"] = cached["total_laps"]
                row["cached"] = True
        return rows

    def _race(self, season: int, round_number: int, download: bool = False) -> dict:
        matches = [r for r in self.schedules(season, refresh=download) if r["round_number"] == round_number]
        if not matches:
            raise DataUnavailable(f"Round {round_number} is not in the {season} schedule.")
        return matches[0]

    @staticmethod
    def _base(race: dict, session="Race") -> str:
        date = str(race.get(session.lower().replace(" ", "_") + "_date", race["date"]))[:10]
        event_date = str(race["date"])[:10]
        return f"https://livetiming.formula1.com/static/{race['season']}/{event_date}_{race['name'].replace(' ', '_')}/{date}_{session.replace(' ', '_')}/"

    def _aux_cache_path(self, kind: str, season: int, round_number: int, race=None) -> Path:
        race = race or self._race(season, round_number)
        # A round can be reassigned after cancellations. Auxiliary data must
        # follow the actual event, not just the old ordinal in the calendar.
        identity = json.dumps([str(race["date"])[:10], race["name"], race.get("location")])
        suffix = hashlib.sha256(identity.encode()).hexdigest()[:12]
        return self.root / f"{kind}_{season}_{round_number}_{suffix}.json"

    def entries(self, season: int, round_number: int, refresh: bool = False) -> list[dict]:
        race = self._race(season, round_number)
        path = self._aux_cache_path("entries", season, round_number, race)
        if path.exists() and not refresh:
            return json.loads(path.read_text())
        # Entry identities are known before the race. Never read finishing results.
        payload = {}
        for session in ("Qualifying", "Race"):
            try:
                rows = parse_stream(self._get(self._base(race, session) + "DriverList.jsonStream", refresh))
                cutoff = float("inf")
                if session == "Race":
                    statuses = parse_stream(self._get(self._base(race) + "SessionStatus.jsonStream", refresh))
                    cutoff = min((t for t, value in statuses if value.get("Status") == "Started"), default=0.0)
                for t, value in rows:
                    if t > cutoff:
                        continue
                    for driver, data in value.items():
                        if isinstance(data, dict):
                            payload.setdefault(driver, {}).update(data)
                if payload:
                    break
            except DataUnavailable:
                continue
        if not payload:
            raise DataUnavailable("Driver entries are not cached. Download the selected session while online.")
        result = [{"driver_id": str(number), "abbreviation": row.get("Tla", str(number)),
                   "name": row.get("FullName", row.get("BroadcastName", str(number))),
                   "team": row.get("TeamName", "Unknown")} for number, row in payload.items()]
        self.root.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2))
        return result

    def cached_sessions(self) -> list[dict]:
        result = []
        for path in sorted(self.root.glob("replay_*.json.gz")):
            with gzip.open(path, "rt") as fh:
                record = json.load(fh)
            result.append({"season": record["season"], "round_number": record["round_number"],
                           "name": record["name"], "total_laps": record["total_laps"]})
        return result

    def load_replay(self, season: int, round_number: int, download: bool = False) -> ReplaySession:
        race = self._race(season, round_number, download)
        path = self.root / f"replay_{season}_{round_number}.json.gz"
        if path.exists():
            with gzip.open(path, "rt") as fh:
                record = json.load(fh)
            metadata = record.get("metadata", {})
            cached_date = str(metadata.get("race_date", ""))[:10]
            cached_venue = metadata.get("circuit_key")
            if cached_date != str(race["date"])[:10] or record.get("name") != race["name"] or (cached_venue and cached_venue != race.get("circuit_key")):
                raise DataUnavailable("Cached replay belongs to a different event date or venue than this calendar round. Saved file retained; choose the correct event or refresh source data.")
            if metadata.get("cache_schema") == 2:
                geometry = CircuitGeometry(**record.pop("geometry")) if record.get("geometry") else None
                record.pop("geometry", None)
                return ReplaySession(events=[Event(**v) for v in record.pop("events")], geometry=geometry, **record)
        streams = {}
        for topic in TOPICS:
            try:
                streams[topic] = parse_stream(self._get(self._base(race) + topic + ".jsonStream", download))
            except DataUnavailable:
                if topic == "TimingData":
                    raise
        if not streams.get("TimingData"):
            raise DataUnavailable("No usable archived timing rows for this session.")
        starts = [t for t, row in streams.get("SessionStatus", []) if row.get("Status") == "Started"]
        if not starts:
            raise DataUnavailable("Race-start timestamp unavailable; replay clock cannot be established safely.")
        origin = min(starts)
        geometry = self.prepare_geometry(season, round_number)
        normalizer = TimingNormalizer(sector_fractions=geometry.sector_fractions if geometry else None)
        events = []
        for t, topic, payload in sorted(((t, topic, payload) for topic, rows in streams.items() for t, payload in rows), key=lambda item: (item[0], item[1])):
            events.extend(normalizer.normalize(topic, payload, t - origin))
        total_laps = next((int(row["TotalLaps"]) for t, row in streams.get("LapCount", []) if t <= origin and row.get("TotalLaps")), None)
        metadata = {"cache_schema": 2, "source": "F1 public archived timing via existing FastF1 HTTP cache",
                    "event_name": race["name"], "race_date": race["date"],
                    **venue_identity(race.get("location"), race.get("country"), race.get("circuit_name")),
                    "timestamp_note": "Original archive feed timestamps relative to first Started message; receipt times unavailable. Lap/sector crossings approximate message timestamps. No completed lap row lookahead.",
                    "geometry_note": geometry.label if geometry else "No prior-session centreline cached; schematic progress view.",
                    "synthetic": False, "pre_race_observations": self.practice_observations(season, round_number)}
        result = ReplaySession(race["name"], season, round_number, events, total_laps, geometry, metadata)
        self.root.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt") as fh:
            record = asdict(result)
            if record.get("geometry"):
                record["geometry"] = {k: v for k, v in record["geometry"].items() if not k.startswith("_")}
            json.dump(record, fh, separators=(",", ":"))
        return result

    def _geometry(self, season, round_number):
        path = self._aux_cache_path("geometry", season, round_number)
        return CircuitGeometry(**json.loads(path.read_text())) if path.exists() else None

    def practice_observations(self, season: int, round_number: int) -> list[dict]:
        """Cached pre-race running only; qualifying is explicitly labelled.

        Availability uses scheduled session start plus its entire stream
        duration and fifteen minutes. This deliberately includes the pre-session
        stream offset. No race lap is admitted to pre-race model fitting.
        """
        race = self._race(season, round_number)
        from src.ingest.laps import practice_observations_from_cache
        try:
            cached = practice_observations_from_cache(season, round_number, root=self.laps_dir,
                                                      race_start=race.get("race_date"))
        except ValueError:
            cached = []  # Stale or mismatched lap cache: fall back, never guess.
        if cached:
            return cached
        path = self._aux_cache_path("practice", season, round_number, race)
        if path.exists():
            return json.loads(path.read_text())
        observations = []
        for name, code in (("Practice 2", "FP2"), ("Practice 1", "FP1"), ("Practice 3", "FP3"), ("Qualifying", "Q")):
            try:
                self._get(self._base(race, name) + "TimingData.jsonStream")
            except DataUnavailable:
                continue
            try:
                session = self._load_fastf1_cached(season, round_number, code, telemetry=False)
                end = session.session_status["Time"].max()
                import pandas as pd
                stamp = pd.Timestamp(session.date) + end
                if stamp.tzinfo is None:
                    stamp = stamp.tz_localize("UTC")
                available_at = stamp.timestamp() + 900
                for _, lap in session.laps.iterrows():
                    def finite_number(value):
                        import pandas as pd
                        return float(value) if value is not None and pd.notna(value) else None
                    lap_seconds = seconds(lap.get("LapTime").total_seconds()) if hasattr(lap.get("LapTime"), "total_seconds") else None
                    if lap_seconds is None or not 30 < lap_seconds < 500:
                        continue
                    import pandas as pd
                    in_lap, out_lap = pd.notna(lap.get("PitInTime")), pd.notna(lap.get("PitOutTime"))
                    observations.append({"available_at": available_at, "driver_id": str(lap.get("DriverNumber")),
                                         "lap_seconds": lap_seconds, "compound": str(lap.get("Compound", "UNKNOWN")),
                                         "tyre_age": finite_number(lap.get("TyreLife")), "lap_number": finite_number(lap.get("LapNumber")),
                                         "track_status": "GREEN" if str(lap.get("TrackStatus")) == "1" else "NEUTRALISED",
                                         "pit": bool(in_lap or out_lap), "in_lap": bool(in_lap), "out_lap": bool(out_lap),
                                         "is_accurate": bool(lap.get("IsAccurate", False)), "session": code,
                                         "source": f"FastF1 cached {season} round {round_number} {code}; conservative scheduled-start + stream-duration cutoff"})
                if observations:
                    break
            except Exception:
                continue  # Offline cache can be partial; assumptions remain visible.
        if observations:
            self.root.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(observations, allow_nan=False))
        return observations

    def _load_fastf1_cached(self, season, round_number, session_code, telemetry=False):
        # Existing loader controls cache setup. The global FastF1 offline setting
        # is restored even on parse failures. Caller is a UI background worker.
        import fastf1
        from src.ingest.fastf1_loader import enable_cache
        enable_cache(self.cache_dir)
        previous = fastf1.Cache._requests_session_cached.settings.only_if_cached
        fastf1.Cache.offline_mode(True)
        try:
            session = fastf1.get_session(season, round_number, session_code)
            session.load(telemetry=telemetry, messages=False)
            return session
        finally:
            fastf1.Cache.offline_mode(previous)

    def prepare_geometry(self, season: int, round_number: int) -> CircuitGeometry | None:
        """Build a small centreline/profile from a cached qualifying lap only."""
        existing = self._geometry(season, round_number)
        if existing:
            return existing
        race = self._race(season, round_number)
        try:
            self._get(self._base(race, "Qualifying") + "Position.z.jsonStream")
            session = self._load_fastf1_cached(season, round_number, "Q", telemetry=True)
            lap = session.laps.pick_fastest()
            telemetry = lap.get_telemetry().dropna(subset=["X", "Y", "Time", "Distance"])
            import numpy as np
            times = telemetry["Time"].dt.total_seconds().to_numpy()
            distances = telemetry["Distance"].to_numpy()
            if len(times) < 20 or times[-1] <= times[0] or distances[-1] <= distances[0]:
                return None
            times = (times - times[0]) / (times[-1] - times[0])
            distances = (distances - distances[0]) / (distances[-1] - distances[0])
            indices = np.unique(np.linspace(0, len(times) - 1, 300).astype(int))
            points = [(float(telemetry.iloc[i]["X"]), float(telemetry.iloc[i]["Y"])) for i in indices]
            profile = [(0.0, 0.0)]
            for t, d in zip(times, distances):
                if t > profile[-1][0] + .012 and d > profile[-1][1] and t < 1 and d < 1:
                    profile.append((float(t), float(d)))
            profile.append((1.0, 1.0))
            duration = lap["LapTime"].total_seconds()
            s1 = lap["Sector1Time"].total_seconds() / duration
            s2 = s1 + lap["Sector2Time"].total_seconds() / duration
            fractions = (0.0, float(np.interp(s1, times, distances)), float(np.interp(s2, times, distances)), 1.0)
            geometry = CircuitGeometry(points, fractions, profile,
                                       f"{race['name']} / cached {season} qualifying centreline; approximate timing profile")
            record = {k: v for k, v in asdict(geometry).items() if not k.startswith("_")}
            self.root.mkdir(parents=True, exist_ok=True)
            self._aux_cache_path("geometry", season, round_number, race).write_text(json.dumps(record))
            return geometry
        except Exception:
            return None
