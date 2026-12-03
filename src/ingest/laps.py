"""Cached lap-by-lap ingestion for practice and race sessions.

Two cache layers:

1. FastF1's own HTTP cache (``data/cache``) holds the raw API responses.
2. One normalised parquet file per session under ``data/processed/laps`` holds
   the lap table the planner and later tyre models read. Reading it never
   touches the network.

Sources, in order: FastF1's local cache (offline, no requests), then the free
OpenF1 historical API. F1's own static archive now answers 401 to anonymous
requests, so uncached sessions are never requested from it.

Sessions an event never held (FP2/FP3 on sprint weekends) are recorded with a
small ``.unavailable.json`` marker so a resumed backfill does not ask again.
A FastF1 request limit pauses the run; saved sessions are reused on resume.
"""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd
from fastf1.exceptions import RateLimitExceededError

from config import CACHE_DIR, LAPS_DIR
from src.ingest.fastf1_loader import enable_cache, select_races

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
SESSION_CODES = ("FP1", "FP2", "FP3", "SQ", "S", "Q", "R")
DEFAULT_SESSIONS = ("FP1", "FP2", "FP3", "R")
PRACTICE_SESSIONS = ("FP2", "FP1", "FP3")  # planner preference order
# Conservative publication margin after the session's timing stream ends.
AVAILABILITY_MARGIN = pd.Timedelta(minutes=15)

COLUMNS = [
    "schema_version", "season", "round", "session", "event_name", "race_start",
    "driver_number", "abbreviation", "team", "lap_number", "stint", "compound",
    "tyre_age", "fresh_tyre", "lap_seconds", "sector1_seconds", "sector2_seconds",
    "sector3_seconds", "pit_in", "pit_out", "track_status", "is_green",
    "is_accurate", "deleted", "position", "lap_start_utc", "available_at", "source", "clean",
]
OPENF1_URL = "https://api.openf1.org/v1"
OPENF1_NAMES = {"FP1": ("Practice 1",), "FP2": ("Practice 2",), "FP3": ("Practice 3",),
                "Q": ("Qualifying",), "SQ": ("Sprint Qualifying", "Sprint Shootout"),
                "S": ("Sprint",), "R": ("Race",)}


class SessionUnavailable(RuntimeError):
    """The event never held this session, or it has no timing data."""


class SourcePaused(RuntimeError):
    """A source is rate-limiting, timing out or down; the backfill pauses and can resume."""


SourceRateLimited = SourcePaused  # earlier name


def _seconds(series: pd.Series) -> pd.Series:
    if series is None:
        return pd.Series(dtype=float)
    if pd.api.types.is_timedelta64_dtype(series):
        return series.dt.total_seconds()
    return pd.to_numeric(series, errors="coerce")


def _flag(series, index) -> pd.Series:
    if series is None:
        return pd.Series(False, index=index)
    return series.astype("boolean").fillna(False).astype(bool)


def _utc(value) -> pd.Timestamp | None:
    if value is None or pd.isna(value):
        return None
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def normalize_laps(laps: pd.DataFrame, *, season: int, round_num: int, session_code: str,
                   available_at: pd.Timestamp, event_name: str = "", race_start=None,
                   source: str = "fastf1") -> pd.DataFrame:
    """Convert a FastF1 ``Laps`` frame into the cached lap schema."""
    if session_code not in SESSION_CODES:
        raise ValueError(f"Unknown session code {session_code!r}")
    available_at = _utc(available_at)
    if available_at is None:
        raise ValueError("Lap availability time is required")
    laps = pd.DataFrame(laps).reset_index(drop=True)
    index = laps.index
    get = laps.get
    status = get("TrackStatus", pd.Series("", index=index)).fillna("").astype(str)
    lap_seconds = _seconds(get("LapTime"))
    compound = get("Compound", pd.Series(None, index=index)).astype("string").str.upper().fillna("UNKNOWN")
    compound = compound.replace({"": "UNKNOWN", "NAN": "UNKNOWN", "NONE": "UNKNOWN"})
    start = get("LapStartDate")
    lap_start = pd.to_datetime(start, errors="coerce") if start is not None else pd.Series(pd.NaT, index=index)
    if getattr(lap_start.dt, "tz", None) is None:
        lap_start = lap_start.dt.tz_localize("UTC")
    frame = pd.DataFrame({
        "schema_version": SCHEMA_VERSION,
        "season": int(season),
        "round": int(round_num),
        "session": session_code,
        "event_name": str(event_name),
        "race_start": _utc(race_start),
        "driver_number": get("DriverNumber", pd.Series("", index=index)).astype(str),
        "abbreviation": get("Driver", pd.Series("", index=index)).astype(str),
        "team": get("Team", pd.Series("", index=index)).fillna("").astype(str),
        "lap_number": pd.to_numeric(get("LapNumber"), errors="coerce"),
        "stint": pd.to_numeric(get("Stint"), errors="coerce"),
        "compound": compound.astype(str),
        "tyre_age": pd.to_numeric(get("TyreLife"), errors="coerce"),
        "fresh_tyre": _flag(get("FreshTyre"), index),
        "lap_seconds": lap_seconds,
        "sector1_seconds": _seconds(get("Sector1Time")),
        "sector2_seconds": _seconds(get("Sector2Time")),
        "sector3_seconds": _seconds(get("Sector3Time")),
        "pit_in": get("PitInTime", pd.Series(pd.NaT, index=index)).notna(),
        "pit_out": get("PitOutTime", pd.Series(pd.NaT, index=index)).notna(),
        "track_status": status,
        # A lap's status string lists every state seen during it; only "1"s is green.
        "is_green": status.map(lambda value: bool(value) and set(value) == {"1"}),
        "is_accurate": _flag(get("IsAccurate"), index),
        "deleted": _flag(get("Deleted"), index),
        "position": pd.to_numeric(get("Position"), errors="coerce"),
        "lap_start_utc": lap_start,
        "available_at": available_at,
        "source": source,
    }, index=index)
    frame["clean"] = (frame.is_green & frame.is_accurate & ~frame.pit_in & ~frame.pit_out & ~frame.deleted
                      & frame.lap_seconds.between(30, 400) & frame.tyre_age.notna() & frame.compound.ne("UNKNOWN"))
    frame = frame[frame.lap_number.notna()]
    return frame.sort_values(["driver_number", "lap_number"], kind="stable").reset_index(drop=True)[COLUMNS]


def _available_at(session, laps: pd.DataFrame) -> pd.Timestamp:
    """Latest defensible publication time: end of the timing stream plus a margin."""
    candidates = []
    status = getattr(session, "session_status", None)
    end = status["Time"].max() if status is not None and len(status) and "Time" in status else None
    if end is not None and pd.notna(end):
        for name in ("t0_date", "date"):
            try:  # t0_date only exists when telemetry was loaded
                anchor = _utc(getattr(session, name, None))
            except Exception:
                anchor = None
            if anchor is not None:
                candidates.append(anchor + end)
    if "LapStartDate" in laps and "LapTime" in laps:
        finish = pd.to_datetime(laps["LapStartDate"], errors="coerce") + laps["LapTime"]
        if finish.notna().any():
            candidates.append(_utc(finish.max()))
    if not candidates:
        raise SessionUnavailable("Session end time unavailable")
    return max(candidates) + AVAILABILITY_MARGIN


def fastf1_cached_laps(season: int, round_num: int, session_code: str, *,
                       event_name: str = "", race_start=None) -> pd.DataFrame:
    """Laps from FastF1's local cache only. Offline: never sends a request."""
    previous = fastf1.Cache._requests_session_cached.settings.only_if_cached \
        if getattr(fastf1.Cache, "_requests_session_cached", None) is not None else False
    fastf1.Cache.offline_mode(True)
    try:
        try:
            session = fastf1.get_session(season, round_num, session_code)
        except ValueError as exc:  # FastF1: this event has no such session
            raise SessionUnavailable(str(exc)) from exc
        session.load(laps=True, telemetry=False, weather=False, messages=session_code in ("Q", "SQ"))
        try:
            laps = session.laps
        except Exception as exc:  # DataNotLoadedError: not in the local cache
            raise SessionUnavailable(f"Not in FastF1 cache: {type(exc).__name__}") from exc
        if laps is None or len(laps) == 0:
            raise SessionUnavailable("FastF1 cache has no laps")
        frame = pd.DataFrame(laps)
        return normalize_laps(frame, season=season, round_num=round_num, session_code=session_code,
                              available_at=_available_at(session, frame), event_name=event_name,
                              race_start=race_start, source="fastf1-cache")
    except SessionUnavailable:
        raise
    except Exception as exc:  # partial/corrupt offline cache: let the next source try
        raise SessionUnavailable(f"FastF1 cache unusable: {type(exc).__name__}") from exc
    finally:
        fastf1.Cache.offline_mode(previous)


class OpenF1Client:
    """Small OpenF1 reader with its own HTTP cache and polite pacing."""

    def __init__(self, cache_dir: Path | str = CACHE_DIR, http=None, pause: float = 0.4, retries: int = 3):
        if http is None:
            import requests_cache
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            # Completed-session data is kept; the session list refreshes for new events.
            http = requests_cache.CachedSession(str(Path(cache_dir) / "openf1_http_cache"),
                                                expire_after=-1,
                                                urls_expire_after={"*/v1/sessions*": 6 * 3600})
        self.http, self.pause, self.retries = http, pause, retries

    def get(self, endpoint: str, **params) -> list[dict]:
        import requests
        for attempt in range(self.retries + 1):
            backoff = min(5 * 2 ** attempt, 60)
            try:
                response = self.http.get(f"{OPENF1_URL}/{endpoint}", params=params, timeout=(5, 30))
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                if attempt == self.retries:
                    raise SourcePaused(f"OpenF1 /{endpoint} unreachable after {self.retries + 1} tries: "
                                       f"{type(exc).__name__}") from exc
                time.sleep(backoff)
                continue
            if not getattr(response, "from_cache", False):
                time.sleep(self.pause)
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == self.retries:
                    raise SourcePaused(f"OpenF1 /{endpoint} answered {response.status_code} after "
                                       f"{self.retries + 1} tries")
                time.sleep(min(float(response.headers.get("Retry-After", backoff)), 60))
                continue
            if response.status_code in (404, 422):
                return []  # OpenF1's answer for "no data for this filter"
            if response.status_code != 200:
                raise RuntimeError(f"OpenF1 /{endpoint} answered {response.status_code}")
            data = response.json()
            return data if isinstance(data, list) else []
        return []

    def find_session(self, season: int, session_code: str, race_start) -> dict | None:
        start = _utc(race_start)
        names = OPENF1_NAMES[session_code]
        best = None
        for row in self.get("sessions", year=int(season)):
            if row.get("session_name") not in names:
                continue
            when = _utc(row.get("date_start"))
            # Every session of a weekend falls within four days before the race.
            if start is None or when is None or not (start - pd.Timedelta(days=4) <= when <= start + pd.Timedelta(hours=6)):
                continue
            if best is None or abs(when - start) < abs(_utc(best["date_start"]) - start):
                best = row
        return best


def _neutral_windows(messages: list[dict], session_end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """Track-wide neutralisations (SC/VSC/red) and local yellows from race control."""
    windows, open_state, open_at = [], None, None
    for msg in sorted(messages, key=lambda m: str(m.get("date") or "")):
        when = _utc(msg.get("date"))
        if when is None:
            continue
        text = str(msg.get("message") or "").upper()
        flag = str(msg.get("flag") or "").upper()
        category = str(msg.get("category") or "")
        state = None
        if category == "SafetyCar" and "DEPLOYED" in text:
            state = "6" if "VIRTUAL" in text else "4"
        elif flag == "RED":
            state = "5"
        if state:
            if open_state is None:
                open_state, open_at = state, when
            continue
        if open_state and category == "SafetyCar" and ("ENDING" in text or "IN THIS LAP" in text):
            # VSC ends seconds after "ENDING"; the SC pits at the end of "IN THIS LAP".
            windows.append((open_at, when + pd.Timedelta(seconds=15 if open_state == "6" else 120), open_state))
            open_state = None
        elif open_state and (flag in ("GREEN", "CLEAR") and str(msg.get("scope") or "Track") == "Track"):
            windows.append((open_at, when, open_state))
            open_state = None
        elif flag in ("YELLOW", "DOUBLE YELLOW"):
            windows.append((when, when + pd.Timedelta(seconds=60), "2"))
    if open_state:
        windows.append((open_at, session_end, open_state))
    return windows


def openf1_session_laps(season: int, round_num: int, session_code: str, *, event_name: str = "",
                        race_start=None, client: OpenF1Client | None = None) -> pd.DataFrame:
    """Laps for one session from OpenF1, shaped like FastF1's and normalised."""
    client = client or OpenF1Client()
    info = client.find_session(season, session_code, race_start)
    if info is None:
        raise SessionUnavailable(f"OpenF1 lists no {OPENF1_NAMES[session_code][0]} for this event")
    key = info["session_key"]
    laps = client.get("laps", session_key=key)
    if not laps:
        raise SessionUnavailable("OpenF1 has no laps for this session")
    stints = client.get("stints", session_key=key)
    pits = client.get("pit", session_key=key)
    control = client.get("race_control", session_key=key)
    drivers = {str(d.get("driver_number")): d for d in client.get("drivers", session_key=key)}
    end = _utc(info.get("date_end"))
    if end is None:
        raise SessionUnavailable("OpenF1 session has no end time yet")
    windows = _neutral_windows(control, end)
    pit_in = {(str(p.get("driver_number")), p.get("lap_number")) for p in pits}
    deleted = set()
    for msg in control:
        text = str(msg.get("message") or "").upper()
        car, lap = re.search(r"CAR (\d+)", text), re.search(r"\bLAP (\d+)", text)
        if "DELETED" in text and "REINSTATED" not in text and car and lap:
            deleted.add((car[1], int(lap[1])))
    by_driver: dict[str, list[dict]] = {}
    for stint in stints:
        by_driver.setdefault(str(stint.get("driver_number")), []).append(stint)
    rows = []
    for lap in laps:
        number, lap_no = str(lap.get("driver_number")), lap.get("lap_number")
        if lap_no is None:
            continue
        stint = next((s for s in by_driver.get(number, [])
                      if s.get("lap_start") is not None and s.get("lap_end") is not None
                      and s["lap_start"] <= lap_no <= s["lap_end"]), None)
        duration = lap.get("lap_duration")
        sectors = [lap.get(f"duration_sector_{i}") for i in (1, 2, 3)]
        start = _utc(lap.get("date_start"))
        finish = start + pd.Timedelta(seconds=duration) if start is not None and duration else None
        status = "1"
        if start is not None:
            hits = {code for a, b, code in windows if a <= (finish or start) and b >= start}
            status = "".join(sorted(hits)) or "1"
        else:
            status = ""
        is_last_of_stint = stint is not None and lap_no == stint["lap_end"]
        in_lap = (number, lap_no) in pit_in or (session_code not in ("R", "S") and is_last_of_stint)
        age = None if stint is None or stint.get("tyre_age_at_start") is None \
            else stint["tyre_age_at_start"] + (lap_no - stint["lap_start"]) + 1
        rows.append({
            "Driver": drivers.get(number, {}).get("name_acronym", number),
            "DriverNumber": number,
            "Team": drivers.get(number, {}).get("team_name", ""),
            "LapNumber": float(lap_no),
            "Stint": None if stint is None else float(stint.get("stint_number")),
            "Compound": None if stint is None else stint.get("compound"),
            "TyreLife": None if age is None else float(age),
            "FreshTyre": None if stint is None else stint.get("tyre_age_at_start") == 0,
            "LapTime": pd.Timedelta(seconds=duration) if duration else pd.NaT,
            "Sector1Time": pd.Timedelta(seconds=sectors[0]) if sectors[0] else pd.NaT,
            "Sector2Time": pd.Timedelta(seconds=sectors[1]) if sectors[1] else pd.NaT,
            "Sector3Time": pd.Timedelta(seconds=sectors[2]) if sectors[2] else pd.NaT,
            "PitOutTime": pd.Timedelta(0) if lap.get("is_pit_out_lap") else pd.NaT,
            "PitInTime": pd.Timedelta(0) if in_lap else pd.NaT,
            "TrackStatus": status,
            # OpenF1 has no accuracy flag: require a full lap with all three sectors.
            "IsAccurate": bool(duration) and all(sectors),
            "Deleted": (number, int(lap_no)) in deleted,
            "Position": np.nan,
            "LapStartDate": None if start is None else start.tz_convert(None),
        })
    frame = pd.DataFrame(rows)
    return normalize_laps(frame, season=season, round_num=round_num, session_code=session_code,
                          available_at=end + AVAILABILITY_MARGIN, event_name=event_name,
                          race_start=race_start, source=f"openf1 session {key}")


def load_session_laps(season: int, round_num: int, session_code: str, *,
                      event_name: str = "", race_start=None) -> pd.DataFrame:
    """FastF1's local cache first (no requests), then OpenF1."""
    try:
        return fastf1_cached_laps(season, round_num, session_code, event_name=event_name, race_start=race_start)
    except SessionUnavailable as exc:
        logger.debug("%s %s %s: %s; trying OpenF1", season, round_num, session_code, exc)
    return openf1_session_laps(season, round_num, session_code, event_name=event_name, race_start=race_start)


def lap_cache_path(root: Path, season: int, round_num: int, session_code: str) -> Path:
    return Path(root) / f"{season}-{round_num:02d}-{session_code}.parquet"


def _marker_path(root: Path, season: int, round_num: int, session_code: str) -> Path:
    return Path(root) / f"{season}-{round_num:02d}-{session_code}.unavailable.json"


def validate_lap_cache(frame: pd.DataFrame, season: int, round_num: int, session_code: str,
                       race_start=None, tolerance: pd.Timedelta = pd.Timedelta(0)) -> None:
    missing = set(COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Lap cache is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Lap cache is empty")
    if set(frame.schema_version) != {SCHEMA_VERSION}:
        raise ValueError("Lap cache schema is out of date; re-run ingest-laps with --refresh")
    if set(zip(frame.season, frame["round"], frame.session)) != {(season, round_num, session_code)}:
        raise ValueError("Lap cache belongs to a different session")
    if pd.to_datetime(frame.available_at, utc=True, errors="coerce").isna().any():
        raise ValueError("Lap cache has invalid availability timestamps")
    expected = _utc(race_start)
    if expected is not None:
        cached = pd.to_datetime(frame.race_start, utc=True, errors="coerce")
        if cached.isna().any() or not ((cached - expected).abs() <= tolerance).all():
            raise ValueError("Lap cache date differs from the current calendar; round numbers may have changed. "
                             "Cached file retained for review.")


def read_cached_laps(season: int, round_num: int, session_code: str, *, root: Path | None = None,
                     race_start=None, tolerance: pd.Timedelta = pd.Timedelta(0)) -> pd.DataFrame | None:
    """Return a validated cached session, or None. Never downloads."""
    path = lap_cache_path(root or LAPS_DIR, season, round_num, session_code)
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    validate_lap_cache(frame, season, round_num, session_code, race_start, tolerance)
    return frame


def _write_atomic(path: Path, frame: pd.DataFrame | None = None, payload: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    if frame is not None:
        frame.to_parquet(temporary, index=False)
    else:
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False))
    temporary.replace(path)


def _progress(root: Path, state: dict) -> None:
    sessions = [s for race in state["races"] for s in race["sessions"].values()]
    state["saved"] = sum(s in ("saved", "cached") for s in sessions)
    state["unavailable"] = sum(s == "unavailable" for s in sessions)
    state["pending"] = sum(s == "pending" for s in sessions)
    state["updated_at"] = pd.Timestamp.now(tz="UTC").isoformat()
    _write_atomic(Path(root) / "progress.json", payload=state)


def ingest_laps(seasons, sessions=DEFAULT_SESSIONS, *, from_race=None, through_race=None, race=None,
                as_of=None, root: Path | None = None, refresh: bool = False,
                retry_missing: bool = False, loader=None) -> dict:
    """Backfill lap caches for completed races. Resumable; stops at a rate limit."""
    seasons = sorted(set(seasons or [pd.Timestamp.now(tz="UTC").year]))
    sessions = tuple(dict.fromkeys(s.upper() for s in sessions))
    unknown = [s for s in sessions if s not in SESSION_CODES]
    if unknown:
        raise ValueError(f"Unknown session code(s) {unknown}; choose from {', '.join(SESSION_CODES)}")
    root = Path(root or LAPS_DIR)
    loader = loader or load_session_laps
    state = {"schema_version": SCHEMA_VERSION, "status": "planning", "seasons": seasons,
             "sessions": list(sessions), "races": [], "last_error": None}
    try:
        enable_cache()
        for season in seasons:
            for event in select_races(fastf1.get_event_schedule(season), from_race, through_race, race, as_of):
                state["races"].append({"season": season, "round": event["round"], "name": event["name"],
                                       "race_start": event["race_start"].isoformat(),
                                       "sessions": {s: "pending" for s in sessions}})
        if not state["races"]:
            raise ValueError("No completed races in the requested range; nothing downloaded")
        # Mark reusable work before any request so the counts are honest from the start.
        for item in state["races"]:
            for code in sessions:
                if refresh:
                    continue
                path = lap_cache_path(root, item["season"], item["round"], code)
                if path.exists():
                    validate_lap_cache(pd.read_parquet(path), item["season"], item["round"], code, item["race_start"])
                    item["sessions"][code] = "cached"
                elif not retry_missing and _marker_path(root, item["season"], item["round"], code).exists():
                    item["sessions"][code] = "unavailable"
        state["status"] = "running"
        _progress(root, state)
        for item in state["races"]:
            for code in sessions:
                if item["sessions"][code] != "pending":
                    continue
                state["current"] = {"season": item["season"], "round": item["round"], "session": code}
                try:
                    frame = loader(item["season"], item["round"], code, event_name=item["name"],
                                   race_start=item["race_start"])
                except SessionUnavailable as exc:
                    _write_atomic(_marker_path(root, item["season"], item["round"], code),
                                  payload={"reason": str(exc), "checked_at": pd.Timestamp.now(tz="UTC").isoformat()})
                    item["sessions"][code] = "unavailable"
                    logger.info("%s %s %s unavailable: %s", item["season"], item["name"], code, exc)
                else:
                    validate_lap_cache(frame, item["season"], item["round"], code, item["race_start"])
                    _write_atomic(lap_cache_path(root, item["season"], item["round"], code), frame=frame)
                    _marker_path(root, item["season"], item["round"], code).unlink(missing_ok=True)
                    item["sessions"][code] = "saved"
                    logger.info("%s %s %s: %d laps saved", item["season"], item["name"], code, len(frame))
                _progress(root, state)
        state["status"] = "complete"
        state.pop("current", None)
        _progress(root, state)
    except (RateLimitExceededError, SourcePaused) as exc:
        state["status"], state["last_error"] = "paused", str(exc)
        _progress(root, state)
        raise ValueError(f"Data source paused the backfill ({exc}). STOPPED with {state['saved']} sessions cached and "
                         f"{state['pending']} pending. Run the same command later to resume.") from exc
    except (KeyboardInterrupt, SystemExit):
        state["status"] = "interrupted"
        if state["races"]:
            _progress(root, state)
        raise
    except Exception as exc:
        state["status"], state["last_error"] = "failed", str(exc)
        if state["races"]:
            _progress(root, state)
        raise ValueError(f"Lap backfill stopped: {exc}. Cached sessions retained in {root}.") from exc
    return state


def laps_status(root: Path | None = None) -> str:
    root = Path(root or LAPS_DIR)
    files = sorted(root.glob("*.parquet"))
    markers = sorted(root.glob("*.unavailable.json"))
    lines = [f"Lap cache: {root}", f"{len(files)} sessions cached, {len(markers)} marked unavailable"]
    by_session: dict[str, int] = {}
    for path in files:
        code = path.stem.split("-")[-1]
        by_session[code] = by_session.get(code, 0) + 1
    if by_session:
        lines.append("By session: " + ", ".join(f"{k} {v}" for k, v in sorted(by_session.items())))
    progress = root / "progress.json"
    if progress.exists():
        state = json.loads(progress.read_text())
        lines.append(f"Last run: {state.get('status')} · {state.get('saved', 0)} saved/cached, "
                     f"{state.get('pending', 0)} pending, {state.get('unavailable', 0)} unavailable")
        if state.get("last_error"):
            lines.append(f"Last error: {state['last_error']}")
    return "\n".join(lines)


def practice_observations_from_cache(season: int, round_num: int, *, root: Path | None = None,
                                     race_start=None) -> list[dict]:
    """Planner-format practice laps from the first cached session in FP2, FP1, FP3 order."""
    for code in PRACTICE_SESSIONS:
        # Another schedule source may round start times differently; a moved
        # round is weeks away, so one day still catches reassigned events.
        frame = read_cached_laps(season, round_num, code, root=root, race_start=race_start,
                                 tolerance=pd.Timedelta(days=1))
        if frame is None:
            continue
        rows = []
        for lap in frame.itertuples(index=False):
            if not (np.isfinite(lap.lap_seconds) and 30 < lap.lap_seconds < 500):
                continue
            rows.append({
                "available_at": pd.Timestamp(lap.available_at).timestamp(),
                "driver_id": str(lap.driver_number), "abbreviation": str(lap.abbreviation),
                "lap_seconds": float(lap.lap_seconds), "compound": str(lap.compound),
                "tyre_age": None if pd.isna(lap.tyre_age) else float(lap.tyre_age),
                "lap_number": None if pd.isna(lap.lap_number) else float(lap.lap_number),
                "stint": None if pd.isna(lap.stint) else int(lap.stint),
                "track_status": "GREEN" if lap.is_green else "NEUTRALISED",
                "pit": bool(lap.pit_in or lap.pit_out), "in_lap": bool(lap.pit_in), "out_lap": bool(lap.pit_out),
                "deleted": bool(lap.deleted), "is_accurate": bool(lap.is_accurate), "session": code,
                "source": f"Lap cache {season} round {round_num} {code}; stream end + 15 min availability",
            })
        if rows:
            return rows
    return []
