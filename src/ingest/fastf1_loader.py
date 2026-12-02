"""FastF1 data ingestion with local caching and validation."""

from __future__ import annotations

import logging
import json
import uuid
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd
from fastf1.exceptions import RateLimitExceededError

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import CACHE_DIR, DNF_STATUSES, DSQ_STATUSES, HISTORICAL_SEASONS, PROCESSED_DIR
from src.pipeline.contracts import validate_field
from src.ingest.identity import cached_driver_aliases, cached_team_aliases, clean_text, driver_identity, identity_token, remember_team_identities, team_identity, event_search_fields, is_cancelled_event, venue_identity

logger = logging.getLogger(__name__)


def enable_cache(cache_dir: Path = CACHE_DIR) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))


def load_qualifying(season: int, round_num: int) -> pd.DataFrame:
    """Load qualifying session and return one row per driver with best laps and sector times."""
    session = fastf1.get_session(season, round_num, "Q")
    session.load(telemetry=True, messages=True)

    laps = session.laps
    if laps.empty:
        logger.warning("No qualifying laps for %d round %d", season, round_num)
        return pd.DataFrame()

    results = session.results
    remember_team_identities(results, season, round_num)
    aliases = cached_driver_aliases() if any(clean_text(row.get("DriverId")) is None for _, row in results.iterrows()) else {}
    team_aliases = cached_team_aliases() if any(clean_text(row.get("TeamId")) is None for _, row in results.iterrows()) else {}
    for _, known in results.iterrows():
        if clean_text(known.get("TeamId")) and clean_text(known.get("TeamName")):
            team_aliases[identity_token(known["TeamName"])] = known["TeamId"]
    weather = _extract_weather(session)
    metadata = _session_metadata(session)

    driver_rows = []
    for _, driver_result in results.iterrows():
        abbrev = driver_result["Abbreviation"]
        driver_laps = laps[laps["Driver"] == abbrev].copy()


        driver_laps["LapSeconds"] = driver_laps["LapTime"].dt.total_seconds()

        timed = _qualifying_pace_laps(driver_laps)
        q_bests = {f"q{n}_best_seconds": _safe_sector(driver_result, f"Q{n}") for n in (1, 2, 3)}
        official_times = [value for value in q_bests.values() if np.isfinite(value) and value > 0]
        best_seconds = min(official_times) if official_times else timed["LapSeconds"].min() if not timed.empty else np.nan
        matching = timed[np.isclose(timed["LapSeconds"], best_seconds, atol=0.002, rtol=0)]
        best_lap = matching.iloc[0] if not matching.empty else pd.Series(dtype=object)

        driver_id, driver_id_source = driver_identity(driver_result, aliases)
        team_key, team_key_source = team_identity(driver_result, team_aliases)
        row = {
            "season": season,
            "round": round_num,
            "driver_id": driver_id,
            "driver_id_source": driver_id_source,
            "driver_abbreviation": abbrev,
            "team": driver_result.get("TeamName", ""),
            "team_key": team_key, "team_key_source": team_key_source,
            "grid_position": _positive_position(driver_result.get("Position")),
            "grid_source": "qualifying_order",
            "best_lap_seconds": best_seconds,
            "sector1_best": _safe_sector(best_lap, "Sector1Time"),
            "sector2_best": _safe_sector(best_lap, "Sector2Time"),
            "sector3_best": _safe_sector(best_lap, "Sector3Time"),
            "compound": best_lap.get("Compound", "UNKNOWN"),
            "lap_count": len(driver_laps),
            "lap_time_std": timed["LapSeconds"].std() if len(timed) > 1 else np.nan,
            "qualifying_pace_samples": len(timed),
            **q_bests,
            **weather,
            **metadata,
        }
        driver_rows.append(row)

    df = pd.DataFrame(driver_rows)
    _validate_qualifying(df, season, round_num)
    return df


def load_race_result(season: int, round_num: int) -> pd.DataFrame:
    """Load race classification and return one row per driver with finish position and status."""
    session = fastf1.get_session(season, round_num, "R")
    session.load(telemetry=True, messages=False)

    results = session.results
    if results.empty:
        logger.warning("No race results for %d round %d", season, round_num)
        return pd.DataFrame()

    remember_team_identities(results, season, round_num)
    aliases = cached_driver_aliases() if any(clean_text(row.get("DriverId")) is None for _, row in results.iterrows()) else {}
    team_aliases = cached_team_aliases() if any(clean_text(row.get("TeamId")) is None for _, row in results.iterrows()) else {}
    for _, known in results.iterrows():
        if clean_text(known.get("TeamId")) and clean_text(known.get("TeamName")):
            team_aliases[identity_token(known["TeamName"])] = known["TeamId"]
    metadata = _session_metadata(session)
    rows = []
    for _, r in results.iterrows():
        status = r.get("Status", "")
        is_dnf, is_dsq, classified = classify_status(status, r.get("ClassifiedPosition"))

        driver_id, driver_id_source = driver_identity(r, aliases)
        team_key, team_key_source = team_identity(r, team_aliases)
        rows.append({
            "season": season,
            "round": round_num,
            "driver_id": driver_id,
            "driver_id_source": driver_id_source,
            "driver_abbreviation": r["Abbreviation"],
            "team": r.get("TeamName", ""),
            "team_key": team_key, "team_key_source": team_key_source,
            "finish_position": int(r.get("Position", 0)),
            "finish_status": status,
            "is_classified": classified,
            "is_dnf": is_dnf,
            "is_dsq": is_dsq,
            "points": float(r.get("Points", 0.0)),
            **{key: value for key, value in metadata.items() if key != "available_at"},
            "result_available_at": metadata["available_at"] + pd.Timedelta(hours=1),
        })

    return pd.DataFrame(rows)


def load_race_laps(season: int, round_num: int) -> pd.DataFrame:
    """Load all race laps for pace-index calculations."""
    session = fastf1.get_session(season, round_num, "R")
    session.load(telemetry=False, messages=False)

    laps = session.laps
    if laps.empty:
        return pd.DataFrame()

    laps = laps.copy()
    laps["LapSeconds"] = laps["LapTime"].dt.total_seconds()

    return laps[["Driver", "Team", "LapNumber", "LapSeconds", "Compound",
                  "TyreLife", "IsAccurate"]].rename(columns={"Driver": "driver_id"})


def select_races(schedule, from_race=None, through_race=None, race=None, as_of=None):
    """Resolve published names, order by scheduled UTC start, exclude unfinished races."""
    if race and (from_race or through_race):
        raise ValueError("Use --race or --from-race/--through-race, not both")
    now = pd.Timestamp.now(tz="UTC") if as_of is None else pd.Timestamp(as_of)
    if now.tzinfo is None:
        raise ValueError("Backfill cutoff must include a timezone")
    events = []
    for _, event in schedule.iterrows():
        rnd = pd.to_numeric(event.get("RoundNumber"), errors="coerce")
        if pd.isna(rnd) or rnd <= 0:
            continue
        if rnd != int(rnd):
            raise ValueError("Published round must be an integer")
        if is_cancelled_event(event) or event.get("EventFormat") not in {"conventional", "sprint", "sprint_shootout", "sprint_qualifying"}:
            continue
        if hasattr(event, "get_session_date"):
            start = event.get_session_date("R", utc=True)
        else:
            start = next((event.get(f"Session{i}DateUtc") for i in range(1, 6)
                          if event.get(f"Session{i}") == "Race"), None)
        if start is None or pd.isna(start):
            raise ValueError(f"Scheduled race time unavailable for round {int(rnd)}")
        start = pd.Timestamp(start)
        start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
        events.append({"round": int(rnd), "name": str(event.get("EventName", "")),
                       "country": str(event.get("Country", "")), "location": str(event.get("Location", "")),
                       "race_start": start, **venue_identity(event.get("Location"), event.get("Country"))})
    events.sort(key=lambda item: (item["race_start"], item["round"]))

    def resolve(query):
        query = str(query).strip().casefold()
        if not query:
            raise ValueError("Race name cannot be blank")
        exact, partial = [], []
        for index, event in enumerate(events):
            fields = [value.casefold() for value in event_search_fields(event)]
            if query in fields:
                exact.append(index)
            elif any(query in field for field in fields):
                partial.append(index)
        matches = exact or partial
        if len(matches) != 1:
            names = ", ".join(events[i]["name"] for i in matches)
            raise ValueError(f"{'Ambiguous' if matches else 'No published'} race match for {query!r}. {names}")
        return matches[0]

    if race:
        first = last = resolve(race)
    else:
        first = resolve(from_race) if from_race else 0
        last = resolve(through_race) if through_race else len(events) - 1
    if first > last:
        raise ValueError("The end race precedes the start race in the published calendar")
    # Four hours is a conservative completion buffer, not an invented result timestamp.
    return [event for event in events[first:last + 1]
            if event["race_start"] + pd.Timedelta(hours=4) <= now]


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def _save_progress(path, progress):
    statuses = [status for item in progress["races"] for status in item["sessions"].values()]
    progress["completed_sessions"] = sum(value in {"saved", "cached"} for value in statuses)
    progress["pending_sessions"] = len(statuses) - progress["completed_sessions"]
    progress["updated_at"] = pd.Timestamp.now(tz="UTC").isoformat()
    _atomic_json(path, progress)


def _validate_checkpoint(frame, season, rnd, kind, expected_event=None):
    validate_field(frame)
    required = {"team", "race_start", "available_at" if kind == "Q" else "result_available_at"}
    if not required.issubset(frame.columns):
        raise ValueError("Session checkpoint is missing availability metadata")
    if set(zip(frame.season, frame["round"])) != {(season, rnd)}:
        raise ValueError("Session checkpoint belongs to a different race")
    if expected_event and ("circuit_key" in frame or "circuit_id" in frame):
        start = pd.to_datetime(frame["race_start"], utc=True, errors="coerce")
        if not start.eq(pd.Timestamp(expected_event["race_start"])).all():
            raise ValueError("Session checkpoint date differs from current calendar; round numbers may have changed. Cached file retained for review.")
        source_column = "circuit_key" if "circuit_key" in frame else "circuit_id"
        expected_key = expected_event.get("circuit_key")
        keys = frame[source_column].map(lambda value: venue_identity(value)["circuit_key"])
        if expected_key and not keys.eq(expected_key).all():
            raise ValueError("Session checkpoint venue differs from current calendar; cached file retained for review.")
    if kind == "R":
        finish = pd.to_numeric(frame.get("finish_position"), errors="coerce")
        if finish is None or not isinstance(finish, pd.Series) or finish.isna().any() or (finish <= 0).any() or finish.duplicated().any():
            raise ValueError("Race checkpoint has no complete official outcome field")
    for column in required - {"team"}:
        times = pd.to_datetime(frame[column], utc=True, errors="coerce")
        if times.isna().any():
            raise ValueError("Session checkpoint has invalid timestamps")


def _load_checkpoint(root, season, rnd, kind, expected_event=None):
    path = root / f"{season}-{rnd:02d}-{kind}.parquet"
    if path.exists():
        frame = pd.read_parquet(path)
        _validate_checkpoint(frame, season, rnd, kind, expected_event)
        return frame, True
    function = load_qualifying if kind == "Q" else load_race_result
    frame = function(season, rnd)
    _validate_checkpoint(frame, season, rnd, kind, expected_event)
    root.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)
    return frame, False


def ingest_season(season, **options):
    """Backfill one explicit season using the same resumable ingestion path."""
    return ingest_all([season], **options)


def ingest_all(seasons=None, *, from_race=None, through_race=None, race=None,
               as_of=None, checkpoint_dir=None):
    """Checkpoint every session; stop on the first limit/error without retrying later races."""
    seasons = sorted(set(seasons if seasons is not None else [pd.Timestamp.now(tz="UTC").year]))
    if not seasons:
        raise ValueError("Choose at least one season")
    root = Path(checkpoint_dir) if checkpoint_dir is not None else PROCESSED_DIR / "raw" / "checkpoints-v1"
    progress_path = root.parent / "ingestion_progress.json"
    progress = {"schema_version": 1, "status": "planning", "seasons": seasons,
                "from_race": from_race, "through_race": through_race, "race": race,
                "races": [], "last_error": None,
                "request_counter": "FastF1 enforces API-request limits; session count is not request count"}
    _save_progress(progress_path, progress)
    all_q, all_r = [], []
    try:
        enable_cache()
        for season in seasons:
            schedule = fastf1.get_event_schedule(season)
            events = select_races(schedule, from_race, through_race, race, as_of)
            progress["races"].extend({"season": season, "round": event["round"], "name": event["name"],
                                      "race_start": event["race_start"].isoformat(),
                                      "location": event["location"], "country": event["country"],
                                      **venue_identity(event["location"], event["country"]),
                                      "sessions": {"Q": "pending", "R": "pending"}} for event in events)
            _save_progress(progress_path, progress)
        if not progress["races"]:
            raise ValueError("No completed races in the requested range; no session downloads attempted")
        progress["races"].sort(key=lambda item: (item["race_start"], item["season"], item["round"]))
        # Count every reusable session before processing, including ones later in the plan.
        for item in progress["races"]:
            for kind in ("Q", "R"):
                path = root / f"{item['season']}-{item['round']:02d}-{kind}.parquet"
                if path.exists():
                    _validate_checkpoint(pd.read_parquet(path), item["season"], item["round"], kind, item)
                    item["sessions"][kind] = "cached"
        progress["status"] = "running"
        _save_progress(progress_path, progress)
        logger.info("Selected %d completed races in explicit seasons %s", len(progress["races"]), seasons)
        for index, item in enumerate(progress["races"], start=1):
            logger.info("[%d/%d] %s round %s: %s", index, len(progress["races"]), item["season"], item["round"], item["name"])
            for kind, destination in (("Q", all_q), ("R", all_r)):
                progress["current_session"] = {"season": item["season"], "round": item["round"], "session": kind}
                _save_progress(progress_path, progress)
                frame, cached = _load_checkpoint(root, item["season"], item["round"], kind, item)
                destination.append(frame)
                item["sessions"][kind] = "cached" if cached else "saved"
                _save_progress(progress_path, progress)
                logger.info("%s %s; %d sessions saved, %d pending", kind, item["sessions"][kind],
                            progress["completed_sessions"], progress["pending_sessions"])
        progress["status"] = "complete"
        progress.pop("current_session", None)
        _save_progress(progress_path, progress)
    except RateLimitExceededError as exc:
        progress["status"], progress["last_error"] = "paused_rate_limit", str(exc)
        _save_progress(progress_path, progress)
        raise ValueError(f"FastF1 request limit reached ({exc}). STOPPED: {progress['completed_sessions']} sessions saved, "
                         f"{progress['pending_sessions']} pending. Progress: {progress_path}. "
                         "Resume the same command later; saved sessions will be reused. No retries or later race requests made.") from exc
    except (KeyboardInterrupt, SystemExit):
        progress["status"] = "interrupted"
        _save_progress(progress_path, progress)
        raise
    except Exception as exc:
        progress["status"], progress["last_error"] = "failed", str(exc)
        _save_progress(progress_path, progress)
        raise ValueError(f"Backfill stopped: {exc}. Completed sessions retained. Progress: {progress_path}") from exc
    return pd.concat(all_q, ignore_index=True), pd.concat(all_r, ignore_index=True)


def ingestion_status():
    path = PROCESSED_DIR / "raw" / "ingestion_progress.json"
    if not path.exists():
        print("No ingestion progress log yet.")
        return
    progress = json.loads(path.read_text())
    print(f"BACKFILL / {progress['status']} / seasons {progress['seasons']}")
    print(f"Sessions saved: {progress['completed_sessions']} / pending: {progress['pending_sessions']}")
    for item in progress["races"]:
        print(f"{item['season']} round {item['round']:02d}  {item['name']}  Q={item['sessions']['Q']} R={item['sessions']['R']}")
    if progress.get("last_error"):
        print(f"Last error: {progress['last_error']}")
    print(f"Progress log: {path}")


# --- Private helpers ---

def _qualifying_pace_laps(laps):
    timed = laps.dropna(subset=["LapSeconds"])
    timed = timed[np.isfinite(timed["LapSeconds"]) & (timed["LapSeconds"] > 0)]
    for key in ("PitInTime", "PitOutTime"):
        if key in timed:
            timed = timed[timed[key].isna()]
    if "Deleted" in timed:
        timed = timed[~timed["Deleted"].eq(True)]
    if "IsAccurate" in timed:
        timed = timed[timed["IsAccurate"].eq(True)]
    if "TrackStatus" in timed:
        timed = timed[timed["TrackStatus"].astype(str).eq("1")]
    return timed


def _safe_sector(lap_row, col: str) -> float:
    val = lap_row.get(col)
    if val is None or pd.isna(val):
        return np.nan
    try:
        return val.total_seconds()
    except AttributeError:
        return float(val)


def _driver_id(result):
    return driver_identity(result)[0]


def _positive_position(value):
    value = pd.to_numeric(value, errors="coerce")
    return float(value) if pd.notna(value) and value > 0 else np.nan


def classify_status(status, classified_position=None):
    """Completion and official classification are distinct (a DNF may be classified)."""
    import re
    if status is None or pd.isna(status) or str(status).strip() in {"", "Unknown"}:
        raise ValueError("Finishing status unavailable; cannot assign a reliability label")
    # Jolpica's current enumeration collapses +N Lap(s) into status 143,
    # 'Lapped'. A lapped finisher is not a retirement.
    completed = status in {"Finished", "Lapped"} or bool(re.fullmatch(r"\+\d+ Laps?", str(status)))
    dsq = status in DSQ_STATUSES
    dnf = not completed and not dsq
    official = str(classified_position).isdigit() and int(classified_position) > 0
    return dnf, dsq, not dsq and (official or completed)


def _session_metadata(session):
    race_start = pd.Timestamp(session.event.get_session_date("R", utc=True))
    if race_start.tzinfo is None:
        race_start = race_start.tz_localize("UTC")
    # Conservative availability: final session timestamp plus 15 minutes.
    status = session.session_status
    if status is None or status.empty or session.t0_date is None:
        raise ValueError("Session end timestamp unavailable; cannot establish cutoff")
    end = pd.Timestamp(session.t0_date) + status["Time"].max()
    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    try:
        messages = session.race_control_messages
    except (AttributeError, fastf1.exceptions.DataNotLoadedError):
        messages = None
    if isinstance(messages, pd.DataFrame) and "Time" in messages:
        latest_decision = pd.to_datetime(messages["Time"], utc=True, errors="coerce").max()
        if pd.notna(latest_decision):
            end = max(end, latest_decision)
    location = str(session.event["Location"])
    event_name = clean_text(session.event.get("EventName"))
    country = clean_text(session.event.get("Country"))
    try:
        info = session.session_info
    except (AttributeError, fastf1.exceptions.DataNotLoadedError):
        info = {}
    meeting = info.get("Meeting", {}) if isinstance(info, dict) else {}
    circuit_name = meeting.get("Circuit", {}).get("ShortName")
    return {"circuit_id": location, **venue_identity(location, country, circuit_name),
            "event_name": event_name, "event_country": country, "race_start": race_start,
            "available_at": end + pd.Timedelta(minutes=15)}


def _extract_weather(session) -> dict:
    """Pull summary weather from a session's weather data."""
    try:
        weather = session.weather_data
        if weather is None or weather.empty:
            return {"air_temp": np.nan, "track_temp": np.nan, "humidity": np.nan, "rainfall": np.nan}
        return {
            "air_temp": weather["AirTemp"].median(),
            "track_temp": weather["TrackTemp"].median(),
            "humidity": weather["Humidity"].median(),
            "rainfall": bool(weather["Rainfall"].any()),
        }
    except Exception:
        return {"air_temp": np.nan, "track_temp": np.nan, "humidity": np.nan, "rainfall": np.nan}


def _validate_qualifying(df: pd.DataFrame, season: int, round_num: int) -> None:
    """Log warnings for common data quality issues."""
    if df.empty:
        return

    dupes = df["driver_id"].duplicated().sum()
    if dupes > 0:
        raise ValueError(f"{dupes} duplicate driver identities in {season} round {round_num}; source field requires review")

    null_laps = df["best_lap_seconds"].isna().sum()
    if null_laps > 0:
        logger.warning("%d null best laps in %d round %d qualifying", null_laps, season, round_num)
