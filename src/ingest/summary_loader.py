"""Small Jolpica qualifying/results archives for local finish-order modelling.

Sources: https://github.com/jolpica/jolpica-f1/tree/main/docs . The public API
allows 100 rows/page, 4 requests/second and 500/hour (checked 2026-10-11).
These are retrospective summaries, NOT archived pre-event information snapshots.
Availability is conservatively reconstructed from the session schedule; later
classification amendments are not timestamped by this source.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

from config import CACHE_DIR
from src.ingest.identity import venue_identity
from src.ingest.fastf1_loader import classify_status
from src.pipeline.contracts import validate_field

BASE = "https://api.jolpi.ca/ergast/f1"


class SummaryUnavailable(RuntimeError):
    pass


class SummaryClient:
    """Explicit-download, bounded, resumable JSON client; no telemetry calls."""
    def __init__(self, cache_dir: Path | str = CACHE_DIR, download: bool = False):
        self.root = Path(cache_dir) / "jolpica_summary"
        self.download = download
        self.http = requests.Session()
        self.http.headers["User-Agent"] = "RaceControlLocal/0.1.0 requests/" + requests.__version__
        self.last_request = 0.0
        self.requests = 0

    def fetch(self, season: int, topic: str, offset: int = 0) -> dict:
        path = self.root / f"{season}_{topic or 'schedule'}_{offset}.json"
        current_season = season == pd.Timestamp.now(tz="UTC").year
        expired = path.exists() and current_season and time.time() - path.stat().st_mtime > 6 * 3600
        if path.exists() and not (self.download and expired):
            try:
                return json.loads(path.read_text())
            except (ValueError, OSError):
                if not self.download:
                    raise SummaryUnavailable(f"Invalid local summary cache: {path.name}")
        if not self.download:
            raise SummaryUnavailable(f"Summary {season} {topic or 'schedule'} page {offset} is not cached; explicitly download summaries first.")
        if self.requests >= 120:
            raise SummaryUnavailable("Summary request budget reached; cached pages retained. Resume later.")
        url = f"{BASE}/{season}/{topic + '.json' if topic else '.json'}".replace("/.json", ".json")
        for attempt in range(3):
            if self.requests >= 120:
                raise SummaryUnavailable("Summary request budget reached; cached pages retained. Resume later.")
            time.sleep(max(0, .35 - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            self.requests += 1
            try:
                response = self.http.get(url, params={"limit": 100, "offset": offset}, timeout=(5, 20))
                if response.status_code == 429:
                    wait = response.headers.get("Retry-After", "10")
                    wait = float(wait) if wait.replace(".", "", 1).isdigit() else 10.0
                    if attempt == 2 or wait > 30:
                        raise SummaryUnavailable("Jolpica rate limit reached; local pages retained. Resume after the source's retry interval.")
                    time.sleep(max(1, wait))
                    continue
                response.raise_for_status()
                data = response.json()
                if "MRData" not in data:
                    raise ValueError("Missing MRData")
                self.root.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(data), encoding="utf-8")
                temporary.replace(path)
                return data
            except (requests.RequestException, ValueError) as exc:
                if attempt == 2:
                    raise SummaryUnavailable(f"Summary source unavailable: {type(exc).__name__}; cached progress retained.") from exc
                time.sleep(2 ** attempt)
        raise SummaryUnavailable("No response from summary source")

    def races(self, season: int, topic: str = "") -> list[dict]:
        key = {"qualifying": "QualifyingResults", "results": "Results"}.get(topic)
        combined: dict[tuple[int, int], dict] = {}
        offset = 0
        for _ in range(20):  # a season cannot silently consume unlimited pages
            payload = self.fetch(season, topic, offset)["MRData"]
            races = payload["RaceTable"]["Races"]
            for race in races:
                identity = (int(race["season"]), int(race["round"]))
                if identity[0] != season or identity[1] < 1:
                    raise SummaryUnavailable("Summary response does not match the requested season/round")
                if identity not in combined:
                    combined[identity] = race.copy()
                    if key:
                        combined[identity][key] = list(race.get(key, []))
                elif key:
                    combined[identity][key].extend(race.get(key, []))
            count = sum(len(r.get(key, [])) for r in races) if key else len(races)
            if count == 0 or offset + count >= int(payload["total"]):
                return list(combined.values())
            offset += count
        raise SummaryUnavailable("Unexpectedly many source pages; refusing an unbounded download.")


def _seconds(value: str | None) -> float:
    try:
        fields = str(value).split(":")
        return sum(float(v) * 60 ** i for i, v in enumerate(reversed(fields)))
    except (TypeError, ValueError):
        return np.nan


def _stamp(record: dict) -> pd.Timestamp | None:
    if not record.get("date") or not record.get("time"):
        return None
    return pd.to_datetime(record["date"] + "T" + record["time"], utc=True)


def load_summary_history(seasons: list[int], cache_dir: Path | str = CACHE_DIR,
                         download: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Return the existing raw schema from cheap summaries, preserving unknowns.

    The grid feature is qualifying position, never the retrospective race-grid
    result. Only races with scheduled Q timestamps and a full matching source
    classification are used. Known qualifying entrants with no timed lap retain
    unknown pace. Mismatched fields and same-day Q too close to cutoff are excluded.
    """
    client = SummaryClient(cache_dir, download)
    qualifying, outcomes, skipped = [], [], []
    for season in sorted(set(seasons)):
        if not 1950 <= season <= pd.Timestamp.now(tz="UTC").year:
            raise ValueError("Summary seasons must be completed or current calendar years.")
        schedule = {int(r["round"]): r for r in client.races(season)}
        qs = {int(r["round"]): r for r in client.races(season, "qualifying")}
        rs = {int(r["round"]): r for r in client.races(season, "results")}
        for rnd, result_race in sorted(rs.items()):
            race = schedule.get(rnd, {})
            start, qstart = _stamp(race), _stamp(race.get("Qualifying", {}))
            qualifying_schedule = race.get("Qualifying", {})
            # Older summaries give only the qualifying UTC date. The end of
            # that day is a conservative upper bound on scheduled start; +3h
            # also covers session duration. Same-day uncertain Q is excluded.
            if qstart is None and qualifying_schedule.get("date"):
                qstart = pd.to_datetime(qualifying_schedule["date"], utc=True) + pd.Timedelta(days=1)
            reason = None
            if start is None or qstart is None:
                reason = "No scheduled race/qualifying timestamp"
            elif qstart + pd.Timedelta(hours=3) > start - pd.Timedelta(hours=1):
                reason = "Conservative qualifying availability is after prediction cutoff"
            elif start + pd.Timedelta(days=1) >= pd.Timestamp.now(tz="UTC"):
                reason = "Outcome availability not reached"
            if reason:
                skipped.append({"season": season, "round": rnd, "reason": reason})
                continue
            source_q = qs.get(rnd, {}).get("QualifyingResults", [])
            source_r = result_race.get("Results", [])
            for source in (qs.get(rnd, {}), result_race):
                if source and (source.get("date") != race.get("date") or source.get("Circuit", {}).get("circuitId") != race.get("Circuit", {}).get("circuitId")):
                    reason = "Schedule/qualifying/result date or circuit mismatch; source round mapping needs review"
            if reason:
                skipped.append({"season": season, "round": rnd, "reason": reason})
                continue
            if not source_q or len(source_r) < 2:
                skipped.append({"season": season, "round": rnd, "reason": "Incomplete qualifying/results source"})
                continue
            qmap = {r["Driver"]["driverId"]: r for r in source_q}
            if len(qmap) != len(source_q):
                raise SummaryUnavailable(f"Duplicate qualifying driver in {season}/{rnd}")
            result_ids = [r["Driver"]["driverId"] for r in source_r]
            positions = [int(r["position"]) for r in source_r]
            if len(set(result_ids)) != len(result_ids) or len(set(positions)) != len(positions) or min(positions) < 1:
                raise SummaryUnavailable(f"Invalid duplicate/unknown outcome classification in {season}/{rnd}")
            if set(result_ids) != set(qmap):
                skipped.append({"season": season, "round": rnd,
                    "reason": "Qualifying/results entry fields differ; cannot reconstruct complete pre-race identities",
                    "qualifying_only": sorted(set(qmap) - set(result_ids)), "results_only": sorted(set(result_ids) - set(qmap))})
                continue
            if any(str(r.get("status", "")).strip().casefold() in {"", "unknown", "none"} for r in source_r):
                skipped.append({"season": season, "round": rnd, "reason": "Unknown outcome status; no DNF label inferred"})
                continue
            circuit = race["Circuit"]["circuitId"]
            for result in source_r:
                identity = result["Driver"]["driverId"]
                q = qmap.get(identity, {})
                driver = q.get("Driver", result["Driver"])
                constructor = q.get("Constructor", result.get("Constructor", {}))
                team = constructor.get("name", "Unknown")
                team_key = constructor.get("constructorId")
                venue = race["Circuit"]
                location = venue.get("Location", {})
                base = dict(season=season, round=rnd, driver_id=identity,
                            driver_abbreviation=driver.get("code", identity), team=team, team_key=team_key,
                            circuit_id=circuit, race_start=start,
                            **venue_identity(location.get("locality"), location.get("country"), venue.get("circuitName")),
                            availability_source="reconstructed_schedule",
                            summary_source="Jolpica retrospective qualifying/results")
                qtimes = [_seconds(q.get(f"Q{i}")) for i in (1, 2, 3)]
                qtimes = [v if np.isfinite(v) and v > 0 else np.nan for v in qtimes]
                finite = [v for v in qtimes if np.isfinite(v)]
                qualifying.append({**base, "grid_position": float(q["position"]) if q.get("position") else np.nan,
                    "grid_source": "qualifying_order", "best_lap_seconds": min(finite) if finite else np.nan,
                    **{f"q{i}_best_seconds": qtimes[i - 1] for i in (1, 2, 3)},
                    **{f"sector{i}_best": np.nan for i in (1, 2, 3)},
                    "lap_count": np.nan, "lap_time_std": np.nan, "compound": "UNKNOWN",
                    "air_temp": np.nan, "track_temp": np.nan, "humidity": np.nan, "rainfall": np.nan,
                    "available_at": qstart + pd.Timedelta(hours=3)})
                status = result.get("status", "Unknown")
                dnf, dsq, classified = classify_status(status, result.get("positionText"))
                outcomes.append({**base, "finish_position": int(result["position"]),
                    "finish_status": status, "is_classified": classified, "is_dnf": dnf,
                    "is_dsq": dsq, "points": float(result.get("points", 0)),
                    "result_available_at": start + pd.Timedelta(days=1)})
    qdf, rdf = pd.DataFrame(qualifying), pd.DataFrame(outcomes)
    if not qdf.empty:
        validate_field(qdf)
        validate_field(rdf)
    report = {"source": "https://api.jolpi.ca/ergast/f1/", "source_docs": "https://github.com/jolpica/jolpica-f1/tree/main/docs",
        "seasons": sorted(set(seasons)), "races": int(qdf[["season", "round"]].drop_duplicates().shape[0]) if not qdf.empty else 0,
        "driver_race_rows": len(qdf), "network_requests": client.requests, "skipped": skipped,
        "availability": "RECONSTRUCTED: qualifying scheduled start (or end of UTC date when time absent) +3h, scheduled race +1day; cutoff race -1h.",
        "limitations": "Retrospective classification/qualifying amendments have no arrival timestamps. This is an archive benchmark, not proof of as-published pre-race performance. Weather, sector times, actual grid penalties and telemetry absent; no missing value invented as zero."}
    return qdf, rdf, report
