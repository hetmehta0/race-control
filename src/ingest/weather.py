"""Open-Meteo forecast snapshots. No race-day observations in backtests."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from src.pipeline.contracts import utc_time
from src.ingest.identity import venue_identity

VARIABLES = ["temperature_2m", "precipitation_probability", "precipitation", "wind_speed_10m"]


class WeatherClient:
    def __init__(self, cache_dir, http=None, timeout=8, ttl_hours=1):
        self.cache_dir = Path(cache_dir)
        self.http = http or requests.Session()
        self.timeout = timeout
        self.ttl = pd.Timedelta(hours=ttl_hours)

    def circuit_coordinates(self, season, round_num, *, expected_circuit_key=None, race_start=None):
        """Resolve the selected race's circuit, never a user-location geocode."""
        path = self.cache_dir / f"circuit-{int(season)}-{int(round_num)}.json"
        expected = venue_identity(expected_circuit_key)["circuit_key"] if expected_circuit_key else None
        selected_start = utc_time(race_start).isoformat() if race_start is not None else None
        try:
            if path.exists():
                cached = json.loads(path.read_text())
                identity_matches = not expected or cached.get("circuit_key") == expected
                date_matches = not selected_start or cached.get("race_start") == selected_start
                if identity_matches and date_matches and pd.Timestamp.now(tz="UTC") - utc_time(cached["fetched_at"]) < pd.Timedelta(days=1):
                    return float(cached["latitude"]), float(cached["longitude"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        try:
            response = self.http.get(
                f"https://api.jolpi.ca/ergast/f1/{int(season)}/{int(round_num)}/circuits/",
                timeout=self.timeout, headers={"User-Agent": "F1RaceControl/0.1"},
            )
            response.raise_for_status()
            circuits = response.json()["MRData"]["CircuitTable"]["Circuits"]
            if len(circuits) != 1:
                raise ValueError("Selected race circuit unavailable or ambiguous")
            circuit = circuits[0]
            location = circuit["Location"]
            source_key = venue_identity(location.get("locality"), location.get("country"), circuit.get("circuitName"))["circuit_key"]
            aliases = {source_key, venue_identity(circuit.get("circuitId"))["circuit_key"]}
            if expected and expected not in aliases:
                raise ValueError("Circuit response does not match the selected venue; calendar round mapping may be stale")
            lat, lon = float(location["lat"]), float(location["long"])
            if not np.isfinite([lat, lon]).all() or not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError("Invalid circuit coordinates")
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"latitude": lat, "longitude": lon,
                                           "circuit_key": expected or source_key, "race_start": selected_start,
                                           "fetched_at": pd.Timestamp.now(tz="UTC").isoformat()}))
            except OSError:
                pass
            return lat, lon
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
            return np.nan, np.nan

    def forecast(self, latitude, longitude, session_time, cutoff=None, now=None):
        clock_supplied = now is not None
        now = utc_time(now) if clock_supplied else pd.Timestamp.now(tz="UTC")
        session_time = utc_time(session_time)
        cutoff = utc_time(cutoff) if cutoff is not None else None
        missing = {f"forecast_{v}": np.nan for v in VARIABLES}
        missing.update(weather_status="unavailable", weather_source="Open-Meteo forecast", weather_reason="")
        try:
            latitude, longitude = float(latitude), float(longitude)
            if not np.isfinite([latitude, longitude]).all() or not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
                raise ValueError("Invalid circuit coordinates")
        except (ValueError, TypeError):
            return {**missing, "weather_reason": "circuit_coordinates_unavailable"}
        key = hashlib.sha256(f"{latitude},{longitude},{session_time.isoformat()}".encode()).hexdigest()
        snapshots = []
        for file in sorted(self.cache_dir.glob(f"{key}-*.json")):
            try:
                snapshot = json.loads(file.read_text())
                fetched = utc_time(snapshot["fetched_at"])
                if not isinstance(snapshot.get("values"), dict) or snapshot["values"].get("weather_status") != "available":
                    continue
                if fetched <= (cutoff if cutoff is not None else now) and (cutoff is not None or now - fetched <= self.ttl):
                    snapshots.append((fetched, snapshot))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        if snapshots:
            cached = max(snapshots, key=lambda x: x[0])[1]["values"]
            return {k: np.nan if k.startswith("forecast_") and v is None else v for k, v in cached.items()}
        if cutoff is not None:
            return {**missing, "weather_reason": "no_forecast_snapshot_available_by_cutoff"}
        if session_time < now or session_time >= now.normalize() + pd.Timedelta(days=16):
            return {**missing, "weather_reason": "outside_forecast_horizon"}
        try:
            response = self.http.get("https://api.open-meteo.com/v1/forecast", params={
                "latitude": latitude, "longitude": longitude, "hourly": ",".join(VARIABLES),
                "timezone": "UTC", "start_date": session_time.date().isoformat(),
                # An explicit date interval is mutually exclusive with
                # forecast_days in the current free forecast API.
                "end_date": session_time.date().isoformat(),
            }, timeout=self.timeout)
            response.raise_for_status()
            hourly = response.json()["hourly"]
            times = pd.to_datetime(hourly["time"], utc=True)
            distances = abs(times - session_time)
            idx = int(np.argmin(distances))
            if distances[idx] > pd.Timedelta(hours=1):
                raise ValueError("Requested session hour absent from forecast")
            values = missing.copy()
            for v in VARIABLES:
                arr = hourly.get(v, [])
                val = arr[idx] if len(arr) > idx else None
                values[f"forecast_{v}"] = float(val) if val is not None else np.nan
            if not any(np.isfinite(values[f"forecast_{v}"]) for v in VARIABLES):
                raise ValueError("Forecast contains no usable measurements")
            fetched = now if clock_supplied else pd.Timestamp.now(tz="UTC")
            values.update(weather_status="available", weather_reason="", weather_fetched_at=fetched.isoformat(),
                          weather_session_time=session_time.isoformat())
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                path = self.cache_dir / f"{key}-{fetched.value}.json"
                serializable = {k: None if k.startswith("forecast_") and pd.isna(v) else v for k, v in values.items()}
                path.write_text(json.dumps({"fetched_at": fetched.isoformat(), "values": serializable}, allow_nan=False))
            except OSError:
                values["weather_reason"] = "forecast_available_but_cache_write_failed"
            return values
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
            return {**missing, "weather_reason": f"api_failure:{type(exc).__name__}"}
