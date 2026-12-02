"""Source identity helpers: sporting event titles are not circuit identities."""
from __future__ import annotations

from collections import defaultdict
import json
import re
from pathlib import Path
import unicodedata

from config import CACHE_DIR


def clean_text(value) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return None if value.casefold() in {"", "nan", "none", "null", "<na>", "nat"} else value


def identity_token(value) -> str:
    value = clean_text(value) or ""
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode().casefold())


# These aliases identify physical venues, never a race title or sporting nation.
# Sepang's 2026 host role is confirmed by F1/FIA, 26 July 2026:
# https://corp.formula1.com/formula-1-and-fia-confirm-that-malaysia-will-join-the-2026-calendar-as-host-venue-for-the-bahrain-grand-prix/
_VENUES = {
    "sepang": ("sepang", "Sepang International Circuit", "Malaysia"),
    "sepanginternationalcircuit": ("sepang", "Sepang International Circuit", "Malaysia"),
    "kualalumpur": ("sepang", "Sepang International Circuit", "Malaysia"),
    "sakhir": ("sakhir", "Bahrain International Circuit", "Bahrain"),
    "bahraininternationalcircuit": ("sakhir", "Bahrain International Circuit", "Bahrain"),
    "albertpark": ("albert_park", "Albert Park Grand Prix Circuit", "Australia"),
    "albertparkgrandprixcircuit": ("albert_park", "Albert Park Grand Prix Circuit", "Australia"),
    "melbourne": ("albert_park", "Albert Park Grand Prix Circuit", "Australia"),
}

# Matched FastF1 locations and Jolpica Circuit/Location records for the same
# event date. Keep the summary-source key stable across the two input paths.
for aliases, record in (
    (("Monaco", "Monte Carlo", "Circuit de Monaco"), ("monte_carlo", "Circuit de Monaco", "Monaco")),
    (("Spa", "Spa-Francorchamps", "Circuit de Spa-Francorchamps"), ("spa", "Circuit de Spa-Francorchamps", "Belgium")),
    (("Yas Island", "Yas Marina", "Abu Dhabi", "Yas Marina Circuit"), ("abu_dhabi", "Yas Marina Circuit", "United Arab Emirates")),
    (("Miami", "Miami Gardens", "Miami International Autodrome"), ("miami", "Miami International Autodrome", "United States")),
    (("Barcelona", "Montmelo", "Circuit de Barcelona-Catalunya"), ("montmelo", "Circuit de Barcelona-Catalunya", "Spain")),
):
    for alias in aliases:
        _VENUES[identity_token(alias)] = record


def venue_identity(location, country=None, circuit_name=None) -> dict:
    """Separate host metadata while retaining the caller's original circuit_id."""
    location, country, circuit_name = map(clean_text, (location, country, circuit_name))
    known = _VENUES.get(identity_token(circuit_name)) or _VENUES.get(identity_token(location))
    if known:
        key, name, host_country = known
    else:
        # Location is the portable fallback shared by FastF1 seasons. Do not use
        # EventName/Country, which can refer to a relocated sporting event.
        key = re.sub(r"[^a-z0-9]+", "_", unicodedata.normalize("NFKD", location or circuit_name or "").encode("ascii", "ignore").decode().casefold()).strip("_") or None
        name, host_country = circuit_name or location, country
    return {"circuit_key": key, "circuit_name": name, "host_location": location,
            "host_country": host_country}


def _identity_documents(cache_dir):
    # Summary pages and the older FastF1 HTTP cache are both authoritative source
    # identities. Reading these documents must never initiate a network request.
    paths = list((cache_dir / "jolpica_summary").glob("*.json"))
    verified_teams = cache_dir / "source_team_identities.json"
    if verified_teams.exists():
        paths.append(verified_teams)
    for path in paths:
        try:
            yield json.loads(path.read_text()).get("MRData", {})
        except (ValueError, OSError, AttributeError):
            continue
    if not (cache_dir / "fastf1_http_cache.sqlite").exists():
        return
    import requests
    import requests_cache
    with requests_cache.CachedSession(str(cache_dir / "fastf1_http_cache")) as client:
        for url in client.cache.urls():
            if not any(host in url for host in ("api.jolpi.ca/ergast/f1/", "ergast.com/api/f1/")):
                continue
            response = client.cache.get_response(client.cache.create_key(requests.Request("GET", url).prepare()))
            if response is None or response.status_code != 200:
                continue
            try:
                yield response.json().get("MRData", {})
            except (ValueError, TypeError, AttributeError):
                continue


def _cached_source_aliases(cache_dir: Path | str = CACHE_DIR, kind="driver") -> dict[str, str]:
    """Read only identity subtrees; ambiguous aliases never merge two entities."""
    candidates = defaultdict(set)
    for root in _identity_documents(Path(cache_dir)):
        if not isinstance(root, dict):
            continue
        identities = list(root.get("DriverTable" if kind == "driver" else "ConstructorTable", {}).get("Drivers" if kind == "driver" else "Constructors", []))
        for race in root.get("RaceTable", {}).get("Races", []):
            for field in ("Results", "QualifyingResults", "SprintResults"):
                identities.extend(row.get("Driver" if kind == "driver" else "Constructor", {}) for row in race.get(field, []))
        for identity in identities:
            source_id = clean_text(identity.get("driverId" if kind == "driver" else "constructorId"))
            if not source_id:
                continue
            full_name = " ".join(filter(None, (clean_text(identity.get("givenName")), clean_text(identity.get("familyName")))))
            aliases = (full_name, identity.get("code")) if kind == "driver" else (identity.get("name"), source_id)
            for alias in aliases:
                if token := identity_token(alias):
                    candidates[token].add(source_id)
    return {alias: next(iter(ids)) for alias, ids in candidates.items() if len(ids) == 1}


def cached_driver_aliases(cache_dir: Path | str = CACHE_DIR) -> dict[str, str]:
    return _cached_source_aliases(cache_dir, "driver")


def remember_team_identities(results, season, round_number, cache_dir: Path | str = CACHE_DIR) -> None:
    """Retain observed TeamName/constructorId pairs for source-result gaps."""
    records = []
    for _, row in results.iterrows():
        name, team_id = clean_text(row.get("TeamName")), clean_text(row.get("TeamId"))
        if name and team_id:
            records.append({"name": name, "constructorId": team_id, "source": "FastF1 SessionResults.TeamId",
                            "season": int(season), "round": int(round_number)})
    if not records:
        return
    path = Path(cache_dir) / "source_team_identities.json"
    try:
        old = json.loads(path.read_text()).get("MRData", {}).get("ConstructorTable", {}).get("Constructors", []) if path.exists() else []
        unique = {(row["name"], row["constructorId"]): row for row in [*old, *records]}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"MRData": {"ConstructorTable": {"Constructors": list(unique.values())}}}, indent=2))
    except (OSError, ValueError, KeyError, TypeError):
        return  # Persistence is optional; same-session aliases still apply.


def cached_team_aliases(cache_dir: Path | str = CACHE_DIR) -> dict[str, str]:
    return _cached_source_aliases(cache_dir, "team")


def team_identity(result, aliases=None) -> tuple[str | None, str]:
    # FastF1 documents TeamId as the Ergast constructorId, not a display name.
    if value := clean_text(result.get("TeamId")):
        return value, "source_constructor_id"
    name = clean_text(result.get("TeamName"))
    if value := (aliases or {}).get(identity_token(name)):
        return value, "cached_source_identity"
    key = re.sub(r"[^a-z0-9]+", "_", (name or "").casefold()).strip("_") or None
    return key, "team_name_fallback"


def driver_identity(result, aliases=None) -> tuple[str, str]:
    """Return an explicit valid source ID, a verified cached ID or visible fallback."""
    if value := clean_text(result.get("DriverId")):
        return value, "source_driver_id"
    full_name = " ".join(filter(None, (clean_text(result.get("FirstName")), clean_text(result.get("LastName")))))
    for name in (full_name, result.get("Abbreviation")):
        value = (aliases or {}).get(identity_token(name))
        if value:
            return value, "cached_source_identity"
    if value := clean_text(result.get("Abbreviation")):
        return value, "abbreviation_fallback"
    raise ValueError("Driver identity unavailable in source")


def event_search_fields(event) -> list[str]:
    """Search sporting title and physical venue independently, including aliases."""
    name = clean_text(event.get("EventName")) or clean_text(event.get("name")) or clean_text(event.get("event_name"))
    location = clean_text(event.get("Location")) or clean_text(event.get("location")) or clean_text(event.get("host_location"))
    country = clean_text(event.get("Country")) or clean_text(event.get("country")) or clean_text(event.get("event_country"))
    venue = venue_identity(location, country, event.get("circuit_name"))
    return list(dict.fromkeys(value for value in [name, location, country, *venue.values()] if value))


def is_cancelled_event(event) -> bool:
    return event.get("Cancelled") is True or any(identity_token(event.get(key)) in
        {"cancelled", "canceled", "calledoff"} for key in ("EventStatus", "event_status", "Status", "status", "EventFormat"))
