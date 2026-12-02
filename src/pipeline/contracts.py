"""Identity, cutoff and ranking contracts shared by every prediction path."""
from __future__ import annotations
import numpy as np
import pandas as pd

KEYS = ["season", "round", "driver_id"]
PREDICTION_SCHEMA_VERSION = 3


def validate_field(df):
    if df.empty:
        raise ValueError("No source entry field available; refusing to invent drivers")
    if not set(KEYS).issubset(df.columns):
        raise ValueError(f"Missing identity columns: {sorted(set(KEYS) - set(df.columns))}")
    if df[KEYS].isna().any().any() or df["driver_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Missing driver/race identity")
    if df.duplicated(KEYS).any():
        raise ValueError("Duplicate driver-race rows")
    for col in ["season", "round"]:
        if not pd.api.types.is_numeric_dtype(df[col]) or (df[col] <= 0).any() or (df[col] % 1 != 0).any():
            raise ValueError(f"{col} must contain positive numeric integers")
    if not df["driver_id"].map(lambda x: isinstance(x, str)).all():
        raise ValueError("driver_id must contain stable source strings")


def utc_time(value):
    t = pd.Timestamp(value)
    if pd.isna(t) or t.tzinfo is None:
        raise ValueError("Timestamp must include a timezone, e.g. 2026-10-09T01:00:00Z")
    return t.tz_convert("UTC")


def guard_cutoff(df, cutoff, race_start):
    cutoff, race_start = utc_time(cutoff), utc_time(race_start)
    if cutoff >= race_start:
        raise ValueError("Prediction cutoff must be before scheduled race start")
    if "available_at" not in df or df["available_at"].isna().any():
        raise ValueError("Entry/qualifying source must have an available_at timestamp")
    available = df["available_at"].map(utc_time)
    if (available > cutoff).any():
        raise ValueError("Entry/qualifying features were not available by prediction cutoff")
    if "grid_available_at" in df:
        grid_available = df.grid_available_at.dropna().map(utc_time)
        if (grid_available > cutoff).any():
            raise ValueError("Starting grid was not available by prediction cutoff")
    return cutoff


def rank_scores(df, scores, *, higher_is_better=False):
    """Map positional scores to identities before sorting; ties break by driver ID."""
    validate_field(df)
    values = np.asarray(scores, dtype=float)
    if values.shape != (len(df),):
        raise ValueError("Expected one score per source driver row")
    if not np.isfinite(values).all():
        raise ValueError("Model scores must be finite")
    out = df.copy()
    out["prediction_score"] = values
    out = out.sort_values(
        ["season", "round", "prediction_score", "driver_id"],
        ascending=[True, True, not higher_is_better, True], kind="stable",
    )
    out["predicted_position"] = out.groupby(["season", "round"]).cumcount() + 1
    return out.reset_index(drop=True)


def _race_identity(df):
    """Validate race identifiers without requiring one row per driver."""
    if not {"season", "round"}.issubset(df.columns):
        raise ValueError("Race chronology requires season and round identifiers")
    for column in ("season", "round"):
        values = df[column]
        if values.isna().any() or not pd.api.types.is_numeric_dtype(values) or (values <= 0).any() or (values % 1 != 0).any():
            raise ValueError(f"{column} must contain positive numeric integers")


def _race_start_times(df):
    """One explicit UTC start per race; partial timestamps never fall back."""
    if df["race_start"].isna().any():
        raise ValueError("Every timestamped race row needs a race_start; re-ingest incomplete metadata")
    starts = df["race_start"].map(utc_time)
    counts = starts.groupby([df["season"], df["round"]], sort=False).transform("nunique")
    if (counts != 1).any():
        raise ValueError("One consistent race_start is required for every source race")
    return starts


def race_order(df):
    """Race identities in scheduled UTC order, including postponed rounds.

    Numeric season/round order is supported only for legacy frames without a
    ``race_start`` column. Round numbers remain identities, not timestamps.
    """
    _race_identity(df)
    if df.empty:
        return []
    races = df[["season", "round"]].copy()
    if "race_start" in df:
        races["_start"] = _race_start_times(df)
        races = races.drop_duplicates(["season", "round"]).sort_values(["_start", "season", "round"])
    else:
        races = races.drop_duplicates().sort_values(["season", "round"])
    return [(int(season), int(rnd)) for season, rnd in races[["season", "round"]].itertuples(index=False, name=None)]


def race_availability(df, column="result_available_at"):
    """Broadcast each *complete* race's latest publication time to its rows.

    A missing timestamp on even one supplied driver row makes that whole race
    unavailable (NaT). This prevents partial team/result fields entering form
    features before the complete race can enter model training. The function
    cannot detect a driver missing altogether; entry coverage is a separate
    ingestion contract. Malformed or timezone-free known timestamps raise.
    """
    _race_identity(df)
    unknown = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    if df.empty or column not in df:
        return unknown
    times = pd.Series([pd.NaT if pd.isna(value) else utc_time(value) for value in df[column]],
                      index=df.index, dtype="datetime64[ns, UTC]")
    group_keys = [df["season"], df["round"]]
    complete = times.notna().groupby(group_keys, sort=False).transform("all")
    latest = times.groupby(group_keys, sort=False).transform("max")
    return latest.where(complete)


def eligible_history(results, target):
    """Return an aligned mask of complete prior races known at target cutoff.

    Timestamped source/target pairs use race_start, so a completed higher round
    is eligible for a postponed lower round. Legacy pairs missing the column
    use numeric identifiers. If a prediction cutoff is supplied, every row of
    each race must have a known outcome publication no later than that cutoff.
    """
    _race_identity(results)
    if results.empty:
        return pd.Series(False, index=results.index, dtype=bool)
    season, rnd = target["season"], target["round"]
    if "race_start" in results and "race_start" in target:
        start = utc_time(target["race_start"])
        prior = _race_start_times(results) < start
    else:
        prior = (results["season"] < season) | ((results["season"] == season) & (results["round"] < rnd))
    prior &= ~((results["season"] == season) & (results["round"] == rnd))
    cutoff = target.get("prediction_cutoff")
    if cutoff is not None and pd.notna(cutoff):
        cutoff = utc_time(cutoff)
        available = race_availability(results)
        prior &= available.notna() & (available <= cutoff)
    return prior.astype(bool)
