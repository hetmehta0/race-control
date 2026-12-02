"""Time-aware walk-forward validation for F1 race data."""

from __future__ import annotations

from typing import Iterator

import pandas as pd
from src.pipeline.contracts import race_order, race_availability, utc_time


def walk_forward_splits(
    df: pd.DataFrame,
    min_train_races: int = 40,
    val_window: int = 5,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Generate chronological train/validation splits.

    Each split trains on all prior races and validates on the next
    `val_window` races. Drivers from the same race always stay together.
    """
    if min_train_races < 1 or val_window < 1:
        raise ValueError("Race windows must be positive")
    df = df.copy()
    race_keys = race_order(df)
    df["race_key"] = list(zip(df["season"], df["round"]))
    total = len(race_keys)

    start = min_train_races
    while start < total:
        train_keys = set(race_keys[:start])
        val_keys = set(race_keys[start:start + val_window])

        train_df = df[df["race_key"].isin(train_keys)].drop(columns=["race_key"])
        val_df = df[df["race_key"].isin(val_keys)].drop(columns=["race_key"])

        yield train_df, val_df

        start += val_window


def check_leakage(train_df: pd.DataFrame, val_df: pd.DataFrame) -> list[str]:
    """Verify no future race data leaked into training set."""
    issues = []

    if "race_start" in train_df and "race_start" in val_df:
        race_order(train_df)
        race_order(val_df)
        train_max = train_df["race_start"].map(utc_time)
        val_min = val_df["race_start"].map(utc_time)
    else:
        train_max = train_df["season"] * 100 + train_df["round"]
        val_min = val_df["season"] * 100 + val_df["round"]

    if train_max.max() >= val_min.min():
        issues.append(
            f"Temporal leakage: train max race_key {train_max.max()} >= "
            f"val min race_key {val_min.min()}"
        )

    train_race_keys = set(zip(train_df["season"], train_df["round"]))
    val_race_keys = set(zip(val_df["season"], val_df["round"]))
    overlap = train_race_keys & val_race_keys
    if overlap:
        issues.append(f"Race overlap between train and val: {overlap}")

    if "prediction_cutoff" in val_df and "result_available_at" in train_df:
        available = race_availability(train_df)
        cutoff = val_df["prediction_cutoff"].map(utc_time).min()
        if available.isna().any() or (available > cutoff).any():
            issues.append("Training outcomes unavailable before validation cutoff")

    return issues
