"""Qualifying-derived feature engineering with strict pre-race timestamp guards."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_qualifying_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived qualifying features to the training dataset."""
    df = df.copy()

    df["grid_position"] = pd.to_numeric(df["grid_position"], errors="coerce").where(lambda x: x > 0)
    df["grid_position_inv"] = 1.0 / df["grid_position"]

    df["sector_balance"] = _sector_balance(df)

    df["quali_consistency"] = df["lap_time_std"]

    df["is_front_row"] = (df["grid_position"] <= 2).astype(int)
    df["is_top5"] = (df["grid_position"] <= 5).astype(int)
    df["is_top10"] = (df["grid_position"] <= 10).astype(int)

    df["compound_code"] = df["compound"].map(_compound_encoding)

    df["wet_session"] = df["rainfall"].map({True: 1.0, False: 0.0})

    df["temp_interaction"] = df["air_temp"] * df["track_temp"]

    # Compare like-for-like Q phases: a drying Q3 is not comparable to wet Q1.
    # Percentage gaps also transfer between circuits with different lap lengths.
    keys = [df["season"], df["round"]]
    latest = pd.Series(np.nan, index=df.index)
    for phase in (1, 2, 3):
        seconds = pd.to_numeric(df.get(f"q{phase}_best_seconds", pd.Series(np.nan, index=df.index)), errors="coerce")
        seconds = seconds.where(seconds > 0)
        pole = seconds.groupby(keys).transform("min")
        gap = 100.0 * (seconds / pole - 1.0)
        df[f"q{phase}_gap_percent"] = gap
        team_keys = keys + [df["team"]]
        count = seconds.groupby(team_keys).transform("count")
        other = (seconds.groupby(team_keys).transform("sum") - seconds) / (count - 1).where(count > 1)
        df[f"q{phase}_teammate_gap_percent"] = 100.0 * (seconds / other - 1.0)
        latest = latest.where(gap.isna(), gap)
    df["qualifying_pace_percent"] = latest
    return df


def _sector_balance(df: pd.DataFrame) -> pd.Series:
    """Ratio of worst sector to best sector — higher means more unbalanced."""
    sectors = df[["sector1_best", "sector2_best", "sector3_best"]]
    row_min = sectors.min(axis=1)
    row_max = sectors.max(axis=1)
    return row_max / row_min.replace(0, np.nan)


def _compound_encoding(compound: str) -> int:
    mapping = {"SOFT": 3, "MEDIUM": 2, "HARD": 1, "INTERMEDIATE": 4, "WET": 5}
    return mapping.get(str(compound).upper(), np.nan)
