"""2025 → 2026 regulation-era pace normalisation.

Uses the Australian GP as a reference anchor: compare team pace indices
between 2025 and 2026 AUS, then adjust historical pace-sensitive features
so pre-2026 data can be used without era distortion.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import SHRINKAGE_K, PACE_SENSITIVE_FEATURES, RATIO_FEATURES, REFERENCE_RACE

logger = logging.getLogger(__name__)


def compute_pace_index(race_laps: pd.DataFrame, season: int, round_num: int) -> pd.DataFrame:
    """Compute per-team pace index for a specific race.

    pace_index = median(team clean laps) / median(field clean laps)
    Values > 1.0 mean slower than field average.
    """
    laps = race_laps[
        (race_laps["IsAccurate"] == True) &
        (race_laps["LapSeconds"].notna()) &
        (race_laps["LapSeconds"] > 0)
    ].copy()

    if laps.empty:
        logger.warning("No clean laps for pace index: season=%d round=%d", season, round_num)
        return pd.DataFrame(columns=["team", "pace_index", "n_clean_laps"])

    field_median = laps["LapSeconds"].median()

    team_stats = laps.groupby("Team").agg(
        team_median=("LapSeconds", "median"),
        n_clean_laps=("LapSeconds", "count"),
    ).reset_index()

    team_stats["pace_index"] = team_stats["team_median"] / field_median
    team_stats.rename(columns={"Team": "team"}, inplace=True)

    return team_stats[["team", "pace_index", "n_clean_laps"]]


def compute_regulation_deltas(
    pace_2025: pd.DataFrame,
    pace_2026: pd.DataFrame,
    shrinkage_k: int = SHRINKAGE_K,
) -> pd.DataFrame:
    """Compute per-team regulation shift delta with shrinkage.

    delta = pace_index_2026 - pace_index_2025
    Shrunk toward the field-wide median delta for robustness.
    """
    merged = pace_2025.merge(
        pace_2026,
        on="team",
        suffixes=("_2025", "_2026"),
        how="outer",
    )

    merged["raw_delta"] = merged["pace_index_2026"] - merged["pace_index_2025"]

    median_delta = merged["raw_delta"].median()

    n = merged["n_clean_laps_2026"].fillna(0)
    w = n / (n + shrinkage_k)
    merged["shrunk_delta"] = w * merged["raw_delta"] + (1 - w) * median_delta

    merged["norm_confidence"] = w

    merged["shrunk_delta"] = merged["shrunk_delta"].fillna(median_delta)
    merged["norm_confidence"] = merged["norm_confidence"].fillna(0.0)

    return merged[["team", "pace_index_2025", "pace_index_2026",
                    "raw_delta", "shrunk_delta", "norm_confidence"]]


def apply_normalisation(
    df: pd.DataFrame,
    deltas: pd.DataFrame,
    pace_2025: pd.DataFrame,
    pace_2026: pd.DataFrame,
    target_season: int = 2026,
) -> pd.DataFrame:
    """Adjust pace-sensitive features for regulation-era shift.

    Only applies to rows from seasons before target_season.
    Keeps raw features alongside normalised versions for ablation.
    """
    df = df.copy()

    delta_map = deltas.set_index("team")["shrunk_delta"].to_dict()
    conf_map = deltas.set_index("team")["norm_confidence"].to_dict()

    pace_2025_map = pace_2025.set_index("team")["pace_index"].to_dict()
    pace_2026_map = pace_2026.set_index("team")["pace_index"].to_dict()

    pre_2026_mask = df["season"] < target_season

    df["norm_confidence"] = df["team"].map(conf_map).fillna(0.0)

    for feat in PACE_SENSITIVE_FEATURES:
        if feat not in df.columns:
            continue
        raw_col = f"{feat}_raw"
        df[raw_col] = df[feat]

        team_delta = df["team"].map(delta_map).fillna(0.0)
        df.loc[pre_2026_mask, feat] = df.loc[pre_2026_mask, feat] + team_delta[pre_2026_mask]

    for feat in RATIO_FEATURES:
        if feat not in df.columns:
            continue
        raw_col = f"{feat}_raw"
        df[raw_col] = df[feat]

        pi_2025 = df["team"].map(pace_2025_map).fillna(1.0)
        pi_2026 = df["team"].map(pace_2026_map).fillna(1.0)
        ratio = pi_2026 / pi_2025.replace(0, 1.0)

        df.loc[pre_2026_mask, feat] = df.loc[pre_2026_mask, feat] * ratio[pre_2026_mask]

    return df


def build_normalisation_from_reference(
    race_laps_2025: pd.DataFrame,
    race_laps_2026: pd.DataFrame,
) -> pd.DataFrame:
    """End-to-end: compute pace indices and deltas from two reference-race lap datasets."""
    ref = REFERENCE_RACE
    pace_2025 = compute_pace_index(race_laps_2025, ref["season_2025"], ref["round_2025"])
    pace_2026 = compute_pace_index(race_laps_2026, ref["season_2026"], ref["round_2026"])
    return compute_regulation_deltas(pace_2025, pace_2026)
