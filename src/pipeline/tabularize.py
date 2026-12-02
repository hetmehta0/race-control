"""Transform raw FastF1 data into canonical tabular format.

Produces one training row per (driver, race) with only pre-race-available features
joined to the race outcome label.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from src.pipeline.contracts import validate_field


def build_race_meta(quali_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate qualifying data into per-race metadata."""
    if quali_df.empty:
        return pd.DataFrame()

    validate_field(quali_df)

    meta = quali_df.groupby(["season", "round"]).agg(
        pole_time=("best_lap_seconds", "min"),
        field_median_time=("best_lap_seconds", "median"),
        num_drivers=("driver_id", "nunique"),
        air_temp=("air_temp", "first"),
        track_temp=("track_temp", "first"),
        humidity=("humidity", "first"),
        rainfall=("rainfall", "first"),
    ).reset_index()

    return meta


def build_quali_driver(quali_df: pd.DataFrame, race_meta: pd.DataFrame) -> pd.DataFrame:
    """Build the driver-level qualifying feature table with gaps and ratios."""
    if quali_df.empty or race_meta.empty:
        return pd.DataFrame()

    df = quali_df.merge(
        race_meta[["season", "round", "pole_time", "field_median_time"]],
        on=["season", "round"],
        how="left",
        validate="many_to_one",
    )

    df["gap_to_pole_seconds"] = df["best_lap_seconds"] - df["pole_time"]

    teammate_best = df.groupby(["season", "round", "team"])["best_lap_seconds"].transform("min")
    df["gap_to_teammate_seconds"] = df["best_lap_seconds"] - teammate_best

    df["pace_ratio_to_field"] = df["best_lap_seconds"] / df["field_median_time"]

    df.drop(columns=["pole_time", "field_median_time"], inplace=True)

    return df


def build_race_result(results_df: pd.DataFrame) -> pd.DataFrame:
    """Standardize race result labels and add encoding for two-stage target."""
    if results_df.empty:
        return pd.DataFrame()

    df = results_df.copy()
    validate_field(df)
    if "finish_status" in df:
        # Repair older local imports without redownloading source records.
        # Official classification and completion are separate: do not use a
        # numeric position alone to reinterpret a classified retirement.
        completed = df.finish_status.isin(["Finished", "Lapped"]) | df.finish_status.astype(str).str.fullmatch(r"\+\d+ Laps?")
        df.loc[completed, "is_dnf"] = False
        df.loc[completed, "is_classified"] = True
    if df["finish_position"].isna().any() or (df["finish_position"] <= 0).any():
        raise ValueError("Missing official finishing classification")
    if df.duplicated(["season", "round", "finish_position"]).any():
        raise ValueError("Duplicate official finishing positions")

    classified = df[df["is_classified"]].copy()
    classified["classified_rank"] = classified.groupby(["season", "round"])["finish_position"].rank(
        method="min"
    ).astype(int)

    df = df.merge(
        classified[["season", "round", "driver_id", "classified_rank"]],
        on=["season", "round", "driver_id"],
        how="left",
        validate="one_to_one",
    )

    total_drivers = df.groupby(["season", "round"])["driver_id"].transform("count")
    df["classified_rank"] = df["classified_rank"].fillna(total_drivers)

    return df


def build_training_dataset(
    quali_driver: pd.DataFrame,
    race_result: pd.DataFrame,
) -> pd.DataFrame:
    """Join qualifying features to race labels on (season, round, driver_id).

    Returns one row per driver-race with features and target columns.
    """
    if quali_driver.empty or race_result.empty:
        return pd.DataFrame()

    join_keys = ["season", "round", "driver_id"]

    label_cols = [
        "finish_position", "finish_status", "is_classified",
        "is_dnf", "is_dsq", "classified_rank", "points",
    ]

    validate_field(quali_driver)
    validate_field(race_result)
    # Labels define the observed historical field; retain entrants with no Q laps.
    # Never silently shrink a race through an inner join.
    context = [c for c in ["team", "team_key", "circuit_id", "circuit_key", "race_start", "result_available_at"]
               if c in race_result and c not in quali_driver]
    dataset = race_result[join_keys + label_cols + context].merge(
        quali_driver,
        on=join_keys,
        how="left",
        validate="one_to_one",
    )

    # Restore metadata for an entrant missing from the qualifying table. Outcomes
    # supply identity/metadata only; actual race grid is never used as a feature.
    indexed_results = race_result.set_index(join_keys)
    row_keys = pd.MultiIndex.from_frame(dataset[join_keys])
    for col in ["team", "team_key", "circuit_id", "circuit_key", "race_start"]:
        if col in indexed_results:
            values = indexed_results[col].reindex(row_keys).to_numpy()
            if col in dataset:
                dataset[col] = dataset[col].where(dataset[col].notna(), values)
            else:
                dataset[col] = values
    if "available_at" in dataset:
        dataset["available_at"] = dataset.groupby(["season", "round"])["available_at"].transform("max")
    if "available_at" in dataset and "race_start" in dataset:
        dataset["prediction_cutoff"] = pd.to_datetime(dataset["race_start"], utc=True) - pd.Timedelta(hours=1)
        available = pd.to_datetime(dataset["available_at"], utc=True)
        cutoff = pd.to_datetime(dataset["prediction_cutoff"], utc=True)
        if (available > cutoff).any():
            raise ValueError("Qualifying ended after pre-race cutoff; this race cannot be evaluated")

    if "grid_position" not in dataset:
        dataset["grid_position"] = np.nan
    dataset.sort_values(["season", "round", "grid_position"], inplace=True)
    dataset.reset_index(drop=True, inplace=True)

    _validate_training_dataset(dataset)

    return dataset


def save_tables(
    race_meta: pd.DataFrame,
    quali_driver: pd.DataFrame,
    race_result: pd.DataFrame,
    dataset: pd.DataFrame,
    output_dir,
) -> None:
    """Persist canonical tables as parquet files."""
    from pathlib import Path
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    race_meta.to_parquet(output_dir / "race_meta.parquet", index=False)
    quali_driver.to_parquet(output_dir / "quali_driver.parquet", index=False)
    race_result.to_parquet(output_dir / "race_result.parquet", index=False)
    dataset.to_parquet(output_dir / "training_dataset.parquet", index=False)


def load_tables(input_dir) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load canonical tables from parquet files."""
    from pathlib import Path
    input_dir = Path(input_dir)

    return (
        pd.read_parquet(input_dir / "race_meta.parquet"),
        pd.read_parquet(input_dir / "quali_driver.parquet"),
        pd.read_parquet(input_dir / "race_result.parquet"),
        pd.read_parquet(input_dir / "training_dataset.parquet"),
    )


def _validate_training_dataset(df: pd.DataFrame) -> None:
    """Raise on critical join issues."""
    dupes = df.duplicated(subset=["season", "round", "driver_id"]).sum()
    if dupes > 0:
        raise ValueError(
            f"Training dataset has {dupes} duplicate (season, round, driver_id) rows"
        )
