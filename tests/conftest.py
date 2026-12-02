"""Shared synthetic data fixtures for all tests."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def quali_df():
    """Synthetic qualifying data for 2 races, 4 drivers each."""
    np.random.seed(42)
    rows = []
    for rnd in [1, 2]:
        pole = 80.0 + np.random.rand()
        for i, (drv, team) in enumerate([
            ("VER", "Red Bull"), ("HAM", "Mercedes"),
            ("LEC", "Ferrari"), ("NOR", "McLaren"),
        ]):
            lap = pole + i * 0.3 + np.random.rand() * 0.1
            rows.append({
                "season": 2024, "round": rnd, "driver_id": drv, "team": team,
                "grid_position": i + 1,
                "best_lap_seconds": lap,
                "sector1_best": lap * 0.30,
                "sector2_best": lap * 0.35,
                "sector3_best": lap * 0.35,
                "compound": "SOFT",
                "lap_count": 5 + i,
                "lap_time_std": 0.1 + i * 0.02,
                "q1_best_seconds": lap + 0.5,
                "q2_best_seconds": lap + 0.2,
                "q3_best_seconds": lap,
                "air_temp": 25.0, "track_temp": 40.0,
                "humidity": 50.0, "rainfall": False,
            })
    return pd.DataFrame(rows)


@pytest.fixture
def results_df():
    """Synthetic race results matching the quali_df fixture."""
    rows = []
    for rnd in [1, 2]:
        for i, (drv, team) in enumerate([
            ("VER", "Red Bull"), ("HAM", "Mercedes"),
            ("LEC", "Ferrari"), ("NOR", "McLaren"),
        ]):
            is_dnf = (drv == "NOR" and rnd == 2)
            rows.append({
                "season": 2024, "round": rnd, "driver_id": drv, "team": team,
                "finish_position": i + 1 if not is_dnf else 4,
                "finish_status": "Retired" if is_dnf else "Finished",
                "is_classified": not is_dnf,
                "is_dnf": is_dnf,
                "is_dsq": False,
                "points": max(0, 25 - i * 7) if not is_dnf else 0,
            })
    return pd.DataFrame(rows)


@pytest.fixture
def race_laps_df():
    """Synthetic race laps for pace index calculations."""
    np.random.seed(42)
    rows = []
    teams = ["Red Bull", "Mercedes", "Ferrari", "McLaren"]
    for team in teams:
        base = 82.0 + teams.index(team) * 0.5
        for lap_num in range(1, 21):
            rows.append({
                "driver_id": team[:3].upper(),
                "Team": team,
                "LapNumber": lap_num,
                "LapSeconds": base + np.random.randn() * 0.3,
                "Compound": "MEDIUM",
                "TyreLife": lap_num,
                "IsAccurate": True,
            })
    return pd.DataFrame(rows)


@pytest.fixture
def training_dataset(quali_df, results_df):
    """Build a minimal training dataset through the tabularize pipeline."""
    from src.pipeline.tabularize import (
        build_race_meta, build_quali_driver,
        build_race_result, build_training_dataset,
    )
    race_meta = build_race_meta(quali_df)
    quali_driver = build_quali_driver(quali_df, race_meta)
    race_result = build_race_result(results_df)
    return build_training_dataset(quali_driver, race_result)


@pytest.fixture
def featured_dataset(training_dataset, results_df):
    """Training dataset with qualifying and historical features added."""
    from src.features.qualifying import add_qualifying_features
    from src.features.historical import add_historical_features
    df = add_qualifying_features(training_dataset)
    df = add_historical_features(df, results_df)
    return df
