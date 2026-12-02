"""Cutoff-safe driver/team form, ordered by event time instead of round number."""
from __future__ import annotations

import numpy as np
import pandas as pd
from src.pipeline.contracts import eligible_history, race_order, validate_field


def add_historical_features(df, race_results_full, decay_alpha=0.15):
    validate_field(df)
    out = df.copy()
    if not 0 < decay_alpha <= 1:
        raise ValueError("decay_alpha must be in (0, 1]")
    results = race_results_full.copy()
    if not results.empty:
        validate_field(results)
        order = {key: i for i, key in enumerate(race_order(results))}
        results["_order"] = [order[key] for key in zip(results.season, results["round"])]
        size = results.groupby(["season", "round"])["driver_id"].transform("size")
        results["_finish_fraction"] = results.finish_position / size
        grid = pd.to_numeric(results.get("grid_position", pd.Series(np.nan, index=results.index)), errors="coerce")
        # This is gain relative to the input qualifying/grid proxy, never a future grid.
        results["_grid_gain"] = grid.where(grid > 0) - results.finish_position
    rows = []
    histories = {}
    for _, row in out.iterrows():
        cache_key = (row["season"], row["round"], str(row.get("prediction_cutoff")), str(row.get("race_start")))
        if cache_key not in histories:
            histories[cache_key] = results.loc[eligible_history(results, row)] if not results.empty else results
        past = histories[cache_key]
        features = {}
        team_col = "team_key" if "team_key" in past and pd.notna(row.get("team_key")) else "team"
        for prefix, col in [("driver", "driver_id"), ("team", team_col)]:
            entity = past[past[col] == row[col]] if not past.empty else past
            # Aggregate teammates within each race before weighting.
            agg = entity.groupby("_order", sort=True).agg(
                finish=("finish_position", "mean"), dnf=("is_dnf", "mean"),
                fraction=("_finish_fraction", "mean"), gain=("_grid_gain", "mean"),
                season=("season", "first"),
            ) if not entity.empty else pd.DataFrame(columns=["finish", "dnf", "fraction", "gain", "season"])
            n = len(agg)
            weights = (1 - decay_alpha) ** np.arange(n - 1, -1, -1)
            def weighted(column):
                valid = agg[column].notna().to_numpy()
                return float(np.average(agg.loc[valid, column], weights=weights[valid])) if valid.any() else np.nan
            form = weighted("finish")
            features[f"{prefix}_rolling_finish_avg"] = form
            features[f"{prefix}_rolling_dnf_rate"] = weighted("dnf")
            features[f"{prefix}_prior_race_count"] = n
            features[f"{prefix}_rolling_finish_fraction"] = weighted("fraction")
            features[f"{prefix}_rolling_grid_gain"] = weighted("gain")
            features[f"{prefix}_recent_finish_avg"] = agg.finish.tail(5).mean()
            current = agg[agg.season == row["season"]]
            features[f"{prefix}_current_season_finish_avg"] = current.finish.tail(5).mean()
            features[f"{prefix}_current_season_race_count"] = len(current)
            circuit_col = "circuit_key" if "circuit_key" in entity and pd.notna(row.get("circuit_key")) else "circuit_id"
            circuit = entity[entity[circuit_col] == row[circuit_col]] if (
                circuit_col in entity and pd.notna(row.get(circuit_col))
            ) else entity.iloc[:0]
            circuit_avg = circuit.groupby("_order").finish_position.mean() if not circuit.empty else pd.Series(dtype=float)
            m = len(circuit_avg)
            features[f"{prefix}_circuit_finish_avg"] = (circuit_avg.sum() + 5 * form) / (m + 5) if n else np.nan
            features[f"{prefix}_circuit_race_count"] = m
        rows.append(features)
    for col in rows[0]:
        out[col] = [row[col] for row in rows]
    return out
