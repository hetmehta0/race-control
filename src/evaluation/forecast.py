"""Honest probabilistic scoring and as-of race forecast reconstruction.

These diagnostics never replace the existing model-selection backtest. A
reconstructed forecast is explicitly different from one saved before the race.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.features.historical import add_historical_features
from src.pipeline.contracts import (
    KEYS, PREDICTION_SCHEMA_VERSION, eligible_history, guard_cutoff,
    race_availability, race_order, utc_time, validate_field,
)

logger = logging.getLogger(__name__)
OUTCOMES = {
    "finish_position", "finish_status", "is_classified", "is_dnf", "is_dsq",
    "classified_rank", "points", "result_available_at", "actual_position",
}
# Race-observed weather must never be mistaken for a pre-race forecast. Even
# the available qualifying weather is not a verified historical race forecast.
WEATHER_OBSERVATIONS = {
    "rainfall", "air_temp", "track_temp", "humidity", "pressure", "wind_speed",
    "wind_direction", "weather_rain_probability", "weather_temperature",
}
SCORE_NAMES = (
    "mean_order_mae", "exact_position_accuracy", "mean_order_exact_position_accuracy", "grid_exact_position_accuracy",
    "mae", "grid_mae", "expected_finish_mae", "winner_brier", "winner_log_loss",
    "uniform_winner_brier", "uniform_winner_log_loss", "podium_brier",
    "podium_log_loss", "uniform_podium_brier", "uniform_podium_log_loss",
    "dnf_brier", "dnf_log_loss", "dnf_baseline_brier", "coverage_80",
)


def _binary_log_loss(probabilities: np.ndarray, outcomes: np.ndarray) -> float:
    p = np.clip(probabilities, 1e-12, 1 - 1e-12)
    return float(-np.mean(outcomes * np.log(p) + (1 - outcomes) * np.log1p(-p)))


def _probability(rows: pd.DataFrame, column: str) -> np.ndarray | None:
    if column not in rows or rows[column].isna().any():
        return None
    values = pd.to_numeric(rows[column], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError(f"{column} must contain finite probabilities in [0, 1]")
    return values


def _one_race(frame: pd.DataFrame, season: int | None, round_number: int | None) -> pd.DataFrame:
    selected = frame.copy()
    if season is not None:
        selected = selected[selected.season == season]
    if round_number is not None:
        selected = selected[selected["round"] == round_number]
    validate_field(selected)
    if len(selected[["season", "round"]].drop_duplicates()) != 1:
        raise ValueError("Choose exactly one race before comparing a forecast")
    return selected


def prepare_race_comparison(
    predictions: pd.DataFrame,
    actual: pd.DataFrame | None = None,
    *,
    season: int | None = None,
    round_number: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join one forecast to the exact observed field, without mutating either.

    Missing results remain unknown. Partial classifications can be displayed,
    but never receive an aggregate score. Mismatched dates/entrants raise rather
    than silently dropping drivers. Errors are prediction minus actual position.
    """
    rows = _one_race(predictions, season, round_number)
    # Reconstructed prediction frames may carry labels. Only the separate
    # actual argument is authoritative for this comparison.
    rows = rows.drop(columns=list(OUTCOMES & set(rows)), errors="ignore")
    if "predicted_position" not in rows:
        raise ValueError("Forecast has no predicted finishing order")
    if "grid_benchmark_position" not in rows:
        if "grid_position" not in rows:
            raise ValueError("Forecast has no qualifying-order benchmark")
        grid = pd.to_numeric(rows.get("qualifying_position", rows.grid_position), errors="coerce")
        if grid.isna().any() or (grid <= 0).any() or grid.duplicated().any():
            raise ValueError("Qualifying-order benchmark is incomplete")
        rows["grid_benchmark_position"] = grid.rank(method="first").astype(int)
    n = len(rows)
    for column in ("predicted_position", "grid_benchmark_position"):
        values = pd.to_numeric(rows[column], errors="coerce")
        if values.isna().any() or sorted(values) != list(range(1, n + 1)):
            raise ValueError(f"{column} must rank the complete driver field once")
    kinds = rows.get("forecast_kind", pd.Series("unspecified", index=rows.index)).fillna("unspecified").unique()
    if len(kinds) != 1:
        raise ValueError("Compare one forecast type at a time")
    summary: dict[str, Any] = {
        "season": int(rows.season.iloc[0]), "round": int(rows["round"].iloc[0]),
        "drivers": n, "forecast_kind": str(kinds[0]), "status": "awaiting_results",
        **dict.fromkeys(SCORE_NAMES),
    }
    rows["actual_position"] = np.nan
    rows["actual_dnf"] = np.nan
    if actual is not None and not actual.empty:
        observed = actual[(actual.season == summary["season"]) & (actual["round"] == summary["round"])].copy()
        if not observed.empty:
            validate_field(observed)
            if set(map(tuple, rows[KEYS].to_numpy())) != set(map(tuple, observed[KEYS].to_numpy())):
                raise ValueError("Forecast and result entrant fields differ; refresh matching race data")
            for frame in (rows, observed):
                if "race_start" not in frame or frame.race_start.isna().any():
                    raise ValueError("Race date is required to safely compare forecast and results")
                if frame.race_start.map(utc_time).nunique() != 1:
                    raise ValueError("Race has inconsistent scheduled dates")
            if utc_time(rows.race_start.iloc[0]) != utc_time(observed.race_start.iloc[0]):
                raise ValueError("Forecast and results refer to different race dates")
            if "finish_position" not in observed:
                summary["status"] = "incomplete_results"
            else:
                columns = KEYS + ["finish_position"] + (["is_dnf"] if "is_dnf" in observed else [])
                rows = rows.drop(columns=["actual_position", "actual_dnf"]).merge(
                    observed[columns].rename(columns={"finish_position": "actual_position", "is_dnf": "actual_dnf"}),
                    on=KEYS, validate="one_to_one", how="left",
                )
                if "actual_dnf" not in rows:
                    rows["actual_dnf"] = np.nan
                positions = pd.to_numeric(rows.actual_position, errors="coerce")
                known = positions.dropna()
                if ((known <= 0) | (known > n) | (known % 1 != 0)).any() or known.duplicated().any():
                    raise ValueError("Actual classification contains invalid or duplicate positions")
                rows["actual_position"] = positions
                summary["status"] = "complete" if positions.notna().all() else "incomplete_results"
    rows["prediction_error"] = rows.predicted_position - rows.actual_position
    rows["grid_error"] = rows.grid_benchmark_position - rows.actual_position
    rows["absolute_error"] = rows.prediction_error.abs()
    rows["grid_absolute_error"] = rows.grid_error.abs()
    if summary["status"] == "complete":
        summary["mae"] = float(rows.absolute_error.mean())
        summary["grid_mae"] = float(rows.grid_absolute_error.mean())
        summary["exact_position_accuracy"] = float(rows.prediction_error.eq(0).mean())
        summary["grid_exact_position_accuracy"] = float(rows.grid_error.eq(0).mean())
        if "expected_finish" in rows and rows.expected_finish.notna().all():
            expected = pd.to_numeric(rows.expected_finish, errors="raise")
            if not np.isfinite(expected).all() or ((expected < 1) | (expected > n)).any():
                raise ValueError("Expected finishes must be finite and inside the driver field")
            summary["expected_finish_mae"] = float((expected - rows.actual_position).abs().mean())
            ordered = rows.sort_values(["expected_finish", "driver_id"], kind="stable")
            mean_ranks = pd.Series(np.arange(1, n + 1), index=ordered.index).reindex(rows.index)
            summary["mean_order_mae"] = float((mean_ranks - rows.actual_position).abs().mean())
            summary["mean_order_exact_position_accuracy"] = float(mean_ranks.eq(rows.actual_position).mean())
        winner = rows.actual_position.eq(1).to_numpy(dtype=float)
        podium = rows.actual_position.le(min(3, n)).to_numpy(dtype=float)
        pwin = _probability(rows, "win_probability")
        ppodium = _probability(rows, "podium_probability")
        if pwin is not None:
            if not np.isclose(pwin.sum(), 1, atol=.001):
                raise ValueError("Win probabilities must sum to one for the full field")
            summary["winner_brier"] = float(np.sum((pwin - winner) ** 2))
            summary["winner_log_loss"] = float(-np.log(np.clip(pwin[winner == 1][0], 1e-12, 1)))
            summary["uniform_winner_brier"] = float(np.sum((1 / n - winner) ** 2))
            summary["uniform_winner_log_loss"] = float(np.log(n))
        if ppodium is not None:
            if not np.isclose(ppodium.sum(), min(3, n), atol=.001):
                raise ValueError("Podium probabilities must sum to the number of podium places")
            summary["podium_brier"] = float(np.mean((ppodium - podium) ** 2))
            summary["podium_log_loss"] = _binary_log_loss(ppodium, podium)
            uniform = np.full(n, min(3, n) / n)
            summary["uniform_podium_brier"] = float(np.mean((uniform - podium) ** 2))
            summary["uniform_podium_log_loss"] = _binary_log_loss(uniform, podium)
        pdnf = _probability(rows, "predicted_dnf_prob")
        if pdnf is not None and rows.actual_dnf.notna().all():
            if not rows.actual_dnf.isin([False, True, 0, 1]).all():
                raise ValueError("DNF outcomes must be Boolean or unknown")
            dnf = rows.actual_dnf.to_numpy(dtype=float)
            summary["dnf_brier"] = float(np.mean((pdnf - dnf) ** 2))
            summary["dnf_log_loss"] = _binary_log_loss(pdnf, dnf)
            prior = _probability(rows, "dnf_baseline_probability")
            if prior is not None:
                summary["dnf_baseline_brier"] = float(np.mean((prior - dnf) ** 2))
        if {"finish_p10", "finish_p90"}.issubset(rows) and rows[["finish_p10", "finish_p90"]].notna().all().all():
            low = pd.to_numeric(rows.finish_p10, errors="raise")
            high = pd.to_numeric(rows.finish_p90, errors="raise")
            if not np.isfinite(low).all() or not np.isfinite(high).all() or ((low < 1) | (high > n) | (low > high)).any():
                raise ValueError("Finish intervals must be ordered and inside the driver field")
            summary["coverage_80"] = float(((rows.actual_position >= low) & (rows.actual_position <= high)).mean())
    return rows.sort_values(["predicted_position", "driver_id"]).reset_index(drop=True), summary


def calibration_bins(probabilities: np.ndarray, outcomes: np.ndarray, bins: int = 10) -> list[dict[str, Any]]:
    """Equal-width reliability diagnostic; empty bins retain unknown rates."""
    p, y = np.asarray(probabilities, dtype=float), np.asarray(outcomes, dtype=float)
    if bins < 1 or p.shape != y.shape or p.ndim != 1:
        raise ValueError("Calibration requires aligned one-dimensional observations")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() or not np.isin(y, [0, 1]).all():
        raise ValueError("Calibration requires valid probabilities and binary outcomes")
    indices = np.minimum((p * bins).astype(int), bins - 1)
    return [{"lower": i / bins, "upper": (i + 1) / bins, "count": int((indices == i).sum()),
             "mean_probability": float(p[indices == i].mean()) if (indices == i).any() else None,
             "observed_frequency": float(y[indices == i].mean()) if (indices == i).any() else None}
            for i in range(bins)]


def run_forecast_backtest(
    dataset: pd.DataFrame,
    *,
    season: int | None = None,
    last_races: int | None = None,
    min_train_races: int = 20,
    simulations: int = 3000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Re-fit the fixed probabilistic model using only prior available results.

    Returns metrics, predictions, report. Selection filters only the scored
    races; it never removes earlier seasons from training. No target outcomes
    or observed target weather are passed to ``predict``.
    """
    from src.models.probabilistic import ProbabilisticRaceModel

    validate_field(dataset)
    required = {"available_at", "race_start", "result_available_at", "prediction_cutoff", "finish_position", "is_dnf"}
    if not required.issubset(dataset):
        raise ValueError("Timestamped qualifying, complete outcomes and prediction cutoffs are required")
    if min_train_races < 1 or (last_races is not None and last_races < 1):
        raise ValueError("Training and evaluation race counts must be positive")
    if race_availability(dataset).isna().any():
        raise ValueError("Every historical race needs complete outcome publication timestamps")
    if "finish_status" in dataset:
        running = dataset.finish_status.astype(str).str.strip().str.lower().str.fullmatch(r"finished|lapped|\+\d+ laps?")
        if (running & dataset.is_dnf.eq(True)).any():
            raise ValueError("Finished/lapped drivers marked DNF; refresh corrected historical features before evaluation")
    df = dataset.copy().reset_index(drop=True)
    for _, race in df.groupby(["season", "round"]):
        if race.prediction_cutoff.map(utc_time).nunique() != 1 or race.race_start.map(utc_time).nunique() != 1:
            raise ValueError("Each race needs one consistent cutoff and scheduled date")
        guard_cutoff(race, race.prediction_cutoff.iloc[0], race.race_start.iloc[0])
        if race.finish_position.isna().any() or race.is_dnf.isna().any():
            raise ValueError("Historical evaluation requires complete finish and DNF outcomes")
    # This function reconstructs EACH row's form using its own historical
    # cutoff. Computing once is cheaper than repeating the same reconstruction
    # per fold and does not expose later labels through the feature matrix.
    df = add_historical_features(df, df)
    keys = [key for key in race_order(df) if season is None or key[0] == season]
    if last_races is not None:
        keys = keys[-last_races:]
    predictions, metrics, skipped, folds = [], [], [], []
    reference_weather = {"dry": 1.0, "mixed": 0.0, "wet": 0.0,
                         "source": "historical_reference_no_archived_forecast"}
    for race_index, (year, rnd) in enumerate(keys):
        test = df[(df.season == year) & (df["round"] == rnd)].copy()
        train = df.loc[eligible_history(df, test.iloc[0])].copy()
        count = len(train[["season", "round"]].drop_duplicates())
        if count < min_train_races:
            skipped.append({"season": year, "round": rnd, "reason": f"Only {count} prior available races; need {min_train_races}"})
            continue
        logger.info("Probabilistic evaluation %s/%s: %s round %s (%s prior races)", race_index + 1, len(keys), year, rnd, count)
        inputs = test.drop(columns=list((OUTCOMES | WEATHER_OBSERVATIONS) & set(test)))
        model = ProbabilisticRaceModel(simulations=simulations, seed=seed).fit(train)
        pred = model.predict(inputs, weather=reference_weather)
        if set(map(tuple, pred[KEYS].to_numpy())) != set(map(tuple, test[KEYS].to_numpy())):
            raise ValueError("Probabilistic model changed the evaluation field")
        pred["forecast_kind"] = "retrospective_walk_forward"
        pred["model"] = "probabilistic_v1"
        pred["training_races"] = count
        pred["dnf_baseline_probability"] = (float(train.is_dnf.sum()) + .5) / (len(train) + 1)
        compared, scores = prepare_race_comparison(pred, test)
        scores.update(race_start=utc_time(test.race_start.iloc[0]).isoformat(), training_races=count)
        predictions.append(compared)
        metrics.append(scores)
        folds.append({"season": year, "round": rnd,
                      "prediction_cutoff": utc_time(test.prediction_cutoff.iloc[0]).isoformat(),
                      "training_races": count, "model_metadata": getattr(model, "metadata", {}).copy()})
    if not predictions:
        raise ValueError("No eligible races to evaluate; ingest more history or lower the minimum training count")
    predicted = pd.concat(predictions, ignore_index=True)
    scored = pd.DataFrame(metrics)
    report = {
        "model": "probabilistic_v1", "prediction_schema": PREDICTION_SCHEMA_VERSION,
        "forecast_kind": "retrospective_walk_forward", "evaluation_races": len(scored),
        "driver_race_rows": len(predicted), "min_train_races": min_train_races,
        "simulations": simulations, "seed": seed, "season_filter": season,
        "last_races": last_races, "skipped": skipped, "folds": folds,
        "date_start": scored.race_start.min(), "date_end": scored.race_start.max(),
        "metrics": {key: float(scored[key].mean()) if scored[key].notna().any() else None for key in SCORE_NAMES},
        "metric_definitions": {
            "mae": "Mean absolute error of the unique position-likelihood assignment, averaged equally across races",
            "expected_finish_mae": "Absolute error of the fractional expected finishing position",
            "winner_brier": "Multiclass Brier: sum across drivers, then mean across races; lower is better",
            "winner_log_loss": "Negative log probability assigned to actual winner; probabilities clipped to 1e-12 for scoring",
            "podium_brier": "Mean driver-wise Bernoulli Brier for top-three membership",
            "dnf_brier": "Mean driver-wise retirement Brier; reference is smoothed prior-training DNF prevalence",
            "coverage_80": "Fraction of actual positions inside inclusive simulated 10th–90th percentiles; discrete ranks may over-cover",
            "calibration": "Pooled driver-race reliability bins are descriptive, correlated observations; not evidence of calibrated probabilities",
        },
        "weather": reference_weather,
        "weather_caveat": "No as-of archived forecast supplied. The simulation's dry reference uses pooled historical conditions; wet/mixed effects are scenario assumptions, not validated historical weather forecasts.",
        "availability_provenance": sorted(df.get("availability_source", pd.Series("source timestamps", index=df.index)).dropna().astype(str).unique().tolist()),
        "archive_limitations": "Historical archives may contain later amendments. Schedule-derived availability cannot recover original publication times. These are retrospective reconstructions, not forecasts recorded before each race.",
        "selection": "Fixed model/settings; all prior available races used for training. This report does not select a model or replace the existing calibration/evaluation benchmark.",
        "calibration": {
            "winner": calibration_bins(predicted.win_probability.to_numpy(), predicted.actual_position.eq(1).to_numpy()),
            "podium": calibration_bins(predicted.podium_probability.to_numpy(), predicted.actual_position.le(3).to_numpy()),
            "dnf": calibration_bins(predicted.predicted_dnf_prob.to_numpy(), predicted.actual_dnf.to_numpy()),
        },
    }
    return scored, predicted, report
