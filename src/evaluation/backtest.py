"""Race-level chronological calibration and untouched evaluation races."""
from __future__ import annotations
import logging
import numpy as np
import pandas as pd
from src.features.historical import add_historical_features
from src.models.simple import FormRidge, baseline_prediction
from src.models.two_stage import TwoStagePredictor
from src.models.finish_regressor import RegularizedFinish
from src.pipeline.contracts import (validate_field, guard_cutoff, utc_time, KEYS,
                                    race_order, race_availability, eligible_history,
                                    PREDICTION_SCHEMA_VERSION)
from src.evaluation.metrics import evaluate_all_races

MODELS = ("grid_baseline", "recent_form", "form_ridge", "existing_two_stage", "two_stage", "regularized_finish")
logger = logging.getLogger(__name__)


def fit_predict(name, train, test):
    if name in ("grid_baseline", "recent_form"):
        return baseline_prediction(test, name)
    if name == "form_ridge":
        return FormRidge().fit(train).predict(test)
    if name == "regularized_finish":
        return RegularizedFinish().fit(train).predict(test)
    if name == "two_stage":
        # Test labels NEVER enter fitting or early stopping.
        return TwoStagePredictor().fit(train).predict(test)
    if name == "existing_two_stage":
        # Retain the original feature set, classified-only rank target and
        # exponential relevance gains, with the shared data/cutoff fixes applied.
        predictor = TwoStagePredictor()
        predictor.rank_model.feature_cols = [c for c in predictor.rank_model.feature_cols if c not in {
            "driver_circuit_finish_avg", "team_circuit_finish_avg", "team_rolling_dnf_rate"}]
        classified = train[train.is_classified].copy()
        if classified.empty:
            raise ValueError("Existing model has no classified training outcomes")
        max_label = int(classified.groupby(["season", "round"])["classified_rank"].max().max())
        predictor.rank_model.params["label_gain"] = [2**i - 1 for i in range(max_label + 1)]
        predictor.dnf_model.fit(train)
        predictor.rank_model.fit(classified.drop(columns=["finish_position"]))
        return predictor.predict(test)
    raise ValueError(f"Unknown model: {name}")


def choose_model(metrics):
    """Prefer grid unless paired calibration races support a meaningful gain."""
    pivot = metrics.pivot(index=["season", "round"], columns="model", values="mae")
    pivot = pivot.reindex(pd.MultiIndex.from_tuples(race_order(metrics), names=["season", "round"]))
    if pivot.reindex(columns=MODELS).isna().any().any():
        raise ValueError("Selection requires every candidate on the same calibration races")
    chosen = "grid_baseline"
    best = pivot[chosen].mean()
    decisions = {}
    rng = np.random.default_rng(42)
    base_rho = metrics.loc[metrics.model == "grid_baseline", "spearman_rho"].mean()
    # Consecutive races share weather/form/regulation effects. Resample short
    # blocks and use a family-wise upper bound across the fixed candidate set.
    n = len(pivot)
    if n == 0:
        raise ValueError("Selection requires calibration races")
    block = min(3, n)
    starts = rng.integers(0, n, size=(2000, (n + block - 1) // block))
    indices = ((starts[..., None] + np.arange(block)) % n).reshape(2000, -1)[:, :n]
    upper_quantile = 1 - .05 / (len(MODELS) - 1)
    for name in MODELS[1:]:
        diff = (pivot[name] - pivot.grid_baseline).to_numpy()
        upper = float(np.quantile(diff[indices].mean(axis=1), upper_quantile))
        rho = metrics.loc[metrics.model == name, "spearman_rho"].mean()
        credible = len(diff) >= 10 and diff.mean() < -0.1 and upper < 0 and rho >= base_rho
        decisions[name] = {"paired_mae_delta": float(diff.mean()), "bootstrap_upper_95": upper,
                           "bootstrap_method": f"paired circular blocks of {block} races; family-wise 95% upper bound",
                           "credible_on_calibration": bool(credible)}
        if credible and pivot[name].mean() < best:
            chosen, best = name, pivot[name].mean()
    return chosen, decisions


def paired_evaluation_comparisons(metrics, selected):
    """Descriptive intervals; these never alter the frozen historical selection.

    The selected model is frozen using the earlier calibration period. Short
    circular blocks preserve some race-to-race correlation; the intervals do
    not account for retrospective source revisions or future regulation shifts.
    """
    pivot = metrics.pivot(index=["season", "round"], columns="model", values="mae")
    pivot = pivot.reindex(pd.MultiIndex.from_tuples(race_order(metrics), names=["season", "round"]))
    n = len(pivot)
    if not n or pivot.reindex(columns=[selected, "grid_baseline", "existing_two_stage"]).isna().any().any():
        raise ValueError("Paired evaluation requires complete predictions for the same races")
    block = min(3, n)
    rng = np.random.default_rng(1948)
    starts = rng.integers(0, n, size=(5000, (n + block - 1) // block))
    indices = ((starts[..., None] + np.arange(block)) % n).reshape(5000, -1)[:, :n]
    result = {}
    for reference in ("grid_baseline", "existing_two_stage"):
        difference = (pivot[selected] - pivot[reference]).to_numpy()
        interval = np.quantile(difference[indices].mean(axis=1), [.025, .975])
        result[reference] = {
            "selected_model": selected, "races": n,
            "mean_mae_delta": float(difference.mean()),
            "mae_delta_interval_95": interval.tolist(),
            "method": f"paired circular {block}-race block bootstrap; 5,000 shared draws; descriptive pointwise 95% interval",
        }
    return result


def monitoring_guards(predictions, selected):
    """Dated baseline fallbacks for *later* forecasts, never rescored backtests.

    This monitoring policy is not itself an evaluated walk-forward model.
    Every contributing outcome must be known before the guard can be applied.
    """
    guards = []
    if selected == "grid_baseline":
        return guards
    scored = predictions[predictions.phase == "evaluation"]
    for season, group in scored.groupby("season"):
        metrics = evaluate_all_races_by_model(group)
        comparison = paired_evaluation_comparisons(metrics, selected)["grid_baseline"]
        if (comparison["races"] >= 10 and comparison["mean_mae_delta"] > .1
                and comparison["mae_delta_interval_95"][0] > 0):
            available = race_availability(group[group.model == selected])
            if available.isna().any():
                continue
            guards.append({
                "season": int(season), "assessed_model": selected,
                "fallback_model": "grid_baseline", "races": comparison["races"],
                "available_at": available.max().isoformat(),
                "last_race_start": pd.to_datetime(group.race_start, utc=True).max().isoformat(),
                "comparison": comparison,
                "reason": "Completed current-season races favour qualifying order; prospective baseline fallback",
            })
    return guards


def prediction_model(report, target):
    """Choose only from evidence available before this particular prediction."""
    cutoff, start = utc_time(target["prediction_cutoff"]), utc_time(target["race_start"])
    if (not report or report.get("prediction_schema") != PREDICTION_SCHEMA_VERSION
            or utc_time(report["selection_available_at"]) > cutoff
            or utc_time(report["selection_race_start"]) >= start):
        return "grid_baseline", "No compatible calibration evidence available by cutoff"
    selected = report["selected_model"]
    for guard in report.get("monitoring_guards", []):
        if (guard["season"] == int(target["season"]) and guard["assessed_model"] == selected
                and guard["races"] >= 10 and guard["comparison"]["mean_mae_delta"] > .1
                and guard["comparison"]["mae_delta_interval_95"][0] > 0
                and utc_time(guard["available_at"]) <= cutoff
                and utc_time(guard["last_race_start"]) < start):
            return "grid_baseline", guard["reason"]
    return selected, "Model selected on earlier calibration races"


def run_backtest(dataset, min_train_races=40, tuning_races=10):
    validate_field(dataset)
    required = {"available_at", "race_start", "result_available_at", "prediction_cutoff"}
    if not required.issubset(dataset):
        raise ValueError("Re-ingest data: timestamped availability and pre-race cutoffs are required")
    if min_train_races < 1 or tuning_races < 1:
        raise ValueError("Race counts must be positive")
    df = dataset.copy()
    keys = race_order(df)
    order = {key: i for i, key in enumerate(keys)}
    df["_chronology"] = [order[key] for key in zip(df.season, df["round"])]
    df = df.sort_values(["_chronology", "driver_id"]).drop(columns="_chronology")
    race_available = race_availability(df)
    if race_available.isna().any():
        raise ValueError("Complete outcome publication timestamps are required for every evaluated race")
    for _, race in df.groupby(["season", "round"]):
        if race.prediction_cutoff.nunique() != 1:
            raise ValueError("One prediction cutoff required per race")
        guard_cutoff(race, race.prediction_cutoff.iloc[0], race.race_start.iloc[0])
    # Never trust stale history/normalisation artifacts from an earlier code version.
    df = add_historical_features(df, df)
    if len(keys) <= min_train_races + tuning_races:
        raise ValueError(f"Need more than {min_train_races + tuning_races} complete races")
    predictions = []
    selected = None
    decisions = {}
    for i, (season, rnd) in enumerate(keys[min_train_races:], start=min_train_races):
        test = df[(df.season == season) & (df["round"] == rnd)].copy()
        if test.prediction_cutoff.nunique() != 1 or test.race_start.nunique() != 1:
            raise ValueError("One scheduled time and cutoff required per race")
        cutoff = guard_cutoff(test, test.prediction_cutoff.iloc[0], test.race_start.iloc[0])
        train = df[eligible_history(df, test.iloc[0])].copy()
        validate_field(train)
        phase = "calibration" if i < min_train_races + tuning_races else "evaluation"
        logger.info("Backtest %s/%s: %s season %s round %s (%s training rows)",
                    i - min_train_races + 1, len(keys) - min_train_races,
                    phase, season, rnd, len(train))
        if phase == "evaluation" and selected is None:
            calibration_predictions = pd.concat(predictions, ignore_index=True)
            if (calibration_predictions.result_available_at.map(utc_time) > cutoff).any():
                selected = "grid_baseline"
                decisions = {"reason": "calibration outcomes not all available before evaluation began"}
            else:
                calibration = evaluate_all_races_by_model(calibration_predictions)
                selected, decisions = choose_model(calibration)
        for name in MODELS:
            pred = fit_predict(name, train, test)
            if set(map(tuple, pred[KEYS].to_numpy())) != set(map(tuple, test[KEYS].to_numpy())):
                raise ValueError("Model changed the evaluation driver field")
            pred["model"], pred["phase"] = name, phase
            predictions.append(pred)
    predictions = pd.concat(predictions, ignore_index=True)
    metrics = evaluate_all_races_by_model(predictions)
    evaluation = metrics[metrics.phase == "evaluation"]
    summary = evaluation.groupby("model")[["mae", "spearman_rho", "winner_accuracy", "podium_overlap"]].mean()
    evaluated = predictions[predictions.phase == "evaluation"]
    calibration = predictions[predictions.phase == "calibration"]
    report = {
        "prediction_schema": PREDICTION_SCHEMA_VERSION,
        "training_races_initial": min_train_races,
        "dataset_races": len(keys),
        "dataset_driver_race_rows": len(df),
        "selected_model": selected,
        "selection_basis": "paired calibration races only; evaluation labels never used for selection",
        "selection_decisions": decisions,
        "selection_available_at": pd.to_datetime(calibration.result_available_at, utc=True).max().isoformat(),
        "selection_last_race": list(keys[min_train_races + tuning_races - 1]),
        "selection_race_start": pd.to_datetime(calibration.race_start, utc=True).max().isoformat(),
        "evaluation_races": len(evaluated[["season", "round"]].drop_duplicates()),
        "calibration_races": tuning_races,
        "calibration_date_start": pd.to_datetime(calibration.race_start, utc=True).min().isoformat(),
        "calibration_date_end": pd.to_datetime(calibration.race_start, utc=True).max().isoformat(),
        "date_start": pd.to_datetime(evaluated.race_start, utc=True).min().isoformat(),
        "date_end": pd.to_datetime(evaluated.race_start, utc=True).max().isoformat(),
        "cutoff": "one hour before scheduled race start; qualifying must have ended by then",
        "weather": "race forecasts excluded: no time-valid archived forecasts supplied",
        "comparison": "original feature set/classified-only two-stage; full-field two-stage; ridge; grid/form baselines; fixed shallow absolute-error finish regressor. Candidates frozen before evaluation; no holdout tuning.",
        "regularized_finish_settings": RegularizedFinish().model.get_params(),
        "availability_provenance": sorted(df.get("availability_source", pd.Series("source timestamps", index=df.index)).dropna().astype(str).unique().tolist()),
        "archive_limitations": "Reconstructed schedule timestamps do not recover historical publication times or later classification amendments." if "availability_source" in df and df.availability_source.eq("reconstructed_schedule").any() else None,
        "metrics": summary.to_dict(orient="index"),
        "evaluation_comparisons": paired_evaluation_comparisons(evaluation, selected),
        "monitoring_guards": monitoring_guards(predictions, selected),
    }
    return metrics, predictions, report


def evaluate_all_races_by_model(predictions):
    rows = []
    for (model, phase), group in predictions.groupby(["model", "phase"]):
        metrics = evaluate_all_races(group)
        if "race_start" in group:
            dates = group.groupby(["season", "round"], as_index=False).race_start.first()
            metrics = metrics.merge(dates, on=["season", "round"], validate="one_to_one")
        metrics["model"], metrics["phase"] = model, phase
        rows.append(metrics)
    return pd.concat(rows, ignore_index=True)
