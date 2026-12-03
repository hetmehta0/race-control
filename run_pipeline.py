"""End-to-end pipeline orchestrator.

Usage:
    python run_pipeline.py ingest       # Pull data from FastF1
    python run_pipeline.py tabularize   # Build canonical tables
    python run_pipeline.py features     # Engineer features
    python run_pipeline.py train        # Train two-stage model
    python run_pipeline.py evaluate     # Run walk-forward evaluation
    python run_pipeline.py predict      # Predict next race
    python run_pipeline.py all          # Run full pipeline
"""

from __future__ import annotations

import argparse
import logging
import sys
import json
import numpy as np
from pathlib import Path

import pandas as pd

from config import CACHE_DIR, PROCESSED_DIR, HISTORICAL_SEASONS, REFERENCE_RACE
from src.ingest.fastf1_loader import (
    enable_cache,
    ingest_all,
    load_race_laps,
    ingestion_status,
)
from src.ingest.laps import DEFAULT_SESSIONS, SESSION_CODES, ingest_laps, laps_status
from src.pipeline.tabularize import (
    build_race_meta,
    build_quali_driver,
    build_race_result,
    build_training_dataset,
    save_tables,
    load_tables,
)
from src.features.qualifying import add_qualifying_features
from src.features.historical import add_historical_features
from src.features.normalize_2026 import (
    compute_pace_index,
    compute_regulation_deltas,
    apply_normalisation,
)
from src.models.baseline import GridOrderBaseline, MeanDeltaBaseline
from src.models.two_stage import TwoStagePredictor
from src.evaluation.validation import walk_forward_splits, check_leakage
from src.evaluation.metrics import evaluate_all_races
from src.evaluation.backtest import run_backtest, fit_predict, prediction_model
from src.pipeline.contracts import (
    validate_field, guard_cutoff, utc_time, eligible_history, PREDICTION_SCHEMA_VERSION,
)
from src.ingest.weather import WeatherClient
from src.ingest.fastf1_loader import load_qualifying
from src.ingest.identity import event_search_fields, is_cancelled_event, venue_identity
from src.ingest.starting_grid import load_grid_snapshot, prepare_starting_grid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
# FastF1 already owns a console handler; avoid duplicate root output.
logging.getLogger("fastf1").propagate = False
logger = logging.getLogger(__name__)


def step_ingest(seasons: list[int] | None = None, from_race=None, through_race=None, race=None):
    """Pull qualifying and race data from FastF1 and save raw parquet files."""
    logger.info("=== INGESTION ===")
    enable_cache()
    quali_df, results_df = ingest_all(seasons, from_race=from_race, through_race=through_race, race=race)

    return _save_raw_tables(quali_df, results_df)


def _save_raw_tables(quali_df, results_df, *, prefer_detailed=False, replace_summary_seasons=None):
    """Atomically save individual tables, retaining unrelated source race fields."""
    out = PROCESSED_DIR / "raw"
    out.mkdir(parents=True, exist_ok=True)
    # A scoped refresh replaces only its race fields, preserving unrelated history.
    def merge_saved(frame, path):
        if not path.exists():
            return frame
        previous = pd.read_parquet(path)
        if previous.empty:
            return frame
        if frame.empty:
            return previous
        validate_field(previous)
        if replace_summary_seasons and "summary_source" in previous:
            # A refreshed archive may remove a cancelled event or an incomplete
            # field. Do not retain stale summary rows merely because it vanished.
            remove = previous.season.isin(replace_summary_seasons) & previous.summary_source.notna()
            previous = previous.loc[~remove]
        if prefer_detailed:
            protected = set()
            for key, old in previous.groupby(["season", "round"]):
                new = frame[(frame.season == key[0]) & (frame["round"] == key[1])]
                if new.empty or "race_start" not in old or "race_start" not in new:
                    continue
                detailed = "summary_source" not in old or old.summary_source.isna().all()
                same_event = set(old.race_start.map(utc_time)) == set(new.race_start.map(utc_time))
                if detailed and same_event and set(old.driver_id) == set(new.driver_id):
                    protected.add(key)
            keys = pd.Series(list(zip(frame.season, frame["round"])), index=frame.index)
            frame = frame.loc[~keys.isin(protected)]
        selected = set(zip(frame.season, frame["round"]))
        retain = ~pd.Series(list(zip(previous.season, previous["round"])), index=previous.index).isin(selected)
        return pd.concat([previous[retain], frame], ignore_index=True).sort_values(["season", "round", "driver_id"])

    quali_df = merge_saved(quali_df, out / "qualifying_raw.parquet")
    results_df = merge_saved(results_df, out / "results_raw.parquet")
    for frame, name in ((quali_df, "qualifying_raw.parquet"), (results_df, "results_raw.parquet")):
        temporary = out / (name + ".tmp")
        frame.to_parquet(temporary, index=False)
        temporary.replace(out / name)

    logger.info("Ingested %d qualifying rows, %d result rows", len(quali_df), len(results_df))
    return quali_df, results_df


def step_ingest_laps(args):
    """Cache practice and race laps (one parquet per session) for completed races."""
    logger.info("=== LAP INGESTION ===")
    seasons = args.seasons or ([args.season] if args.season else None)
    state = ingest_laps(seasons, args.sessions, from_race=args.from_race, through_race=args.through_race,
                        race=args.race, refresh=args.refresh, retry_missing=args.retry_missing)
    print(f"Lap ingestion {state['status']}: {state['saved']} sessions cached, "
          f"{state['unavailable']} not held/unavailable, {state['pending']} pending.")
    print(laps_status())


def step_regularisation(args):
    """Side experiment: L1 / Elastic Net / tuned L2 vs FormRidge. Never changes the production selection."""
    from src.evaluation.regularisation import format_report, run_regularisation_experiment
    logger.info("=== REGULARISATION EXPERIMENT ===")
    report = run_regularisation_experiment(load_features(), args.min_train_races, args.tuning_races,
                                           last_races=args.last_races)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    (PROCESSED_DIR / "regularisation_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(format_report(report))


def step_ingest_summary(seasons=None):
    """Explicit lightweight archive import; no telemetry download or training."""
    from src.ingest.summary_loader import load_summary_history, SummaryUnavailable
    try:
        quali, results, report = load_summary_history(seasons or HISTORICAL_SEASONS, download=True)
    except SummaryUnavailable as exc:
        raise ValueError(str(exc)) from exc
    if quali.empty or results.empty:
        raise ValueError("No complete summary race fields available; existing data retained")
    saved = _save_raw_tables(quali, results, prefer_detailed=True,
                             replace_summary_seasons=seasons or HISTORICAL_SEASONS)
    (PROCESSED_DIR / "raw" / "summary_import.json").write_text(json.dumps(report, indent=2, default=str))
    logger.info("Imported summary history. Availability times are reconstructed; final archive revisions may differ from pre-race publications.")
    return saved


def step_tabularize(quali_df: pd.DataFrame = None, results_df: pd.DataFrame = None):
    """Build canonical tables from raw data."""
    logger.info("=== TABULARIZE ===")
    raw_dir = PROCESSED_DIR / "raw"

    if quali_df is None:
        quali_df = pd.read_parquet(raw_dir / "qualifying_raw.parquet")
    if results_df is None:
        results_df = pd.read_parquet(raw_dir / "results_raw.parquet")

    race_meta = build_race_meta(quali_df)
    quali_driver = build_quali_driver(quali_df, race_meta)
    race_result = build_race_result(results_df)
    dataset = build_training_dataset(quali_driver, race_result)

    save_tables(race_meta, quali_driver, race_result, dataset, PROCESSED_DIR / "canonical")
    logger.info("Training dataset: %d rows", len(dataset))
    return dataset, race_result


def step_features(dataset: pd.DataFrame = None, race_result: pd.DataFrame = None):
    """Add qualifying and historical features."""
    logger.info("=== FEATURE ENGINEERING ===")
    canonical = PROCESSED_DIR / "canonical"

    if dataset is None:
        _, _, race_result, dataset = load_tables(canonical)
    if race_result is None:
        race_result = pd.read_parquet(canonical / "race_result.parquet")

    dataset = add_qualifying_features(dataset)
    history = race_result.copy()
    # Lagged qualifying-to-finish gain must use the known qualifying proxy,
    # never the final starting grid supplied by a completed race result.
    history = history.drop(columns=["grid_position"], errors="ignore").merge(
        dataset[["season", "round", "driver_id", "grid_position"]],
        on=["season", "round", "driver_id"], how="left", validate="one_to_one",
    )
    dataset = add_historical_features(dataset, history)
    dataset["prediction_schema"] = PREDICTION_SCHEMA_VERSION

    dataset.to_parquet(PROCESSED_DIR / "features_v1.parquet", index=False)
    logger.info("Feature dataset: %d rows, %d columns", len(dataset), len(dataset.columns))
    return dataset


def step_normalize(dataset: pd.DataFrame = None):
    """Apply 2025→2026 regulation normalisation using AUS GP reference race."""
    logger.info("=== 2025→2026 NORMALISATION ===")

    if dataset is None:
        dataset = pd.read_parquet(PROCESSED_DIR / "features_v1.parquet")

    ref = REFERENCE_RACE
    try:
        laps_2025 = load_race_laps(ref["season_2025"], ref["round_2025"])
        laps_2026 = load_race_laps(ref["season_2026"], ref["round_2026"])
    except Exception:
        logger.warning("Reference race laps not available yet — skipping normalisation")
        dataset.to_parquet(PROCESSED_DIR / "features_v2_norm.parquet", index=False)
        return dataset

    pace_2025 = compute_pace_index(laps_2025, ref["season_2025"], ref["round_2025"])
    pace_2026 = compute_pace_index(laps_2026, ref["season_2026"], ref["round_2026"])
    deltas = compute_regulation_deltas(pace_2025, pace_2026)

    logger.info("Regulation deltas:\n%s", deltas.to_string())

    dataset = apply_normalisation(dataset, deltas, pace_2025, pace_2026)

    dataset.to_parquet(PROCESSED_DIR / "features_v2_norm.parquet", index=False)
    deltas.to_parquet(PROCESSED_DIR / "normalisation_deltas.parquet", index=False)

    logger.info("Normalised dataset: %d rows", len(dataset))
    return dataset


def load_features():
    path = PROCESSED_DIR / "features_v1.parquet"
    if not path.exists():
        raise ValueError("No feature data. Run ingest, tabularize and features first")
    frame = pd.read_parquet(path)
    if "finish_status" in frame:
        completed = frame.finish_status.isin(["Finished", "Lapped"]) | frame.finish_status.astype(str).str.fullmatch(r"\+\d+ Laps?")
        if (completed & frame.is_dnf.fillna(False)).any():
            raise ValueError("Cached finishers are incorrectly labelled DNF. Run tabularize and features to rebuild labels locally.")
    return frame


def step_train(dataset=None):
    """Fit fixed-round models to timestamped historical outcomes."""
    dataset = load_features() if dataset is None else dataset
    return TwoStagePredictor().fit(dataset)


def step_evaluate(predictor=None, dataset=None, min_train_races=40, tuning_races=10):
    dataset = load_features() if dataset is None else dataset
    metrics, predictions, report = run_backtest(dataset, min_train_races, tuning_races)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_parquet(PROCESSED_DIR / "evaluation_results.parquet", index=False)
    predictions.to_parquet(PROCESSED_DIR / "evaluation_predictions.parquet", index=False)
    (PROCESSED_DIR / "evaluation_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    logger.info("Untouched evaluation: %d races, %s to %s", report["evaluation_races"], report["date_start"], report["date_end"])
    logger.info("Model selected from calibration only: %s", report["selected_model"])
    logger.info("Measured metrics:\n%s", pd.DataFrame(report["metrics"]).T.to_string())
    return metrics


def _prediction_quali_features(entries):
    numeric = ["best_lap_seconds", "sector1_best", "sector2_best", "sector3_best",
               "lap_count", "lap_time_std", "q1_best_seconds", "q2_best_seconds", "q3_best_seconds",
               "air_temp", "track_temp", "humidity", "rainfall", "grid_position"]
    entries = entries.copy()
    for col in numeric:
        if col not in entries:
            entries[col] = np.nan
    if "compound" not in entries:
        entries["compound"] = "UNKNOWN"
    return add_qualifying_features(build_quali_driver(entries, build_race_meta(entries)))


def step_predict(args):
    from src.models.forecast_weather import weather_scenarios
    from src.pipeline.forecast_storage import save_forecast
    weather_mode = getattr(args, "weather", "auto")
    rain_probability = getattr(args, "rain_probability", None)
    # Validate manual scenarios before loading sources or starting network I/O.
    weather_scenarios({}, scenario=weather_mode, rain_probability=rain_probability)
    if args.entries:
        entries = pd.read_csv(args.entries) if args.entries.suffix.lower() == ".csv" else pd.read_parquet(args.entries)
    else:
        if args.season is None or args.round is None:
            raise ValueError("predict needs --entries or both --season and --round")
        enable_cache()
        entries = load_qualifying(args.season, args.round)
    validate_field(entries)
    if "team" not in entries:
        raise ValueError("Source entries must include a team column (unknown values may be missing)")
    if len(entries[["season", "round"]].drop_duplicates()) != 1:
        raise ValueError("predict accepts exactly one source race field")
    source_order = pd.to_numeric(entries.get("grid_position", pd.Series(dtype=float)), errors="coerce")
    if not source_order.gt(0).any():
        raise ValueError("Qualifying classification is unavailable. Refresh the completed qualifying session or supply timestamped entries; refusing an alphabetical prediction.")
    if args.race_start:
        race_start = utc_time(args.race_start)
    elif "race_start" in entries and entries.race_start.nunique() == 1:
        race_start = utc_time(entries.race_start.iloc[0])
    else:
        raise ValueError("Scheduled UTC session time required via source race_start or --race-start")
    if args.cutoff is None:
        raise ValueError("Explicit --cutoff required (timezone timestamp or now)")
    live = args.cutoff == "now"
    cutoff = None if live else utc_time(args.cutoff)
    lat = args.latitude if args.latitude is not None else entries.get("circuit_latitude", pd.Series([np.nan])).iloc[0]
    lon = args.longitude if args.longitude is not None else entries.get("circuit_longitude", pd.Series([np.nan])).iloc[0]
    if weather_mode == "auto" and rain_probability is None:
        client = WeatherClient(PROCESSED_DIR.parent / "weather")
        if pd.isna(lat) or pd.isna(lon):
            expected = entries.iloc[0].get("circuit_key")
            kwargs = {"expected_circuit_key": expected, "race_start": race_start} if pd.notna(expected) else {}
            lat, lon = client.circuit_coordinates(entries.season.iloc[0], entries["round"].iloc[0], **kwargs)
        weather = client.forecast(lat, lon, race_start, cutoff=cutoff)
    else:
        weather = {"weather_status": "manual" if weather_mode != "reference" else "unavailable",
                   "weather_reason": "user scenario; no weather request", "weather_source": "manual scenario"}
    cutoff = pd.Timestamp.now(tz="UTC") if live else cutoff
    guard_cutoff(entries, cutoff, race_start)
    penalties = getattr(args, "grid_penalty", None) or ()
    grid_file = getattr(args, "starting_grid", None)
    if penalties and grid_file:
        raise ValueError("Use --starting-grid or --grid-penalty, not both")
    if grid_file:
        snapshot = json.loads(Path(grid_file).read_text())
    elif penalties:
        # An explicit manual scenario starts from qualifying, rather than
        # applying a second penalty to an already amended official grid.
        snapshot = None
    else:
        snapshot = load_grid_snapshot(PROCESSED_DIR / "starting_grids", entries,
                                      cutoff=cutoff, race_start=race_start)
    entries = prepare_starting_grid(entries, cutoff=cutoff, race_start=race_start,
                                    penalties=penalties, snapshot=snapshot)
    guard_cutoff(entries, cutoff, race_start)
    dataset = load_features()
    if "result_available_at" not in dataset:
        raise ValueError("Re-ingest historical data to establish outcome availability")
    target = entries.iloc[0].copy()
    target["race_start"], target["prediction_cutoff"] = race_start, cutoff
    train = dataset.loc[eligible_history(dataset, target)].copy()
    validate_field(train)
    train = add_historical_features(train, train)
    entries = _prediction_quali_features(entries)
    entries["prediction_cutoff"] = cutoff
    entries["race_start"] = race_start
    entries = add_historical_features(entries, train)
    probabilistic = getattr(args, "prediction_model", "probabilistic") == "probabilistic"
    metadata = {}
    if probabilistic:
        from src.models.probabilistic import ProbabilisticRaceModel
        scenarios = weather_scenarios(weather, scenario=weather_mode, rain_probability=rain_probability)
        model = ProbabilisticRaceModel(simulations=getattr(args, "simulations", 10000),
                                       seed=getattr(args, "seed", 42), ordering=getattr(args, "ordering", "likelihood")).fit(train)
        predictions = model.predict(entries, weather=scenarios)
        name = "probabilistic_v1"
        selection_reason = "Simulated race forecast; qualifying benchmark retained separately; superiority is not assumed"
        metadata = dict(model.metadata, weather_scenarios=scenarios)
        predictions["weather_scenario_source"] = scenarios["source"]
        predictions["weather_scenario_assumption"] = scenarios["assumption"]
        predictions["weather_weights_json"] = json.dumps({k: scenarios[k] for k in ("dry", "mixed", "wet")})
    else:
        report = None
        report_path = PROCESSED_DIR / "evaluation_report.json"
        if report_path.exists():
            report = json.loads(report_path.read_text())
        name, selection_reason = prediction_model(report, target)
        predictions = fit_predict(name, train, entries)
    predictions["model"] = name
    predictions["model_selection_reason"] = selection_reason
    predictions["prediction_cutoff"] = cutoff
    predictions["prediction_schema"] = PREDICTION_SCHEMA_VERSION
    predictions["training_races"] = len(train[["season", "round"]].drop_duplicates())
    predictions["circuit_latitude"] = lat
    predictions["circuit_longitude"] = lon
    for col, value in weather.items():
        predictions[col] = value
    if probabilistic:
        metadata["starting_grid"] = {
            "sources": sorted(entries.grid_source.dropna().astype(str).unique().tolist()),
            "manual_penalties": list(penalties),
            "pit_lane_starters": entries.loc[entries.pit_lane_start, "driver_id"].tolist(),
            "note": "Starting positions enter the model; qualifying order remains the comparison benchmark. Pit lane is represented after the grid without a separately fitted pit-exit time loss.",
        }
        predictions = save_forecast(predictions, metadata, PROCESSED_DIR / "forecasts")
    predictions.to_parquet(PROCESSED_DIR / "predictions.parquet", index=False)
    predictions.to_csv(PROCESSED_DIR / "predictions.csv", index=False)
    logger.info("Cutoff: %s; model: %s; weather: %s (%s)", cutoff, name, weather["weather_status"], weather["weather_reason"])
    if not probabilistic:
        logger.info("Legacy model: forecast is context only; no trained race-weather features")
    print(f"History: {predictions.training_races.iloc[0]} completed races available by cutoff. Model: {name}.")
    print(f"Selection: {selection_reason}.")
    if source_order.isna().any() or source_order.le(0).any():
        print(f"Qualifying order unknown for {int((source_order.isna() | source_order.le(0)).sum())} entrants; their predictions have weaker input data.")
    if entries.get("grid_source", pd.Series("qualifying_order", index=entries.index)).eq("qualifying_order").any():
        print("Starting grid unconfirmed: qualifying order used. Supply --starting-grid or --grid-penalty for known changes.")
    else:
        print("Starting grid: " + ", ".join(entries.grid_source.dropna().astype(str).unique()))
        for _, row in entries.loc[entries.grid_penalty.fillna("").ne("")].iterrows():
            start_label = "PIT" if row.pit_lane_start else f"P{int(row.grid_position)}"
            print(f"  {row.driver_id}: {start_label} / {row.grid_penalty}")
        if entries.pit_lane_start.any():
            print("Pit-lane starts are modeled behind the grid; additional pit-exit time loss is not fitted.")
    if "availability_source" in train and train.availability_source.str.contains("reconstructed", na=False).any():
        print("History uses archived summaries with reconstructed publication times; not an audit of forecasts saved live.")
    if probabilistic:
        print(f"Weather: {scenarios['source']}.")
        print(f"Scenarios: dry/reference {scenarios['dry']:.0%}, mixed {scenarios['mixed']:.0%}, wet {scenarios['wet']:.0%}.")
        print(f"Order: {predictions.prediction_order.iloc[0]}; expected finish is shown separately.")
        print("Weather effects are sensitivity assumptions, not fitted driver rain skill. Range: model 10th–90th percentiles.")
        display = pd.DataFrame({"PRED": predictions.predicted_position, "DRIVER": predictions.driver_id,
            "QUAL": predictions.qualifying_position,
            "GRID": predictions.apply(lambda row: "PIT" if row.pit_lane_start else f"{row.grid_position:g}", axis=1),
            "EXPECTED": predictions.expected_finish.map(lambda x: f"{x:.1f}"),
            "80% RANGE": predictions.apply(lambda row: f"{row.finish_p10:.0f}-{row.finish_p90:.0f}", axis=1),
            "DNF": predictions.predicted_dnf_prob.map(lambda x: f"{x:.1%}"),
            "WIN": predictions.win_probability.map(lambda x: f"{x:.1%}"),
            "PODIUM": predictions.podium_probability.map(lambda x: f"{x:.1%}")})
        print(display.to_string(index=False))
        print("\nRETIREMENT WATCH / highest estimated risk, not certain DNFs")
        watch = predictions.sort_values("predicted_dnf_prob", ascending=False).head(5)
        for _, row in watch.iterrows():
            print(f"  {row.driver_id:<18} {str(row.team):<18} {row.predicted_dnf_prob:.1%}  | team season {row.team_season_dnfs}/{row.team_season_starts} car starts ended DNF")
        print(f"Saved {predictions.forecast_kind.iloc[0]}: {predictions.forecast_id.iloc[0]}")
        print("Home → FORECAST / RESULTS: inspect ranges, weather sensitivity and actual-result comparisons.")
    else:
        print(predictions[["predicted_position", "driver_id", "team", "qualifying_position", "grid_position", "grid_penalty"]].to_string(index=False))
    return predictions


def step_forecast_backtest(args):
    """Score the probability model without altering existing model-selection reports."""
    from src.evaluation.forecast import run_forecast_backtest
    metrics, predictions, report = run_forecast_backtest(load_features(), season=args.season,
        last_races=getattr(args, "last_races", None), min_train_races=args.min_train_races,
        simulations=args.simulations, seed=args.seed)
    for frame, name in ((metrics, "probabilistic_backtest_metrics.parquet"),
                        (predictions, "probabilistic_backtest_predictions.parquet")):
        path = PROCESSED_DIR / name
        temporary = path.with_suffix(".parquet.tmp")
        frame.to_parquet(temporary, index=False)
        temporary.replace(path)
    (PROCESSED_DIR / "probabilistic_backtest_report.json").write_text(json.dumps(report, indent=2, default=str))
    print("PROBABILISTIC FORECAST / RETROSPECTIVE WALK-FORWARD")
    columns = ["season", "round", "mae", "grid_mae", "winner_brier", "podium_brier", "dnf_brier", "coverage_80"]
    print(metrics[columns].to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    overall = report["metrics"]
    print(f"\n{report['evaluation_races']} races. Position error: model {overall['mae']:.3f}, qualifying {overall['grid_mae']:.3f} (lower is better).")
    print(f"Winner Brier: {overall['winner_brier']:.3f}; uniform odds {overall['uniform_winner_brier']:.3f}.")
    print(f"DNF Brier: {overall['dnf_brier']:.4f}; prior-rate baseline {overall['dnf_baseline_brier']:.4f}.")
    print(f"Nominal 80% interval coverage: {overall['coverage_80']:.1%}. Weather sensitivity remains unvalidated.")
    print("Saved probability scores and driver-level comparisons. Home → FORECAST / RESULTS.")
    return metrics, predictions, report


def run_all(seasons=None, from_race=None, through_race=None, race=None):
    quali_df, results_df = step_ingest(seasons, from_race, through_race, race)
    dataset, race_result = step_tabularize(quali_df, results_df)
    dataset = step_features(dataset, race_result)
    # The old regulation transform used 2026 race outcomes to rewrite past features.
    # Keep it an explicit research stage, outside training/evaluation/prediction.
    step_evaluate(dataset=dataset)



def _predict_from_input(args):
    import fastf1

    args.cutoff = args.cutoff or "now"
    if args.entries:
        return step_predict(args)

    query = (args.race or input("Race name or next [next]: ")).strip()
    query = query.casefold() or "next"
    next_race = query in {"next", "next race"}
    cutoff = (
        pd.Timestamp.now(tz="UTC")
        if args.cutoff == "now"
        else utc_time(args.cutoff)
    )
    year = args.season if args.season is not None else cutoff.year
    years = [year, year + 1] if next_race and args.season is None else [year]

    def session_time(event, name):
        for slot in range(1, 6):
            if event.get(f"Session{slot}") == name:
                value = event.get(f"Session{slot}DateUtc")
                if pd.isna(value):
                    return pd.NaT
                timestamp = pd.Timestamp(value)
                return (
                    timestamp.tz_localize("UTC")
                    if timestamp.tzinfo is None
                    else timestamp.tz_convert("UTC")
                )
        return pd.NaT

    enable_cache()
    matches = []
    for selected_year in years:
        try:
            schedule = fastf1.get_event_schedule(selected_year)
        except ValueError:
            if selected_year == year:
                raise
            continue

        for _, event in schedule.iterrows():
            if pd.isna(event.get("RoundNumber")) or event["RoundNumber"] <= 0 or is_cancelled_event(event):
                continue
            start = session_time(event, "Race")
            if pd.isna(start):
                continue
            fields = [value.casefold() for value in event_search_fields(event)]
            matched = (
                start > cutoff if next_race
                else any(query in value for value in fields)
            )
            if matched:
                matches.append((selected_year, event, start))

        if matches:
            break

    if not matches:
        raise ValueError(
            f"No published race matched '{query}' for the selected season. "
            "Try a race name, country, location, or --season YEAR."
        )
    if not next_race and len(matches) > 1:
        names = ", ".join(str(event["EventName"]) for _, event, _ in matches)
        raise ValueError(f"Ambiguous race name. Matches: {names}")

    selected_year, event, start = min(matches, key=lambda item: item[2])
    name = str(event["EventName"])
    venue = venue_identity(event.get("Location"), event.get("Country"))
    print(f"Selected: {name} — {venue['circuit_name']}, {venue['host_country']} — {start.strftime('%Y-%m-%d %H:%M UTC')}")

    if start <= cutoff:
        raise ValueError(
            "This race has already started by the cutoff. "
            "Choose a future season or supply an earlier --cutoff timestamp."
        )

    qualifying_start = session_time(event, "Qualifying")
    if pd.notna(qualifying_start) and qualifying_start > cutoff:
        raise ValueError(
            f"{name} qualifying is scheduled for {qualifying_start}. "
            "Run again once qualifying results are available, "
            "or supply a timestamped entry field through --entries."
        )

    args.season = int(selected_year)
    args.round = int(event["RoundNumber"])
    args.race_start = start.isoformat()
    return step_predict(args)



def _retro_terminal(args):
    import os
    import subprocess
    import sys

    def command(*arguments):
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), *arguments],
            check=True,
        )

    def year_input():
        value = input(
            f"Season [{pd.Timestamp.now(tz='UTC').year}]: "
        ).strip()
        year = int(value) if value else pd.Timestamp.now(tz="UTC").year
        if year < 1950 or year > pd.Timestamp.now(tz="UTC").year:
            raise ValueError("Choose a historical season or the current season.")
        return year

    def season_report(year):
        # Evaluate with preceding seasons retained for training and tuning.
        command("evaluate")

        aliases = {
            "MAE": (
                "mae", "finish_mae", "position_mae",
                "finishing_position_mae", "finishing_mae",
            ),
            "Spearman": (
                "spearman", "spearman_rho", "spearman_corr",
                "spearman_correlation", "rank_correlation",
            ),
            "Winner": ("winner_accuracy", "winner_hit", "winner_correct"),
            "Podium": ("podium_overlap", "podium_overlap_fraction"),
        }

        candidates = []
        for file in PROCESSED_DIR.glob("*eval*.parquet"):
            if "prediction" in file.name.lower():
                continue
            frame = pd.read_parquet(file)
            if "season" not in frame.columns and "season" in frame.index.names:
                frame = frame.reset_index()
            columns = {}
            for label, options in aliases.items():
                column = next(
                    (name for name in options if name in frame.columns), None
                )
                if column:
                    columns[label] = column
            if {"season", "round"}.issubset(frame.columns) and len(columns) == 4:
                candidates.append((file, frame, columns))

        if not candidates:
            raise ValueError(
                "Evaluation ran, but its saved metric columns could not be "
                "recognised. Check the evaluation output above; no scores guessed."
            )

        file, frame, columns = max(
            candidates, key=lambda item: item[0].stat().st_mtime_ns
        )
        frame = frame[
            pd.to_numeric(frame["season"], errors="coerce") == year
        ].copy()

        # Some formats store calibration and evaluation in one table.
        for split_column in ("split", "phase"):
            if split_column in frame.columns:
                labels = frame[split_column].astype(str).str.lower()
                mask = labels.isin(["evaluation", "eval", "test"])
                if not mask.any():
                    raise ValueError("No separate evaluation rows were found.")
                frame = frame[mask]

        if frame.empty:
            raise ValueError(
                f"No evaluation races for {year}. Choose [3] to load history. "
                "Early races used for training or tuning are excluded."
            )

        model_column = next(
            (name for name in ("model", "model_name") if name in frame.columns),
            None,
        )
        if model_column is None:
            frame["model"] = "evaluated_model"
            model_column = "model"

        if frame.duplicated(["season", "round", model_column]).any():
            raise ValueError(
                "Expected one metric row per race and model. "
                "Duplicate rows would distort the report."
            )

        # Require every displayed model to cover the same evaluation races.
        groups = list(frame.groupby(model_column, sort=True))
        fields = [
            set(zip(group["season"], group["round"])) for _, group in groups
        ]
        if any(field != fields[0] for field in fields[1:]):
            raise ValueError(
                "Models cover different races; refusing an unequal comparison."
            )

        print(f"\n{'=' * 76}")
        print(f"  {year} SEASON SO FAR // RETROSPECTIVE PRE-RACE BACKTEST")
        print(f"  Evaluated races: {len(fields[0])}")
        print("  Earlier seasons remain available for training and calibration.")

        feature_file = PROCESSED_DIR / "features_v1.parquet"
        if feature_file.exists():
            features = pd.read_parquet(feature_file)
            date_column = next(
                (name for name in ("race_start", "race_date", "date")
                 if name in features.columns), None
            )
            if date_column and {"season", "round"}.issubset(features.columns):
                keys = pd.MultiIndex.from_frame(features[["season", "round"]])
                dates = pd.to_datetime(
                    features.loc[keys.isin(list(fields[0])), date_column],
                    utc=True, errors="coerce",
                ).dropna()
                if not dates.empty:
                    print(
                        f"  Race dates: {dates.min():%Y-%m-%d} "
                        f"to {dates.max():%Y-%m-%d} UTC"
                    )

        print(f"{'-' * 76}")
        print(f"{'Model':<32} {'MAE':>8} {'Rho':>8} {'Winner':>10} {'Podium':>10}")
        print(f"{'-' * 76}")
        for model, group in groups:
            means = {}
            for label, column in columns.items():
                values = pd.to_numeric(group[column], errors="coerce")
                if values.isna().any():
                    raise ValueError(f"Missing {label} metrics for {model}.")
                means[label] = values.mean()
            print(
                f"{str(model):<32} {means['MAE']:>8.2f} "
                f"{means['Spearman']:>8.3f} "
                f"{means['Winner']:>9.1%} {means['Podium']:>9.1%}"
            )
        print(f"{'=' * 76}")
        print("MAE: average finishing-position error; lower is better.")
        print("Rho: Spearman rank correlation; closer to 1 is better.")
        print("Winner: fraction of races with the correct predicted winner.")
        print("Podium: fraction of actual podium drivers in the predicted podium.")
        print("Races receive equal weight. Training/tuning races are excluded.")
        print("These are replayed predictions, not proof of predictions saved live.")
        print("Race-day weather is not substituted for archived pre-race forecasts.")
        print(f"Saved metrics: {file}\n")

    def calendar(year):
        import fastf1
        enable_cache()
        schedule = fastf1.get_event_schedule(year)
        print(f"\n{year} // PUBLISHED RACE DIRECTORY")
        print("-" * 70)
        for _, event in schedule.iterrows():
            if pd.isna(event.get("RoundNumber")) or event["RoundNumber"] <= 0:
                continue
            print(
                f"{int(event['RoundNumber']):>2}  "
                f"{str(event.get('EventName', '')):<36} "
                f"{event.get('Location', '')}"
            )
        print()

    green = "\033[92m" if sys.stdout.isatty() and "NO_COLOR" not in os.environ else ""
    reset = "\033[0m" if green else ""
    print(green + r"""
+========================================================================+
|                                                                        |
|        ______  __       P R E D I C T O R                               |
|       |  ____|/_ |                                                     |
|       | |__    | |      RACE CONTROL // PIT WALL TERMINAL               |
|       |  __|   | |                                                     |
|       | |      | |             ___                                     |
|       |_|      |_|         ___/___\___                                 |
|                          _/  | F1 |  \_                                |
|                         [O]--|____|--[O]                                |
|                               /__\                                     |
|                                                                        |
|       LIGHTS OUT. LAPTOP ON.                                            |
+========================================================================+
""" + reset)

    while True:
        print(green + """
  [1] PREDICT        Race name or next race
  [2] SEASON SO FAR  Run backtest and show measured accuracy
  [3] REFRESH DATA   Resume a race range in the selected season
  [4] RACE DIRECTORY
  [0] EXIT
""" + reset)
        try:
            choice = input("RACE CONTROL > ").strip().lower()
            if choice in {"0", "q", "quit", "exit"}:
                print("Session closed. Box, box.")
                return
            if choice == "1":
                args.race = input("Race name or next [next]: ").strip() or "next"
                _predict_from_input(args)
            elif choice == "2":
                season_report(year_input())
            elif choice == "3":
                year = year_input()
                first = input("From race [Australia]: ").strip() or "Australia"
                last = input("Through race [Bahrain]: ").strip() or "Bahrain"
                print(f"Backfill {year}: {first} through {last}. Saved sessions will be reused.")
                for stage in ("ingest", "tabularize", "features"):
                    arguments = [stage]
                    if stage == "ingest":
                        arguments += ["--seasons", str(year), "--from-race", first, "--through-race", last]
                    command(*arguments)
                print("Data refreshed. Choose [2] to evaluate.")
            elif choice == "4":
                calendar(year_input())
            else:
                print("Choose 0, 1, 2, 3 or 4.")
        except (EOFError, KeyboardInterrupt):
            print("\nSession closed.")
            return
        except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as exc:
            print(f"\nRACE CONTROL: {exc}\n")


def main():
    parser = argparse.ArgumentParser(description="RACE CONTROL — local strategy terminal and F1 prediction pipeline")
    parser.add_argument(
        "stage",
        nargs="?", default="interactive",
        choices=["interactive", "legacy-menu", "status", "ingest", "ingest-summary", "ingest-status", "ingest-laps", "laps-status", "regularisation", "tabularize", "features", "normalize", "train", "evaluate", "forecast-backtest", "predict", "all"],
        help="Pipeline stage to run",
    )
    parser.add_argument("--seasons", nargs="+", type=int, default=None)
    parser.add_argument("--from-race", help="Inclusive first race in each selected season")
    parser.add_argument("--through-race", help="Inclusive last race in each selected season")
    parser.add_argument("--sessions", nargs="+", type=str.upper, choices=SESSION_CODES, default=list(DEFAULT_SESSIONS),
                        help="ingest-laps sessions (default: FP1 FP2 FP3 R)")
    parser.add_argument("--refresh", action="store_true", help="ingest-laps: re-download sessions already cached")
    parser.add_argument("--retry-missing", action="store_true",
                        help="ingest-laps: ask again for sessions previously marked unavailable")
    parser.add_argument("--min-train-races", type=int, default=40)
    parser.add_argument("--tuning-races", type=int, default=10)
    parser.add_argument("--entries", type=Path)
    parser.add_argument("--starting-grid", type=Path,
                        help="Timestamped full starting-grid JSON; otherwise use a matching saved grid when available")
    parser.add_argument("--grid-penalty", action="append", metavar="DRIVER=DROP",
                        help="Manual grid scenario from qualifying: driver ID/abbreviation=5, =back or =pit; repeat per driver")
    parser.add_argument("--season", type=int)
    parser.add_argument("--round", type=int)
    parser.add_argument("--cutoff", help="Timezone timestamp or 'now' after source/forecast acquisition")
    parser.add_argument("--race-start", help="Scheduled race start, including timezone")
    parser.add_argument("--latitude", type=float, help="Circuit latitude, not user location")
    parser.add_argument("--longitude", type=float, help="Circuit longitude")
    parser.add_argument("--race", help="Race name, country, location, or next")
    parser.add_argument("--prediction-model", choices=["probabilistic", "selected"], default="probabilistic",
                        help="Probability forecast (default) or existing calibrated/monitored point model")
    parser.add_argument("--ordering", choices=["likelihood", "mean", "win"], default="likelihood",
                        help="Probability forecast order: unique position likelihood (default), mean finish or win odds")
    parser.add_argument("--weather", choices=["auto", "reference", "dry", "mixed", "wet"], default="auto",
                        help="Use an available forecast or an explicit weather scenario; reference needs no weather network")
    parser.add_argument("--rain-probability", type=float,
                        help="Manual scenario probability 0–1; use with --weather auto; not observed weather")
    parser.add_argument("--simulations", type=int, default=10000, help="Seeded race simulations (100–100000)")
    parser.add_argument("--seed", type=int, default=42, help="Nonnegative simulation seed saved with the forecast")
    parser.add_argument("--last-races", type=int, help="Limit probability backtest to the latest N eligible races")
    parser.add_argument("--demo", action="store_true", help="Open the deterministic offline DEMO in RACE CONTROL")
    parser.add_argument("--ascii", action="store_true", help="Use ASCII circuit marks and borders")
    parser.add_argument("--fps", type=int, choices=[8, 10, 12], default=10, help="Terminal animation rate (default: 10)")
    args = parser.parse_args()

    if not 100 <= args.simulations <= 100000 or args.seed < 0:
        parser.error("--simulations must be 100–100000 and --seed nonnegative")
    if args.last_races is not None and args.last_races < 1:
        parser.error("--last-races must be positive")

    if args.stage == "interactive" or args.demo:
        from src.race_control.ui import launch
        launch(demo=args.demo, ascii_mode=args.ascii, fps=args.fps)
        return

    if args.stage == "ingest-summary" and any((args.from_race, args.through_race, args.race, args.round)):
        parser.error("ingest-summary imports whole --seasons; use ingest for a specific race or range")

    stage_map = {
        "ingest": lambda: step_ingest(args.seasons, args.from_race, args.through_race, args.race),
        "ingest-summary": lambda: step_ingest_summary(args.seasons or ([args.season] if args.season else None)),
        "ingest-status": ingestion_status,
        "ingest-laps": lambda: step_ingest_laps(args),
        "laps-status": lambda: print(laps_status()),
        "regularisation": lambda: step_regularisation(args),
        "tabularize": step_tabularize,
        "features": step_features,
        "normalize": step_normalize,
        "train": step_train,
        "evaluate": lambda: step_evaluate(min_train_races=args.min_train_races, tuning_races=args.tuning_races),
        "forecast-backtest": lambda: step_forecast_backtest(args),
        "predict": lambda: _predict_from_input(args) if args.race else step_predict(args),
        "all": lambda: run_all(args.seasons, args.from_race, args.through_race, args.race),
        "legacy-menu": lambda: _retro_terminal(args),
        "status": lambda: print("Environment ready. Use ingest --seasons YEAR, tabularize, features, evaluate, or predict --help.\nProcessed data: " + str(PROCESSED_DIR)),
    }

    try:
        stage_map[args.stage]()
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"{exc}\n")
    except (KeyboardInterrupt, EOFError):
        print("\nSession closed.")


if __name__ == "__main__":
    main()
