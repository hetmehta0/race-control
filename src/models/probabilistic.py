"""Seeded full-field forecasts, with explicit retirement and weather scenarios.

This is an interpretable simulator, not a claim of calibrated race odds. Pace
is fitted only to finishers, and retirement is sampled separately. Historical
weather is not a pre-race forecast archive: the ``dry`` scenario is therefore a
historical reference, with mixed/wet sensitivity assumptions layered on top.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.pipeline.contracts import eligible_history, race_order, rank_scores, utc_time, validate_field
from src.models.forecast_order import order_forecast


SCENARIOS = ("dry", "mixed", "wet")
PACE_MULTIPLIERS = {"dry": 1.0, "mixed": 1.35, "wet": 1.7}
DNF_ODDS_MULTIPLIERS = {"dry": 1.0, "mixed": 1.35, "wet": 1.8}
FEATURES = ("grid_fraction", "driver_finisher_gain", "team_finisher_gain", "qualifying_pace_percent")


def _number(df: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(df.get(name, pd.Series(np.nan, index=df.index)), errors="coerce").replace(
        [np.inf, -np.inf], np.nan)


def _teams(df: pd.DataFrame) -> pd.Series:
    """Unknown teams remain separate; they must not acquire a fictitious teammate."""
    names = df.get("team_key", pd.Series(None, index=df.index, dtype=object)).copy()
    valid = names.notna() & ~names.astype(str).str.lower().isin(("", "nan", "none", "unknown"))
    names = names.where(valid, df.get("team", pd.Series(None, index=df.index, dtype=object)))
    valid = names.notna() & ~names.astype(str).str.lower().isin(("", "nan", "none", "unknown"))
    return names.where(valid, "unknown:" + df.driver_id.astype(str)).astype(str)


def _grid(df: pd.DataFrame, column: str = "grid_position") -> tuple[np.ndarray, np.ndarray]:
    """Known order plus neutral mid-field score for an unknown position."""
    raw = _number(df, column)
    known = raw.where(raw > 0)
    order = pd.DataFrame({"grid": known.fillna(len(df) + 1), "id": df.driver_id}, index=df.index)
    ranks = order.sort_values(["grid", "id"], kind="stable").assign(rank=np.arange(1, len(df) + 1))
    benchmark = ranks["rank"].reindex(df.index).to_numpy(dtype=int)
    fraction = (benchmark - .5) / len(df)
    fraction[known.isna().to_numpy()] = .5
    return fraction, benchmark


def _weather(value: dict[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {"dry": 1.0, "mixed": 0.0, "wet": 0.0,
                "source": "weather unavailable: historical reference, not observed dry"}
    try:
        weights = np.array([float(value.get(name, 0)) for name in SCENARIOS])
    except (TypeError, ValueError) as exc:
        raise ValueError("Weather weights must be finite probabilities") from exc
    if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1, atol=1e-8):
        raise ValueError("Weather dry/mixed/wet weights must be nonnegative and sum to 1")
    return {**dict(zip(SCENARIOS, (float(x) for x in weights))),
            "source": str(value.get("source", "manually specified scenario weights"))}


class ProbabilisticRaceModel:
    """Conditional-finisher ridge plus pooled retirement draws, before a cutoff.

    ``fit`` expects completed prior races. ``predict`` refuses any training
    outcome that was not available before the target's cutoff. All supplied
    target outcome, observed-race-weather and precomputed form columns are
    ignored by the simulation. Every draw assigns each entrant one position.
    """

    name = "probabilistic_v1"

    def __init__(self, simulations: int = 10000, seed: int = 42, ordering: str = "likelihood"):
        if isinstance(simulations, bool) or not isinstance(simulations, (int, np.integer)) or not 100 <= simulations <= 100000:
            raise ValueError("simulations must be an integer between 100 and 100000")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.simulations, self.seed = int(simulations), int(seed)
        if ordering not in {"likelihood", "mean", "win"}:
            raise ValueError("Forecast ordering must be likelihood, mean or win")
        self.ordering = ordering
        self.metadata: dict[str, Any] = {}
        self.history: pd.DataFrame | None = None
        self.pace_model = None
        self.dispersion = .14

    @staticmethod
    def _prepare_history(df: pd.DataFrame) -> pd.DataFrame:
        validate_field(df)
        history = df.copy().reset_index(drop=True)
        finish = _number(history, "finish_position")
        field_size = history.groupby(["season", "round"]).driver_id.transform("size")
        if finish.isna().any() or (finish < 1).any() or (finish > field_size).any() or (finish % 1 != 0).any():
            raise ValueError("Training requires finite official finish positions within each complete field")
        if history.assign(_finish=finish).duplicated(["season", "round", "_finish"]).any():
            raise ValueError("Training requires unique official finish positions per race")
        dnf = _number(history, "is_dnf")
        if dnf.notna().any() and not dnf.dropna().isin([0, 1]).all():
            raise ValueError("Known is_dnf outcomes must be boolean or 0/1")
        status = history.get("finish_status", pd.Series("", index=history.index)).fillna("").astype(str).str.strip().str.lower()
        confirmed_finish = status.isin(["finished", "lapped"]) | status.str.fullmatch(r"\+\d+ laps?")
        if (confirmed_finish & dnf.eq(1)).any():
            raise ValueError("Finished/lapped outcomes incorrectly labeled DNF; rebuild source history before fitting")
        disqualified = _number(history, "is_dsq").eq(1) | status.eq("disqualified")
        # DSQ gives neither usable finishing pace nor a clean reliability
        # outcome. A car can complete the race and be excluded afterwards.
        history["_dnf"] = dnf.mask(disqualified)
        history["_censored_dsq"] = disqualified
        history["_team"] = _teams(history)
        order = {key: i for i, key in enumerate(race_order(history))}
        history["_order"] = [order[key] for key in zip(history.season, history["round"])]
        history["_finisher_gain"] = np.nan
        # Both grid and result ranks are measured among finishers. This removes
        # positions gained simply because a rival retired from the pace target.
        for _, race in history.groupby(["season", "round"], sort=False):
            finishers = race[race._dnf.eq(0)]
            if len(finishers) < 2:
                continue
            valid = _number(finishers, "grid_position").gt(0)
            finishers = finishers[valid]
            if len(finishers) < 2:
                continue
            grid, _ = _grid(finishers)
            actual = finishers.finish_position.rank(method="first").to_numpy()
            history.loc[finishers.index, "_finisher_gain"] = grid - (actual - .5) / len(finishers)
        return history

    @staticmethod
    def _form(history: pd.DataFrame, column: str) -> dict[str, float]:
        if history.empty:
            return {}
        # Aggregate teammates before weighting to avoid giving a two-car team
        # twice the form evidence of a driver. Five prior equivalent races
        # shrink sparse gain estimates to zero.
        grouped = history.groupby([column, "_order"])._finisher_gain.mean().dropna().reset_index()
        if grouped.empty:
            return {}
        grouped["weight"] = .5 ** ((history._order.max() - grouped._order) / 12)
        grouped["weighted_gain"] = grouped.weight * grouped._finisher_gain
        sums = grouped.groupby(column)[["weight", "weighted_gain"]].sum()
        return (sums.weighted_gain / (sums.weight + 5)).to_dict()

    def _matrix(self, entries: pd.DataFrame, history: pd.DataFrame) -> np.ndarray:
        grid, _ = _grid(entries)
        driver_form = self._form(history, "driver_id")
        team_form = self._form(history, "_team")
        pace = _number(entries, "qualifying_pace_percent").clip(-5, 20)
        prior_pace = _number(history, "qualifying_pace_percent").clip(-5, 20).dropna()
        # Missing qualifying pace must not masquerade as a zero gap to pole.
        # Use a prior-only median, then the known current qualifying field.
        known_pace = prior_pace if len(prior_pace) else pace.dropna()
        pace_reference = known_pace.median() if len(known_pace) else 0.0
        return np.column_stack([
            grid,
            entries.driver_id.map(driver_form).fillna(0).to_numpy(),
            _teams(entries).map(team_form).fillna(0).to_numpy(),
            pace.fillna(pace_reference).to_numpy(),
        ])

    @staticmethod
    def _fit_pace(matrix: np.ndarray, target: np.ndarray):
        if len(target) < 40:
            return None
        model = make_pipeline(StandardScaler(), Ridge(alpha=40.0))
        model.fit(matrix, target)
        return model

    @staticmethod
    def _delta(model, matrix: np.ndarray) -> np.ndarray:
        if model is None:
            # Sparse-history fallback retains qualifying, with modest earlier
            # finisher-only form effects and no invented trained coefficients.
            return np.clip(-.5 * matrix[:, 1] - .5 * matrix[:, 2], -.2, .2)
        return np.clip(model.predict(matrix), -.25, .25)

    def fit(self, train: pd.DataFrame) -> "ProbabilisticRaceModel":
        self.history = self._prepare_history(train)
        matrices, targets, race_indices = [], [], []
        races = race_order(self.history)
        for order, (season, rnd) in enumerate(races):
            race = self.history[(self.history.season == season) & (self.history["round"] == rnd)]
            past = self.history.loc[eligible_history(self.history, race.iloc[0])]
            finishers = race[race._finisher_gain.notna()]
            if len(finishers) < 2:
                continue
            matrices.append(self._matrix(finishers, past))
            targets.append(-finishers._finisher_gain.to_numpy())
            race_indices.extend([order] * len(finishers))
        matrix = np.concatenate(matrices) if matrices else np.empty((0, len(FEATURES)))
        target = np.concatenate(targets) if targets else np.array([])
        race_indices = np.asarray(race_indices)
        boundary = max(4, int(len(races) * .8))
        early = race_indices < boundary
        held = ~early
        residual_method = "Conservative 0.14-field prior: insufficient chronological finisher residuals"
        residual_samples = 0
        self.dispersion = .14
        if early.sum() >= 40 and held.sum() >= 20 and len(races) >= 8:
            early_model = self._fit_pace(matrix[early], target[early])
            residuals = target[held] - self._delta(early_model, matrix[held])
            # RMS includes systematic errors; a floor prevents near-deterministic
            # forecasts on tiny/easy samples. These are score residuals, not a
            # validated coverage guarantee for simulated finishing positions.
            self.dispersion = float(np.clip(np.sqrt(np.mean(residuals ** 2)), .06, .3))
            residual_method = "Chronological final-20%-of-training finisher score residual RMS; floor 0.06 field"
            residual_samples = int(held.sum())
        self.pace_model = self._fit_pace(matrix, target)
        self.metadata = {
            "model": self.name, "simulations": self.simulations, "seed": self.seed,
            "ordering": self.ordering,
            "ordering_objective": "Maximum sum of assigned marginal position probabilities; maximizes expected exact-position hits with one driver per position, not joint full-order probability",
            "training_races": len(races), "training_rows": len(train),
            "finisher_pace_samples": int(len(target)),
            "reliability_samples": int(self.history._dnf.notna().sum()),
            "reliability_censored_dsq_samples": int(self.history._censored_dsq.sum()),
            "conditional_pace_model": "ridge correction to qualifying order" if self.pace_model is not None else "qualifying plus conservative finisher-form fallback",
            "pace_features": list(FEATURES), "ridge_alpha": 40.0,
            "missing_qualifying_pace": "prior-only median, or known current field median; zero only when the entire feature is unknown",
            "pace_dispersion_field_fraction": self.dispersion,
            "dispersion_method": residual_method, "dispersion_samples": residual_samples,
            "reliability_method": "Beta-smoothed historical fleet/team/driver outcomes; 16-race half-life; 65% driver + 35% team posterior draws",
            "reliability_prior": {"fleet_dnf": 2, "fleet_finish": 18, "team_strength": 20, "driver_strength": 12},
            "weather_pace_multipliers": PACE_MULTIPLIERS.copy(),
            "weather_dnf_odds_multipliers": DNF_ODDS_MULTIPLIERS.copy(),
            "shared_race_incident_log_odds_sigma": .35,
            "shared_team_pace_variance_fraction": .15,
            "pace_student_t_degrees_of_freedom": 5,
            "assumptions": [
                "Starting grid is an input, using qualifying when unconfirmed; qualifying remains a separate benchmark. Grid changes require a pre-cutoff source or an explicit manual scenario.",
                "Pit-lane starters are placed behind the grid; a separate pit-exit time loss is not fitted. Historical training may still use qualifying proxies.",
                "Pace is conditioned on both drivers finishing; retirement gains are excluded before fitting.",
                "Disqualifications are censored from pace and reliability fitting rather than interpreted as slow finishes or mechanical failures.",
                "Dry is a pooled historical-condition reference, not a weather-isolated fitted dry model.",
                "Mixed/wet odds and pace-spread multipliers are stress assumptions, not learned rain skill or calibrated weather effects.",
                "Student-t pace variation and shared team/race incident factors approximate race uncertainty; no lap-by-lap strategy or safety-car simulation.",
                "Retirements are placed behind finishers by a sampled uniform distance fraction; official 90% classification and disqualifications are not modeled.",
                "Intervals are central 80% simulator outcomes, not validated coverage guarantees; probabilities require out-of-sample calibration assessment.",
                "Historical result publication may be reconstructed; retrospective amendments remain a source limitation.",
            ],
        }
        if self.pace_model is not None:
            scaler, ridge = self.pace_model.steps[0][1], self.pace_model.steps[1][1]
            coefficients = ridge.coef_ / scaler.scale_
            self.metadata["pace_correction_coefficients"] = dict(zip(FEATURES, map(float, coefficients)))
            self.metadata["pace_correction_intercept"] = float(ridge.intercept_ - np.dot(coefficients, scaler.mean_))
        return self

    def _reliability(self, entries: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        history = self.history[self.history._dnf.notna()].copy()
        if history.empty:
            fleet = .1
            weights = np.array([])
        else:
            weights = .5 ** ((self.history._order.max() - history._order.to_numpy()) / 16)
            fleet = float((2 + np.sum(weights * history._dnf)) / (20 + weights.sum()))
        history["_weight"] = weights
        history["_failure"] = weights * history._dnf
        totals = {}
        for key in ("_team", "driver_id"):
            totals[key] = history.groupby(key)[["_weight", "_failure"]].sum().to_dict("index")
        driver_parameters, team_parameters, driver_counts, team_counts = [], [], [], []
        for driver, team in zip(entries.driver_id, _teams(entries)):
            team_row = totals["_team"].get(team, {"_weight": 0, "_failure": 0})
            ta = fleet * 20 + team_row["_failure"]
            tb = (1 - fleet) * 20 + team_row["_weight"] - team_row["_failure"]
            team_mean = ta / (ta + tb)
            driver_row = totals["driver_id"].get(driver, {"_weight": 0, "_failure": 0})
            da = team_mean * 12 + driver_row["_failure"]
            db = (1 - team_mean) * 12 + driver_row["_weight"] - driver_row["_failure"]
            driver_parameters.append((da, db))
            team_parameters.append((ta, tb))
            driver_counts.append(driver_row["_weight"])
            team_counts.append(team_row["_weight"])
        return (np.asarray(driver_parameters), np.asarray(team_parameters),
                np.asarray(driver_counts), np.asarray(team_counts))

    def predict(self, entries: pd.DataFrame, weather: dict[str, Any] | None = None) -> pd.DataFrame:
        if self.history is None:
            raise ValueError("Fit the probabilistic model before predicting")
        validate_field(entries)
        if len(entries[["season", "round"]].drop_duplicates()) != 1:
            raise ValueError("Forecast one complete race field at a time")
        for field in ("race_start", "prediction_cutoff"):
            if field in entries and (entries[field].isna().any() or entries[field].map(utc_time).nunique() != 1):
                raise ValueError(f"Every entrant needs one consistent {field}")
        if {"race_start", "prediction_cutoff"}.issubset(entries) and utc_time(entries.prediction_cutoff.iloc[0]) >= utc_time(entries.race_start.iloc[0]):
            raise ValueError("Prediction cutoff must be before scheduled race start")
        if "grid_available_at" in entries and entries.grid_available_at.notna().any():
            if "prediction_cutoff" not in entries:
                raise ValueError("Starting grid requires a prediction cutoff")
            if (entries.grid_available_at.dropna().map(utc_time) > utc_time(entries.prediction_cutoff.iloc[0])).any():
                raise ValueError("Starting grid was not available by prediction cutoff")
        entries = entries.sort_values("driver_id", kind="stable").reset_index(drop=True)
        if not eligible_history(self.history, entries.iloc[0]).all():
            raise ValueError("Training contains outcomes unavailable before the target prediction cutoff")
        weather = _weather(weather)
        n, draws = len(entries), self.simulations
        rng = np.random.default_rng(self.seed)
        matrix = self._matrix(entries, self.history)
        scores = matrix[:, 0] + self._delta(self.pace_model, matrix)
        teams = _teams(entries)
        team_codes, unique_teams = pd.factorize(teams, sort=True)
        driver_beta, team_beta, driver_counts, team_counts = self._reliability(entries)
        driver_risk = rng.beta(driver_beta[:, 0], driver_beta[:, 1], size=(draws, n))
        team_first = [int(np.flatnonzero(team_codes == i)[0]) for i in range(len(unique_teams))]
        team_risk = rng.beta(team_beta[team_first, 0], team_beta[team_first, 1], size=(draws, len(unique_teams)))[:, team_codes]
        risk = .65 * driver_risk + .35 * team_risk
        # Shared random numbers make weather comparisons attributable to the
        # changed scenario assumptions, rather than a different random seed.
        incidents = rng.random((draws, n))
        retirement_fraction = rng.random((draws, n))
        severity = np.exp(rng.normal(-.5 * .35 ** 2, .35, size=(draws, 1)))
        independent_pace = rng.standard_t(5, size=(draws, n)) * math.sqrt(3 / 5)
        team_pace = rng.normal(size=(draws, len(unique_teams)))[:, team_codes]
        pace_noise = math.sqrt(.85) * independent_pace + math.sqrt(.15) * team_pace
        unknown_grid = ~_number(entries, "grid_position").gt(0).to_numpy()
        spread = self.dispersion * np.where(unknown_grid, 1.5, 1.0)
        result = entries.copy()
        qualifying_column = "qualifying_position" if "qualifying_position" in entries else "grid_position"
        _, result["grid_benchmark_position"] = _grid(entries, qualifying_column)
        result["driver_reliability_effective_samples"] = driver_counts
        result["team_reliability_effective_samples"] = team_counts
        # Observed evidence is kept separate from the smoothed simulated risk.
        current = self.history[self.history.season.eq(entries.season.iloc[0]) & self.history._dnf.notna()]
        evidence = current.groupby("_team")._dnf.agg(["sum", "count"])
        result["team_season_starts"] = teams.map(evidence["count"]).fillna(0).astype(int)
        result["team_season_dnfs"] = pd.to_numeric(teams.map(evidence["sum"]), errors="coerce").fillna(0).astype(int)
        result["team_reference_dnf_probability"] = team_beta[:, 0] / team_beta.sum(axis=1)
        scenario_positions = {}
        for scenario in SCENARIOS:
            odds = risk / (1 - risk) * severity * DNF_ODDS_MULTIPLIERS[scenario]
            retired = incidents < odds / (1 + odds)
            pace = scores + pace_noise * spread * PACE_MULTIPLIERS[scenario]
            # All finishers sort before DNFs; later simulated retirements rank
            # ahead of earlier ones. No probability threshold demotes a driver.
            order = np.lexsort((-retirement_fraction, np.where(retired, 0, pace), retired), axis=1)
            positions = np.empty_like(order)
            np.put_along_axis(positions, order, np.arange(1, n + 1)[None, :], axis=1)
            scenario_positions[scenario] = positions
            result[f"{scenario}_expected_finish"] = positions.mean(axis=0)
            result[f"{scenario}_win_probability"] = (positions == 1).mean(axis=0)
            result[f"{scenario}_podium_probability"] = (positions <= min(3, n)).mean(axis=0)
            result[f"{scenario}_dnf_probability"] = retired.mean(axis=0)
        for output, source in (("expected_finish", "expected_finish"), ("win_probability", "win_probability"),
                               ("podium_probability", "podium_probability"), ("predicted_dnf_prob", "dnf_probability")):
            result[output] = sum(weather[name] * result[f"{name}_{source}"] for name in SCENARIOS)
        # Compute exact weighted empirical mixture CDFs (no second random
        # weather draw), preserving scenario probability coherence.
        cdf = np.zeros((n, n))
        for scenario, positions in scenario_positions.items():
            for rank in range(1, n + 1):
                cdf[:, rank - 1] += weather[scenario] * (positions <= rank).mean(axis=0)
        result["finish_p10"] = np.argmax(cdf >= .1 - 1e-12, axis=1) + 1
        result["finish_p90"] = np.argmax(cdf >= .9 - 1e-12, axis=1) + 1
        result["position_probabilities"] = np.diff(np.column_stack([np.zeros(n), cdf]), axis=1).clip(0, 1).tolist()
        result["model"] = self.name
        result["weather_scenario_source"] = weather["source"]
        for scenario in SCENARIOS:
            result[f"weather_weight_{scenario}"] = weather[scenario]
        self.metadata["weather"] = weather.copy()
        self.metadata["entry_count"] = n
        self.metadata["unknown_qualifying_count"] = int((~_number(entries, qualifying_column).gt(0)).sum())
        self.metadata["unknown_driver_history_count"] = int((driver_counts == 0).sum())
        mean_order = rank_scores(result, result.expected_finish.to_numpy())
        mean_order["mean_predicted_position"] = mean_order.predicted_position
        return order_forecast(mean_order, self.ordering)
