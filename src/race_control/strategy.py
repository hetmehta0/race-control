"""Small, inspectable tyre strategy model; never consumes map coordinates.

All speeds, degradation, pit losses, set counts and scenario probabilities are
assumptions unless accompanied by a fitted sample count.  Expected time is a
counterfactual simulation, not an observed result or an optimal racing policy.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from itertools import combinations, product
import json
import math
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping

import numpy as np

DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
FIA_2026 = "https://www.fia.com/system/files/documents/fia_2026_f1_regulations_-_section_b_sporting_-_iss_09_-_2026-10-01.pdf"
FIA_2025 = "https://www.fia.com/system/files/documents/fia_2025_formula_1_sporting_regulations_-_issue_5_-_2025-04-30.pdf"
FIA_2024 = "https://www.fia.com/sites/default/files/fia_2024_formula_1_sporting_regulations_-_issue_7_-_2024-07-31.pdf"
QATAR_2023 = "https://www.fia.com/news/fia-statement-treatment-tyres-2023-fia-formula-1-qatar-grand-prix-update"
QATAR_2025 = "https://press.pirelli.com/a-maximum-of-25-laps-per-tyre-set-in-qatar/"


@dataclass(frozen=True)
class SportingRules:
    """Configurable race constraints, separate from tyre performance limits.

    min_sets is sets *used*, not necessarily pit stops: a red flag can change
    tyres. Red-flag continuation is deliberately unsupported by this model.
    """
    min_dry_compounds: int = 2
    mandatory_dry: tuple[str, ...] = ("MEDIUM", "HARD")
    min_sets: int = 1
    max_tyre_laps: int | None = None
    verified: bool = False
    description: str = "Manual dry-race rules; event directives must be checked."
    sources: tuple[str, ...] = ()


def rules_for_event(season: int, event_name: str, wet: bool = False) -> SportingRules:
    """Verified general rules for 2024–26, explicitly scoped event exceptions.

    Read 2026-10-10: 2026 B6.3.6; 2025/2024 30.5. Mandatory compounds and
    remaining set ages still require the event tyre document / manual input.
    Earlier seasons use a labelled configurable assumption, not a legal claim.
    """
    sources = {2024: FIA_2024, 2025: FIA_2025, 2026: FIA_2026}
    minimum_sets, life_limit = 1, None
    source = (sources[season],) if season in sources else ()
    note = f"{season}: {'verified general race tyre rule' if source else 'unverified general tyre assumption'}"
    if season == 2025 and "monaco" in event_name.lower():
        minimum_sets = 3
        note += "; Monaco requires three sets, including in wet conditions"
    if "qatar" in event_name.lower() or "lusail" in event_name.lower():
        if season in (2023, 2025):
            life_limit = 18 if season == 2023 else 25
            source += (QATAR_2023 if season == 2023 else QATAR_2025,)
            note += f"; Qatar maximum total tyre age {life_limit} laps (new replacement sets assumed)"
    note += "; event mandatory compounds assumed M/H; other directives not verified"
    return SportingRules(1 if wet else 2, () if wet else ("MEDIUM", "HARD"),
                         minimum_sets, life_limit, season in sources, note, source)


@dataclass(frozen=True)
class StrategySettings:
    total_laps: int = 57
    baseline_pace: float = 90.0
    green_pit_loss: float = 22.0
    sc_pit_loss: float = 12.0
    vsc_pit_loss: float = 16.0
    pit_loss_uncertainty: float = 2.0
    compound_offsets: tuple[tuple[str, float], ...] = (("SOFT", -0.7), ("MEDIUM", 0.0), ("HARD", 0.65), ("INTERMEDIATE", 7.0), ("WET", 12.0))
    degradation: tuple[tuple[str, float], ...] = (("SOFT", 0.12), ("MEDIUM", 0.065), ("HARD", 0.035), ("INTERMEDIATE", 0.07), ("WET", 0.045))
    max_stint: tuple[tuple[str, int], ...] = (("SOFT", 28), ("MEDIUM", 40), ("HARD", 55), ("INTERMEDIATE", 40), ("WET", 45))
    available_sets: tuple[tuple[str, int], ...] = (("SOFT", 2), ("MEDIUM", 2), ("HARD", 2), ("INTERMEDIATE", 3), ("WET", 2))
    fuel_correction: float = 0.045
    traffic_penalty: float = 1.5
    safety_car_probability: float = 0.3
    weather: str = "dry"
    rain_probability: float = 0.0
    seed: int = 2026
    simulations: int = 96
    max_stops: int = 3
    grid_points: int = 9
    window_tolerance: float = 1.5

    def __post_init__(self) -> None:
        if not 2 <= self.total_laps <= 200:
            raise ValueError("Race length must be between 2 and 200 laps.")
        if not 30 <= self.baseline_pace <= 400:
            raise ValueError("Baseline pace must be 30–400 seconds per lap.")
        for value in (self.green_pit_loss, self.sc_pit_loss, self.vsc_pit_loss, self.pit_loss_uncertainty, self.traffic_penalty):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Pit-loss and traffic assumptions must be finite and nonnegative.")
        if not 0 <= self.fuel_correction <= 0.15:
            raise ValueError("Fuel pace correction must be between 0 and 0.15 s/lap.")
        if self.weather not in ("dry", "wet"):
            raise ValueError("Weather must be 'dry' or 'wet' (manual scenario, not forecast).")
        if not 0 <= self.rain_probability <= 1 or not 0 <= self.safety_car_probability <= 1:
            raise ValueError("Scenario probabilities must be between 0 and 1.")
        if not 8 <= self.simulations <= 2048 or not 0 <= self.max_stops <= 3 or not 3 <= self.grid_points <= 15:
            raise ValueError("Use 8–2048 simulations, 0–3 stops and 3–15 search points.")
        for compound, count in self.available_sets:
            if compound not in dict(self.degradation) or count < 0 or int(count) != count:
                raise ValueError("Available tyre sets must be known compounds with nonnegative whole counts.")
        for compound, deg in self.degradation:
            if not math.isfinite(deg) or not 0 <= deg <= 1:
                raise ValueError("Degradation must be between 0 and 1 seconds per tyre lap.")


@dataclass(frozen=True)
class PaceEstimate:
    baseline_pace: float
    degradation: tuple[tuple[str, float], ...]
    samples: int = 0
    compound_samples: tuple[tuple[str, int], ...] = ()
    residual_seconds: float = 1.5
    cutoff: str = "not fitted"
    explanation: str = "No suitable as-of laps: manual pace and degradation assumptions."


@dataclass(frozen=True)
class StrategyPlan:
    compounds: tuple[str, ...]
    pit_laps: tuple[int, ...]
    pit_windows: tuple[tuple[int, int], ...]
    expected_seconds: float
    uncertainty_seconds: float
    delta_seconds: float = 0.0
    relative_uncertainty_seconds: float = 0.0


@dataclass(frozen=True)
class PlanResult:
    best: StrategyPlan
    alternatives: tuple[StrategyPlan, ...]
    evaluated: int
    assumptions: tuple[str, ...]
    settings: StrategySettings
    rules: SportingRules
    pace: PaceEstimate
    objective: str = "Minimum expected race time among evaluated feasible sequences and pit windows."


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _suitable(row: Mapping[str, Any], cutoff: Any) -> bool:
    # Availability is mandatory. A complete lap's fields cannot be used merely
    # because its *start* precedes the cutoff. Missing provenance is excluded.
    available = row.get("available_at")
    try:
        if available is None or not available < cutoff:
            return False
    except TypeError:
        return False
    if any(bool(row.get(flag, False)) for flag in ("pit", "in_lap", "out_lap", "deleted")):
        return False
    if row.get("is_accurate", True) is not True or str(row.get("track_status", "UNKNOWN")).upper() not in ("GREEN", "1"):
        return False
    return all(_finite(row.get(key)) is not None for key in ("lap_seconds", "tyre_age", "lap_number")) and 30 < float(row["lap_seconds"]) < 400


def fit_pace(observations: Iterable[Mapping[str, Any]], cutoff: Any, settings: StrategySettings | None = None) -> PaceEstimate:
    """Fit a robust compound-specific linear degradation model before cutoff.

    Fuel is a fixed bounded correction, not jointly fit against correlated age.
    Only compounds with >=6 laps and >=4 laps of age variation get a fitted
    slope; offsets remain explicit manual assumptions. Training MAE is reported
    separately from out-of-sample evaluation.
    """
    settings = settings or StrategySettings()
    # Bound the robust pairwise fit and favour recent evidence. Callers choose
    # comparable sessions; unrelated circuit pace should not be pooled.
    rows = sorted((row for row in observations if _suitable(row, cutoff) and row.get("compound") in dict(settings.degradation)), key=lambda r: r["available_at"])[-240:]
    if not rows:
        return PaceEstimate(settings.baseline_pace, settings.degradation, cutoff=str(cutoff))
    offsets, degradation = dict(settings.compound_offsets), dict(settings.degradation)
    counts, fitted = Counter(row["compound"] for row in rows), []
    for compound in counts:
        values = [r for r in rows if r["compound"] == compound]
        if len(values) < 6 or max(float(r["tyre_age"]) for r in values) - min(float(r["tyre_age"]) for r in values) < 4:
            continue
        ages = np.array([float(r["tyre_age"]) for r in values])
        times = np.array([float(r["lap_seconds"]) + settings.fuel_correction * float(r["lap_number"]) for r in values])
        # Median pairwise slope tolerates occasional slow traffic laps.
        slopes = [(times[j] - times[i]) / (ages[j] - ages[i]) for i in range(len(values)) for j in range(i + 1, len(values)) if abs(ages[j] - ages[i]) >= 3]
        if slopes:
            degradation[compound] = float(np.clip(np.median(slopes), 0.0, 0.35))
            fitted.append(compound)
    bases = [float(r["lap_seconds"]) - offsets[r["compound"]] - degradation[r["compound"]] * float(r["tyre_age"]) + settings.fuel_correction * float(r["lap_number"]) for r in rows]
    base = float(np.clip(median(bases), 30, 400))
    residual = float(median(abs(value - base) for value in bases))
    explanation = f"{len(rows)} suitable laps before cutoff; fitted slopes: {', '.join(sorted(fitted)) or 'none (sparse age range)'}; other slopes and compound offsets are assumptions."
    return PaceEstimate(base, tuple(degradation.items()), len(rows), tuple(sorted(counts.items())), max(0.2, residual), str(cutoff), explanation)


@dataclass(frozen=True)
class _Candidate:
    compounds: tuple[str, ...]
    pits: tuple[int, ...]
    draws: np.ndarray


def _search(settings: StrategySettings, rules: SportingRules, pace: PaceEstimate,
            *, start_lap: int = 0, current_compound: str | None = None,
            current_age: int = 0, used_compounds: tuple[str, ...] = (),
            completed_stops: int = 0, track_status: str = "GREEN",
            extra_traffic: float = 0.0) -> list[_Candidate]:
    remaining = settings.total_laps - start_lap
    if remaining <= 0:
        return []
    compounds = ("INTERMEDIATE", "WET") if settings.weather == "wet" else DRY_COMPOUNDS
    inventory = dict(settings.available_sets)
    available = tuple(c for c in compounds if inventory.get(c, 0) > 0)
    offsets, degradation, lengths = dict(settings.compound_offsets), dict(pace.degradation), dict(settings.max_stint)
    rng = np.random.default_rng(settings.seed)
    # All candidates use these exact common draws. No candidate-local RNG.
    deg_draw = np.clip(rng.normal(1, 0.20, settings.simulations), 0.35, 1.8)
    pit_draw = rng.normal(0, settings.pit_loss_uncertainty, settings.simulations)
    pace_draw = rng.normal(0, pace.residual_seconds * 0.35, settings.simulations)
    sc_lap = np.where(rng.random(settings.simulations) < settings.safety_car_probability,
                      rng.integers(start_lap, settings.total_laps, settings.simulations), -100)
    rain_lap = np.where(rng.random(settings.simulations) < settings.rain_probability,
                        rng.integers(start_lap, settings.total_laps, settings.simulations), settings.total_laps)
    base = (pace.baseline_pace + pace_draw) * remaining - settings.fuel_correction * sum(range(start_lap + 1, settings.total_laps + 1))
    # We model the SC pit opportunity, not exact field bunching, tyre cooling or
    # restart order. Shared neutralised running time cancels in comparisons.
    pit_points = set(int(round(v)) for v in np.linspace(start_lap + 1, settings.total_laps - 1, settings.grid_points))
    if current_compound:
        pit_points.update((start_lap, start_lap + 1, start_lap + 2, start_lap + 3))
    # Equal-stint anchors prevent a coarse grid from excluding tight life limits.
    for stops in range(1, settings.max_stops + 1):
        pit_points.update(start_lap + round(remaining * i / (stops + 1)) for i in range(1, stops + 1))
    pit_points = sorted(p for p in pit_points if start_lap <= p < settings.total_laps and (current_compound or p > 0))
    candidates: list[_Candidate] = []
    for stops in range(settings.max_stops + 1):
        if stops + completed_stops + 1 < rules.min_sets:
            continue
        for pits in combinations(pit_points, stops):
            boundaries = (start_lap, *pits, settings.total_laps)
            stint_lengths = tuple(b - a for a, b in zip(boundaries, boundaries[1:]))
            # Very short stops are permitted only for a current pit-now action.
            if any(n < min(3, remaining) for n in stint_lengths[1:]) or (stint_lengths[0] < 1 and not current_compound):
                continue
            seqs = ((current_compound, *tail) for tail in product(available, repeat=stops)) if current_compound else product(available, repeat=stops + 1)
            for sequence in seqs:
                if any(count > inventory.get(c, 0) for c, count in Counter(sequence).items()):
                    continue
                used = set(sequence) | set(used_compounds)
                wet_used = bool(used & {"INTERMEDIATE", "WET"})
                if not wet_used and (len(used & set(DRY_COMPOUNDS)) < rules.min_dry_compounds or (rules.mandatory_dry and not used.intersection(rules.mandatory_dry))):
                    continue
                ages = (current_age, *([0] * stops))
                if any(n + age > min(lengths[c], rules.max_tyre_laps or 10000) for c, n, age in zip(sequence, stint_lengths, ages)):
                    continue
                times = base.copy()
                for c, begin, end, age in zip(sequence, boundaries, boundaries[1:], ages):
                    n = end - begin
                    age_sum = n * age + n * (n + 1) / 2
                    times += n * offsets[c] + age_sum * degradation[c] * deg_draw
                    if settings.weather == "dry":
                        # Stress test only: no clairvoyant rain-triggered stop.
                        times += np.maximum(0, end - np.maximum(begin, rain_lap)) * 8.0
                    elif c == "WET":
                        # Manual all-wet scenario permits a heavier-rain draw.
                        times -= np.maximum(0, end - np.maximum(begin, rain_lap)) * 6.0
                for pit in pits:
                    neutralized = (sc_lap <= pit) & (pit < sc_lap + 3)
                    loss = np.where(neutralized, settings.sc_pit_loss, settings.green_pit_loss)
                    if pit <= start_lap + 1 and track_status in ("SC", "VSC"):
                        loss = np.full(settings.simulations, settings.sc_pit_loss if track_status == "SC" else settings.vsc_pit_loss)
                    times += np.maximum(0, loss + pit_draw) + settings.traffic_penalty
                    if pit <= start_lap + 1:
                        times += extra_traffic
                candidates.append(_Candidate(tuple(sequence), tuple(pits), times))
    return sorted(candidates, key=lambda c: (float(c.draws.mean()), c.pits, c.compounds))


def _plan(candidate: _Candidate, candidates: list[_Candidate], best: _Candidate, settings: StrategySettings) -> StrategyPlan:
    close = [c for c in candidates if c.compounds == candidate.compounds and float(c.draws.mean()) <= float(candidate.draws.mean()) + settings.window_tolerance]
    windows = tuple((min(c.pits[i] for c in close), max(c.pits[i] for c in close)) for i in range(len(candidate.pits)))
    delta = candidate.draws - best.draws
    return StrategyPlan(candidate.compounds, candidate.pits, windows, float(candidate.draws.mean()), float(candidate.draws.std()), float(delta.mean()), float(delta.std()))


def plan_strategy(settings: StrategySettings, rules: SportingRules | None = None, pace: PaceEstimate | None = None) -> PlanResult:
    rules = rules or SportingRules(min_dry_compounds=1 if settings.weather == "wet" else 2)
    pace = pace or PaceEstimate(settings.baseline_pace, settings.degradation)
    candidates = _search(settings, rules, pace)
    if not candidates:
        raise ValueError("No feasible strategy: increase available sets/stint limits or check race rules and stop limit.")
    best = candidates[0]
    # Alternatives must differ in compound sequence or stop count, not merely a
    # one-lap shift already represented by the best candidate's pit window.
    alternatives, seen = [], {best.compounds}
    for candidate in candidates[1:]:
        if candidate.compounds not in seen:
            alternatives.append(_plan(candidate, candidates, best, settings))
            seen.add(candidate.compounds)
        if len(alternatives) == 3:
            break
    assumptions = (
        pace.explanation,
        "Available sets ASSUMED new: " + ", ".join(f"{c} {n}" for c, n in settings.available_sets) + "; actual remaining inventory unknown.",
        f"Pit loss manual: green {settings.green_pit_loss:g}s / SC {settings.sc_pit_loss:g}s / VSC {settings.vsc_pit_loss:g}s, SD {settings.pit_loss_uncertainty:g}s.",
        f"Fuel correction {settings.fuel_correction:g}s per race lap (bounded pace effect; no refuelling). Traffic {settings.traffic_penalty:g}s per stop; rivals stay out.",
        f"Weather: user {settings.weather} scenario, rain stress probability {settings.rain_probability:.0%}; no forecast or future weather used.",
        f"SC occurrence {settings.safety_car_probability:.0%} / random lap / 3 laps; no exact bunching, overtaking or reactive future policy.",
        rules.description,
        f"{settings.simulations} shared seeded scenarios, seed {settings.seed}; uncertainty is scenario SD, not a calibrated confidence interval.",
        "Pit window bounds span evaluated timings within tolerance; windows are conditional on the other stops, not every combination is feasible. Reassess for flags, rain, pace changes or rival stops. Red-flag tyre changes unsupported.",
    )
    return PlanResult(_plan(best, candidates, best, settings), tuple(alternatives), len(candidates), assumptions, settings, rules, pace)


def save_plan(result: PlanResult, path: str | Path) -> Path:
    """Save the original plan, settings, training provenance, seed and rules."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    return path


def load_plan(path: str | Path) -> PlanResult:
    """Restore a saved plan without running a new fit or changing its seed."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    settings_data = record["settings"]
    for key in ("compound_offsets", "degradation", "max_stint", "available_sets"):
        settings_data[key] = tuple(tuple(value) for value in settings_data[key])
    settings = StrategySettings(**settings_data)
    rules_data = record["rules"]
    for key in ("mandatory_dry", "sources"):
        rules_data[key] = tuple(rules_data[key])
    pace_data = record["pace"]
    for key in ("degradation", "compound_samples"):
        pace_data[key] = tuple(tuple(value) for value in pace_data[key])
    def restore_plan(value: dict) -> StrategyPlan:
        return StrategyPlan(**{**value, "compounds": tuple(value["compounds"]), "pit_laps": tuple(value["pit_laps"]), "pit_windows": tuple(tuple(v) for v in value["pit_windows"])})
    return PlanResult(restore_plan(record["best"]), tuple(restore_plan(p) for p in record["alternatives"]), int(record["evaluated"]), tuple(record["assumptions"]), settings, SportingRules(**rules_data), PaceEstimate(**pace_data), record["objective"])


@dataclass(frozen=True)
class RejoinEstimate:
    low: int | None
    high: int | None
    nearby: tuple[str, ...]
    pit_loss: float
    uncertainty: float
    assumption: str


def _status(value: Any) -> str:
    return str(getattr(value, "value", value)).upper()


def estimate_rejoin(state: Any, driver_id: str, settings: StrategySettings) -> RejoinEstimate:
    """Project relative *timing* over pit loss. No distance conversion or dots.

    Same-lap rivals advance according to their own recent lap pace. Unknown
    gaps widen the range; lapped status alone does not invent a time gap.
    """
    driver = state.drivers.get(driver_id)
    status = _status(state.track_status)
    loss = settings.sc_pit_loss if status == "SC" else settings.vsc_pit_loss if status == "VSC" else settings.green_pit_loss
    spread = max(2, settings.pit_loss_uncertainty * 2)
    assumption = "Rivals stay out; recent pace held over pit loss; timing-gap range, no map-derived distance."
    if driver is None or getattr(driver, "position", None) is None or status == "RED":
        return RejoinEstimate(None, None, (), loss, spread, "Rejoin unavailable: classification or supported race state missing.")
    def timing_gap(car):
        if getattr(car, "lapped", 0):
            return None
        gap = getattr(car, "gap", None)
        # The feed uses a LAP n badge instead of a delta for its confirmed
        # leader. Truly missing gaps remain unknown, including on snapshots.
        if car.position == 1 and isinstance(gap, str) and gap.upper().startswith("LAP "):
            return 0.0
        return _finite(gap)

    own_gap = timing_gap(driver)
    own_pace = _finite(getattr(driver, "last_lap", None)) or settings.baseline_pace
    if own_gap is None:
        return RejoinEstimate(None, None, (), loss, spread, "Rejoin unavailable: selected driver time gap unknown (possibly lapped).")
    definitely_ahead, possibly_ahead, nearby = 0, 0, []
    for rival in state.drivers.values():
        if rival.driver_id == driver_id or getattr(rival, "retired", False):
            continue
        gap = timing_gap(rival)
        if gap is None:
            # Officially ahead lapped competitors remain ahead over one pit stop;
            # unknown contenders behind can widen the uncertainty, never vanish.
            if rival.position is not None and rival.position < driver.position:
                definitely_ahead += 1
            possibly_ahead += 1
            continue
        rival_pace = _finite(getattr(rival, "last_lap", None)) or own_pace
        pace_drift = loss * (rival_pace - own_pace) / max(30, own_pace)
        difference = gap + pace_drift - (own_gap + loss)
        definitely_ahead += difference < -spread
        possibly_ahead += difference < spread
        if abs(difference) <= max(5, spread):
            nearby.append(getattr(rival, "abbreviation", None) or rival.driver_id)
    if status in ("SC", "VSC"):
        assumption += f" {status}: queue/restart effects unresolved; no assumed bunching."
    return RejoinEstimate(1 + definitely_ahead, 1 + possibly_ahead, tuple(nearby[:5]), loss, spread, assumption)


@dataclass(frozen=True)
class Recommendation:
    action: str
    compound: str | None
    pit_window: tuple[int, int] | None
    advantage_seconds: float | None
    rejoin: RejoinEstimate | None
    reason: str
    qualified: bool = False
    options: tuple[tuple[str, float], ...] = ()


class LiveStrategy:
    """Event/lap-triggered continuation search with hysteresis.

    Call from a worker, not a rendering timer. The original PlanResult is
    immutable and never changed. This class mutates no observed race state.
    """
    def __init__(self, hysteresis_seconds: float = 1.5) -> None:
        self.hysteresis_seconds = hysteresis_seconds
        self._key: tuple[Any, ...] | None = None
        self._last: Recommendation | None = None
        self._red_seen = False

    def update(self, state: Any, driver_id: str, baseline: PlanResult) -> Recommendation:
        driver = state.drivers.get(driver_id)
        status = _status(state.track_status)
        feed = _status(state.feed_status)
        if driver is None:
            return Recommendation("UNAVAILABLE", None, None, None, None, "Select a driver with confirmed timing.", True)
        if getattr(driver, "retired", False) or getattr(driver, "finished", False) or getattr(state, "finished", False):
            return Recommendation("NO ACTION", None, None, None, None, "Driver retired or session finished.")
        if status == "RED":
            self._red_seen = True
            return Recommendation("HOLD", None, None, None, None, "RED FLAG: suspension tyre changes/restart rules require confirmed instructions; normal strategy suspended.", True)
        if status not in ("GREEN", "YELLOW", "SC", "VSC"):
            return Recommendation("UNAVAILABLE", None, None, None, None, "Track status unknown: wait for confirmed race-control state.", True)
        distance = getattr(state, "total_laps", None)
        if distance is None:
            return Recommendation("UNAVAILABLE", None, None, None, None, f"Race distance unknown. Saved/manual {baseline.settings.total_laps}-lap plan shown for reference; waiting for confirmed scheduled laps.", True)
        if feed in ("STALE", "DISCONNECTED", "ACCESS UNAVAILABLE", "CONNECTING", "WAITING FOR SESSION"):
            return Recommendation("UNAVAILABLE", None, None, None, None, f"{feed}: wait for fresh timing before recommending a stop.", True)
        if getattr(driver, "in_pit", False):
            return Recommendation("IN PIT", None, None, None, None, "Confirmed pit entry; waiting for confirmed tyres and exit.", True)
        lap, age, compound = getattr(driver, "lap", None), getattr(driver, "tyre_age", None), getattr(driver, "compound", None)
        if lap is None or age is None or compound not in dict(baseline.settings.degradation):
            return Recommendation("UNAVAILABLE", None, None, None, None, "Confirmed lap, tyre compound and tyre age are needed.", True)
        if lap >= distance:
            return Recommendation("NO ACTION", None, None, None, None, "Race distance complete.")
        if baseline.rules.min_sets > 1 and getattr(driver, "stops", None) is None:
            return Recommendation("UNAVAILABLE", None, None, None, None, "Required tyre-set count cannot be checked: confirmed stop history unknown.", True)
        rainfall = getattr(state, "weather", {}).get("Rainfall", getattr(state, "weather", {}).get("rainfall"))
        is_raining = str(rainfall).lower() in ("true", "1", "1.0", "yes")
        if is_raining and baseline.settings.weather == "dry":
            return Recommendation("REASSESS WEATHER", None, None, None, None, "Observed rain differs from saved dry scenario. Dry/wet crossover and grip are not measured: compare a manual wet plan; no tyre-switch recommendation.", True)
        checkpoint = _finite(getattr(driver, "last_timing_time", None))
        if checkpoint is None:
            checkpoint = _finite(getattr(driver, "last_update", None))
        if checkpoint is not None and state.clock - checkpoint > max(30, (getattr(driver, "last_lap", None) or baseline.settings.baseline_pace) * 1.5):
            return Recommendation("UNAVAILABLE", None, None, None, None, "Selected driver timing is stale.", True)
        recent = tuple(getattr(driver, "recent_laps", ()))[-5:]
        key = (id(baseline), driver_id, lap, age, compound, status, tuple((d.driver_id, d.stops, d.in_pit, d.retired) for d in state.drivers.values()), repr(getattr(state, "weather", {})), tuple(round(float(v), 1) for v in recent if _finite(v) is not None), distance)
        if key == self._key and self._last:
            return self._last
        settings = replace(baseline.settings, total_laps=int(distance))
        rejoin = estimate_rejoin(state, driver_id, settings)
        extra_traffic = min(8.0, len(rejoin.nearby) * 1.5)
        used = tuple(getattr(driver, "compounds_used", ()) or (compound,))
        # Remaining inventory is hypothetical. Observed compound counts cannot
        # reveal which allocated physical sets remain available.
        observations = getattr(driver, "pace_observations", ())
        # Only explicit clean lap observations collected by the reducer can
        # alter the model. A raw recent_laps list has no pit/flag provenance.
        fitted = fit_pace(observations, state.clock + 1e-9, replace(settings, baseline_pace=baseline.pace.baseline_pace, degradation=baseline.pace.degradation))
        current_pace = fitted if fitted.samples >= 6 else baseline.pace
        candidates = _search(settings, baseline.rules, current_pace, start_lap=int(lap), current_compound=compound, current_age=int(age), used_compounds=used, completed_stops=int(getattr(driver, "stops", 0) or 0), track_status=status, extra_traffic=extra_traffic)
        if not candidates:
            result = Recommendation("UNAVAILABLE", None, None, None, rejoin, "No feasible continuation under assumed set inventory, tyre life and sporting rules.", True)
        else:
            now = next((c for c in candidates if c.pits and c.pits[0] <= lap + 1), None)
            window = next((c for c in candidates if c.pits and c.pits[0] > lap + 1), None)
            stay = next((c for c in candidates if not c.pits), None)
            options = tuple((name, float(c.draws.mean())) for name, c in (("STAY OUT", stay), ("PIT NOW", now), ("PIT WITHIN A WINDOW", window)) if c is not None)
            best = candidates[0]
            other = min((c for c in (now, window, stay) if c is not None and c is not best), key=lambda c: c.draws.mean(), default=None)
            advantage = float(np.mean(other.draws - best.draws)) if other is not None else None
            action = "STAY OUT" if not best.pits else "PIT NOW" if best.pits[0] <= lap + 1 else "PIT WITHIN A WINDOW"
            # Hold a still-feasible previous action when the model advantage is
            # smaller than noise. Never hold across neutralisation or tyre change.
            prev_candidate = {"STAY OUT": stay, "PIT NOW": now, "PIT WITHIN A WINDOW": window}.get(self._last.action if self._last else "")
            stable_context = self._key is not None and self._key[1] == driver_id and self._key[4:6] == key[4:6]
            if stable_context and prev_candidate is not None and self._last and self._last.action != action and float(np.mean(prev_candidate.draws - best.draws)) < self.hysteresis_seconds:
                best, action = prev_candidate, self._last.action
                advantage = 0.0
            plan = _plan(best, candidates, candidates[0], settings)
            next_compound = best.compounds[1] if best.pits else best.compounds[0]
            pit_window = plan.pit_windows[0] if plan.pit_windows else None
            reason = f"L{lap}, {compound} age {age}; {status} pit loss {rejoin.pit_loss:g}s. Compares tyre time, remaining stints and traffic ({extra_traffic:g}s extra); rivals stay out."
            if self._key and key[6] != self._key[6]:
                reason += " Pit/retirement state changed."
            if status in ("SC", "VSC"):
                reason += f" {status} discount applies only now/next lap; duration and queue effects uncertain."
            if current_pace is fitted:
                reason += f" Refit from {fitted.samples} confirmed clean as-of laps."
            elif recent:
                reason += " Insufficient clean-lap provenance for a pace refit; saved model retained."
            if self._red_seen:
                reason += " Post-red-flag tyre changes/inventory unresolved; continuation is conditional."
            if settings.total_laps != baseline.settings.total_laps:
                reason += f" Confirmed distance {settings.total_laps} laps replaces the original {baseline.settings.total_laps}-lap assumption in this continuation."
            if getattr(driver, "stops", None) is None:
                reason += " Stop history unknown; tyre-rule compliance assumes only confirmed compounds."
            reason += " Set inventory assumed; time advantage is a simulator estimate."
            result = Recommendation(action, next_compound, pit_window, advantage, rejoin, reason, True, options)
        self._key, self._last = key, result
        return result


def evaluate_pace(training: Iterable[Mapping[str, Any]], validation: Iterable[Mapping[str, Any]], cutoff: Any, settings: StrategySettings | None = None) -> dict[str, Any]:
    """Chronological held-out pace MAE against a training-only median baseline."""
    settings = settings or StrategySettings()
    training = list(training)
    fitted = fit_pace(training, cutoff, settings)
    train = [r for r in training if _suitable(r, cutoff)]
    future = []
    for row in validation:
        try:
            if row.get("available_at") is not None and row["available_at"] >= cutoff and _suitable(row, row["available_at"] + (1 if isinstance(row["available_at"], (int, float)) else timedelta(microseconds=1))):
                future.append(row)
        except TypeError:
            continue
    if not train or not future:
        return {"samples": 0, "pace_mae": None, "median_baseline_mae": None, "reason": "Need suitable laps on both sides of the cutoff."}
    offsets, degradation = dict(settings.compound_offsets), dict(fitted.degradation)
    errors, baseline_errors = [], []
    simple = median(float(row["lap_seconds"]) for row in train)
    for row in future:
        if row.get("compound") not in offsets:
            continue
        predicted = fitted.baseline_pace + offsets[row["compound"]] + degradation[row["compound"]] * float(row["tyre_age"]) - settings.fuel_correction * float(row["lap_number"])
        errors.append(abs(predicted - float(row["lap_seconds"])))
        baseline_errors.append(abs(simple - float(row["lap_seconds"])))
    return {"samples": len(errors), "pace_mae": float(np.mean(errors)) if errors else None, "median_baseline_mae": float(np.mean(baseline_errors)) if errors else None, "cutoff": str(cutoff)}


def evaluate_pit_loss(observations: Iterable[Mapping[str, Any]], settings: StrategySettings, cutoff: Any) -> dict[str, Any]:
    """Evaluate measured *time lost*, never pit transit duration masquerading as loss.

    Inputs must supply pit_loss_seconds, available_at and GREEN/SC/VSC status.
    No benchmark is reported when only pit entry/exit transit is available.
    """
    values, errors = [], []
    for row in observations:
        measured = _finite(row.get("pit_loss_seconds"))
        status = _status(row.get("track_status", "UNKNOWN"))
        try:
            if measured is None or measured < 0 or row.get("available_at") is None or row["available_at"] >= cutoff or status not in ("GREEN", "SC", "VSC"):
                continue
        except TypeError:
            continue
        estimate = settings.sc_pit_loss if status == "SC" else settings.vsc_pit_loss if status == "VSC" else settings.green_pit_loss
        values.append(measured)
        errors.append(abs(measured - estimate))
    return {"samples": len(values), "mae": float(np.mean(errors)) if errors else None,
            "observed_median": float(median(values)) if values else None,
            "reason": "Measured pit-loss samples only; pit-lane duration is not race time lost." if values else "No matched observed pit-loss samples; manual pit loss remains unvalidated."}


def fit_cached_model(repository: Any, season: int | None, round_number: int | None,
                     driver_id: str, settings: StrategySettings) -> tuple[PaceEstimate, dict[str, Any]]:
    """Use cached same-event practice only; no network request, race or future rows.

    Qualifying-only data cannot identify race-fuel pace or representative tyre
    degradation and therefore does not silently replace manual race settings.
    Diagnostics use a chronological 75/25 split before the race cutoff.
    """
    fallback = PaceEstimate(settings.baseline_pace, settings.degradation)
    diagnostic: dict[str, Any] = {"summary": "No cached suitable pre-race practice laps; manual assumptions retained.", "pace": {"samples": 0}, "pit_loss": {"samples": 0}, "cutoff": None}
    if season is None or round_number is None:
        diagnostic["summary"] = "DEMO: synthetic scenario; all model inputs are manual assumptions."
        return fallback, diagnostic
    try:
        race = next(row for row in repository.schedules(season) if row["round_number"] == round_number)
        raw_date = str(race.get("race_date", race.get("date", "")))
        cutoff_dt = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
        if cutoff_dt.tzinfo is None or cutoff_dt.utcoffset() is None:
            diagnostic["summary"] = "Race-start timezone is unavailable; a safe prediction cutoff cannot be established. Manual assumptions retained."
            return replace(fallback, explanation=diagnostic["summary"]), diagnostic
        cutoff = cutoff_dt.timestamp()
        rows = repository.practice_observations(season, round_number)
    except (ValueError, OSError, StopIteration, AttributeError, RuntimeError) as exc:
        diagnostic["summary"] += f" ({type(exc).__name__})"
        return fallback, diagnostic
    diagnostic["cutoff"] = raw_date
    selected = [row for row in rows if str(row.get("driver_id", "")) == str(driver_id) or str(row.get("abbreviation", "")) == str(driver_id)]
    practice = [row for row in selected if str(row.get("session", "")).upper() not in ("Q", "QUALIFYING", "SQ", "SPRINT QUALIFYING") and _suitable(row, cutoff)]
    if not practice:
        if selected:
            diagnostic["summary"] = f"{len(selected)} cached rows, but no suitable practice race-pace sample before {raw_date}; qualifying excluded; manual race assumptions retained."
        return replace(fallback, cutoff=raw_date, explanation=diagnostic["summary"]), diagnostic
    fitted = fit_pace(practice, cutoff, settings)
    ordered = sorted(practice, key=lambda r: r["available_at"])
    split = ordered[min(len(ordered) - 1, max(1, int(len(ordered) * 0.75)))]["available_at"]
    evaluation = evaluate_pace(ordered, ordered, split, settings)
    pits = evaluate_pit_loss(selected, settings, cutoff)
    summary = fitted.explanation + " Practice fuel loads unknown; fuel and offsets remain assumptions."
    if evaluation["samples"]:
        summary += f" Held-out MAE {evaluation['pace_mae']:.2f}s vs median {evaluation['median_baseline_mae']:.2f}s ({evaluation['samples']} laps)."
    summary += " " + pits["reason"]
    diagnostic.update(summary=summary, pace=evaluation, pit_loss=pits)
    return replace(fitted, explanation=summary), diagnostic
