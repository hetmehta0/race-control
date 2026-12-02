"""Strategy tests are offline and use deterministic known timing only."""
from dataclasses import asdict, replace
import json

import pytest

from src.race_control.state import DriverState, RaceState
from src.race_control.strategy import (
    LiveStrategy, SportingRules, StrategySettings, estimate_rejoin,
    evaluate_pace, evaluate_pit_loss, fit_cached_model, fit_pace, load_plan,
    plan_strategy, rules_for_event, save_plan,
)


def settings(**kwargs):
    return StrategySettings(total_laps=24, simulations=16, grid_points=5, **kwargs)


def race(**kwargs):
    driver = DriverState("A", abbreviation="AAA", position=1, lap=20, gap=0,
                         compound="HARD", tyre_age=2, stops=1, last_lap=90,
                         compounds_used=["MEDIUM", "HARD"], last_update=1800)
    state = RaceState(drivers={"A": driver}, clock=1800, track_status="GREEN", feed_status="RECEIVING DATA", total_laps=24)
    for name, value in kwargs.items():
        setattr(state, name, value)
    return state


def test_deterministic_feasible_plans_and_meaningful_alternatives():
    s = settings()
    p = plan_strategy(s, rules_for_event(2026, "Bahrain"))
    assert p == plan_strategy(s, p.rules)
    assert p.evaluated > 50
    for plan in (p.best, *p.alternatives):
        assert len(set(plan.compounds)) >= 2
        assert set(plan.compounds).intersection(p.rules.mandatory_dry)
        assert len(plan.pit_laps) == len(plan.compounds) - 1
        assert all(0 < n < s.total_laps for n in plan.pit_laps)
        assert plan.delta_seconds >= -1e-8
        assert all(lo <= n <= hi for n, (lo, hi) in zip(plan.pit_laps, plan.pit_windows))
        assert all(plan.compounds.count(c) <= count for c, count in s.available_sets)
    assert len({p.best.compounds, *(p.compounds for p in p.alternatives)}) == 1 + len(p.alternatives)


def test_seed_changes_uncertainty_and_inventory_is_enforced():
    s = settings(available_sets=(("MEDIUM", 1), ("HARD", 1)))
    first = plan_strategy(s)
    assert len(first.best.compounds) == 2
    assert first.best.expected_seconds != plan_strategy(replace(s, seed=9)).best.expected_seconds
    with pytest.raises(ValueError, match="No feasible"):
        plan_strategy(replace(s, available_sets=(("HARD", 1),)))


def test_event_specific_rules_do_not_leak_to_other_seasons():
    assert rules_for_event(2025, "Monaco Grand Prix").min_sets == 3
    assert rules_for_event(2026, "Monaco Grand Prix").min_sets == 1
    assert rules_for_event(2025, "Monaco", wet=True).min_sets == 3
    assert rules_for_event(2024, "Qatar").max_tyre_laps is None
    assert rules_for_event(2023, "Qatar").max_tyre_laps == 18
    assert rules_for_event(2025, "Qatar").max_tyre_laps == 25
    assert not rules_for_event(2019, "Monaco").verified


def test_qatar_life_limit_enforced_for_each_stint():
    p = plan_strategy(StrategySettings(total_laps=57, simulations=8, grid_points=3), rules_for_event(2023, "Qatar"))
    assert len(p.best.pit_laps) == 3
    limits = (0, *p.best.pit_laps, 57)
    assert max(b - a for a, b in zip(limits, limits[1:])) <= 18


def test_cutoff_filters_future_unknown_pit_and_neutralized_laps():
    rows = [dict(available_at=n, lap_seconds=90 + 0.1 * n - 0.045 * n,
                 compound="MEDIUM", tyre_age=n, lap_number=n, track_status="GREEN") for n in range(1, 11)]
    bad = [dict(rows[0], available_at=50, lap_seconds=35),
           dict(rows[0], available_at=2, pit=True, lap_seconds=200),
           dict(rows[0], available_at=3, track_status="SC", lap_seconds=300),
           dict(rows[0], available_at=None, lap_seconds=35),
           dict(rows[0], available_at=4, out_lap=True, lap_seconds=200),
           dict(rows[0], available_at=5, in_lap=True, lap_seconds=200)]
    p = fit_pace(rows + bad, cutoff=10, settings=settings())
    assert p.samples == 9  # Strictly less than cutoff, not <=.
    assert p.baseline_pace == pytest.approx(90)
    assert dict(p.degradation)["MEDIUM"] == pytest.approx(0.1)
    assert p == fit_pace(rows, cutoff=10, settings=settings())
    assert fit_pace([], cutoff=10).samples == 0


def test_rejoin_uses_timing_and_pace_not_map_progress():
    state = race()
    state.drivers.update({
        "B": DriverState("B", abbreviation="BBB", position=2, gap=10, lap=20, last_lap=90),
        "C": DriverState("C", abbreviation="CCC", position=3, gap=23, lap=20, last_lap=90),
        "D": DriverState("D", abbreviation="DDD", position=4, gap=50, lap=20, last_lap=90),
    })
    r = estimate_rejoin(state, "A", settings())
    assert (r.low, r.high) == (2, 3)
    assert r.nearby == ("CCC",)
    state.drivers["A"].checkpoint_progress = 0.99
    state.drivers["C"].checkpoint_progress = 0.01
    assert r == estimate_rejoin(state, "A", settings())
    state.drivers["C"].gap = None
    state.drivers["C"].lapped = 1
    assert estimate_rejoin(state, "A", settings()).high == 3


def test_rejoin_unknown_gap_stays_unknown():
    state = race()
    state.drivers["A"].gap = None
    assert estimate_rejoin(state, "A", settings()).low is None


def test_safety_car_is_not_always_pit_and_baseline_is_immutable():
    baseline = plan_strategy(settings(), rules_for_event(2026, "Bahrain"))
    original = asdict(baseline)
    state = race(track_status="SC")
    before = asdict(state)
    recommendation = LiveStrategy().update(state, "A", baseline)
    assert recommendation.action == "STAY OUT"
    assert recommendation.rejoin.pit_loss == 12
    assert asdict(state) == before
    assert asdict(baseline) == original


def test_old_tyres_can_justify_pitting_under_sc():
    baseline = plan_strategy(settings(), rules_for_event(2026, "Bahrain"))
    state = race(track_status="SC")
    state.drivers["A"].lap = 8
    state.drivers["A"].compound = "SOFT"
    state.drivers["A"].compounds_used = ["SOFT"]
    state.drivers["A"].tyre_age = 25
    r = LiveStrategy().update(state, "A", baseline)
    assert r.action == "PIT NOW"
    assert r.compound in ("MEDIUM", "HARD")


@pytest.mark.parametrize("feed", ["STALE", "DISCONNECTED", "CONNECTING", "ACCESS UNAVAILABLE", "WAITING FOR SESSION"])
def test_missing_feed_prevents_false_recommendation(feed):
    baseline = plan_strategy(settings())
    r = LiveStrategy().update(race(feed_status=feed), "A", baseline)
    assert r.action == "UNAVAILABLE"
    assert r.qualified
    assert r.advantage_seconds is None


def test_sc_vsc_and_red_are_distinct():
    baseline = plan_strategy(settings())
    engine = LiveStrategy()
    assert engine.update(race(track_status="VSC"), "A", baseline).rejoin.pit_loss == 16
    red = engine.update(race(track_status="RED"), "A", baseline)
    assert red.action == "HOLD" and red.qualified
    assert red.rejoin is None


def test_saved_plan_contains_reproducibility_settings(tmp_path):
    p = plan_strategy(settings())
    file = save_plan(p, tmp_path / "plan.json")
    stored = json.loads(file.read_text())
    assert stored["settings"]["seed"] == p.settings.seed
    assert stored["pace"]["samples"] == 0
    assert stored["assumptions"]
    assert load_plan(file) == p


def test_out_of_sample_evaluation_uses_only_pre_cutoff_training():
    rows = [dict(available_at=n, lap_seconds=90 + 0.1 * n - 0.045 * n,
                 compound="MEDIUM", tyre_age=n, lap_number=n, track_status="GREEN") for n in range(1, 20)]
    r = evaluate_pace(rows, rows, cutoff=11, settings=settings())
    assert r["samples"] == 9
    assert r["pace_mae"] < 1e-10
    assert r["median_baseline_mae"] > 0.1


def test_pit_transit_duration_is_not_substituted_for_race_time_loss():
    rows = [{"available_at": 1, "pit_duration": 23, "track_status": "GREEN"}]
    assert evaluate_pit_loss(rows, settings(), cutoff=10)["samples"] == 0
    rows.append({"available_at": 2, "pit_loss_seconds": 24, "track_status": "GREEN"})
    rows.append({"available_at": 20, "pit_loss_seconds": 100, "track_status": "GREEN"})
    report = evaluate_pit_loss(rows, settings(), cutoff=10)
    assert report["samples"] == 1
    assert report["mae"] == 2


def test_auto_cached_fit_filters_driver_qualifying_and_future():
    class Cache:
        def schedules(self, _):
            return [{"round_number": 1, "date": "1970-01-01T00:01:40+00:00"}]

        def practice_observations(self, *_):
            rows = [dict(driver_id="A", session="FP2", available_at=n, lap_seconds=90 + 0.1 * n - 0.045 * n,
                         compound="MEDIUM", tyre_age=n, lap_number=n, track_status="GREEN") for n in range(1, 20)]
            return rows + [dict(rows[0], session="Q", lap_seconds=50), dict(rows[0], available_at=101, lap_seconds=300), dict(rows[0], driver_id="B", lap_seconds=40)]

    fitted, diagnostic = fit_cached_model(Cache(), 2026, 1, "A", settings())
    assert fitted.samples == 19
    assert fitted.baseline_pace == pytest.approx(90)
    assert diagnostic["pace"]["samples"] > 0
    assert diagnostic["pit_loss"]["samples"] == 0


def test_leader_lap_label_has_zero_gap_to_itself_for_rejoin():
    state = race()
    state.drivers['A'].gap = 'LAP 21'
    state.drivers['B'] = DriverState('B', position=2, gap=10, lap=20, last_lap=90)
    result = estimate_rejoin(state, 'A', settings())
    assert result.low == result.high == 2


def test_auto_cached_fit_refuses_naive_race_cutoff():
    class Cache:
        def schedules(self, _):
            return [{"round_number": 1, "race_date": "2023-03-05T18:00:00"}]

        def practice_observations(self, *_):
            pytest.fail("No model data should be loaded before establishing a safe cutoff")

    configured = settings()
    fitted, diagnostic = fit_cached_model(Cache(), 2023, 1, "A", configured)
    assert fitted.samples == 0
    assert fitted.baseline_pace == configured.baseline_pace
    assert fitted.degradation == configured.degradation
    assert diagnostic["cutoff"] is None
    assert "timezone is unavailable" in diagnostic["summary"]


def test_observed_rain_qualifies_dry_scenario_without_mutating_it():
    baseline = plan_strategy(settings())
    state = race(weather={"Rainfall": "1"})
    r = LiveStrategy().update(state, "A", baseline)
    assert r.action == "REASSESS WEATHER" and r.qualified
    assert baseline.settings.weather == "dry"


def test_unknown_distance_blocks_continuation_but_preserves_original():
    baseline = plan_strategy(settings())
    state = race(total_laps=None)
    r = LiveStrategy().update(state, "A", baseline)
    assert r.action == "UNAVAILABLE"
    assert "Race distance unknown" in r.reason
    assert baseline.settings.total_laps == 24


def test_confirmed_distance_updates_continuation_not_original():
    baseline = plan_strategy(settings())
    r = LiveStrategy().update(race(total_laps=22), "A", baseline)
    assert r.action == "STAY OUT"
    assert "Confirmed distance 22" in r.reason
    assert baseline.settings.total_laps == 24


def test_unknown_stop_history_blocks_mandatory_set_claim():
    baseline = plan_strategy(settings(), rules_for_event(2025, "Monaco"))
    state = race()
    state.drivers["A"].stops = None
    assert LiveStrategy().update(state, "A", baseline).action == "UNAVAILABLE"


def test_clean_observed_degradation_changes_continuation_costs():
    baseline = plan_strategy(settings())
    state = race()
    driver = state.drivers["A"]
    driver.lap = 12
    driver.compound = "MEDIUM"
    driver.tyre_age = 12
    driver.compounds_used = ["MEDIUM"]
    first = LiveStrategy().update(state, "A", baseline)
    driver.pace_observations = [dict(available_at=i * 90, lap_seconds=90 + .3 * i - .045 * i,
                                    compound="MEDIUM", tyre_age=i, lap_number=i,
                                    track_status="GREEN") for i in range(1, 9)]
    updated = LiveStrategy().update(state, "A", baseline)
    assert "Refit from 8" in updated.reason
    assert updated.options != first.options
    assert baseline.pace.samples == 0


def test_lapped_status_overrides_leftover_numeric_gap_for_rejoin():
    state = race()
    state.drivers["A"].lapped = 1
    assert estimate_rejoin(state, "A", settings()).low is None


@pytest.mark.parametrize("kw", [{"total_laps": 0}, {"weather": "sunny"}, {"fuel_correction": 4}, {"rain_probability": 2}, {"green_pit_loss": -1}])
def test_invalid_manual_assumptions_produce_actionable_errors(kw):
    with pytest.raises(ValueError):
        StrategySettings(**kw)
