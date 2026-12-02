"""Feature behaviour across qualifying phases, eras and reordered calendars."""
import numpy as np
import pandas as pd
import pytest

from src.features.historical import add_historical_features
from src.features.qualifying import add_qualifying_features
from src.pipeline.tabularize import build_training_dataset, build_race_result


def qualifying_phases():
    return pd.DataFrame({
        "season": [2025] * 3, "round": [1] * 3, "driver_id": ["a", "b", "c"],
        "team": ["Alpha", "Alpha", "Beta"], "grid_position": [1, 2, 3],
        "sector1_best": [25., 27., 30.], "sector2_best": [30., 33., 35.],
        "sector3_best": [25., 32., 40.], "lap_time_std": [1., 2., np.nan],
        "compound": ["SOFT"] * 3, "rainfall": [True] * 3,
        "air_temp": [20.] * 3, "track_temp": [25.] * 3,
        "q1_best_seconds": [100., 101., 105.],
        "q2_best_seconds": [90., 92., np.nan],
        "q3_best_seconds": [80., np.nan, np.nan],
    })


def past_results():
    records = []
    for season, rnd, day, finish_a, circuit in (
        (2024, 20, "2024-12-01", 4, "gp"),
        (2025, 2, "2025-06-01", 1, "gp"),
        (2025, 3, "2025-06-08", 3, "outer"),
        (2025, 1, "2025-06-22", 2, "gp"),
    ):
        start = pd.Timestamp(day + "T15:00:00Z")
        for driver, finish in zip(("a", "b", "c", "d"), (finish_a, *[p for p in range(1, 5) if p != finish_a])):
            records.append(dict(season=season, round=rnd, driver_id=driver, team="Alpha" if driver in {"a", "b"} else "Beta",
                                grid_position=2, finish_position=finish, is_dnf=False,
                                circuit_id="Same location", circuit_key=circuit,
                                event_name=f"Different event {season} {rnd}", race_start=start,
                                result_available_at=start + pd.Timedelta(4, unit="h")))
    return pd.DataFrame(records)


def target_driver(**overrides):
    return pd.DataFrame([dict(season=2025, round=1, driver_id="a", team="Alpha",
                             circuit_id="Same location", circuit_key="gp", event_name="Postponed event",
                             race_start="2025-06-22T15:00:00Z", prediction_cutoff="2025-06-22T14:00:00Z", **overrides)])


def test_phase_relative_gaps_do_not_compare_wet_q1_with_dry_q3():
    source = qualifying_phases()
    out = add_qualifying_features(source).set_index("driver_id")
    assert out.loc["c", "qualifying_pace_percent"] == pytest.approx(5.0)
    assert out.loc["b", "qualifying_pace_percent"] == pytest.approx(100 * (92 / 90 - 1))
    assert out.loc["a", "qualifying_pace_percent"] == 0
    assert pd.isna(out.loc["c", "q2_gap_percent"])
    assert pd.isna(out.loc["b", "q3_gap_percent"])
    assert "qualifying_pace_percent" not in source  # Pure transform.


def test_same_phase_teammate_feature_is_signed_and_unknown_for_lone_car():
    out = add_qualifying_features(qualifying_phases()).set_index("driver_id")
    assert out.loc["a", "q1_teammate_gap_percent"] == pytest.approx(100 * (100 / 101 - 1))
    assert out.loc["b", "q1_teammate_gap_percent"] == pytest.approx(1)
    assert pd.isna(out.loc["a", "q3_teammate_gap_percent"])
    assert pd.isna(out.loc["c", "q1_teammate_gap_percent"])


def test_relative_phase_features_are_scale_and_row_order_invariant():
    original = qualifying_phases()
    scaled = original.sample(frac=1, random_state=4).copy()
    for phase in (1, 2, 3):
        scaled[f"q{phase}_best_seconds"] *= 2
    columns = [f"q{phase}_{suffix}" for phase in (1, 2, 3) for suffix in ("gap_percent", "teammate_gap_percent")]
    columns += ["qualifying_pace_percent"]
    a = add_qualifying_features(original).set_index("driver_id").sort_index()[columns]
    b = add_qualifying_features(scaled).set_index("driver_id").sort_index()[columns]
    pd.testing.assert_frame_equal(a, b)


def test_nonpositive_phase_times_remain_unknown_not_perfect():
    out = add_qualifying_features(qualifying_phases().assign(q1_best_seconds=0, q2_best_seconds=-1, q3_best_seconds=np.nan))
    assert out.qualifying_pace_percent.isna().all()
    assert out.q1_gap_percent.isna().all()


def test_historical_decay_uses_event_time_through_postponed_round():
    result = add_historical_features(target_driver(), past_results(), decay_alpha=.5).iloc[0]
    # Available prior finishes in actual date order are 4,1,3; target outcome2 excluded.
    assert result.driver_prior_race_count == 3
    assert result.driver_rolling_finish_avg == pytest.approx((.25 * 4 + .5 * 1 + 3) / 1.75)
    assert result.driver_rolling_finish_fraction == pytest.approx(result.driver_rolling_finish_avg / 4)
    assert result.driver_rolling_grid_gain == pytest.approx(2 - result.driver_rolling_finish_avg)


def test_current_season_form_excludes_old_era_without_discarding_history():
    out = add_historical_features(target_driver(), past_results()).iloc[0]
    assert out.driver_current_season_finish_avg == 2  # current-year finishes1,3
    assert out.driver_current_season_race_count == 2
    assert out.driver_recent_finish_avg == pytest.approx(8 / 3)
    assert out.driver_prior_race_count == 3
    early = target_driver()
    early["round"] = 2
    early["race_start"] = "2025-06-01T15:00:00Z"
    early["prediction_cutoff"] = "2025-06-01T14:00:00Z"
    old_only = add_historical_features(early, past_results()).iloc[0]
    assert old_only.driver_prior_race_count == 1
    assert old_only.driver_current_season_race_count == 0
    assert pd.isna(old_only.driver_current_season_finish_avg)


def test_circuit_key_matches_geometry_not_event_title_or_shared_location():
    source = past_results()
    result = add_historical_features(target_driver(), source).iloc[0]
    assert result.driver_circuit_race_count == 2  # Same GP layout in2024 and2025; excludes outer layout.
    changed = source.copy()
    changed["event_name"] = "Completely renamed event"
    changed.loc[changed.circuit_key == "gp", "circuit_id"] = "Another display name"
    again = add_historical_features(target_driver(), changed).iloc[0]
    assert again.driver_circuit_finish_avg == result.driver_circuit_finish_avg
    assert again.driver_circuit_race_count == result.driver_circuit_race_count


def test_partial_late_race_never_enters_driver_or_team_form():
    source = past_results()
    source.loc[(source.season == 2025) & (source["round"] == 3) & (source.driver_id == "b"), "result_available_at"] = pd.Timestamp("2025-06-23T00:00:00Z")
    out = add_historical_features(target_driver(), source).iloc[0]
    assert out.driver_prior_race_count == 2
    assert out.team_prior_race_count == 2
    assert out.driver_current_season_finish_avg == 1


def test_race_result_grid_cannot_supply_missing_qualifying_feature(quali_df, results_df):
    quali = quali_df.drop(columns="grid_position")
    outcomes = build_race_result(results_df.assign(grid_position=19))
    joined = build_training_dataset(quali, outcomes)
    assert len(joined) == len(outcomes)
    assert joined.grid_position.isna().all()
    assert joined.finish_position.notna().all()


def test_stable_team_key_bridges_display_names_and_missing_target_key_falls_back():
    source = past_results()
    source["team_key"] = source.team.map({"Alpha": "stable_alpha", "Beta": "stable_beta"})
    target = target_driver()
    target["team"] = "Alpha Racing Sponsored Display Name"
    target["team_key"] = "stable_alpha"
    matched = add_historical_features(target, source).iloc[0]
    assert matched.team_prior_race_count == 3
    target["team"], target["team_key"] = "Alpha", None
    legacy = add_historical_features(target, source).iloc[0]
    assert legacy.team_prior_race_count == 3
    assert legacy.team_rolling_finish_avg == matched.team_rolling_finish_avg
