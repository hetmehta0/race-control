"""Grid penalties affect starts without rewriting qualifying pace or history."""
from copy import deepcopy
import json

import pandas as pd
import pytest

from src.ingest.starting_grid import load_grid_snapshot, prepare_starting_grid


START = pd.Timestamp("2026-10-11T05:00:00Z")
CUTOFF = START - pd.Timedelta(1, unit="h")


def entries():
    return pd.DataFrame({
        "season": [2026] * 6, "round": [18] * 6,
        "driver_id": ["russell", "hadjar", "norris", "piastri", "leclerc", "verstappen"],
        "driver_abbreviation": ["RUS", "HAD", "NOR", "PIA", "LEC", "VER"],
        "grid_position": range(1, 7), "grid_source": "qualifying_order",
        "best_lap_seconds": [90.0, 90.1, 90.2, 90.3, 90.4, 90.5],
        "q1_best_seconds": [91.0, 91.1, 91.2, 91.3, 91.4, 91.5],
        "available_at": CUTOFF - pd.Timedelta(12, unit="h"), "race_start": START,
    })


def prepare(frame=None, **kwargs):
    return prepare_starting_grid(entries() if frame is None else frame, cutoff=CUTOFF, race_start=START, **kwargs)


def order(frame):
    return frame.sort_values("grid_position")["driver_abbreviation"].tolist()


def snapshot():
    return {
        "season": 2026, "round": 18, "race_start": START.isoformat(),
        "available_at": (CUTOFF - pd.Timedelta(15, unit="m")).isoformat(),
        "source": "https://www.fia.com/example-starting-grid.pdf",
        "drivers": [{"driver_abbreviation": driver, "grid_position": position, "reason": ""}
                    for position, driver in enumerate(["NOR", "PIA", "LEC", "VER", "RUS", "HAD"], 1)],
    }


def test_two_back_penalties_keep_qualifying_pace_and_source_immutable():
    source = entries().sample(frac=1, random_state=7)
    before = source.copy(deep=True)
    adjusted = prepare(source, penalties=["hAd=back", "russell=BACK"])
    assert order(adjusted) == ["NOR", "PIA", "LEC", "VER", "RUS", "HAD"]
    for column in ("best_lap_seconds", "q1_best_seconds", "driver_id"):
        pd.testing.assert_series_equal(adjusted[column], source[column])
    assert adjusted["qualifying_position"].tolist() == source["grid_position"].tolist()
    assert adjusted["available_at"].eq(CUTOFF).all()
    assert adjusted["grid_available_at"].eq(CUTOFF).all()
    assert adjusted["grid_position"].is_unique
    pd.testing.assert_frame_equal(source, before)


def test_pit_lane_starts_come_after_back_penalties():
    adjusted = prepare(penalties=["RUS=pit", "HAD=back", "PIA=pit"])
    assert order(adjusted) == ["NOR", "LEC", "VER", "HAD", "RUS", "PIA"]
    assert set(adjusted.loc[adjusted.pit_lane_start, "driver_abbreviation"]) == {"RUS", "PIA"}


def test_numeric_penalty_allocates_slot_before_filling_unpenalised_drivers():
    # Both drivers' provisional slot is P4; faster Russell gets P3.
    adjusted = prepare(penalties=["RUS=3", "HAD=2"])
    assert order(adjusted) == ["NOR", "PIA", "RUS", "HAD", "LEC", "VER"]
    assert adjusted.set_index("driver_id").loc["russell", "grid_penalty"] == "+3 places"
    assert order(prepare(penalties=["RUS=20", "HAD=back"])) == ["NOR", "PIA", "LEC", "VER", "RUS", "HAD"]


def test_complex_secondary_penalty_collision_requires_explicit_source_grid():
    with pytest.raises(ValueError, match="Overlapping temporary"):
        prepare(penalties=["RUS=5", "HAD=3", "NOR=3"])


@pytest.mark.parametrize("penalties", [
    ["unknown=back"], ["RUS=3", "russell=back"], ["HAD=-1"], ["RUS=1.5"],
    ["RUS=last"], ["RUS"], ["RUS="], ["RUS=back=pit"],
])
def test_invalid_manual_penalties_are_rejected(penalties):
    with pytest.raises(ValueError):
        prepare(penalties=penalties)


def test_already_adjusted_grid_cannot_receive_penalties_twice():
    with pytest.raises(ValueError, match="unadjusted qualifying grid"):
        prepare(prepare(penalties=["RUS=back"]), penalties=["HAD=back"])
    with pytest.raises(ValueError, match="either manual"):
        prepare(penalties=["RUS=back"], snapshot=snapshot())


def test_manual_penalty_requires_complete_classified_qualifying_order():
    for values in ([1, 1, 3, 4, 5, 6], [None, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 7]):
        with pytest.raises(ValueError, match="complete, unique qualifying"):
            prepare(entries().assign(grid_position=values), penalties=["RUS=back"])


@pytest.mark.parametrize('penalty', ['RUS=back', 'RUS=40'])
def test_numeric_qualifying_place_does_not_classify_an_untimed_driver(penalty):
    source = entries().assign(q2_best_seconds=float('nan'), q3_best_seconds=float('nan'))
    source.loc[source.driver_id.eq('hadjar'), ['best_lap_seconds', 'q1_best_seconds']] = float('nan')
    with pytest.raises(ValueError, match='untimed qualifying entrants'):
        prepare(source, penalties=[penalty])
    # A complete published grid still handles the exception safely.
    adjusted = prepare(source, snapshot=snapshot()).set_index('driver_id')
    assert adjusted.loc['russell', 'grid_position'] == 5
    assert adjusted.loc['hadjar', 'grid_position'] == 6


def test_no_adjustment_preserves_unknown_grid_and_existing_metadata():
    source = entries().assign(grid_position=float("nan"))
    adjusted = prepare(source)
    assert adjusted.grid_position.isna().all()
    assert adjusted.available_at.equals(source.available_at)
    sourced = prepare(snapshot=snapshot())
    pd.testing.assert_frame_equal(prepare(sourced), sourced)


def test_snapshot_preserves_qualifying_and_uses_publication_not_file_time():
    data = snapshot()
    data["drivers"][-1].update(grid_position=0, pit_lane_start=True, reason="Parc ferme")
    adjusted = prepare(snapshot=data)
    assert order(adjusted) == ["NOR", "PIA", "LEC", "VER", "RUS", "HAD"]
    assert adjusted.qualifying_position.tolist() == list(range(1, 7))
    had = adjusted.set_index("driver_id").loc["hadjar"]
    assert had.grid_position == 6 and had.pit_lane_start and had.grid_penalty == "Parc ferme"
    assert adjusted.grid_source.eq(data["source"]).all()
    assert adjusted.available_at.eq(pd.Timestamp(data["available_at"])).all()


def test_qualifying_availability_still_governs_when_later_than_grid():
    data = snapshot()
    data["available_at"] = (CUTOFF - pd.Timedelta(1, unit="D")).isoformat()
    adjusted = prepare(snapshot=data)
    assert adjusted.available_at.equals(entries().available_at)
    assert adjusted.grid_available_at.eq(pd.Timestamp(data["available_at"])).all()


@pytest.mark.parametrize("problem", ["future", "season", "round", "start", "missing", "extra", "duplicate", "positions", "pit", "fractional", "identities", "source", "naive"])
def test_invalid_snapshot_is_rejected(problem):
    data = snapshot()
    if problem == "future":
        data["available_at"] = (CUTOFF + pd.Timedelta(1, unit="s")).isoformat()
    elif problem in {"season", "round"}:
        data[problem] += 1
    elif problem == "start":
        data["race_start"] = (START + pd.Timedelta(1, unit="D")).isoformat()
    elif problem == "missing":
        data["drivers"].pop()
    elif problem == "extra":
        data["drivers"].append({"driver_id": "unknown", "grid_position": 7})
    elif problem == "duplicate":
        data["drivers"][-1] = deepcopy(data["drivers"][0])
    elif problem == "positions":
        data["drivers"][0]["grid_position"] = 6
    elif problem == "pit":
        data["drivers"][0]["pit_lane_start"] = True
    elif problem == "fractional":
        data["drivers"][0]["grid_position"] = 1.5
    elif problem == "identities":
        data["drivers"][0]["driver_id"] = "russell"
    elif problem == "source":
        data["source"] = "a source"
    elif problem == "naive":
        data["available_at"] = "2026-10-11T03:00:00"
    with pytest.raises(ValueError):
        prepare(snapshot=data)


def test_load_latest_eligible_snapshot_ignores_future_and_other_races(tmp_path):
    old, latest, future, other = (snapshot() for _ in range(4))
    old["available_at"] = (CUTOFF - pd.Timedelta(1, unit="h")).isoformat()
    future["available_at"] = (CUTOFF + pd.Timedelta(1, unit="s")).isoformat()
    future["drivers"] = []  # Future driver data must not affect earlier cutoffs.
    other["round"] = 19
    for name, data in [("old", old), ("latest", latest), ("future", future), ("other", other)]:
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
    assert load_grid_snapshot(tmp_path, entries(), CUTOFF, START) == latest
    earlier = CUTOFF - pd.Timedelta(2, unit="h")
    assert load_grid_snapshot(tmp_path, entries(), earlier, START) is None
    assert load_grid_snapshot(tmp_path / "missing", entries(), CUTOFF, START) is None


def test_invalid_latest_snapshot_does_not_silently_use_old_grid(tmp_path):
    old, latest = snapshot(), snapshot()
    old["available_at"] = (CUTOFF - pd.Timedelta(1, unit="h")).isoformat()
    latest["drivers"].pop()
    (tmp_path / "old.json").write_text(json.dumps(old))
    (tmp_path / "latest.json").write_text(json.dumps(latest))
    with pytest.raises(ValueError, match="complete entry field"):
        load_grid_snapshot(tmp_path, entries(), CUTOFF, START)


def test_duplicate_dataframe_indices_keep_driver_alignment():
    frame = entries()
    frame.index = [9, 9, 1, 1, 3, 3]
    adjusted = prepare(frame, penalties=["RUS=back", "HAD=pit"])
    assert adjusted.index.equals(frame.index)
    assert order(adjusted) == ["NOR", "PIA", "LEC", "VER", "RUS", "HAD"]


def test_mixed_races_and_source_after_cutoff_are_rejected():
    with pytest.raises(ValueError, match="exactly one race"):
        prepare(entries().assign(round=[18, 18, 18, 18, 18, 19]))
    with pytest.raises(ValueError, match="not available"):
        prepare(entries().assign(available_at=CUTOFF + pd.Timedelta(1, unit="s")))
    with pytest.raises(ValueError, match="before scheduled"):
        prepare_starting_grid(entries(), cutoff=START, race_start=START)
