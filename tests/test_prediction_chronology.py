"""Chronology is scheduled UTC order; round numbers are identity labels."""
import pandas as pd
import pytest

from src.pipeline.contracts import eligible_history, race_availability, race_order


def postponed_calendar():
    rows = []
    # Round 1 was postponed until after round 3.
    for rnd, day in ((1, 22), (2, 1), (3, 8)):
        start = pd.Timestamp(f"2025-06-{day:02}T15:00:00Z")
        for driver in ("a", "b"):
            rows.append({"season": 2025, "round": rnd, "driver_id": driver,
                         "race_start": start, "result_available_at": start + pd.Timedelta(4, unit="h")})
    return pd.DataFrame(rows)


def test_race_order_uses_utc_start_and_is_independent_of_row_order():
    frame = postponed_calendar()
    expected = [(2025, 2), (2025, 3), (2025, 1)]
    assert race_order(frame) == expected
    assert race_order(frame.sample(frac=1, random_state=11)) == expected
    assert race_order(frame[["season", "round", "race_start"]]) == expected


def test_postponed_low_round_uses_completed_higher_rounds_without_target_outcome():
    frame = postponed_calendar()
    target = frame[frame["round"] == 1].iloc[0].copy()
    target["prediction_cutoff"] = target.race_start - pd.Timedelta(1, unit="h")
    assert set(frame.loc[eligible_history(frame, target), "round"]) == {2, 3}
    early = frame[frame["round"] == 2].iloc[0].copy()
    early["prediction_cutoff"] = early.race_start - pd.Timedelta(1, unit="h")
    assert not eligible_history(frame, early).any()


def test_whole_race_latest_publication_governs_training_and_features():
    frame = postponed_calendar()
    target = frame[frame["round"] == 1].iloc[0].copy()
    target["prediction_cutoff"] = target.race_start - pd.Timedelta(1, unit="h")
    late = (frame["round"] == 2) & (frame.driver_id == "b")
    frame.loc[late, "result_available_at"] = target["prediction_cutoff"] + pd.Timedelta(1, unit="s")
    assert set(frame.loc[eligible_history(frame, target), "round"]) == {3}
    available = race_availability(frame)
    assert available[frame["round"] == 2].eq(frame.loc[late, "result_available_at"].iloc[0]).all()
    # Equality is available, while any later outcome remains withheld.
    target["prediction_cutoff"] += pd.Timedelta(1, unit="s")
    assert set(frame.loc[eligible_history(frame, target), "round"]) == {2, 3}


def test_one_unknown_outcome_withholds_the_entire_race():
    frame = postponed_calendar()
    frame.loc[(frame["round"] == 2) & (frame.driver_id == "b"), "result_available_at"] = pd.NaT
    available = race_availability(frame)
    assert available[frame["round"] == 2].isna().all()
    assert available[frame["round"] == 3].notna().all()
    target = dict(season=2025, round=1, race_start="2025-06-22T15:00:00Z", prediction_cutoff="2025-06-22T14:00:00Z")
    assert set(frame.loc[eligible_history(frame, target), "round"]) == {3}
    assert not eligible_history(frame.drop(columns="result_available_at"), target).any()


def test_numeric_legacy_fallback_is_explicit_and_still_honours_cutoff():
    frame = postponed_calendar().drop(columns="race_start")
    assert race_order(frame) == [(2025, 1), (2025, 2), (2025, 3)]
    assert set(frame.loc[eligible_history(frame, dict(season=2025, round=3)), "round"]) == {1, 2}
    target = dict(season=2025, round=3, prediction_cutoff="2025-06-08T14:00:00Z")
    assert set(frame.loc[eligible_history(frame, target), "round"]) == {2}


@pytest.mark.parametrize("problem", ["missing", "inconsistent", "naive"])
def test_timestamped_race_metadata_cannot_silently_fall_back(problem):
    frame = postponed_calendar()
    frame["race_start"] = frame["race_start"].astype(object)
    frame.loc[0, "race_start"] = {"missing": pd.NaT, "inconsistent": "2025-06-23T15:00:00Z", "naive": "2025-06-22 15:00:00"}[problem]
    with pytest.raises(ValueError):
        race_order(frame)
    with pytest.raises(ValueError):
        eligible_history(frame, dict(season=2025, round=4, race_start="2025-07-01T15:00:00Z"))


def test_timezone_conversion_not_wall_clock_string_sorting():
    frame = pd.DataFrame({"season": [2025, 2025], "round": [1, 2],
                          "race_start": ["2025-06-01T10:00:00-07:00", "2025-06-01T18:00:00+02:00"]})
    assert race_order(frame) == [(2025, 2), (2025, 1)]


def test_masks_preserve_duplicate_noncontiguous_dataframe_index():
    frame = postponed_calendar()
    frame.index = [9, 9, 2, 2, 42, 1]
    target = dict(season=2025, round=1, race_start="2025-06-22T15:00:00Z", prediction_cutoff="2025-06-22T14:00:00Z")
    mask = eligible_history(frame, target)
    assert mask.index.equals(frame.index)
    assert mask.tolist() == [False, False, True, True, True, True]


def test_empty_race_frame_and_unknown_availability():
    frame = postponed_calendar().iloc[:0]
    assert race_order(frame) == []
    assert race_availability(frame).empty
    assert eligible_history(frame, {"season": 2025, "round": 1}).empty
