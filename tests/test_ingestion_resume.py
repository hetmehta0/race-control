"""No network: exercise scope selection, interruption, rate-limit pause and restart."""
import json
from unittest.mock import Mock
import pandas as pd
import pytest
from fastf1.exceptions import RateLimitExceededError
from src.ingest import fastf1_loader as loader

NOW = pd.Timestamp("2026-10-11T00:00:00Z")


def schedule():
    return pd.DataFrame([
        {"RoundNumber": rnd, "EventFormat": "conventional", "EventName": name + " Grand Prix",
         "Country": name, "Location": location, "Session5": "Race", "Session5DateUtc": start}
        for rnd, name, location, start in [
            (3, "Japan", "Suzuka", "2026-03-29T05:00:00Z"),
            (1, "Australia", "Melbourne", "2026-03-08T05:00:00Z"),
            (4, "Bahrain", "Sakhir", "2026-04-12T15:00:00Z"),
            (2, "China", "Shanghai", "2026-03-15T07:00:00Z"),
            (5, "Singapore", "Singapore", "2026-10-11T12:00:00Z"),
        ]
    ])


def field(year, rnd, kind):
    start = pd.Timestamp("2026-01-01T15:00:00Z") + pd.Timedelta(days=rnd * 7)
    data = {"season": [year] * 2, "round": [rnd] * 2, "driver_id": ["a", "b"],
            "team": ["team", "team"], "race_start": [start] * 2}
    if kind == "Q":
        data.update(available_at=[start - pd.Timedelta(days=1)] * 2, grid_position=[1, 2])
    else:
        data.update(result_available_at=[start + pd.Timedelta(hours=4)] * 2, finish_position=[2, 1])
    return pd.DataFrame(data)


def setup(monkeypatch, tmp_path):
    get_schedule = Mock(return_value=schedule())
    monkeypatch.setattr(loader.fastf1, "get_event_schedule", get_schedule)
    monkeypatch.setattr(loader, "enable_cache", lambda: None)
    q = Mock(side_effect=lambda year, rnd: field(year, rnd, "Q"))
    r = Mock(side_effect=lambda year, rnd: field(year, rnd, "R"))
    monkeypatch.setattr(loader, "load_qualifying", q)
    monkeypatch.setattr(loader, "load_race_result", r)
    return get_schedule, q, r, tmp_path / "checkpoints"


def test_range_is_inclusive_chronological_and_excludes_future():
    selected = loader.select_races(schedule(), "Australia", "Bahrain", as_of=NOW)
    assert [event["round"] for event in selected] == [1, 2, 3, 4]
    assert [event["round"] for event in loader.select_races(schedule(), as_of=NOW)] == [1, 2, 3, 4]


def test_unpublished_race_rejected_before_session_downloads(monkeypatch, tmp_path):
    _, q, r, root = setup(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="No published"):
        loader.ingest_all([2026], race="Malaysia", as_of=NOW, checkpoint_dir=root)
    q.assert_not_called()
    r.assert_not_called()


def test_reversed_and_ambiguous_bounds_are_rejected():
    with pytest.raises(ValueError, match="precedes"):
        loader.select_races(schedule(), "Bahrain", "Australia", as_of=NOW)
    with pytest.raises(ValueError, match="Ambiguous"):
        loader.select_races(schedule(), race="Grand Prix", as_of=NOW)


def test_default_does_not_request_prior_seasons(monkeypatch, tmp_path):
    get_schedule, q, r, root = setup(monkeypatch, tmp_path)
    loader.ingest_all(race="Australia", as_of=NOW, checkpoint_dir=root)
    get_schedule.assert_called_once_with(pd.Timestamp.now(tz="UTC").year)
    assert q.call_count == r.call_count == 1


def test_named_race_only_in_explicit_historical_seasons(monkeypatch, tmp_path):
    get_schedule, q, r, root = setup(monkeypatch, tmp_path)
    loader.ingest_all([2023, 2024, 2025], race="Bahrain", as_of=NOW, checkpoint_dir=root)
    assert [call.args for call in q.call_args_list] == [(2023, 4), (2024, 4), (2025, 4)]
    assert r.call_count == 3


def test_half_race_is_saved_and_resume_makes_no_completed_session_calls(monkeypatch, tmp_path):
    _, q, r, root = setup(monkeypatch, tmp_path)
    r.side_effect = RateLimitExceededError("any API: 500 calls/h")
    with pytest.raises(ValueError, match="STOPPED: 1 sessions saved"):
        loader.ingest_all([2026], from_race="Australia", through_race="Bahrain", as_of=NOW, checkpoint_dir=root)
    assert q.call_count == r.call_count == 1
    assert (root / "2026-01-Q.parquet").exists()
    progress = json.loads((root.parent / "ingestion_progress.json").read_text())
    assert progress["status"] == "paused_rate_limit"
    assert progress["completed_sessions"] == 1
    assert progress["pending_sessions"] == 7

    q.reset_mock()
    r.reset_mock()
    r.side_effect = lambda year, rnd: field(year, rnd, "R")
    quali, results = loader.ingest_all([2026], from_race="Australia", through_race="Bahrain", as_of=NOW, checkpoint_dir=root)
    assert [call.args for call in q.call_args_list] == [(2026, 2), (2026, 3), (2026, 4)]
    assert r.call_count == 4
    assert len(quali) == len(results) == 8
    assert json.loads((root.parent / "ingestion_progress.json").read_text())["status"] == "complete"

    q.reset_mock()
    r.reset_mock()
    loader.ingest_all([2026], from_race="Australia", through_race="Bahrain", as_of=NOW, checkpoint_dir=root)
    q.assert_not_called()
    r.assert_not_called()


def test_interrupt_keeps_completed_session(monkeypatch, tmp_path):
    _, q, r, root = setup(monkeypatch, tmp_path)
    r.side_effect = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        loader.ingest_all([2026], race="Australia", as_of=NOW, checkpoint_dir=root)
    progress = json.loads((root.parent / "ingestion_progress.json").read_text())
    assert progress["status"] == "interrupted"
    assert progress["completed_sessions"] == 1
    assert (root / "2026-01-Q.parquet").exists()


def test_other_failure_stops_without_requesting_later_races(monkeypatch, tmp_path):
    _, q, r, root = setup(monkeypatch, tmp_path)
    q.side_effect = RuntimeError("bad source")
    with pytest.raises(ValueError, match="bad source"):
        loader.ingest_all([2026], as_of=NOW, checkpoint_dir=root)
    assert q.call_count == 1
    r.assert_not_called()


def test_foreign_checkpoint_cannot_change_driver_alignment(monkeypatch, tmp_path):
    _, q, r, root = setup(monkeypatch, tmp_path)
    root.mkdir()
    field(2025, 1, "Q").to_parquet(root / "2026-01-Q.parquet", index=False)
    with pytest.raises(ValueError, match="different race"):
        loader.ingest_all([2026], race="Australia", as_of=NOW, checkpoint_dir=root)
    q.assert_not_called()
    r.assert_not_called()


def test_unfinished_race_does_not_request_sessions(monkeypatch, tmp_path):
    _, q, r, root = setup(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="No completed"):
        loader.ingest_all([2026], race="Singapore", as_of=NOW, checkpoint_dir=root)
    q.assert_not_called()
    r.assert_not_called()


def test_scoped_raw_merge_preserves_other_seasons_and_replaces_whole_field(monkeypatch, tmp_path):
    import run_pipeline as pipeline
    monkeypatch.setattr(pipeline, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "enable_cache", lambda: None)
    q, r = field(2026, 1, "Q"), field(2026, 1, "R")
    monkeypatch.setattr(pipeline, "ingest_all", lambda *args, **kwargs: (q, r))
    raw = tmp_path / "raw"
    raw.mkdir()
    for kind, filename in (("Q", "qualifying_raw.parquet"), ("R", "results_raw.parquet")):
        old = field(2026, 1, kind)
        old.loc[1, "driver_id"] = "stale-driver"
        pd.concat([field(2025, 4, kind), old], ignore_index=True).to_parquet(raw / filename, index=False)
    quali, results = pipeline.step_ingest([2026], "Australia", "Bahrain")
    assert set(zip(quali.season, quali["round"])) == {(2025, 4), (2026, 1)}
    assert "stale-driver" not in set(quali.driver_id)
    assert len(quali) == len(results) == 4


def test_terminal_refresh_passes_only_selected_scope_and_stops_after_pause(monkeypatch):
    import asyncio
    from textual.widgets import Input
    from src.race_control.ui import RaceControlApp, ToolsScreen
    calls = []

    class Process:
        returncode = None

        def __init__(self):
            self.stdout = self
            self.lines = [b"FastF1 request limit reached; STOPPED; checkpoint saved\n", b""]

        async def readline(self):
            return self.lines.pop(0)

        async def wait(self):
            self.returncode = 2
            return 2

        def terminate(self):
            self.returncode = 2

    async def create(*args, **kwargs):
        calls.append(args)
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create)

    async def check():
        app = RaceControlApp()
        async with app.run_test(size=(120, 36)) as pilot:
            screen = ToolsScreen()
            app.push_screen(screen)
            await pilot.pause()
            assert screen.query_one("#tool-from-race", Input).value == "Australia"
            assert screen.query_one("#tool-through-race", Input).value == "Bahrain"
            await screen.execute_tool("refresh", 2026, "next").wait()

    asyncio.run(check())
    assert len(calls) == 1  # No tabularize/features after a paused ingest.
    assert calls[0][2:] == ("ingest", "--seasons", "2026", "--from-race", "Australia", "--through-race", "Bahrain")
