"""Append-only local forecast snapshots, separate from retrospective evaluation."""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pandas as pd

from src.pipeline.contracts import guard_cutoff, utc_time, validate_field


def save_forecast(frame: pd.DataFrame, metadata: dict, directory: Path,
                  *, generated_at=None) -> pd.DataFrame:
    validate_field(frame)
    if len(frame[["season", "round"]].drop_duplicates()) != 1:
        raise ValueError("Save one forecast race at a time")
    if frame.race_start.nunique() != 1 or frame.prediction_cutoff.nunique() != 1:
        raise ValueError("Forecast must have one race start and cutoff")
    start = utc_time(frame.race_start.iloc[0])
    cutoff = guard_cutoff(frame, frame.prediction_cutoff.iloc[0], start)
    generated = utc_time(generated_at) if generated_at is not None else pd.Timestamp.now(tz="UTC")
    if cutoff > generated:
        raise ValueError("Cannot save a forecast with a future information cutoff")
    # An explicit historical cutoff cannot turn a newly generated backcast into
    # a live pre-race prediction. Never carry source outcome columns into it.
    out = frame.drop(columns=[c for c in ("finish_position", "finish_status", "is_dnf", "is_dsq", "is_classified",
        "classified_rank", "result_available_at", "status", "points", "laps_completed",
        "actual_position") if c in frame]).copy()
    out["generated_at"] = generated
    out["forecast_kind"] = "saved_pre_race" if generated < start else "retrospective_forecast"
    forecast_id = f"{int(out.season.iloc[0])}-{int(out['round'].iloc[0]):02}-{generated.strftime('%Y%m%dT%H%M%S')}-{uuid4().hex[:12]}"
    out["forecast_id"] = forecast_id
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    details = dict(metadata, forecast_id=forecast_id, forecast_kind=out.forecast_kind.iloc[0],
                   generated_at=generated.isoformat(), prediction_cutoff=cutoff.isoformat(),
                   race_start=start.isoformat())
    # Each invocation has a new identity. A later forecast never overwrites the
    # original, so accuracy review can distinguish multiple pre-race attempts.
    json_path = directory / f"{forecast_id}.json"
    with json_path.open("x") as handle:
        json.dump(details, handle, indent=2, allow_nan=False, default=str)
    path = directory / f"{forecast_id}.parquet"
    temporary = path.with_suffix(".parquet.tmp")
    out.to_parquet(temporary, index=False)
    temporary.replace(path)
    return out
