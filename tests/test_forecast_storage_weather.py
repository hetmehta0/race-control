"""Weather assumptions and immutable forecast provenance, without live requests."""
import json

import pandas as pd
import pytest

from src.models.forecast_weather import weather_scenarios
from src.pipeline.forecast_storage import save_forecast
from src.ingest.fastf1_loader import classify_status
from src.pipeline.tabularize import build_race_result


def forecast():
    return pd.DataFrame([dict(season=2025, round=1, driver_id='a', race_start='2025-06-22T15:00:00Z',
        available_at='2025-06-21T15:00:00Z', prediction_cutoff='2025-06-22T14:00:00Z',
        finish_position=2, finish_status='Lapped', is_dnf=False, predicted_position=1)])


def test_saved_forecasts_are_append_only_and_remove_outcomes(tmp_path):
    before = forecast()
    first = save_forecast(before, {'seed': 42}, tmp_path, generated_at='2025-06-22T14:01:00Z')
    second = save_forecast(before, {'seed': 42}, tmp_path, generated_at='2025-06-22T14:01:00Z')
    assert first.forecast_id.iloc[0] != second.forecast_id.iloc[0]
    assert first.forecast_kind.eq('saved_pre_race').all()
    assert len(list(tmp_path.glob('*.parquet'))) == 2
    assert 'finish_position' not in first and 'finish_status' not in first and 'is_dnf' not in first
    assert 'finish_position' in before
    assert json.loads(next(tmp_path.glob('*.json')).read_text())['seed'] == 42


def test_historical_cutoff_does_not_backdate_generation(tmp_path):
    result = save_forecast(forecast(), {}, tmp_path, generated_at='2025-06-23T14:00:00Z')
    assert result.forecast_kind.eq('retrospective_forecast').all()
    with pytest.raises(ValueError, match='future information cutoff'):
        save_forecast(forecast(), {}, tmp_path, generated_at='2025-06-22T13:00:00Z')


def test_unknown_weather_is_labelled_reference_not_observed_dry():
    result = weather_scenarios({'weather_status': 'unavailable'})
    assert result['dry'] == 1
    assert 'unknown' in result['source'] and 'not observed dry' in result['source']
    assert weather_scenarios({'weather_status': 'available', 'forecast_precipitation_probability': None}) == result


def test_available_forecast_and_manual_rain_control_scenario_weights():
    auto = weather_scenarios({'weather_status': 'available', 'forecast_precipitation_probability': 60})
    manual = weather_scenarios({}, rain_probability=.6)
    assert [auto[k] for k in ('dry','mixed','wet')] == pytest.approx([.4,.4,.2])
    assert [manual[k] for k in ('dry','mixed','wet')] == pytest.approx([.4,.4,.2])
    assert 'forecast-informed' in auto['source'] and 'manual' in manual['source']
    assert weather_scenarios({}, scenario='wet')['wet'] == 1
    assert 'not whole-race' in auto['assumption']


@pytest.mark.parametrize('value', [-.1, 1.1, float('nan'), float('inf')])
def test_invalid_rain_probability_rejected(value):
    with pytest.raises(ValueError):
        weather_scenarios({}, rain_probability=value)


def test_conflicting_manual_weather_rejected():
    with pytest.raises(ValueError, match='auto only'):
        weather_scenarios({}, scenario='wet', rain_probability=.2)


@pytest.mark.parametrize('status', ['Finished','Lapped','+1 Lap','+12 Laps'])
def test_lapped_finisher_not_a_retirement(status):
    assert classify_status(status, '12') == (False, False, True)
    frame = forecast().assign(finish_status=status, is_dnf=True, is_classified=True)
    assert not build_race_result(frame).is_dnf.any()


def test_classified_retirement_is_still_a_dnf():
    assert classify_status('Retired', '19') == (True, False, True)
    assert classify_status('Disqualified', '19') == (False, True, False)
