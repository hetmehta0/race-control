"""Ordering objectives and ASCII comparison keep probabilities and actuals honest."""
import asyncio
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linear_sum_assignment
from textual.widgets import OptionList, Select, Static

from src.models.forecast_order import order_forecast
from src.race_control.forecast_art import lane, race_card, retirement_watch
from src.race_control.forecast_ui import ForecastScreen
from src.race_control.ui import RaceControlApp


def frame():
    # Each row and column sums to 1: valid marginal full-field distributions.
    return pd.DataFrame(dict(driver_id=['a','b','c'], position_probabilities=[[.5,.1,.4],[.4,.6,0],[.1,.3,.6]],
        expected_finish=[1.9,1.6,2.5], win_probability=[.5,.4,.1], predicted_position=[2,1,3]))


def test_likelihood_assigns_unique_positions_instead_of_sorting_means():
    source = frame()
    result = order_forecast(source)
    assert result.driver_id.tolist() == ['a','b','c']
    assert order_forecast(source,'mean').driver_id.tolist() == ['b','a','c']
    assert order_forecast(source,'win').driver_id.tolist() == ['a','b','c']
    assert source.predicted_position.tolist() == [2,1,3]
    p=np.asarray(source.position_probabilities.tolist())
    i,j=linear_sum_assignment(p,maximize=True)
    assigned=result.set_index('driver_id').predicted_position
    score=sum(p[k,assigned[driver]-1] for k,driver in enumerate(source.driver_id))
    assert score == pytest.approx(p[i,j].sum())


def test_old_forecasts_need_distributions_for_likelihood():
    with pytest.raises(ValueError,match='regenerate'):
        order_forecast(frame().drop(columns='position_probabilities'))
    malformed=frame()
    malformed.at[0,'position_probabilities']=[.9,.9,.9]
    with pytest.raises(ValueError,match='complete race field'):
        order_forecast(malformed)


def test_ascii_pending_never_invents_actual_car_position():
    assert '[O=O]' not in lane(np.nan,22,50,observed=True)
    assert 'PENDING' in lane(None,22,50)
    assert lane(1,22,30).index('[o=o]') < lane(22,22,30).index('[o=o]')
    row=pd.Series(dict(driver_id='a',team='Team',predicted_position=5,actual_position=2,predicted_dnf_prob=.3))
    text=race_card(row,22,70,'AAA').plain
    assert 'BEAT BY 3' in text and '[o=o]' in text and '[O=O]' in text
    watch=retirement_watch(pd.DataFrame([dict(driver_id='a',team='Aston Martin',predicted_dnf_prob=.4,team_season_dnfs=4,team_season_starts=10)]))
    assert '40.0%' in watch and '4/10' in watch


@pytest.mark.parametrize('size',[(120,36),(80,24)])
def test_ascii_default_and_order_selector_work_with_actual_results(tmp_path,size):
    rows=frame().assign(season=2025,round=1,race_start='2025-06-01T12:00:00Z',
        grid_benchmark_position=[1,2,3],finish_p10=1,finish_p90=3,
        predicted_dnf_prob=[.1,.2,.3],podium_probability=1.,team=['Red','Blue','Blue'],
        prediction_order='mean',model='probabilistic_v1',forecast_kind='retrospective_walk_forward')
    rows.to_parquet(tmp_path/'probabilistic_backtest_predictions.parquet',index=False)
    rows[['season','round','driver_id','race_start']].assign(finish_position=[1,2,3],is_dnf=False).to_parquet(tmp_path/'features_v1.parquet',index=False)
    async def check():
        app=RaceControlApp()
        async with app.run_test(size=size) as pilot:
            app.push_screen(ForecastScreen(tmp_path))
            screen=app.screen
            for _ in range(100):
                if not screen.loading_forecasts: break
                await pilot.pause(.02)
            await pilot.pause()
            art=screen.query_one('#forecast-art',OptionList)
            assert screen.ascii_view and art.display
            assert art.region.height>=5 and art.region.bottom<size[1]
            assert '[o=o]' in art.get_option_at_index(0).prompt.plain
            screen.query_one('#forecast-order',Select).value='likelihood'
            await pilot.pause()
            assert screen.display_rows.driver_id.tolist()==['a','b','c']
            assert screen.display_rows.predicted_position.tolist()==[1,2,3]
            art.focus()
            await pilot.press('down')
            assert art.highlighted==1
            assert 'B' in str(screen.query_one('#forecast-driver',Static).render())
            await pilot.press('a')
            assert not screen.ascii_view
            await pilot.press('a','escape','q')
    asyncio.run(check())
