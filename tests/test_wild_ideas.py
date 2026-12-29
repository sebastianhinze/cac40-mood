"""The quick idea checks: right days, right sign, no hindsight."""

import numpy as np
import pandas as pd
import pytest

from cac40_mood.trading import wild_ideas as wild


def _data(wide: pd.DataFrame | None = None, index: pd.Series | None = None) -> wild.Data:
    empty = pd.DataFrame()
    wide = empty if wide is None else wide
    return wild.Data(empty, wide, pd.Series(dtype=float) if index is None else index, empty, empty)


def _index_from_returns(returns: pd.Series) -> pd.Series:
    return 100 * (1 + returns).cumprod()


def test_full_moon_dates():
    # New moon on 6 June 2024, full moon on 22 June 2024 (01:08 UTC).
    days = pd.bdate_range("2024-05-27", "2024-07-01")
    returns = pd.Series(0.0, index=days)
    returns["2024-06-06"], returns["2024-06-21"] = 0.02, -0.01
    trades = wild.full_moon(_data(index=_index_from_returns(returns)))
    assert trades["gross"].max() == pytest.approx(0.03)


def test_turn_of_month_window_is_one_plus_three_sessions():
    days = pd.bdate_range("2021-01-01", "2021-06-30")
    returns = pd.Series(0.0, index=days)
    for _, month in returns.groupby(days.to_period("M")):
        returns[month.index[:3]] = 0.01
        returns[month.index[-1]] = 0.01
    trades = wild.turn_of_month(_data(index=_index_from_returns(returns)))
    assert trades["gross"].tolist() == pytest.approx([0.04] * 5)


def test_dustbin_buys_the_losers_of_the_finished_year():
    days = pd.bdate_range("2020-12-01", "2022-02-28")
    firms = [f"F{i}" for i in range(10)]
    wide = pd.DataFrame(100.0, index=days, columns=firms)
    wide.loc["2021-06-01":, firms[:5]] = 50.0  # the five losers of 2021
    wide.loc["2022-01-05":, firms[:5]] = 55.0  # they rebound by 10% in January
    trades = wild.december_dustbin(_data(wide=wide))
    assert trades["gross"].tolist() == pytest.approx([0.05])


def test_news_later_in_the_day_is_not_known_at_the_open():
    dates = pd.bdate_range("2021-03-01", periods=4)
    days = pd.DataFrame({"firm_id": "AA", "date": dates})
    news = pd.DataFrame(
        {"firm_id": "AA", "event_session": [dates[0], dates[2]], "intraday": [False, True]}
    )
    flagged = wild.flag_news_at_open(days, news)
    # Known at the open: day 0 (before the open), day 1 (yesterday), day 3 (yesterday).
    assert flagged["news_at_open"].tolist() == [True, True, False, True]


def test_long_short_basket_sign():
    scores = pd.DataFrame([np.arange(12.0)])
    later = pd.DataFrame([[0.02] * 5 + [0.0] * 2 + [-0.02] * 5])
    assert wild.buy_low_sell_high(scores, later, buy_low=True)[0] == pytest.approx(0.02)
