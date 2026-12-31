"""Thin ice on quiet days: the calendar, the trade on the day after, and the verdict rule."""

import numpy as np
import pandas as pd
import pytest

from cac40_mood.trading import quiet_days


def _quiet(start: str, end: str) -> dict[str, list[str]]:
    groups = quiet_days.quiet_days(pd.bdate_range(start, end))
    return {name: [str(day.date()) for day in days] for name, days in groups.items()}


def test_quiet_days_of_2023():
    days = _quiet("2023-01-01", "2023-12-31")
    assert days["French holiday"] == [
        "2023-05-08",
        "2023-05-18",  # Ascension Day
        "2023-05-29",  # Whit Monday, and Memorial Day in New York
        "2023-07-14",
        "2023-08-15",
        "2023-11-01",
    ]  # 11 November was a Saturday
    assert days["New York closed"] == [
        "2023-01-02",
        "2023-01-16",
        "2023-02-20",
        "2023-05-29",
        "2023-06-19",
        "2023-07-04",
        "2023-09-04",
        "2023-11-23",
    ]
    assert len(days["all quiet days"]) == 13


def test_sudden_closures_and_december_are_left_out():
    assert "2001-09-11" not in _quiet("2001-09-03", "2001-09-28")["all quiet days"]
    assert _quiet("2021-12-20", "2021-12-31")["all quiet days"] == []
    assert "2021-06-18" not in _quiet("2021-06-01", "2021-06-30")["all quiet days"]


def test_the_trade_starts_after_the_moves_are_known():
    """Twelve firms. The five biggest fallers of day 1 win 2% on day 2, the risers lose 2%."""
    days = pd.bdate_range("2023-05-08", periods=3)
    first = np.linspace(-0.05, 0.06, 12)
    second = np.where(first < -0.005, 0.02, np.where(first > 0.015, -0.02, 0.0))
    closes = pd.DataFrame([np.ones(12), 1 + first, (1 + first) * (1 + second)], index=days)
    opens = closes.shift(1).fillna(1.0)
    earned = quiet_days.trades(closes, opens)
    assert earned.loc[days[1]].tolist() == pytest.approx([0.02, 0.02])
    assert earned.loc[days[2]].isna().all()  # nothing comes after the last day
    changed_later = closes.copy()
    changed_later.loc[days[2]] = 1.0
    ranks_only = quiet_days.trades(changed_later, opens)
    assert ranks_only.loc[days[1]].iloc[0] != earned.loc[days[1]].iloc[0]


def test_verdict():
    table = pd.DataFrame({"holm_p_value": [0.01, 0.20], "after_costs_pct": [-0.1, 0.1]})
    assert quiet_days.verdict(table) == "NOT WORTH A TRIAL"
    table.loc[0, "after_costs_pct"] = 0.05
    assert quiet_days.verdict(table) == "WORTH A TRIAL"


def test_real_trading_is_compared_with_the_days_before():
    days = pd.bdate_range("2020-01-01", periods=400)
    euros = pd.Series(100.0, index=days) + np.arange(400) * 0.001
    euros.iloc[300] = 10.0
    groups = quiet_days.by_real_trading(euros)
    assert days[300] in groups["quietest fifth"]
    assert sum(len(part) for part in groups.values()) == 400 - quiet_days.USUAL_DAYS
