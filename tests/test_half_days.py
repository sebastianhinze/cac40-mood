"""Thin ice on half-days elsewhere: the calendars, the shares that take part, and the trade."""

import numpy as np
import pandas as pd
import pytest

from cac40_mood.trading import half_days


def _dates(days: half_days.Days) -> list[str]:
    return sorted(str(day.date()) for dates in days.values() for day in dates)


def test_stockholm_calendar_matches_the_official_one():
    # Half trading days published by Nasdaq for 2026 and 2027.
    assert _dates(half_days.stockholm_half_days(range(2026, 2028))) == [
        "2026-01-05",
        "2026-04-02",
        "2026-04-30",
        "2026-05-13",
        "2026-10-30",
        "2027-01-05",
        "2027-03-25",
        "2027-04-30",
        "2027-05-05",
        "2027-11-05",
    ]


def test_new_york_calendar():
    days = _dates(half_days.new_york_half_days(range(2020, 2025)))
    assert "2020-07-03" not in days  # a Friday, and a full holiday
    assert {"2023-07-03", "2023-11-24", "2024-07-03", "2024-11-29", "2024-12-24"} <= set(days)
    assert "2021-12-24" not in days


def _shares(sessions: int = 80, number: int = 50) -> pd.DataFrame:
    """Flat prices. Share 0 trades the least money, share 49 the most."""
    days = pd.bdate_range("2020-01-01", periods=sessions)
    return pd.DataFrame(
        [
            {
                "symbol": f"S{share:02d}",
                "date": day,
                "open": 100.0,
                "close": 100.0,
                "traded_close": 100.0,
                "volume": 1000.0 * (share + 1),
            }
            for day in days
            for share in range(number)
        ]
    )


def test_only_the_most_traded_shares_take_part_and_the_trade_starts_the_next_morning():
    shares = _shares()
    days = sorted(shares["date"].unique())
    half_day, next_day = days[70], days[71]
    moves = {"S00": 0.9, "S45": 0.95, "S46": 0.5}  # hardly traded, a real fall, a data error
    for symbol, factor in moves.items():
        after = (shares["symbol"] == symbol) & (shares["date"] >= half_day)
        shares.loc[after, ["open", "close"]] = 100.0 * factor
    opening = (shares["symbol"] == "S45") & (shares["date"] == half_day)
    shares.loc[opening, "open"] = 100.0
    # Only the real fall turns back, between the open and the close of the next day.
    back = (shares["symbol"] == "S45") & (shares["date"] >= next_day)
    shares.loc[back, "close"] = 100.0
    earned = half_days.trades(shares)["next day, open to close"]
    # All other shares are tied, so the basket of fallers holds the one real fall.
    assert earned[half_day] == pytest.approx((100 / 95 - 1) / 2)
    others = earned.drop([half_day, next_day]).dropna()
    assert np.allclose(others, 0)


def test_closed_days_with_a_few_stray_prices_are_dropped():
    shares = _shares(sessions=30)
    stray = shares["date"] == shares["date"].iloc[500]
    shares = shares[~stray | (shares["symbol"] == "S01")]
    kept = half_days.real_sessions(shares)
    assert shares["date"].nunique() == 30
    assert kept["date"].nunique() == 29


def test_thinness_uses_only_the_days_before():
    days = pd.bdate_range("2020-01-01", periods=100)
    money = pd.DataFrame({"A": 100.0}, index=days)
    money.iloc[80] = 16.0
    thin = half_days.thinness(money)
    assert thin.iloc[80] == pytest.approx(0.16)
    assert thin.iloc[79] == pytest.approx(1.0)
