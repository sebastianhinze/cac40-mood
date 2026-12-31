"""The follow-up looks at the half-day result."""

import numpy as np
import pandas as pd

from cac40_mood.trading import half_days, half_days_checks


def _random_shares(sessions: int = 90, number: int = 45) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2020-01-01", periods=sessions)
    closes = 100 * np.exp(rng.normal(0, 0.02, (sessions, number)).cumsum(axis=0))
    opens = closes * np.exp(rng.normal(0, 0.01, (sessions, number)))
    volume = rng.uniform(1e3, 1e5, (sessions, number))
    return pd.DataFrame(
        {
            "date": np.repeat(days, number),
            "symbol": np.tile([f"S{share:02d}" for share in range(number)], sessions),
            "open": opens.ravel(),
            "close": closes.ravel(),
            "traded_close": closes.ravel(),
            "volume": volume.ravel(),
        }
    )


def test_same_trade_as_in_the_main_test():
    shares = _random_shares()
    main = half_days.trades(shares)["next day, open to close"]
    checked = half_days_checks.next_day(shares)["trade"]
    pd.testing.assert_series_equal(main, checked, check_names=False)


def test_repeated_closing_prices_do_not_count_as_openings():
    shares = _random_shares().sort_values(["symbol", "date"]).reset_index(drop=True)
    shares["open"] = shares.groupby("symbol")["close"].shift(1).fillna(shares["open"])
    checked = half_days_checks.next_day(shares, real_openings=True)
    assert checked["trade"].isna().all()


def test_last_full_day_before_a_holiday():
    # Good Friday, Easter Monday and 1 May 2023 were holidays. The rest are normal weeks.
    days = pd.bdate_range("2023-03-27", "2023-05-05")
    sessions = days.drop(["2023-04-07", "2023-04-10", "2023-05-01"])
    half = pd.DatetimeIndex(["2023-04-06"])
    none = pd.DatetimeIndex([])
    eves = half_days_checks.last_full_days(sessions, none)
    assert [str(day.date()) for day in eves] == ["2023-04-06", "2023-04-28"]
    eves = half_days_checks.last_full_days(sessions, half)
    assert [str(day.date()) for day in eves] == ["2023-04-28"]
