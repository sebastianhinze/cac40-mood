"""The same-day check: a crash of all new shares is no lock-up effect, a planted fall is one."""

import numpy as np
import pandas as pd

from cac40_mood.trading import lockup_checks


def _shares(planted_fall: float, seed: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """100 shares, one new listing a week, that all crash together in the same three months."""
    rng = np.random.default_rng(seed)
    calendar = pd.bdate_range("2015-01-05", periods=900)
    crash = pd.Series(0.0, index=calendar)
    crash["2016-03":"2016-05"] = -0.01
    tables = []
    for number in range(100):
        days = calendar[5 * number : 5 * number + 260]
        age = (days - days[0]).days
        daily = rng.normal(0, 0.03, len(days)) + crash[days].to_numpy()
        daily[(age >= 159) & (age < 180)] -= planted_fall / 15
        close = 20 * np.exp(np.cumsum(daily))
        tables.append(
            pd.DataFrame(
                {
                    "symbol": f"S{number}",
                    "date": days,
                    "close": close,
                    "traded_close": close,
                    "volume": 1e6,
                }
            )
        )
    fund = pd.DataFrame({"close": 100.0}, index=calendar)
    return pd.concat(tables), fund


def test_a_common_crash_is_not_taken_for_a_lock_up_effect():
    # A p-value below 0.05 comes up by luck in about 1 of 20 random worlds, not more often.
    results = [
        lockup_checks.same_day_gap(lockup_checks.share_days(*_shares(0.0, seed)))
        for seed in range(20)
    ]
    assert abs(np.mean([result["more_than_others_pct"] for result in results])) < 1
    assert sum(result["p_value"] < 0.05 for result in results) <= 3


def test_a_planted_fall_before_day_180_is_found():
    result = lockup_checks.same_day_gap(lockup_checks.share_days(*_shares(planted_fall=0.10)))
    assert abs(result["more_than_others_pct"] - 10) < 3
    assert result["p_value"] < 0.01


def test_filters_use_the_evening_before():
    shares, fund = _shares(planted_fall=0.0)
    one = shares[shares["symbol"] == "S0"].reset_index(drop=True)
    louder = one.copy()
    louder.loc[150, "volume"] = 1e9
    day = one.loc[150, "date"]
    before = lockup_checks.share_days(one, fund).set_index("date")
    after = lockup_checks.share_days(louder, fund).set_index("date")
    assert before.loc[day, "dollars"] == after.loc[day, "dollars"]


def test_other_ages_apply_the_filter_on_their_own_first_day():
    trades = pd.DataFrame(
        {
            "symbol": "A",
            "entry_day": [54, 96, 138, 159, 201, 222],
            "date": pd.date_range("2015-01-05", periods=6, freq="MS"),
            "short": [0.02, 0.50, 0.50, 0.10, 0.01, 0.03],
            "dollars": [9e6, 1e6, 9e6, 9e6, 9e6, 9e6],
            "swing": 0.03,
        }
    )
    result = lockup_checks.other_ages_gap((trades, {"A"}))
    # Day 96 was too small at the time, and day 138 is a neighbour. Both must not count.
    assert result["trades_at_other_ages"] == 3
    assert np.isclose(result["short_at_other_ages_pct"], 2.0)
    assert np.isclose(result["more_in_window_pct"], 8.0)
