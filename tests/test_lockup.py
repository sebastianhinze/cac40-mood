"""The lock-up short: right sessions, no look ahead, and a planted fall is found."""

import numpy as np
import pandas as pd

from cac40_mood.trading import lockup


def _share(symbol: str, seed: int, planted_fall: float = 0.0, volume: float = 1e6) -> pd.DataFrame:
    """A random share, listed in week number `seed`, that falls by `planted_fall` before day 180."""
    days = pd.bdate_range(pd.Timestamp("2015-01-05") + pd.Timedelta(weeks=seed), periods=300)
    age = (days - days[0]).days
    daily = np.random.default_rng(seed).normal(0, 0.03, len(days))
    in_window = (age >= lockup.ENTRY_DAY) & (age < 180)
    daily[in_window] += np.log(1 - planted_fall) / in_window.sum()
    close = 20 * np.exp(np.cumsum(daily))
    opening = np.concatenate([[20.0], close[:-1]])
    return pd.DataFrame(
        {
            "symbol": symbol,
            "date": days,
            "open": opening,
            "high": np.maximum(opening, close),
            "close": close,
            "traded_close": close,
            "volume": volume,
        }
    )


def _flat_fund() -> pd.DataFrame:
    days = pd.bdate_range("2015-01-05", periods=1000)
    return pd.DataFrame({"open": 100.0, "close": 100.0}, index=days)


def test_trade_starts_on_day_159_and_ends_before_day_180():
    share = _share("A", seed=1)
    trade = lockup.short_trade(share, _flat_fund(), lockup.ENTRY_DAY)
    age = (share["date"] - share["date"].iloc[0]).dt.days
    start, end = share[age >= 159].iloc[0], share[age < 180].iloc[-1]
    assert trade["date"] == start["date"]
    assert np.isclose(trade["short"], 1 - end["close"] / start["open"])


def test_later_prices_change_nothing_and_filters_use_the_past_only():
    share = _share("A", seed=1)
    age = (share["date"] - share["date"].iloc[0]).dt.days
    changed = share.copy()
    changed.loc[age >= 180, ["open", "high", "close", "traded_close", "volume"]] *= 7
    fund = _flat_fund()
    assert lockup.short_trade(changed, fund, 159) == lockup.short_trade(share, fund, 159)
    busier = share.copy()
    busier.loc[age >= 159, "volume"] *= 100
    before, after = lockup.short_trade(share, fund, 159), lockup.short_trade(busier, fund, 159)
    assert before["dollars"] == after["dollars"]


def test_a_trade_needs_prices_until_the_window_is_over():
    share = _share("A", seed=1)
    age = (share["date"] - share["date"].iloc[0]).dt.days
    assert lockup.short_trade(share[age < 175], _flat_fund(), 159) is None
    assert lockup.short_trade(share, _flat_fund(), 14) is None  # fewer than 20 sessions before


def test_only_a_prospectus_near_the_first_day_counts():
    papers = pd.DataFrame(
        {
            "symbol": ["A", "B", "B"],
            "form": "424B4",
            "filed": pd.to_datetime(["2015-01-02", "2015-06-01", "2014-12-01"]),
        }
    )
    listed = pd.Series(pd.Timestamp("2015-01-05"), index=["A", "B", "C"])
    assert lockup.had_offering(papers, listed) == {"A"}


def test_planted_fall_is_found_and_quiet_or_small_shares_are_left_out():
    shares = [_share(f"S{seed}", seed, planted_fall=0.10) for seed in range(60)]
    small = _share("SMALL", seed=99, volume=1e4)
    shell = _share("SHELL", seed=98).assign(open=10.0, high=10.0, close=10.0, traded_close=10.0)
    trades = lockup.all_trades(pd.concat([*shares, small, shell]), _flat_fund())
    trade = lockup.main_window(trades)
    assert set(trade["symbol"]) == {f"S{seed}" for seed in range(60)}
    numbers = lockup.main_numbers(trade).set_index("number")
    assert abs(numbers["mean_pct"].iloc[0] - 9.5) < 5  # 10% fall minus 0.5% costs
    assert (numbers["mean_pct"] > 4).all()


def test_details_and_windows_can_be_printed():
    shares = pd.concat([_share(f"S{seed}", seed) for seed in range(12)])
    trades = lockup.all_trades(shares, _flat_fund())
    offerings = {f"S{seed}" for seed in range(8)}
    assert len(lockup.details(trades, offerings)) >= 3
    assert set(lockup.by_window(trades, offerings)["from_day"]) >= {138, 159, 180}
