"""Short newly listed shares in the three weeks before their insiders may sell for the first time.

    uv run python -m cac40_mood.trading.lockup --download   # filing lists and prices, older years
    uv run python -m cac40_mood.trading.lockup

The one final test on 2025 and 2026 is in `lockup_final.py`.

When a company goes public, its founders, staff and early owners promise not to sell for a while,
nearly always 180 days. The date follows from the prospectus, so everybody knows it half a year
ahead. My idea: others sell before the insiders can, so the share falls in the weeks before.

First look, 31 December 2026: among 181 shares listed from November 2018 to 2024, a short in the
last three weeks before day 180 made 5.8% on average. I picked these three weeks after seeing all
weeks of those years, so that number flatters the idea. It has to prove itself on older listings
that I have not looked at.

Rules, committed before anything of the older listings was downloaded:
- offerings: shares whose company filed a final prospectus with the SEC (form 424B4 or 424B1)
  between 5 days before and 7 days after its first trading day at Yahoo. Empty shells that look for
  a company to buy file one too. Their shares hardly move, so a share must have swung by at least
  1% a day in the 20 sessions before the trade;
- only shares with at least 5 million dollars traded a day in those 20 sessions;
- trade: sell short at the first opening 159 days after the first trading day, buy back at the
  last close before day 180. The small-company fund IWM is bought for the same amount;
- costs: 0.50% for the round trip. The borrowing fee is not known. So results are shown before
  it, and with the yearly fee that would eat up the profit;
- the check uses listings from July 2000 to October 2018. Two main numbers, Holm-adjusted:
  1. what the short makes after the 0.50%,
  2. how much more it makes than the same trade in eleven other three-week windows of the same
     share's first year. The windows right before and right after are left out, because the first
     look showed that they are unusual too.
  Trades that start in the same week count as related. The idea HOLDS UP only if both numbers are
  above zero with an adjusted p-value below 0.05;
- the share list is today's, so companies that have disappeared are missing. Survivors did better
  than the average new share, so number 1 is too low, above all for the oldest listings. Number 2
  compares each share with itself;
- prices from 2025 on are not loaded. They stay closed for one final test.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cac40_mood.config import PROJECT_ROOT, RAW_DIR, load_settings
from cac40_mood.data.polite_http import PoliteSession
from cac40_mood.multiple_tests import holm
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.hype import ROUND_TRIP_COST, load_prices
from cac40_mood.trading.screen import summary
from cac40_mood.trading.share_sales import LIST_URL, SEC_DIR, company_numbers, fetch, read_list
from cac40_mood.trading.us_prices import (
    BATCH_SIZE,
    PAUSE_SECONDS,
    Period,
    download_batch,
    save_fund,
)

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "23_lockup.md"
OLDER: Period = Period(RAW_DIR / "us_prices_older", "2000-01-01", "2020-01-01")
FIRST_OLDER_LISTING: pd.Timestamp = pd.Timestamp("2000-07-01")  # IWM trades since May 2000
FIRST_STUDY_LISTING: pd.Timestamp = pd.Timestamp("2018-11-03")  # 60 days after the prices start

FINAL_PROSPECTUS: tuple[str, ...] = ("424B4", "424B1")
DAYS_EARLY, DAYS_LATE = 5, 7
WINDOW_DAYS: int = 21
ENTRY_DAY: int = 180 - WINDOW_DAYS
OTHER_ENTRY_DAYS: tuple[int, ...] = (54, 75, 96, 117, 201, 222, 243, 264, 285, 306, 327)
NEIGHBOURS: tuple[int, ...] = (138, 180)
USUAL_SESSIONS: int = 20
MIN_DOLLARS_A_DAY: float = 5e6
MIN_DAILY_SWING: float = 0.01


def prospectus_days(years: range, symbols: list[str]) -> pd.DataFrame:
    """Every final prospectus of our companies: symbol and filing day."""
    numbers = company_numbers(SEC_DIR / "company_tickers.json", symbols)
    rows = [
        row
        for year in years
        for quarter in (1, 2, 3, 4)
        for row in read_list(SEC_DIR / f"{year}_Q{quarter}.gz", numbers)
        if row["form"] in FINAL_PROSPECTUS
    ]
    table = pd.DataFrame(rows, columns=["symbol", "form", "filed"])
    return table.assign(filed=pd.to_datetime(table["filed"]))


def had_offering(prospectuses: pd.DataFrame, first_days: pd.Series) -> set[str]:
    """Shares with a final prospectus close to their first trading day (symbol -> day)."""
    table = prospectuses.merge(first_days.rename("listed"), left_on="symbol", right_index=True)
    distance = (table["filed"] - table["listed"]).dt.days
    return set(table.loc[distance.between(-DAYS_EARLY, DAYS_LATE), "symbol"])


def short_trade(share: pd.DataFrame, fund: pd.DataFrame, entry_day: int) -> dict | None:
    """Short from the first opening on `entry_day` to the last close before the window ends.

    `share` holds one row per session, and its first row is the first trading day. The day on
    which the window ends is known in advance, so its last session is known as well.
    """
    age = (share["date"] - share["date"].iloc[0]).dt.days.to_numpy()
    entry = int(age.searchsorted(entry_day))
    after = int(age.searchsorted(entry_day + WINDOW_DAYS))
    if entry <= USUAL_SESSIONS or after >= len(share) or after - entry < 2:
        return None  # too young, or the prices stop inside the window
    before = share.iloc[entry - USUAL_SESSIONS : entry]
    start, end = share.iloc[entry], share.iloc[after - 1]
    first, last = before.iloc[0], before.iloc[-1]
    fund_return = fund["close"].get(end["date"], np.nan) / fund["open"].get(start["date"], np.nan)
    fund_month = fund["close"].get(last["date"], np.nan) / fund["close"].get(first["date"], np.nan)
    return {
        "date": start["date"],
        "short": (fund_return - 1) - (end["close"] / start["open"] - 1),
        "highest": share["high"].iloc[entry:after].max() / start["open"] - 1,
        # Known on the evening before the trade. The last two are only used by `lockup_model.py`.
        "dollars": (before["traded_close"] * before["volume"]).median(),
        "swing": np.log(before["close"]).diff().std(),
        "since_listing": last["close"] / share["close"].iloc[0] - 1,
        "month": last["close"] / first["close"] / fund_month - 1,
    }


def all_trades(shares: pd.DataFrame, fund: pd.DataFrame) -> pd.DataFrame:
    """One row per share and window, with the entry day of the window."""
    rows = []
    for symbol, share in shares.groupby("symbol", sort=False):
        for entry_day in (*OTHER_ENTRY_DAYS, *NEIGHBOURS, ENTRY_DAY):
            trade = short_trade(share, fund, entry_day)
            if trade is not None:
                listed = share["date"].iloc[0]
                rows.append({"symbol": symbol, "listed": listed, "entry_day": entry_day, **trade})
    trades = pd.DataFrame(rows)
    return trades[np.isfinite(trades[["short", "highest", "dollars", "swing"]]).all(axis=1)]


def main_window(trades: pd.DataFrame) -> pd.DataFrame:
    """The trade itself, with `usual`: the average short of the same share in its other windows."""
    usual = trades[trades["entry_day"].isin(OTHER_ENTRY_DAYS)].groupby("symbol")["short"].mean()
    trade = trades[trades["entry_day"] == ENTRY_DAY]
    trade = trade[(trade["dollars"] >= MIN_DOLLARS_A_DAY) & (trade["swing"] >= MIN_DAILY_SWING)]
    return trade.assign(usual=trade["symbol"].map(usual))


def offering_trades(sample: tuple[pd.DataFrame, set[str]]) -> pd.DataFrame:
    """The trades of one sample, with new row numbers."""
    trades, offerings = sample
    return main_window(trades[trades["symbol"].isin(offerings)]).reset_index(drop=True)


def describe(returns: pd.Series, dates: pd.Series) -> dict[str, float]:
    """Mean with its interval. Trades that start in the same week count as related."""
    return summary(returns, dates.dt.strftime("%G-%V"))


def main_numbers(trade: pd.DataFrame) -> pd.DataFrame:
    """The two numbers that decide, with their verdicts."""
    table = pd.DataFrame(
        [
            {
                "number": "short, after 0.50% costs",
                **describe(trade["short"] - ROUND_TRIP_COST, trade["date"]),
            },
            {
                "number": "more than in the other windows",
                **describe(trade["short"] - trade["usual"], trade["date"]),
            },
        ]
    )
    table["holm_p_value"] = holm(table["p_value"].tolist())
    good = (table["mean_pct"] > 0) & (table["holm_p_value"] < 0.05)
    table["verdict"] = np.where(good, "above zero", "NOT above zero")
    return table


def detail_row(name: str, trade: pd.DataFrame) -> dict[str, object]:
    """One line of the details: average, spread and dangers of a group of trades."""
    mean = trade["short"].mean()
    return {
        "group": name,
        **describe(trade["short"], trade["date"]),
        "median_pct": 100 * trade["short"].median(),
        "wins_pct": 100 * (trade["short"] > 0).mean(),
        "worst_pct": 100 * trade["short"].min(),
        "rose_50_pct": 100 * (trade["highest"] > 0.5).mean(),
        "fee_that_eats_it_pct": 100 * (mean - ROUND_TRIP_COST) * 365 / WINDOW_DAYS,
    }


def details(trades: pd.DataFrame, offerings: set[str]) -> pd.DataFrame:
    """The trade by size, by listing years, and for new shares without an offering."""
    with_offering = main_window(trades[trades["symbol"].isin(offerings)])
    without = main_window(trades[~trades["symbol"].isin(offerings)])
    rows = [
        detail_row("offerings", with_offering),
        detail_row("over 20M dollars a day", with_offering[with_offering["dollars"] >= 20e6]),
        detail_row("new shares without an offering", without),
    ]
    for years, group in with_offering.groupby(with_offering["listed"].dt.year // 3 * 3):
        if len(group) >= 10:
            rows.append(detail_row(f"listed {years} to {years + 2}", group))
    return pd.DataFrame(rows)


def by_window(trades: pd.DataFrame, offerings: set[str]) -> pd.DataFrame:
    """The same trade in every window of the first year, to see whether day 180 stands out."""
    kept = set(main_window(trades[trades["symbol"].isin(offerings)])["symbol"])
    chosen = trades[trades["symbol"].isin(kept)]
    return pd.DataFrame(
        [
            {
                "from_day": entry_day,
                "to_day": entry_day + WINDOW_DAYS,
                **describe(group["short"], group["date"]),
            }
            for entry_day, group in chosen.groupby("entry_day")
        ]
    )


def first_days(shares: pd.DataFrame) -> pd.Series:
    """The first trading day of every share in the table."""
    return shares.groupby("symbol")["date"].min()


def new_shares(
    shares: pd.DataFrame, fund: pd.DataFrame, first: pd.Timestamp, last: pd.Timestamp
) -> tuple[pd.DataFrame, set[str]]:
    """Trades of all shares listed from `first` to `last`, and which of them had an offering."""
    listed = first_days(shares)
    listed = listed[listed.between(first, last)]
    papers = prospectus_days(range(first.year, last.year + 1), list(listed.index))
    trades = all_trades(shares[shares["symbol"].isin(listed.index)], fund)
    return trades, had_offering(papers, listed)


def study_sample() -> tuple[pd.DataFrame, set[str]]:
    """Listings from November 2018 to 2024, where the idea was found."""
    return new_shares(*load_prices(), FIRST_STUDY_LISTING, pd.Timestamp("2024-12-31"))


def older_sample() -> tuple[pd.DataFrame, set[str]]:
    """Listings from July 2000 to October 2018, for the check."""
    day_before = FIRST_STUDY_LISTING - pd.Timedelta(days=1)
    return new_shares(*load_prices(OLDER.folder), FIRST_OLDER_LISTING, day_before)


def download_lists(years: range) -> None:
    """The SEC's quarterly lists of all filings. Lists on disk are not downloaded again."""
    settings = load_settings()
    if not settings.sec_user_agent:
        raise SystemExit("Set SEC_USER_AGENT in .env first. The SEC wants a contact email.")
    session = PoliteSession(settings.sec_user_agent, settings.http_min_seconds_between_requests)
    for year in years:
        for quarter in (1, 2, 3, 4):
            url = LIST_URL.format(year=year, quarter=quarter)
            fetch(session, url, SEC_DIR / f"{year}_Q{quarter}.gz")
        print(f"filing lists of {year} are here", flush=True)


def download_older() -> None:
    """The SEC's lists of 2000 to 2017, and prices of the shares that traded before the study."""
    download_lists(range(2000, 2018))
    save_fund(OLDER)
    listed = first_days(load_prices()[0])
    symbols = sorted(listed[listed < FIRST_STUDY_LISTING].index)
    for start in range(0, len(symbols), BATCH_SIZE):
        path = OLDER.folder / f"{start:05d}.parquet"
        if not path.exists():
            download_batch(symbols[start : start + BATCH_SIZE], OLDER).to_parquet(path)
            print(f"{start + BATCH_SIZE} of {len(symbols)} shares asked for", flush=True)
            time.sleep(PAUSE_SECONDS)


def report(study: tuple[pd.DataFrame, set[str]], older: tuple[pd.DataFrame, set[str]]) -> str:
    """The check first, then the details of both samples."""
    return "\n".join(
        [
            "# Short new shares before their insiders may sell",
            "",
            "Rules: `src/cac40_mood/trading/lockup.py`, committed before the older listings were",
            "downloaded. Simulated, in percent per dollar traded, against the small-company fund.",
            "",
            "## The check: listings from July 2000 to October 2018",
            "",
            markdown_table(main_numbers(offering_trades(older))),
            "",
            markdown_table(details(*older)),
            "",
            markdown_table(by_window(*older)),
            "",
            "## Where the idea was found: listings from November 2018 to 2024",
            "",
            "No evidence of its own, because the three weeks were picked after seeing these years.",
            "",
            markdown_table(details(*study)),
            "",
            markdown_table(by_window(*study)),
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="older filing lists and prices")
    if parser.parse_args().download:
        download_older()
        return
    text = report(study_sample(), older_sample())
    REPORT_PATH.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
