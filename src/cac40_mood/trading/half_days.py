"""Does Thin ice work on the half-days of other exchanges?

    uv run python -m cac40_mood.trading.half_days --download
    uv run python -m cac40_mood.trading.half_days

Thin ice (`wild_ideas.py`): on 24 and 31 December the day's biggest moves in Paris turned back the
next day. Other quiet days do not do that (`quiet_days.py`), but they are not really quiet: the
firms still trade about 70% of the usual money, against 16% on 24 and 31 December. Those two are
half-days, on which the exchange closes early. So the next question is whether half-days elsewhere
behave the same:
- Stockholm closes at 13:00 on 5 January, on Maundy Thursday, on 30 April, and on the days before
  Ascension Day and All Saints' Day;
- London and Amsterdam close early on 24 and 31 December, like Paris;
- New York closes at 13:00 on 3 July, on the day after Thanksgiving and on 24 December.

Rules, committed before any of these prices was downloaded:
- shares: all with a market value above a limit on the day of the download. On each half-day, only
  the 40 that were traded most in the 60 sessions before take part, about as many as in Paris.
  Firms that have since disappeared are missing, which hardly matters for a trade of one day;
- the trade: buy the half-day's five biggest fallers and short its five biggest risers at the NEXT
  open, and close both at that day's close. This is how we trade Thin ice now. It also cannot be
  fooled by a wrong closing price on the half-day, because that price is not traded;
- a move of more than 25% on the half-day is treated as a data error, and that share is left out.
  Results are cut at plus and minus 25% for the same reason;
- one main number per exchange: the average per euro traded, since 2000, before costs. The four
  p-values are Holm-adjusted. An exchange is WORTH A TRIAL if its adjusted p-value is below 0.05
  and something is left after costs of 0.20% for the round trip, a guess;
- the other tables are details: how thin the trading really was, early and late years, the trade
  from close to close, and each kind of half-day.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import yfinance as yf
from dateutil.easter import easter
from pandas.tseries.holiday import USThanksgivingDay

from cac40_mood.config import PROJECT_ROOT, RAW_DIR
from cac40_mood.multiple_tests import holm
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.screen import summary
from cac40_mood.trading.us_prices import tidy_share
from cac40_mood.trading.wild_ideas import buy_low_sell_high

HALF_DAYS_DIR: Path = RAW_DIR / "half_days"
REPORT_PATH: Path = PROJECT_ROOT / "reports" / "18_half_days.md"
FIRST_DAY: str = "2000-01-01"
BATCH_SIZE: int = 40
PAUSE_SECONDS: float = 0.5
MOST_TRADED: int = 40
USUAL_DAYS: int = 60
MAX_MOVE: float = 0.25
COST: float = 0.20

Days = dict[str, list[pd.Timestamp]]


def stockholm_half_days(years: range) -> Days:
    """The eves of Swedish holidays. All Saints' Day is the Saturday from 31 October on."""
    sundays = [pd.Timestamp(easter(year)) for year in years]
    first = [pd.Timestamp(year, 10, 31) for year in years]
    saints = [day + pd.Timedelta(days=(5 - day.dayofweek) % 7) for day in first]
    return {
        "5 January": [pd.Timestamp(year, 1, 5) for year in years],
        "Maundy Thursday": [day - pd.Timedelta(days=3) for day in sundays],
        "30 April": [pd.Timestamp(year, 4, 30) for year in years],
        "before Ascension Day": [day + pd.Timedelta(days=38) for day in sundays],
        "before All Saints' Day": [day - pd.Timedelta(days=1) for day in saints],
    }


def december_half_days(years: range) -> Days:
    """London and the Euronext exchanges."""
    return {f"{day} December": [pd.Timestamp(year, 12, day) for year in years] for day in (24, 31)}


def new_york_half_days(years: range) -> Days:
    """Monday to Thursday only: on a Friday, 3 July and 24 December are full holidays."""
    thanksgiving = USThanksgivingDay.dates(f"{years[0]}-01-01", f"{years[-1]}-12-31")
    eves = {
        name: [day for day in (pd.Timestamp(year, *date) for year in years) if day.dayofweek < 4]
        for name, date in (("3 July", (7, 3)), ("24 December", (12, 24)))
    }
    return {"after Thanksgiving": [day + pd.Timedelta(days=1) for day in thanksgiving], **eves}


class Market(NamedTuple):
    """Where Yahoo finds the shares, and when the exchange closes early."""

    region: str
    exchanges: tuple[str, ...]
    min_value: float  # market value in the currency of the price, which is pence in London
    half_days: Callable[[range], Days]


MARKETS: dict[str, Market] = {
    "Stockholm": Market("se", ("STO",), 10e9, stockholm_half_days),
    "London": Market("gb", ("LSE",), 3e9, december_half_days),
    "Amsterdam": Market("nl", ("AMS",), 1e9, december_half_days),
    "New York": Market("us", ("NYQ", "NMS"), 50e9, new_york_half_days),
}


def large_shares(market: Market) -> dict[str, str]:
    """{symbol: name} of all ordinary shares above the market value, from Yahoo's search."""
    query = yf.EquityQuery(
        "and",
        [
            yf.EquityQuery("eq", ["region", market.region]),
            yf.EquityQuery("is-in", ["exchange", *market.exchanges]),
            yf.EquityQuery("gt", ["intradaymarketcap", market.min_value]),
        ],
    )
    shares: dict[str, str] = {}
    while True:
        page = yf.screen(query, size=250, offset=len(shares), sortField="intradaymarketcap")
        shares |= {quote["symbol"]: quote.get("shortName", "") for quote in page["quotes"]}
        if not page["quotes"] or len(shares) >= page["total"]:
            # London also lists foreign shares under symbols that start with a digit.
            return {symbol: name for symbol, name in shares.items() if not symbol[0].isdigit()}


def fetch(symbols: list[str], first_day: str) -> pd.DataFrame:
    """Daily prices from Yahoo, some shares at a time."""
    tables = []
    for start in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[start : start + BATCH_SIZE]
        raw = yf.download(
            batch, start=first_day, auto_adjust=False, group_by="ticker", progress=False
        )
        tables += [
            tidy_share(raw[symbol], symbol)
            for symbol in batch
            if symbol in raw.columns.get_level_values(0)
        ]
        time.sleep(PAUSE_SECONDS)
    return pd.concat(tables, ignore_index=True)


def download(name: str, market: Market) -> None:
    """Daily prices since 2000. What is already on disk is not asked for again."""
    HALF_DAYS_DIR.mkdir(parents=True, exist_ok=True)
    list_path, price_path = HALF_DAYS_DIR / f"{name}.json", HALF_DAYS_DIR / f"{name}.parquet"
    if not list_path.exists():
        snapshot = datetime.now(UTC).isoformat(timespec="seconds")
        list_path.write_text(json.dumps({"snapshot_utc": snapshot, "shares": large_shares(market)}))
    if price_path.exists():
        return
    symbols = sorted(json.loads(list_path.read_text())["shares"])
    fetch(symbols, FIRST_DAY).to_parquet(price_path)
    print(f"{name}: {len(symbols)} shares")


def wide(shares: pd.DataFrame, column: str) -> pd.DataFrame:
    """One row per session, one column per share."""
    return shares.pivot_table(index="date", columns="symbol", values=column)


def real_sessions(shares: pd.DataFrame) -> pd.DataFrame:
    """Drop days on which hardly any share was traded. Yahoo sometimes lists closed days."""
    traded = shares[(shares["volume"] > 0) & (shares[["open", "close"]] > 0).all(axis=1)]
    count = traded.groupby("date")["symbol"].size()
    usual = count.rolling(21, center=True, min_periods=1).median()
    return traded[traded["date"].isin(count.index[count > usual / 2])]


def thinness(money: pd.DataFrame) -> pd.Series:
    """Money traded in all shares, against the middle of the 60 sessions before."""
    total = money.sum(axis=1)
    return total / total.rolling(USUAL_DAYS).median().shift(1)


def money_traded(shares: pd.DataFrame) -> pd.DataFrame:
    """Closing price times number of shares, one row per session."""
    return wide(shares.assign(money=shares["traded_close"] * shares["volume"]), "money")


def moves_of_most_traded(shares: pd.DataFrame, number: int = MOST_TRADED) -> pd.DataFrame:
    """The day's moves of the shares that were traded most in the 60 sessions BEFORE that day."""
    usual = money_traded(shares).rolling(USUAL_DAYS, min_periods=USUAL_DAYS // 2).median().shift(1)
    takes_part = usual.rank(axis=1, ascending=False) <= number
    moves = wide(shares, "close").pct_change(fill_method=None)
    return moves.where(takes_part & (moves.abs() <= MAX_MOVE))


def trades(shares: pd.DataFrame) -> pd.DataFrame:
    """What the trade earned after every session, before costs, for both ways of trading."""
    closes, opens = wide(shares, "close"), wide(shares, "open")
    moves = closes.pct_change(fill_method=None)
    seen = moves_of_most_traded(shares)
    next_session = (closes / opens - 1).shift(-1).clip(-MAX_MOVE, MAX_MOVE)
    next_close = moves.shift(-1).clip(-MAX_MOVE, MAX_MOVE)
    return pd.DataFrame(
        {
            "next day, open to close": buy_low_sell_high(seen, next_session, buy_low=True),
            "close to close": buy_low_sell_high(seen, next_close, buy_low=True),
            "thinness": thinness(money_traded(shares)),
        }
    )


def row(exchange: str, days: str, earned: pd.DataFrame, way: str) -> dict[str, object]:
    """One line of a table. Every half-day stands alone."""
    kept = earned[way].dropna()
    result = summary(kept, pd.Series(kept.index.astype(str), index=kept.index))
    return {
        "exchange": exchange,
        "days": days,
        "way": way,
        **result,
        "wins_pct": 100 * (kept > 0).mean(),
        "after_costs_pct": result["mean_pct"] - COST,
        "money_traded_pct_of_usual": 100 * earned.loc[kept.index, "thinness"].median(),
    }


def report(earned: dict[str, pd.DataFrame]) -> str:
    """The four main numbers with their verdicts, then the details."""
    ways = ["next day, open to close", "close to close"]
    main, details = [], []
    for name, table in earned.items():
        sessions = table.index
        kinds = MARKETS[name].half_days(range(sessions[0].year, sessions[-1].year + 1))
        days = {
            kind: sessions.intersection(pd.DatetimeIndex(dates)) for kind, dates in kinds.items()
        }
        every = sessions.intersection(pd.DatetimeIndex(np.concatenate([*days.values()])))
        main.append(row(name, "all half-days", table.loc[every], ways[0]))
        details += [
            row(name, "all half-days", table.loc[every], ways[1]),
            row(name, "2000 to 2012", table.loc[every[every.year <= 2012]], ways[0]),
            row(name, "2013 to 2026", table.loc[every[every.year >= 2013]], ways[0]),
            *[row(name, kind, table.loc[dates], ways[0]) for kind, dates in days.items()],
            row(name, "all other days", table.drop(every), ways[0]),
        ]
    main_table = pd.DataFrame(main)
    main_table["holm_p_value"] = holm(main_table["p_value"].tolist())
    good = (main_table["holm_p_value"] < 0.05) & (main_table["after_costs_pct"] > 0)
    main_table["verdict"] = np.where(good, "WORTH A TRIAL", "NOT WORTH A TRIAL")
    return "\n\n".join(
        [
            "# Thin ice on the half-days of other exchanges",
            "Rules: `src/cac40_mood/trading/half_days.py`, committed before the prices were\n"
            "downloaded. Simulated, in percent per euro traded. Buy the half-day's five biggest\n"
            "fallers and short its five biggest risers, among the 40 most traded large shares.",
            markdown_table(main_table),
            "## Details",
            markdown_table(pd.DataFrame(details)),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="get the share lists and prices")
    if parser.parse_args().download:
        for name, market in MARKETS.items():
            download(name, market)
        return
    earned = {
        name: trades(real_sessions(pd.read_parquet(HALF_DAYS_DIR / f"{name}.parquet")))
        for name in MARKETS
    }
    text = report(earned)
    REPORT_PATH.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
