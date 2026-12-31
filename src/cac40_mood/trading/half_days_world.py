"""Does Thin ice hold on the short trading days of other countries?

    uv run python -m cac40_mood.trading.half_days_world --lists
    uv run python -m cac40_mood.trading.half_days_world --prices
    uv run python -m cac40_mood.trading.half_days_world --calendars   (money traded, no returns)
    uv run python -m cac40_mood.trading.half_days_world

`half_days.py` found the pattern in Stockholm, London, Amsterdam, New York and Paris. Seventeen
more exchanges have days on which they close early, most of them before a holiday. Tel Aviv is
special: since January 2026 it closes early every Friday, so a pattern there would give a trade
every week.

Rules, committed before any of these prices was downloaded:
- the trade is the same: among the 40 shares that were traded most in the 60 sessions before, buy
  the short day's five biggest fallers and short its five biggest risers at the next opening, and
  close both that evening. The list of each exchange holds its 250 largest shares of today, but
  in Frankfurt Apple and other foreign giants fill that list, so it is a written list of the
  members of the DAX and the MDAX there;
- shares whose next opening price is just the last close repeated are left out, because nobody
  could have traded there. This matters more on small exchanges;
- the calendars come from the rules of the exchanges. They are checked against the money traded,
  never against returns;
- small exchanges can show a turn-back on every day, because their prices are noisy. So each result
  is compared with the same trade on all other days of that exchange ("extra");
- two main numbers, Holm-adjusted: the extra on all short days of the other sixteen exchanges
  together, and the extra on Tel Aviv's Fridays. Cases on the same date count as related. A main
  number HOLDS UP if its adjusted p-value is below 0.05 and the trade itself earns something after
  costs of 0.20% for the round trip;
- the rest are details: every exchange alone, early and late years, and the dates that the first
  five cities had not used yet, which is everything except the last days of December.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import yfinance as yf
from dateutil.easter import easter

from cac40_mood.config import PROJECT_ROOT
from cac40_mood.multiple_tests import holm
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.half_days import (
    COST,
    FIRST_DAY,
    HALF_DAYS_DIR,
    Days,
    december_half_days,
    fetch,
    money_traded,
    real_sessions,
    thinness,
)
from cac40_mood.trading.half_days_checks import WRONG_OPENINGS, next_day
from cac40_mood.trading.screen import summary
from cac40_mood.trading.wild_ideas import CHINESE_NEW_YEAR

WORLD_DIR: Path = HALF_DAYS_DIR / "world"
REPORT_PATH: Path = PROJECT_ROOT / "reports" / "20_half_days_world.md"
SHARES_PER_EXCHANGE: int = 250
TEL_AVIV_FIRST_FRIDAY: str = "2026-01-09"
LAST_DAY: str = "2026-12-31"

LUNAR_NEW_YEAR: tuple[str, ...] = (*CHINESE_NEW_YEAR, "2025-01-29", "2026-02-17")
# First day of each feast in Turkey. The day before is the half-day.
TURKISH_FEASTS: tuple[str, ...] = (
    "2000-12-27", "2001-12-16", "2002-12-05", "2003-11-25", "2004-11-14", "2005-11-03",
    "2006-10-23", "2007-10-12", "2008-09-30", "2009-09-20", "2010-09-09", "2011-08-30",
    "2012-08-19", "2013-08-08", "2014-07-28", "2015-07-17", "2016-07-05", "2017-06-25",
    "2018-06-15", "2019-06-04", "2020-05-24", "2021-05-13", "2022-05-02", "2023-04-21",
    "2024-04-10", "2025-03-30", "2026-03-20",
    "2000-03-16", "2001-03-05", "2002-02-22", "2003-02-11", "2004-02-01", "2005-01-20",
    "2006-01-10", "2006-12-31", "2007-12-20", "2008-12-08", "2009-11-27", "2010-11-16",
    "2011-11-06", "2012-10-25", "2013-10-15", "2014-10-04", "2015-09-24", "2016-09-12",
    "2017-09-01", "2018-08-21", "2019-08-11", "2020-07-31", "2021-07-20", "2022-07-09",
    "2023-06-28", "2024-06-16", "2025-06-06", "2026-05-27",
)  # fmt: skip
# Kuala Lumpur had half-days before Lunar New Year and this feast from 2011 to 2023.
MALAYSIAN_FEASTS: tuple[str, ...] = (
    "2011-08-30", "2012-08-19", "2013-08-08", "2014-07-28", "2015-07-17", "2016-07-06",
    "2017-06-25", "2018-06-15", "2019-06-05", "2020-05-24", "2021-05-13", "2022-05-02",
)  # fmt: skip
# On the evening of Diwali, a holiday, Indian exchanges open for about one hour for good luck.
DIWALI: tuple[str, ...] = (
    "2000-10-26", "2001-11-14", "2002-11-04", "2003-10-25", "2004-11-12", "2005-11-01",
    "2006-10-21", "2007-11-09", "2008-10-28", "2009-10-17", "2010-11-05", "2011-10-26",
    "2012-11-13", "2013-11-03", "2014-10-23", "2015-11-11", "2016-10-30", "2017-10-19",
    "2018-11-07", "2019-10-27", "2020-11-14", "2021-11-04", "2022-10-24", "2023-11-12",
    "2024-11-01", "2025-10-21", "2026-11-08",
)  # fmt: skip

FRANKFURT_SHARES: tuple[str, ...] = (
    "SAP.DE", "SIE.DE", "ALV.DE", "DTE.DE", "AIR.DE", "MUV2.DE", "MBG.DE", "BMW.DE", "VOW3.DE",
    "SHL.DE", "MRK.DE", "BAS.DE", "DBK.DE", "DB1.DE", "IFX.DE", "EOAN.DE", "RWE.DE", "HEN3.DE",
    "DHL.DE", "ADS.DE", "HNR1.DE", "CBK.DE", "BEI.DE", "P911.DE", "DTG.DE", "RHM.DE", "ENR.DE",
    "BAYN.DE", "HEI.DE", "FRE.DE", "FME.DE", "QIA.DE", "SY1.DE", "MTX.DE", "VNA.DE", "ZAL.DE",
    "CON.DE", "BNR.DE", "PAH3.DE", "SRT3.DE", "G1A.DE", "HOT.DE", "LHA.DE", "TKA.DE", "PUM.DE",
    "EVK.DE", "LEG.DE", "NDX1.DE", "KGX.DE", "1COV.DE", "SDF.DE", "LXS.DE", "WCH.DE", "AFX.DE",
    "EVT.DE", "FRA.DE", "BOSS.DE", "TLX.DE", "NEM.DE", "JEN.DE", "AIXA.DE", "KBX.DE", "RAA.DE",
    "SAX.DE", "GXI.DE", "HFG.DE", "TEG.DE", "AT1.DE", "DHER.DE", "TUI1.DE", "SZG.DE", "NDA.DE",
    "HAG.DE", "R3NK.DE", "8TRA.DE", "DEZ.DE", "KCO.DE", "AG1.DE", "BC8.DE", "FNTN.DE", "UTDI.DE",
)  # fmt: skip


def eves(first_days: tuple[str, ...]) -> list[pd.Timestamp]:
    """The day before each holiday. Eves on a closed day drop out later."""
    return [pd.Timestamp(day) - pd.Timedelta(days=1) for day in first_days]


def last_weekday_before(day: pd.Timestamp) -> pd.Timestamp:
    """Monday to Friday, so a Sunday holiday leads back to the Friday before."""
    return pd.bdate_range(end=day - pd.Timedelta(days=1), periods=1)[0]


def last_weekdays(years: range) -> Days:
    """Sydney and Wellington move the short day to the Friday if the 24th or 31st is a weekend."""
    return {
        "before Christmas": [last_weekday_before(pd.Timestamp(y, 12, 25)) for y in years],
        "before New Year": [last_weekday_before(pd.Timestamp(y + 1, 1, 1)) for y in years],
    }


def wellington(years: range) -> Days:
    """The exchange announced its first short days in October 2012."""
    return last_weekdays(range(2012, years.stop))


def frankfurt(years: range) -> Days:
    """31 December is always closed, so the year ends with a short session before it."""
    return {"last session": [last_weekday_before(pd.Timestamp(y, 12, 31)) for y in years]}


def toronto(years: range) -> Days:
    return {"24 December": december_half_days(years)["24 December"]}


def chinese_eves(years: range) -> Days:
    """Hong Kong and Singapore."""
    return december_half_days(years) | {"before Lunar New Year": eves(LUNAR_NEW_YEAR)}


def kuala_lumpur(years: range) -> Days:
    lunar = [day for day in eves(LUNAR_NEW_YEAR) if 2011 <= day.year <= 2023]
    return {"before Lunar New Year": lunar, "before the feast": eves(MALAYSIAN_FEASTS)}


def tokyo(years: range) -> Days:
    """Morning sessions only on the first and last day of the year, until January 2009."""
    first = [pd.bdate_range(pd.Timestamp(y, 1, 4), periods=1)[0] for y in range(2000, 2010)]
    last = [last_weekday_before(pd.Timestamp(y, 12, 31)) for y in range(2000, 2009)]
    return {"first session": first, "last session": last}


def mumbai(years: range) -> Days:
    return {"Diwali evening": [pd.Timestamp(day) for day in DIWALI]}


def istanbul(years: range) -> Days:
    october = [pd.Timestamp(year, 10, 28) for year in years]
    return {"before a feast": eves(TURKISH_FEASTS), "28 October": october}


def oslo(years: range) -> Days:
    sundays = [pd.Timestamp(easter(year)) for year in years]
    return {"Wednesday before Easter": [day - pd.Timedelta(days=4) for day in sundays]}


def tel_aviv(years: range) -> Days:
    return {"Fridays": [*pd.date_range(TEL_AVIV_FIRST_FRIDAY, LAST_DAY, freq="W-FRI")]}


class Exchange(NamedTuple):
    """Where Yahoo finds the shares, and the short days."""

    region: str
    code: str
    short_days: Callable[[range], Days]
    symbols: tuple[str, ...] = ()  # instead of Yahoo's list


EXCHANGES: dict[str, Exchange] = {
    "Tel Aviv": Exchange("il", "TLV", tel_aviv),
    "Toronto": Exchange("ca", "TOR", toronto),
    "Sydney": Exchange("au", "ASX", last_weekdays),
    "Wellington": Exchange("nz", "NZE", wellington),
    "Hong Kong": Exchange("hk", "HKG", chinese_eves),
    "Singapore": Exchange("sg", "SES", chinese_eves),
    "Kuala Lumpur": Exchange("my", "KLS", kuala_lumpur),
    "Tokyo": Exchange("jp", "JPX", tokyo),
    "Mumbai": Exchange("in", "NSI", mumbai),
    "Istanbul": Exchange("tr", "IST", istanbul),
    "Johannesburg": Exchange("za", "JNB", december_half_days),
    "Oslo": Exchange("no", "OSL", oslo),
    "Frankfurt": Exchange("de", "GER", frankfurt, symbols=FRANKFURT_SHARES),
    "Madrid": Exchange("es", "MCE", december_half_days),
    "Brussels": Exchange("be", "BRU", december_half_days),
    "Lisbon": Exchange("pt", "LIS", december_half_days),
    "Dublin": Exchange("ie", "ISE", december_half_days),
}


def largest_shares(exchange: Exchange) -> dict[str, str]:
    """{symbol: name} of the exchange's 250 largest shares on Yahoo's list."""
    query = yf.EquityQuery(
        "and",
        [
            yf.EquityQuery("eq", ["region", exchange.region]),
            yf.EquityQuery("eq", ["exchange", exchange.code]),
            yf.EquityQuery("gt", ["intradaymarketcap", 0]),
        ],
    )
    page = yf.screen(query, size=SHARES_PER_EXCHANGE, sortField="intradaymarketcap")
    return {quote["symbol"]: quote.get("shortName", "") for quote in page["quotes"]}


def save_list(name: str, exchange: Exchange) -> None:
    """The shares that can take part, with the time of the snapshot."""
    path = WORLD_DIR / f"{name}.json"
    if path.exists():
        return
    shares = {symbol: "" for symbol in exchange.symbols} or largest_shares(exchange)
    snapshot = datetime.now(UTC).isoformat(timespec="seconds")
    path.write_text(json.dumps({"snapshot_utc": snapshot, "shares": shares}))
    print(f"{name}: {len(shares)} shares")


def save_prices(name: str) -> None:
    """Daily prices since 2000 of the shares on the list."""
    path = WORLD_DIR / f"{name}.parquet"
    if path.exists():
        return
    symbols = sorted(json.loads((WORLD_DIR / f"{name}.json").read_text())["shares"])
    fetch(symbols, FIRST_DAY).drop(columns=["high", "low"]).to_parquet(path)
    print(f"{name}: prices saved")


def load(name: str) -> pd.DataFrame:
    return real_sessions(pd.read_parquet(WORLD_DIR / f"{name}.parquet"))


def short_days(name: str, sessions: pd.DatetimeIndex) -> dict[str, pd.DatetimeIndex]:
    """The short days on which the exchange was really open."""
    kinds = EXCHANGES[name].short_days(range(2000, 2027))
    return {kind: sessions.intersection(pd.DatetimeIndex(days)) for kind, days in kinds.items()}


def calendar_check() -> pd.DataFrame:
    """Money traded on the short days against the 60 sessions before. No returns."""
    rows = []
    for name in EXCHANGES:
        thin = thinness(money_traded(load(name)))
        for kind, days in short_days(name, thin.index).items():
            for label, part in (
                ("to 2012", days[days.year <= 2012]),
                ("since", days[days.year > 2012]),
            ):
                usual = 100 * thin.reindex(part).median()
                rows.append(
                    {"exchange": name, "days": kind, "years": label, "n": len(part), "money": usual}
                )
    return pd.DataFrame(rows)


def row(exchange: str, days: str, trade: pd.Series, extra: pd.Series) -> dict[str, object]:
    """One line of a table: the trade itself, and what it earned more than on other days."""
    kept = extra.dropna()
    result = summary(kept, pd.Series(kept.index.astype(str), index=kept.index))
    return {
        "exchange": exchange,
        "days": days,
        "n": result["n"],
        "trade_pct": 100 * trade.dropna().mean(),
        "after_costs_pct": 100 * trade.dropna().mean() - COST,
        "extra_pct": result["mean_pct"],
        "ci_low_pct": result["ci_low_pct"],
        "ci_high_pct": result["ci_high_pct"],
        "p_value": result["p_value"],
        "wins_pct": 100 * (trade.dropna() > 0).mean(),
    }


def report(tables: dict[str, pd.DataFrame]) -> str:
    """`tables` holds one table per exchange: trade, extra and kind for every short day."""
    world = pd.concat([table for name, table in tables.items() if name != "Tel Aviv"])
    fridays = tables["Tel Aviv"]
    main = pd.DataFrame(
        [
            row("sixteen exchanges", "all short days", world["trade"], world["extra"]),
            row("Tel Aviv", "Fridays of 2026", fridays["trade"], fridays["extra"]),
        ]
    )
    main["holm_p_value"] = holm(main["p_value"].tolist())
    good = (main["holm_p_value"] < 0.05) & (main["extra_pct"] > 0) & (main["after_costs_pct"] > 0)
    main["verdict"] = np.where(good, "HOLDS UP", "DOES NOT HOLD UP")
    late_december = (world.index.month == 12) & (world.index.day >= 22)
    parts = {
        "last days of December": late_december,
        "all other dates": ~late_december,
        "2000 to 2012": world.index.year <= 2012,
        "2013 to 2026": world.index.year >= 2013,
    }
    details = [
        row("sixteen exchanges", label, world.loc[part, "trade"], world.loc[part, "extra"])
        for label, part in parts.items()
    ]
    details += [row(name, "all short days", t["trade"], t["extra"]) for name, t in tables.items()]
    # Added after the run: Yahoo's openings in those years cannot be right (`half_days_checks.py`).
    right = tables["Frankfurt"]
    right = right[~right.index.year.isin(WRONG_OPENINGS["Frankfurt"])]
    details.append(row("Frankfurt", "without 2000 to 2003", right["trade"], right["extra"]))
    return "\n\n".join(
        [
            "# Thin ice on the short trading days of seventeen more exchanges",
            "Rules: `src/cac40_mood/trading/half_days_world.py`, committed before the prices were\n"
            "downloaded. Simulated, in percent per euro traded. `extra` compares the trade with\n"
            "the same trade on all other days of that exchange.",
            markdown_table(main),
            "## Details",
            markdown_table(pd.DataFrame(details)),
        ]
    )


def result_table(name: str) -> pd.DataFrame:
    """The trade after every short day of one exchange, and its distance to other days."""
    trade = next_day(load(name), real_openings=True)["trade"]
    kinds = short_days(name, trade.index)
    every = pd.DatetimeIndex(np.concatenate([*kinds.values()])).unique().sort_values()
    usual = trade.drop(every).mean()
    return pd.DataFrame({"trade": trade.loc[every], "extra": trade.loc[every] - usual})


def main() -> None:
    parser = argparse.ArgumentParser()
    for step in ("lists", "prices", "calendars"):
        parser.add_argument(f"--{step}", action="store_true")
    asked = parser.parse_args()
    WORLD_DIR.mkdir(parents=True, exist_ok=True)
    if asked.lists:
        for name, exchange in EXCHANGES.items():
            save_list(name, exchange)
    elif asked.prices:
        for name in EXCHANGES:
            save_prices(name)
    elif asked.calendars:
        print(calendar_check().round(0).to_string(index=False))
    else:
        text = report({name: result_table(name) for name in EXCHANGES})
        REPORT_PATH.write_text(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
