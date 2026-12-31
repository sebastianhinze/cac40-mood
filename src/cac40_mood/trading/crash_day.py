"""The day after a crash: do European shares keep falling between the opening and the close?

    uv run python -m cac40_mood.trading.crash_day             # 2001 to 2016, where the idea is from
    uv run python -m cac40_mood.trading.crash_day --check     # both periods, writes the report

When a share has crashed, many people buy it the next morning because it looks cheap. If they pay
too much at the opening, the share falls again until the evening. Then one can short it in the
morning and buy it back the same day, without a night in between.

First look, 31 December 2026, on 21 exchanges and the years 2001 to 2016: after a crash of 12% or
more, shares in Stockholm, London, Frankfurt, Amsterdam and Madrid fell another 1.1% the next day
between the opening and the close (539 cases), and in Brussels, Lisbon, Dublin and Oslo 1.2% (291
cases). In the US, Canada, Australia and Asia there was nothing (716 cases). "Only in Europe" is
something I noticed afterwards, so the idea has to prove itself on later years.

Rules, committed before the years 2017 to 2026 were looked at for this idea:
- exchanges: the nine European ones above. Paris is left out, because a part of its prices is
  still closed for the main project;
- shares: among the 250 largest of today, the 100 that were traded most in the 60 sessions before.
  Shares with a usual daily swing of 5% or more are left out, these are mostly penny shares;
- crash: from one close to the next, the share falls at least 12% more than the middle share of its
  exchange;
- left out: next openings that just repeat the last close, and those more than 5% away from it
  (after taking out the middle share's gap). Many of them are wrong prices at Yahoo. One sees both
  at the opening, before the trade;
- trade: sell short at the next opening, buy back at the close of that day. The result is measured
  against the middle share of the exchange over the same hours. Costs: 0.30% for the round trip,
  more than usual, because prices to buy and to sell are further apart after a crash;
- main number: the average after costs in 2017 to 2026, all nine exchanges together. Cases on the
  same date count as related. The idea HOLDS UP if it is above zero with a p-value below 0.05;
- details without a verdict: the five large exchanges, every exchange, early and late years,
  crashes above 18%, and the exchanges outside Europe, where I expect nothing;
- the lists hold today's large shares, so companies that never recovered from their crash are
  missing. That should make the short look worse than it was, not better.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cac40_mood.config import PROJECT_ROOT
from cac40_mood.trading import half_days_world
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.half_days import (
    HALF_DAYS_DIR,
    MARKETS,
    USUAL_DAYS,
    money_traded,
    real_sessions,
    wide,
)
from cac40_mood.trading.half_days_checks import WRONG_OPENINGS
from cac40_mood.trading.screen import summary

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "28_crash_day.md"
LARGE: tuple[str, ...] = ("Stockholm", "London", "Frankfurt", "Amsterdam", "Madrid")
SMALL: tuple[str, ...] = ("Brussels", "Lisbon", "Dublin", "Oslo")
OUTSIDE: tuple[str, ...] = ("New York", "Toronto", "Sydney", "Tokyo", "Hong Kong", "Singapore")
CRASH: float = 0.12
BIG_CRASH: float = 0.18
MOST_TRADED: int = 100
MAX_USUAL_SWING: float = 0.05
MAX_GAP: float = 0.05
MAX_RESULT: float = 0.50
COST: float = 0.0030
STUDY_YEARS: tuple[int, int] = (2001, 2016)
CHECK_YEARS: tuple[int, int] = (2017, 2026)


def load(city: str) -> pd.DataFrame:
    """Daily prices of one exchange, without days on which it was closed."""
    if city in MARKETS:
        return real_sessions(pd.read_parquet(HALF_DAYS_DIR / f"{city}.parquet"))
    return half_days_world.load(city)


def beyond_middle(table: pd.DataFrame) -> pd.DataFrame:
    """Every share against the middle share of its exchange on the same day."""
    return table.sub(table.median(axis=1), axis=0)


def crashes(shares: pd.DataFrame) -> pd.DataFrame:
    """One row per crash that can be traded: its date and size, and the short on the next day."""
    closes, opens = wide(shares, "close"), wide(shares, "open")
    moves = closes.pct_change(fill_method=None)
    usual_money = money_traded(shares).rolling(USUAL_DAYS, min_periods=USUAL_DAYS // 2)
    usual_swing = moves.rolling(USUAL_DAYS, min_periods=USUAL_DAYS // 2).std().shift(1)
    fall = beyond_middle(moves)
    crashed = (
        (fall <= -CRASH)
        & (usual_money.median().shift(1).rank(axis=1, ascending=False) <= MOST_TRADED)
        & (usual_swing < MAX_USUAL_SWING)
    )
    next_open = opens.shift(-1)
    repeated = pd.DataFrame(
        np.isclose(next_open, closes, rtol=1e-6), index=closes.index, columns=closes.columns
    )
    gap = beyond_middle(next_open / closes - 1)
    next_day = beyond_middle((closes / opens - 1).shift(-1)).clip(-MAX_RESULT, MAX_RESULT)
    chosen = crashed & ~repeated & (gap.abs() < MAX_GAP) & next_day.notna()
    days, columns = np.nonzero(chosen.to_numpy())
    return pd.DataFrame(
        {
            "date": closes.index[days],
            "symbol": closes.columns[columns],
            "fall": fall.to_numpy()[days, columns],
            "short": -next_day.to_numpy()[days, columns],
        }
    )


def all_crashes(cities: tuple[str, ...], years: tuple[int, int]) -> pd.DataFrame:
    """The crashes of some exchanges in some years, without years of wrong opening prices."""
    tables = []
    for city in cities:
        table = crashes(load(city))
        year = table["date"].dt.year
        wrong = year.isin(list(WRONG_OPENINGS.get(city, [])))
        tables.append(table[year.between(*years) & ~wrong].assign(city=city))
    return pd.concat(tables, ignore_index=True)


def row(name: str, table: pd.DataFrame) -> dict[str, object]:
    """One line: average short after costs, and how often and how badly it goes wrong."""
    after = table["short"] - COST
    return {
        "group": name,
        **summary(after, table["date"].astype(str)),
        "median_pct": 100 * after.median(),
        "wins_pct": 100 * (after > 0).mean(),
        "worst_pct": 100 * after.min(),
    }


def verdict(main: dict[str, object]) -> str:
    """The rule of the docstring."""
    return "HOLDS UP" if main["mean_pct"] > 0 and main["p_value"] < 0.05 else "DOES NOT HOLD UP"


def groups(years: tuple[int, int]) -> pd.DataFrame:
    """The main number first, then the details."""
    europe = all_crashes(LARGE + SMALL, years)
    middle = (years[0] + years[1]) // 2
    first_half = europe["date"].dt.year <= middle
    rows = [
        row("nine European exchanges", europe),
        row("five large ones", europe[europe["city"].isin(LARGE)]),
        row("four small ones", europe[europe["city"].isin(SMALL)]),
        row(f"{years[0]} to {middle}", europe[first_half]),
        row(f"{middle + 1} to {years[1]}", europe[~first_half]),
        row("crashes above 18%", europe[europe["fall"] <= -BIG_CRASH]),
        *[row(city, table) for city, table in europe.groupby("city") if len(table) >= 10],
        row("six exchanges outside Europe", all_crashes(OUTSIDE, years)),
    ]
    return pd.DataFrame(rows)


def report() -> str:
    """The check with its verdict, then the years the idea came from."""
    check = groups(CHECK_YEARS)
    return "\n".join(
        [
            "# Short a European share on the day after its crash",
            "",
            "Rules: `src/cac40_mood/trading/crash_day.py`, committed before 2017 to 2026 were",
            "looked at. Simulated, percent per euro traded, from the opening to the close of the",
            "day after a crash of at least 12%, after 0.30% costs.",
            "",
            "## The check: 2017 to 2026",
            "",
            f"**{verdict(check.iloc[0].to_dict())}** (first line)",
            "",
            markdown_table(check),
            "",
            "## Where the idea was found: 2001 to 2016",
            "",
            markdown_table(groups(STUDY_YEARS)),
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="also 2017 to 2026")
    if parser.parse_args().check:
        text = report()
        REPORT_PATH.write_text(text)
        print(text)
    else:
        print(markdown_table(groups(STUDY_YEARS)))


if __name__ == "__main__":
    main()
