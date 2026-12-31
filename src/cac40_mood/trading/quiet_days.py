"""Does Thin ice also work on other quiet days?

    uv run python -m cac40_mood.trading.quiet_days

Thin ice (`wild_ideas.py`): on 24 and 31 December few people trade, and the day's biggest moves
turned back the next day in 24 of 26 cases. That is one or two chances a year. If quiet trading is
the reason, other quiet days should show the same. They can be read from a calendar:
- French holidays on which the Paris exchange is open: 8 May, Ascension Day, Whit Monday, 14 July,
  15 August, 1 and 11 November;
- days on which New York is closed by its yearly calendar, such as Thanksgiving.

Rules, committed before the first run. I had only seen that "every other day" together earns next
to nothing (+0.02%), not the quiet days among them:
- the trade: at the close of a quiet day, buy its five biggest fallers and short its five biggest
  risers among the CAC 40 firms (`wild_ideas.py`, firms that left the index included);
- two main numbers, each per euro traded: (1) in at that close and out at the next close, (2) in at
  the next open and out at its close, which is easier to do. Holm-adjusted for two looks;
- costs: 0.40% for (1), which holds shares overnight, and 0.20% for (2);
- WORTH A TRIAL if at least one of them has an adjusted p-value below 0.05 and earns something
  after costs, otherwise NOT WORTH A TRIAL;
- 24 and 31 December are left out, they were tested before. July 2024 to December 2025 stays
  closed. 2026 was never looked at for this idea, so it is shown on its own, whatever it says;
- the other tables are details: each kind of quiet day, early and late years, and all days sorted
  by how much was really traded.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pandas as pd
from dateutil.easter import easter
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

from cac40_mood.config import PROJECT_ROOT, RAW_DIR
from cac40_mood.data.prices import INDEX_ID, load_raw_prices
from cac40_mood.multiple_tests import holm
from cac40_mood.splits import drop_test_period
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.results_day import LEFT_PRICES_DIR
from cac40_mood.trading.screen import LONG_PRICES_DIR, on_index_sessions, summary
from cac40_mood.trading.wild_ideas import buy_low_sell_high

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "17_quiet_days.md"
PRICES_2026_DIR: Path = RAW_DIR / "prices_2026"
USUAL_DAYS: int = 60
WAYS: dict[str, float] = {"in at the close, out at the next": 0.40, "next day, open to close": 0.20}


class NewYork(AbstractHolidayCalendar):
    """The yearly holidays of the New York exchange. Sudden closures are no quiet days."""

    rules: ClassVar[list[Holiday]] = [
        Holiday("New Year", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
    ]


def french_holidays(years: range) -> pd.DatetimeIndex:
    """French public holidays on which the Paris exchange stays open."""
    days = []
    for year in years:
        days += [
            pd.Timestamp(year, month, day)
            for month, day in ((5, 8), (7, 14), (8, 15), (11, 1), (11, 11))
        ]
        # Ascension Day and Whit Monday.
        days += [pd.Timestamp(easter(year)) + pd.Timedelta(days=wait) for wait in (39, 50)]
    return pd.DatetimeIndex(days)


def quiet_days(sessions: pd.DatetimeIndex) -> dict[str, pd.DatetimeIndex]:
    """The quiet days among the sessions of the Paris exchange, by kind."""
    years = range(sessions[0].year, sessions[-1].year + 1)
    french = sessions.intersection(french_holidays(years))
    new_york = sessions.intersection(NewYork().holidays(sessions[0], sessions[-1]))
    tested_before = sessions[(sessions.month == 12) & sessions.day.isin([24, 31])]
    return {
        "French holiday": french.difference(tested_before),
        "New York closed": new_york.difference(tested_before),
        "all quiet days": french.union(new_york).difference(tested_before),
    }


def trades(closes: pd.DataFrame, opens: pd.DataFrame) -> pd.DataFrame:
    """What the trade earned after every session, one column per way of trading, before costs."""
    moves = closes.pct_change(fill_method=None)
    later = (moves.shift(-1), (closes / opens - 1).shift(-1))
    return pd.DataFrame(
        {
            way: buy_low_sell_high(moves, result, buy_low=True)
            for way, result in zip(WAYS, later, strict=True)
        }
    )


def row(name: str, earned: pd.Series, cost: float) -> dict[str, object]:
    """One line of a table. Every day stands alone, because each trade lasts one day."""
    kept = earned.dropna()
    result = summary(kept, pd.Series(kept.index.astype(str), index=kept.index))
    return {
        "days": name,
        "way": earned.name,
        **result,
        "wins_pct": 100 * (kept > 0).mean(),
        "after_costs_pct": result["mean_pct"] - cost,
    }


def table_for(groups: dict[str, pd.DatetimeIndex], earned: pd.DataFrame) -> pd.DataFrame:
    """Both ways of trading for every group of days."""
    return pd.DataFrame(
        [
            row(name, earned.loc[days, way], cost)
            for name, days in groups.items()
            for way, cost in WAYS.items()
        ]
    )


def verdict(main: pd.DataFrame) -> str:
    """The rule from the top of this file."""
    good = (main["holm_p_value"] < 0.05) & (main["after_costs_pct"] > 0)
    return "WORTH A TRIAL" if good.any() else "NOT WORTH A TRIAL"


def by_real_trading(euros: pd.Series) -> dict[str, pd.DatetimeIndex]:
    """All days in five groups, from the quietest to the busiest against the 60 days before."""
    against_usual = euros / euros.rolling(USUAL_DAYS).median().shift(1)
    names = ["quietest fifth", "second", "third", "fourth", "busiest fifth"]
    fifth = pd.qcut(against_usual.dropna(), 5, labels=names)
    return {name: fifth.index[fifth == name] for name in names}


def wide(shares: pd.DataFrame, column: str) -> pd.DataFrame:
    """One row per session, one column per firm."""
    return shares.pivot_table(index="date", columns="firm_id", values=column)


def with_adjusted_opens(shares: pd.DataFrame) -> pd.DataFrame:
    """Opening prices adjusted for dividends like the closes, and the money traded."""
    factor = shares["adj_close"] / shares["close"]
    return shares.assign(adj_open=shares["open"] * factor, euros=shares["close"] * shares["volume"])


def load_past() -> pd.DataFrame:
    """2000 to June 2024, on days the index traded, with the firms that left the index."""
    long = on_index_sessions(drop_test_period(load_raw_prices(LONG_PRICES_DIR), "date"))
    left = drop_test_period(load_raw_prices(LEFT_PRICES_DIR), "date")
    left = left[left["date"].isin(long["date"])]
    return with_adjusted_opens(pd.concat([long[long["firm_id"] != INDEX_ID], left]))


def main() -> None:
    past = load_past()
    earned = trades(wide(past, "adj_close"), wide(past, "adj_open"))
    groups = quiet_days(earned.index)
    main_table = table_for({"all quiet days": groups["all quiet days"]}, earned)
    main_table["holm_p_value"] = holm(main_table["p_value"].tolist())
    quiet = groups.pop("all quiet days")
    details = groups | {
        "quiet, 2000 to 2012": quiet[quiet.year <= 2012],
        "quiet, 2013 to June 2024": quiet[quiet.year >= 2013],
        "all other days": earned.index.difference(quiet),
    }
    traded = by_real_trading(wide(past, "euros").sum(axis=1))
    recent = with_adjusted_opens(load_raw_prices(PRICES_2026_DIR))
    earned_2026 = trades(wide(recent, "adj_close"), wide(recent, "adj_open"))
    quiet_2026 = quiet_days(earned_2026.index)["all quiet days"]
    quiet_2026 = quiet_2026[quiet_2026.year == 2026]
    text = "\n\n".join(
        [
            "# Thin ice on other quiet days",
            "Rules: `src/cac40_mood/trading/quiet_days.py`, committed before the first run.\n"
            "Simulated, in percent per euro traded. Buy the quiet day's five biggest fallers and\n"
            "short its five biggest risers.",
            f"## {verdict(main_table)}",
            markdown_table(main_table),
            "## Details, 2000 to June 2024",
            markdown_table(table_for(details, earned)),
            "## All days by how much was really traded",
            "Money traded in all firms against the middle of the 60 sessions before.",
            markdown_table(table_for(traded, earned)),
            f"## The {len(quiet_2026)} quiet days of 2026",
            "Not seen before for this idea.",
            markdown_table(table_for({"quiet days of 2026": quiet_2026}, earned_2026)),
        ]
    )
    REPORT_PATH.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
