"""Could the half-day result be a mistake or luck? Six looks at it.

    uv run python -m cac40_mood.trading.half_days_checks

`half_days.py` found the same pattern on all four exchanges. Good news needs a harder look than
bad news. These questions were written down AFTER that result was known, but before their own
answers were. All of them are reported:
1. Real openings: Yahoo sometimes repeats the last close as the next opening price. Nobody could
   have traded at such a price. Is the result still there without those shares?
2. Is it the early closing? The last FULL day before a holiday also has little news and people on
   their way out. If the same trade works there, it is about holidays and not about half-days.
3. Do both sides earn, the fallers that are bought and the risers that are sold short?
4. Do other choices than 5 shares per side out of the 40 most traded give the same picture?
5. All exchanges together, with Paris, where the idea came from. Half-days on the same date count
   as related. This is also split into early and late years, because patterns fade once known.
Added later the same day, after the model of `half_days_model.py` had stumbled over it:
6. Wrong openings: Yahoo's opening prices for London from 2003 to 2006, and for Frankfurt from 2000
   to 2003, cannot be right. On normal days of those years, buying what had opened low the day
   before and shorting what had opened high would have made about 1% a day, and nothing in all
   other years. Is London's result still there without them?
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cac40_mood.config import PROJECT_ROOT, RAW_DIR
from cac40_mood.data.prices import load_raw_prices
from cac40_mood.trading import half_days, quiet_days
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.half_days import MARKETS, MAX_MOVE, moves_of_most_traded, wide
from cac40_mood.trading.screen import summary

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "19_half_days_checks.md"
WRONG_OPENINGS: dict[str, range] = {"London": range(2003, 2007), "Frankfurt": range(2000, 2004)}


def next_day(
    shares: pd.DataFrame, pool: int = 40, basket: int = 5, real_openings: bool = False
) -> pd.DataFrame:
    """Next session, open to close: the fallers, the risers, and all shares that took part."""
    closes, opens = wide(shares, "close"), wide(shares, "open")
    moves = moves_of_most_traded(shares, pool)
    ranks = moves.rank(axis=1)
    later = (closes / opens - 1).shift(-1).clip(-MAX_MOVE, MAX_MOVE)
    if real_openings:
        later = later.where(~np.isclose(opens.shift(-1), closes, rtol=1e-6))
    risers = ranks.gt(ranks.max(axis=1) - basket, axis=0)
    table = pd.DataFrame(
        {
            "fallers": later.where(ranks <= basket).mean(axis=1),
            "risers": later.where(risers).mean(axis=1),
            "all": later.where(moves.notna()).mean(axis=1),
        }
    )
    return table.assign(trade=(table["fallers"] - table["risers"]) / 2)


def last_full_days(sessions: pd.DatetimeIndex, half: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The last session before a weekday on which the exchange stays closed, unless a half-day."""
    days = sessions.to_numpy().astype("datetime64[D]")
    closed_weekdays = np.busday_count(days[:-1] + 1, days[1:])
    return sessions[:-1][closed_weekdays > 0].difference(half)


def row(exchange: str, look: str, earned: pd.Series) -> dict[str, object]:
    """One line of a table. Cases on the same date count as related."""
    kept = earned.dropna()
    result = summary(kept, pd.Series(kept.index.astype(str), index=kept.index))
    return {"exchange": exchange, "look": look, **result, "wins_pct": 100 * (kept > 0).mean()}


def exchange_rows(name: str, shares: pd.DataFrame, half: pd.DatetimeIndex) -> list[dict]:
    """Questions 1 to 4 and 6 for one exchange."""
    usual = next_day(shares)
    on_half_days = usual.loc[half]
    eves = last_full_days(usual.index, half)
    others = [(3, 40), (10, 40), (5, 20)]
    corrected = []
    if name in WRONG_OPENINGS:
        wrong = WRONG_OPENINGS[name]
        right = on_half_days.loc[~on_half_days.index.year.isin(wrong), "trade"]
        corrected.append(row(name, f"without {wrong[0]} to {wrong[-1]}", right))
    return [
        *corrected,
        row(name, "as tested", on_half_days["trade"]),
        row(name, "real openings only", next_day(shares, real_openings=True).loc[half, "trade"]),
        row(name, "last FULL day before a holiday", usual.loc[eves, "trade"]),
        row(name, "fallers against all", on_half_days["fallers"] - on_half_days["all"]),
        row(name, "all against risers", on_half_days["all"] - on_half_days["risers"]),
        *[
            row(
                name,
                f"{basket} per side out of {pool}",
                next_day(shares, pool, basket).loc[half, "trade"],
            )
            for basket, pool in others
        ],
    ]


def paris() -> pd.Series:
    """24 and 31 December in Paris, without the closed period July 2024 to December 2025."""
    recent = quiet_days.with_adjusted_opens(load_raw_prices(RAW_DIR / "prices_2026"))
    tables = [
        quiet_days.trades(quiet_days.wide(part, "adj_close"), quiet_days.wide(part, "adj_open"))
        for part in (quiet_days.load_past(), recent[recent["date"] >= "2026-01-01"])
    ]
    earned = pd.concat(tables)["next day, open to close"]
    december = half_days.december_half_days(range(2000, 2027))
    return earned[earned.index.isin(pd.DatetimeIndex(np.concatenate([*december.values()])))]


def main() -> None:
    rows, earned = [], {"Paris": paris().dropna()}
    for name, market in MARKETS.items():
        raw = pd.read_parquet(half_days.HALF_DAYS_DIR / f"{name}.parquet")
        shares = half_days.real_sessions(raw)
        kinds = market.half_days(range(2000, 2027))
        dates = pd.DatetimeIndex(np.concatenate([*kinds.values()]))
        half = dates.intersection(pd.DatetimeIndex(shares["date"].unique())).sort_values()
        rows += exchange_rows(name, shares, half)
        earned[name] = next_day(shares).loc[half, "trade"].dropna()
    pooled = pd.concat(earned)
    pooled.index = pooled.index.droplevel(0)
    without_paris = pd.concat([earned[name] for name in MARKETS])
    together = [
        row("Paris", "where the idea came from", earned["Paris"]),
        row("all five", "all half-days", pooled),
        row("all five", "2000 to 2012", pooled[pooled.index.year <= 2012]),
        row("all five", "2013 to 2026", pooled[pooled.index.year >= 2013]),
        row("the four new ones", "2013 to 2026", without_paris[without_paris.index.year >= 2013]),
    ]
    by_year = pooled.groupby(pooled.index.year).mean()
    text = "\n\n".join(
        [
            "# Could the half-day result be a mistake or luck?",
            "Follow-up looks at `reports/18_half_days.md`, written down after that result was\n"
            "known: `src/cac40_mood/trading/half_days_checks.py`. Buy the half-day's five biggest\n"
            "fallers and short its five biggest risers at the next open, close both that evening.\n"
            "In percent per euro traded, before costs.",
            "## All exchanges together",
            markdown_table(pd.DataFrame(together)),
            f"The average of the year's half-days was above zero in {(by_year > 0).sum()} of "
            f"{len(by_year)} years.",
            "## One exchange at a time",
            markdown_table(pd.DataFrame(rows)),
        ]
    )
    REPORT_PATH.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
