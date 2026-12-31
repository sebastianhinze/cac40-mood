"""Can a model tell which moves of a half-day turn back, and which stay?

    uv run python -m cac40_mood.trading.half_days_model
    uv run python -m cac40_mood.trading.half_days_model --final   (once, only after Sebastian's OK)

The simple rule trades the five biggest fallers and risers of every half-day. A big move with a
real reason should stay, and a big move that only came from a few orders in an empty market should
turn back. The model gets five things that are known in the evening of the half-day. Each one is
compared with the average of the 40 shares that take part, and moves are divided by the share's
usual daily swing:
- gap: the move from the last close to the opening. News often arrives overnight;
- day: the move from the opening to the close;
- week: the move over the five sessions before;
- gap x busy and day x busy: the same two moves, times how busily the share was traded (log of its
  money traded against usual). Busy trading should mean that there is a real reason.
It is a plain linear regression of the next session (opening to close) on these five numbers.

Rules, committed before the first fit:
- half-days of all 22 exchanges. Training years are 2000 to 2016. The years 2017 to 2026 stay
  closed for the model until the one final test. Paris keeps its own closed period on top;
- within the training years every year is predicted by a model that was fitted on the others;
- one correction after the first fit: London 2003 to 2006 and Frankfurt 2000 to 2003 are left out,
  because Yahoo's opening prices of those years cannot be right (`half_days_checks.py`). The first
  fit without this correction is in the git history (commit of report 22);
- the trade: buy every share whose predicted next session beats the average by more than the costs
  of 0.20%, and short every share that is predicted to trail by more than that. This limit follows
  from the costs and is not tuned. Every position gets the same amount;
- main number of the final test: the average result per position after costs, with positions on the
  same date counted as related. The model is WORTH IT if that is above zero with p below 0.05 and
  above the simple rule's result for the same half-days.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from cac40_mood.config import PROJECT_ROOT
from cac40_mood.data.prices import load_raw_prices
from cac40_mood.trading import half_days_world, quiet_days
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.half_days import (
    COST,
    HALF_DAYS_DIR,
    MARKETS,
    MAX_MOVE,
    USUAL_DAYS,
    december_half_days,
    money_traded,
    moves_of_most_traded,
    real_sessions,
    wide,
)
from cac40_mood.trading.half_days_checks import WRONG_OPENINGS
from cac40_mood.trading.screen import summary

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "22_half_days_model.md"
FINAL_PATH: Path = PROJECT_ROOT / "reports" / "23_half_days_model_final.md"
FEATURES: list[str] = ["gap", "day", "week", "gap x busy", "day x busy"]
FIRST_FINAL_YEAR: int = 2017
FIRST_CITIES: tuple[str, ...] = ("Paris", *MARKETS)
MAX_SWINGS: float = 5.0  # a move of more than five usual days counts as five
PER_SIDE: int = 5


def long(table: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.Series:
    """One row per date and share instead of one column per share."""
    rows = table.loc[dates].rename_axis("date").reset_index()
    return rows.melt(id_vars="date", var_name="symbol").set_index(["date", "symbol"])["value"]


def cases(shares: pd.DataFrame, half: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per share that takes part in a half-day: what is known, and what came next."""
    closes, opens = wide(shares, "close"), wide(shares, "open")
    moves, money = closes.pct_change(fill_method=None), money_traded(shares)
    usual_money = money.rolling(USUAL_DAYS, min_periods=USUAL_DAYS // 2).median().shift(1)
    later = (closes / opens - 1).shift(-1).clip(-MAX_MOVE, MAX_MOVE)
    repeated = np.isclose(opens.shift(-1), closes, rtol=1e-6)
    table = pd.DataFrame(
        {
            "move": long(moves_of_most_traded(shares), half),
            "gap": long(opens / closes.shift(1) - 1, half),
            "day": long(closes / opens - 1, half),
            "week": long(closes.shift(1) / closes.shift(6) - 1, half) / np.sqrt(5),
            "busy": long(np.log((money / usual_money).where(money > 0)), half),
            "swing": long(moves.rolling(USUAL_DAYS, min_periods=30).std().shift(1), half),
            "later": long(later.where(~repeated), half),
        }
    ).dropna()
    table = table[table["swing"] > 0]
    by_date = table.groupby(level="date")
    known = table[["gap", "day", "week", "busy"]] - by_date[
        ["gap", "day", "week", "busy"]
    ].transform("mean")
    for column in ("gap", "day", "week"):
        known[column] = (known[column] / table["swing"]).clip(-MAX_SWINGS, MAX_SWINGS)
    known["gap x busy"] = known["gap"] * known["busy"]
    known["day x busy"] = known["day"] * known["busy"]
    target = (table["later"] - by_date["later"].transform("mean")) / table["swing"]
    return known[FEATURES].assign(
        target=target.clip(-MAX_SWINGS, MAX_SWINGS),
        swing=table["swing"],
        move=table["move"],
        later=table["later"],
    )


def paris_shares() -> pd.DataFrame:
    """Paris without its closed period, in the columns of the other exchanges."""
    recent = load_raw_prices(quiet_days.PRICES_2026_DIR)
    recent = quiet_days.with_adjusted_opens(recent[recent["date"] >= "2026-01-01"])
    both = pd.concat([quiet_days.load_past(), recent])
    return both.assign(
        traded_close=both["close"], open=both["adj_open"], close=both["adj_close"]
    ).rename(columns={"firm_id": "symbol"})


def all_cases() -> pd.DataFrame:
    """All 22 exchanges, with the city as a column."""
    years, tables = range(2000, 2027), {}
    paris = paris_shares()
    calendars = {"Paris": (paris, december_half_days(years))}
    for city, market in MARKETS.items():
        shares = real_sessions(pd.read_parquet(HALF_DAYS_DIR / f"{city}.parquet"))
        calendars[city] = (shares, market.half_days(years))
    for city, exchange in half_days_world.EXCHANGES.items():
        calendars[city] = (half_days_world.load(city), exchange.short_days(years))
    for city, (shares, kinds) in calendars.items():
        dates = pd.DatetimeIndex(np.concatenate([*kinds.values()])).unique()
        half = dates.intersection(pd.DatetimeIndex(shares["date"].unique())).sort_values()
        half = half[~half.year.isin(WRONG_OPENINGS.get(city, []))]
        tables[city] = cases(shares, half)
    return pd.concat(tables, names=["city"]).reset_index()


def fit(table: pd.DataFrame) -> sm.regression.linear_model.RegressionResultsWrapper:
    """Least squares without a constant, because everything is compared with the average."""
    dates = pd.factorize(table["date"])[0]
    return sm.OLS(table["target"], table[FEATURES]).fit(
        cov_type="cluster", cov_kwds={"groups": dates}
    )


def predict(coefficients: pd.Series, table: pd.DataFrame) -> pd.Series:
    """How much better than the average the next session should be, as a return."""
    return table[FEATURES] @ coefficients * table["swing"]


def predicted_by_other_years(table: pd.DataFrame) -> pd.Series:
    """Every year is predicted by a model that has not seen it."""
    parts = []
    for year in sorted(table["date"].dt.year.unique()):
        this_year = table["date"].dt.year == year
        parts.append(predict(fit(table[~this_year]).params, table[this_year]))
    return pd.concat(parts).reindex(table.index)


def simple_rule(table: pd.DataFrame) -> pd.Series:
    """+1 for the five biggest fallers of the half-day, -1 for the five biggest risers."""
    ranks = table.groupby(["city", "date"])["move"].rank()
    number = table.groupby(["city", "date"])["move"].transform("size")
    return (ranks <= PER_SIDE).astype(int) - (ranks > number - PER_SIDE).astype(int)


def positions(table: pd.DataFrame, side: pd.Series) -> pd.DataFrame:
    """The result of every position after costs, in the session after the half-day."""
    taken = table[side != 0]
    return taken.assign(result=side[side != 0] * taken["later"] - COST / 100)


def compare(table: pd.DataFrame) -> pd.DataFrame:
    """The model against the simple rule, on the same half-days. Needs a `predicted` column."""
    limit = COST / 100
    model = (table["predicted"] > limit).astype(int) - (table["predicted"] < -limit).astype(int)
    rules = {"simple rule": simple_rule(table), "model": model}
    groups = {
        "all exchanges": table["city"].notna(),
        "first five cities": table["city"].isin(FIRST_CITIES),
        "the other seventeen": ~table["city"].isin(FIRST_CITIES),
    }
    rows = []
    for group, inside in groups.items():
        for rule, side in rules.items():
            taken = positions(table[inside], side[inside])
            result = summary(taken["result"], taken["date"].astype(str))
            dates = taken["date"].nunique()
            rows.append({"half-days": group, "rule": rule, "dates": dates, **result})
    return pd.DataFrame(rows)


def coefficient_table(table: pd.DataFrame) -> pd.DataFrame:
    """What the model learned. Negative means that this part of the move turns back."""
    result = fit(table)
    return pd.DataFrame(
        {
            "part of the move": FEATURES,
            "coefficient": result.params.to_numpy(),
            "p_value": result.pvalues.to_numpy(),
        }
    )


def report(title: str, note: str, coefficients: pd.DataFrame, comparison: pd.DataFrame) -> str:
    return "\n\n".join(
        [
            f"# {title}",
            note,
            "## What the model learned",
            markdown_table(coefficients),
            "## Result per position after costs, in percent",
            markdown_table(comparison),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="the one final test on 2017 to 2026")
    final = parser.parse_args().final
    table = all_cases()
    training = table[table["date"].dt.year < FIRST_FINAL_YEAR]
    learned = coefficient_table(training)
    if final:
        unseen = table[table["date"].dt.year >= FIRST_FINAL_YEAR]
        unseen = unseen.assign(predicted=predict(fit(training).params, unseen))
        note = "The one final test: fitted on 2000 to 2016, tested on 2017 to 2026."
        text = report("The half-day model on unseen years", note, learned, compare(unseen))
        FINAL_PATH.write_text(text + "\n")
    else:
        training = training.assign(predicted=predicted_by_other_years(training))
        note = (
            "Training years 2000 to 2016 only. Every year is predicted by a model that was fitted\n"
            "on the other years. Rules: `src/cac40_mood/trading/half_days_model.py`."
        )
        text = report(
            "Can a model tell which half-day moves turn back?", note, learned, compare(training)
        )
        REPORT_PATH.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
