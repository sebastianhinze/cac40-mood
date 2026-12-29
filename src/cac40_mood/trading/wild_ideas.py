"""Speed dating with wild trading ideas: one quick number for each.

    uv run python -m cac40_mood.trading.wild_ideas

This is a filter for deciding what to look at next, NOT evidence that an idea makes money. The
rules were committed before the first run, every idea is reported, and with this many looks one or
two will look good by pure luck. That is why the table shows a Benjamini-Hochberg p-value.

Each function returns one row per trade: `gross` (return before costs, positive = the idea was
right) and `group` (trades in the same group are not independent). Costs are listed in IDEAS.
Nothing from the test period (July 2024 to December 2025) is used. The one idea that needs hourly
prices uses 2026, because Yahoo keeps hourly prices for two years only.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from cac40_mood.config import PROJECT_ROOT, RAW_DIR
from cac40_mood.dashboard_data import BUNDLE_DIR
from cac40_mood.data.filings import feed_is_observed
from cac40_mood.data.prices import INDEX_ID, load_raw_prices
from cac40_mood.data.sessions import trading_sessions
from cac40_mood.multiple_tests import benjamini_hochberg
from cac40_mood.splits import drop_test_period
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.results_day import LEFT_PRICES_DIR, old_filings, trades_from
from cac40_mood.trading.screen import (
    LONG_PRICES_DIR,
    RESULTS_TOPICS,
    SAMPLE_START,
    add_news_flag,
    firm_days,
    on_index_sessions,
    summary,
)

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "10_wild_ideas.md"
DIOR_DIR: Path = RAW_DIR / "prices_parent"
HOURLY_INDEX: Path = RAW_DIR / "hourly" / "FCHI.csv"

BASKET: int = 5
NEW_MOON: pd.Timestamp = pd.Timestamp("2000-01-06 18:14")
LUNAR_MONTH_DAYS: float = 29.530588853

# Matches the French men's team lost at a World Cup or European Championship, 2000 to June 2024.
FRANCE_LOST: tuple[str, ...] = (
    "2002-05-31", "2002-06-11", "2004-06-25", "2006-07-09", "2008-06-13", "2008-06-17",
    "2010-06-17", "2010-06-22", "2012-06-19", "2012-06-23", "2014-07-04", "2016-07-10",
    "2021-06-28", "2022-11-30", "2022-12-18",
)  # fmt: skip
CHINESE_NEW_YEAR: tuple[str, ...] = (
    "2001-01-24", "2002-02-12", "2003-02-01", "2004-01-22", "2005-02-09", "2006-01-29",
    "2007-02-18", "2008-02-07", "2009-01-26", "2010-02-14", "2011-02-03", "2012-01-23",
    "2013-02-10", "2014-01-31", "2015-02-19", "2016-02-08", "2017-01-28", "2018-02-16",
    "2019-02-05", "2020-01-25", "2021-02-12", "2022-02-01", "2023-01-22", "2024-02-10",
)  # fmt: skip
LUXURY: tuple[str, ...] = ("MC", "RMS", "KER")
SIBLINGS: tuple[tuple[str, ...], ...] = (
    ("MC", "RMS", "KER", "OR", "EL"),
    ("BNP", "GLE", "ACA", "CS"),
    ("DG", "EN", "FGR", "SGO"),
    ("RNO", "ML"),
    ("HO", "SAF"),
    ("TTE", "ENGI", "VIE"),
    ("BN", "CA", "RI"),
    ("CAP", "DSY", "STMPA", "PUB"),
    ("SU", "LR"),
)
# Yahoo rescales old prices after a split, so their old round numbers are lost.
SPLIT_SINCE_2019: frozenset[str] = frozenset({"AI", "DSY", "ERF", "ML"})
BOAST: str = (
    r"record|historique|excellent|exceptionnel|remarquable|outstanding|strong"
    r"|tr[èe]s (?:bon|solide|forte)|forte (?:croissance|progression|hausse)"
)


class Data(NamedTuple):
    """Everything the ideas read."""

    days: pd.DataFrame  # one row per firm and session (screen.firm_days plus a news flag)
    wide: pd.DataFrame  # closing prices, one column per firm, including firms that left the index
    index: pd.Series  # CAC 40 closing level
    news: pd.DataFrame
    opens: pd.DataFrame  # opening prices, same shape as `wide`


def as_trades(gross: pd.Series, group: pd.Series | None = None) -> pd.DataFrame:
    """Common output. Without a group, every trade stands alone."""
    groups = gross.index.astype(str) if group is None else group
    table = pd.DataFrame({"gross": gross.to_numpy(), "group": np.asarray(groups, dtype=str)})
    return table.dropna()


def buy_low_sell_high(scores: pd.DataFrame, later: pd.DataFrame, buy_low: bool) -> pd.Series:
    """Per date: average return of the 5 lowest minus the 5 highest scores, per euro traded."""
    ranks = scores.rank(axis=1)
    low = later.where(ranks <= BASKET).mean(axis=1)
    high = later.where(ranks.gt(ranks.max(axis=1) - BASKET, axis=0)).mean(axis=1)
    return (low - high) / 2 if buy_low else (high - low) / 2


def december_dustbin(data: Data) -> pd.DataFrame:
    """Buy the year's 5 worst shares at the last close of the year, sell 10 sessions later."""
    wide = data.wide
    last = wide.groupby(wide.index.year).tail(1)
    last = last[last.index.month == 12]
    year_return = last / last.shift(1) - 1
    later = (wide.shift(-10) / wide - 1).loc[last.index]
    losers = later.where(year_return.rank(axis=1) <= BASKET).mean(axis=1)
    return as_trades((losers - later.mean(axis=1)).where(year_return.notna().any(axis=1)))


def turn_of_month(data: Data) -> pd.DataFrame:
    """Hold the index for the last session of a month and the first three of the next."""
    returns = data.index.pct_change().dropna()
    month = returns.index.to_period("M")
    from_start = returns.groupby(month).cumcount()
    from_end = returns.groupby(month).cumcount(ascending=False)
    inside = (from_start < 3) | (from_end == 0)
    # The last session of a month belongs to the window of the month that follows.
    window = pd.Series(month, index=returns.index).where(from_end != 0, month + 1)
    usual = returns[~inside].mean()
    totals = (returns[inside] - usual).groupby(window[inside]).agg(["sum", "size"])
    return as_trades(totals.loc[totals["size"] == 4, "sum"])


def thin_ice(data: Data) -> pd.DataFrame:
    """24 and 31 December are short, sleepy sessions. Bet that their moves are undone next day."""
    moves = data.wide.pct_change(fill_method=None)
    holiday = (moves.index.month == 12) & moves.index.day.isin([24, 31])
    return as_trades(buy_low_sell_high(moves, moves.shift(-1), buy_low=True)[holiday])


def full_moon(data: Data) -> pd.DataFrame:
    """Hold the index in the week around each new moon, bet against it around each full moon."""
    returns = data.index.pct_change().dropna()
    age = (returns.index + pd.Timedelta(hours=12) - NEW_MOON) / pd.Timedelta(days=1)
    month_number = np.floor(age / LUNAR_MONTH_DAYS + 0.25)  # a month runs from first quarter back
    phase = age - month_number * LUNAR_MONTH_DAYS  # 0 = new moon, about 14.8 = full moon
    new = returns.where(np.abs(phase) <= 3, 0.0)
    full = returns.where(np.abs(phase - LUNAR_MONTH_DAYS / 2) <= 3, 0.0)
    return as_trades((new - full).groupby(month_number).sum())


def football_hangover(data: Data) -> pd.DataFrame:
    """Bet against the index on the first session after France loses a tournament match."""
    returns = data.index.pct_change()
    after = [returns[returns.index > pd.Timestamp(day)].iloc[0] for day in FRANCE_LOST]
    return as_trades(-pd.Series(after, index=FRANCE_LOST))


def lunar_luxury(data: Data) -> pd.DataFrame:
    """Hold LVMH, Hermes and Kering for the 15 sessions before Chinese New Year."""
    gain = data.wide / data.wide.shift(15) - 1
    excess = gain[list(LUXURY)].mean(axis=1) - gain.mean(axis=1)
    before = [excess[excess.index < pd.Timestamp(day)].iloc[-1] for day in CHINESE_NEW_YEAR]
    return as_trades(pd.Series(before, index=CHINESE_NEW_YEAR))


def round_level(price: pd.Series) -> pd.Series:
    """Nearest round price: whole euros below 50, steps of 5 above, steps of 50 above 500."""
    step = pd.Series(np.select([price < 50, price < 500], [1.0, 5.0], 50.0), index=price.index)
    return (price / step).round() * step


def magnet_friday(data: Data) -> pd.DataFrame:
    """Options expire on the third Friday. Bet that shares drift to the nearest round price."""
    days = data.days
    third_friday = (days["date"].dt.day_of_week == 4) & days["date"].dt.day.between(15, 21)
    distance = round_level(days["open"]) / days["open"] - 1
    near = distance.abs().between(0.003, 0.015)
    usable = (days["date"] >= SAMPLE_START) & ~days["firm_id"].isin(SPLIT_SINCE_2019)
    chosen = days[third_friday & near & usable]
    return as_trades(np.sign(distance[chosen.index]) * chosen["session_excess"], chosen["date"])


def dior_against_lvmh(data: Data) -> pd.DataFrame:
    """Christian Dior SE owns little besides LVMH shares. Bet that an unusual price gap closes."""
    dior = load_raw_prices(DIOR_DIR).set_index("date")["adj_close"]
    pair = pd.DataFrame({"dior": dior, "lvmh": data.wide["MC"]}).dropna()
    pair = pair[(pair.index >= "2018-01-01") & (pair.index <= data.wide.index.max())]
    gap = np.log(pair["dior"] / pair["lvmh"])
    unusual = (gap - gap.rolling(60).mean()) / gap.rolling(60).std()
    gains, day = {}, 60
    while day + 11 < len(pair):
        if abs(unusual.iloc[day]) < 2:
            day += 1
            continue
        # Enter one session after the signal, leave 10 sessions later, then look again.
        change = gap.iloc[day + 11] - gap.iloc[day + 1]
        gains[pair.index[day]] = -np.sign(unusual.iloc[day]) * change / 2
        day += 11
    return as_trades(pd.Series(gains))


def gap_without_news(data: Data) -> pd.DataFrame:
    """A share opens 2% away from the others and nothing was filed. Bet that the gap fades."""
    days = data.days
    chosen = days[
        (days["date"] >= SAMPLE_START)
        & feed_is_observed(days["date"])
        & (days["night_excess"].abs() >= 0.02)
        & ~days["news_at_open"]
    ]
    return as_trades(-np.sign(chosen["night_excess"]) * chosen["session_excess"], chosen["date"])


def happy_against_grumpy(data: Data) -> pd.DataFrame:
    """Each week: buy the 5 firms in the best mood (phase 5 filter), bet against the 5 worst."""
    mood = drop_test_period(pd.read_parquet(BUNDLE_DIR / "mood.parquet"), "date")
    mood = mood[feed_is_observed(mood["date"])]
    table = mood.pivot_table(index="date", columns="firm_id", values="mood_total")
    prices = data.wide.reindex(columns=table.columns)
    # The mood of day t is known at its close; the trade starts one session later.
    later = (prices.shift(-6) / prices.shift(-1) - 1).reindex(table.index)
    spread = buy_low_sell_high(table, later, buy_low=False)
    return as_trades(spread.groupby(spread.index.to_period("W")).tail(1))


def boasting(data: Data) -> pd.DataFrame:
    """The title brags ("record", "excellent"). Bet against the share for the next 5 sessions."""
    brags = data.news[data.news["title"].str.lower().str.contains(BOAST, na=False)]
    events = brags[["firm_id", "event_session"]].drop_duplicates()
    trades = events.merge(
        data.days, left_on=["firm_id", "event_session"], right_on=["firm_id", "date"]
    )
    return as_trades(-trades["after_excess"], trades["date"])


def friday_night_dump(data: Data) -> pd.DataFrame:
    """News hidden between Friday's close and Monday. Bet against the share for a week."""
    published = pd.to_datetime(data.news["published_paris"])
    after_close = published - published.dt.normalize() >= pd.Timedelta(hours=17, minutes=30)
    weekend = (published.dt.day_of_week == 4) & after_close | (published.dt.day_of_week >= 5)
    hidden = weekend & ~data.news["topic"].isin(RESULTS_TOPICS)
    events = data.news.loc[hidden, ["firm_id", "event_session"]].drop_duplicates()
    days = data.days.assign(from_open=data.days.groupby("firm_id")["after_excess"].shift(1))
    trades = events.merge(days, left_on=["firm_id", "event_session"], right_on=["firm_id", "date"])
    return as_trades(-trades["from_open"], trades["date"])


def late_homework(data: Data) -> pd.DataFrame:
    """Results come 5+ days later than last year: bet against. 5+ days earlier: buy."""
    sessions = trading_sessions(data.index.rename("close").reset_index().assign(firm_id=INDEX_ID))
    parts = []
    for filings in (old_filings(sessions), data.news):
        trades = trades_from(filings, data.days).sort_values(["firm_id", "date"])
        for _, firm in trades.groupby("firm_id"):
            for row in firm.itertuples():
                gaps = (row.date - firm["date"]).dt.days - 364
                last_year = gaps[gaps.abs() <= 35]
                if len(last_year) and abs(shift := last_year.loc[last_year.abs().idxmin()]) >= 5:
                    parts.append({"gross": -np.sign(shift) * row.gross, "date": row.date})
    table = pd.DataFrame(parts)
    return as_trades(table["gross"], table["date"])


def first_hour_last_half_hour(data: Data) -> pd.DataFrame:
    """The index's move until 10:00 sets the direction for a trade from 17:00 to the close."""
    bars = pd.read_csv(HOURLY_INDEX, index_col=0)
    bars.index = pd.to_datetime(bars.index, utc=True).tz_convert("Europe/Paris")
    bars = bars.assign(day=bars.index.date, hour=bars.index.hour)
    price = bars.pivot_table(index="day", columns="hour", values="Close", aggfunc="last")
    morning = price[9] / price[17].shift(1) - 1
    return as_trades(np.sign(morning) * (price[17] / price[16] - 1))


def ripple(data: Data) -> pd.DataFrame:
    """One firm's news moves its opening price by 3%. Trade its quiet siblings the same way."""
    days = data.days
    big_gap = days["filed_before_open"] & (days["night_excess"].abs() >= 0.03)
    leaders = days[(days["date"] >= SAMPLE_START) & big_gap]
    quiet = days[~days["filed_before_open"]].pivot_table(
        index="date", columns="firm_id", values="session_excess"
    )
    rows = []
    for leader in leaders.itertuples():
        family = next((group for group in SIBLINGS if leader.firm_id in group), ())
        others = [firm for firm in family if firm != leader.firm_id]
        if others and leader.date in quiet.index:
            follow = quiet.loc[leader.date].reindex(others).mean()
            rows.append({"gross": np.sign(leader.night_excess) * follow, "date": leader.date})
    table = pd.DataFrame(rows)
    return as_trades(table["gross"], table["date"])


# Name, function, cost of one round trip in percent of the money traded.
# 0.20 = a day trade or a short sale in shares; 0.60 = shares kept overnight (0.40 tax);
# 0.40 = half bought, half sold short, overnight; 0.02 = index futures.
IDEAS: tuple[tuple[str, Callable[[Data], pd.DataFrame], float], ...] = (
    ("December dustbin", december_dustbin, 0.60),
    ("Turn of the month", turn_of_month, 0.02),
    ("Thin ice (24 and 31 December)", thin_ice, 0.40),
    ("Full moon", full_moon, 0.04),
    ("Football hangover", football_hangover, 0.02),
    ("Luxury before Chinese New Year", lunar_luxury, 0.60),
    ("Magnet Friday", magnet_friday, 0.20),
    ("Dior against LVMH", dior_against_lvmh, 0.40),
    ("Gap without news", gap_without_news, 0.20),
    ("Happy against grumpy firms", happy_against_grumpy, 0.40),
    ("Boasting titles", boasting, 0.20),
    ("Friday-night dump", friday_night_dump, 0.20),
    ("Late homework", late_homework, 0.40),
    ("First hour, last half hour", first_hour_last_half_hour, 0.02),
    ("Ripple to the siblings", ripple, 0.20),
)


def election_thermometer(days: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Do the same shares react to French politics each time?

    24 April 2017: relief after the first round. 10 June 2024: shock after the snap election.
    If the ranking is stable, winners of the first day are losers of the second: a correlation
    near -1. Two days cannot give a p-value; this only says whether a "France risk" basket exists.
    """
    table = days.pivot_table(index="firm_id", columns="date", values="day_excess")
    both = table[[pd.Timestamp("2017-04-24"), pd.Timestamp("2024-06-10")]].dropna()
    both.columns = ["relief_2017", "shock_2024"]
    return both["relief_2017"].corr(both["shock_2024"], method="spearman"), both


def flag_news_at_open(days: pd.DataFrame, news: pd.DataFrame) -> pd.DataFrame:
    """What a trader can know at 09:00: filings since the last close, and those of yesterday.

    A filing published later in the same session is not counted, that would be hindsight.
    """
    before_open = add_news_flag(days, news[~news["intraday"]])["filed"].to_numpy()
    flagged = add_news_flag(days, news).assign(filed_before_open=before_open)
    yesterday = flagged.groupby("firm_id")["filed"].shift(1, fill_value=False)
    return flagged.assign(news_at_open=flagged["filed_before_open"] | yesterday)


def follow_up(data: Data) -> pd.DataFrame:
    """Extra looks at the two best rows. Chosen AFTER seeing the main table, so weaker evidence."""
    moves = data.wide.pct_change(fill_method=None)
    dates = moves.index
    eve = dates[(dates.month == 12) & (dates.day == 24)]
    year_end = dates[(dates.month == 12) & (dates.day == 31)]
    both = eve.union(year_end)
    to_next_close = buy_low_sell_high(moves, moves.shift(-1), buy_low=True)
    # Enter at the next open instead: the closing prices are then known, and there is no tax.
    next_session = (data.wide / data.opens - 1).shift(-1)
    day_trade = buy_low_sell_high(moves, next_session, buy_low=True)
    gain = data.wide / data.wide.shift(15) - 1
    luxury = gain[list(LUXURY)].mean(axis=1) - gain.mean(axis=1)
    looks = {
        "Thin ice: 24 December": to_next_close[eve],
        "Thin ice: 31 December": to_next_close[year_end],
        "Thin ice: every other day": to_next_close.drop(both),
        "Thin ice: enter at the next open, leave at its close": day_trade[both],
        "Same day trade after every other day": day_trade.drop(both),
        "Luxury: any 15 sessions": luxury.iloc[::15],
    }
    rows = []
    for name, gross in looks.items():
        kept = gross.dropna()
        row = summary(kept, pd.Series(kept.index.astype(str), index=kept.index))
        rows.append({"look": name, **row, "wins_pct": 100 * (kept > 0).mean()})
    return pd.DataFrame(rows)


def load_data() -> Data:
    """Prices to June 2024 and the public announcement table, test period removed."""
    prices = on_index_sessions(drop_test_period(load_raw_prices(LONG_PRICES_DIR), "date"))
    left = drop_test_period(load_raw_prices(LEFT_PRICES_DIR), "date")
    news = pd.read_parquet(BUNDLE_DIR / "announcements.parquet")
    news = drop_test_period(news, "event_session")
    days = firm_days(prices).sort_values(["firm_id", "date"]).reset_index(drop=True)
    for part in ("night", "session"):
        days[f"{part}_excess"] = days[part] - days.groupby("date")[part].transform("mean")
    days = flag_news_at_open(days, news)
    index = prices[prices["firm_id"] == INDEX_ID].set_index("date")["close"]
    shares = pd.concat([prices[prices["firm_id"] != INDEX_ID], left])
    wide = shares.pivot_table(index="date", columns="firm_id", values="adj_close")
    wide = wide[wide.index.isin(index.index)]
    shares = shares.assign(adj_open=shares["open"] * shares["adj_close"] / shares["close"])
    opens = shares.pivot_table(index="date", columns="firm_id", values="adj_open")
    observed_news = news[feed_is_observed(news["event_session"])]
    return Data(days, wide, index, observed_news, opens.reindex(wide.index))


def main() -> None:
    data = load_data()
    rows = []
    for name, idea, cost in IDEAS:
        trades = idea(data)
        row = summary(trades["gross"], trades["group"])
        wins = 100 * (trades["gross"] > 0).mean()
        rows.append({"idea": name, **row, "wins_pct": wins, "net_pct": row["mean_pct"] - cost})
    table = pd.DataFrame(rows)
    table["bh_p_value"] = benjamini_hochberg(table["p_value"].tolist())
    rank_correlation, reactions = election_thermometer(data.days)
    text = "\n\n".join(
        [
            "# Wild ideas: one quick number each",
            "Rules: `src/cac40_mood/trading/wild_ideas.py`, committed before the first run. A\n"
            "filter for what to look at next, not evidence of profit. `mean_pct` is the average\n"
            "trade in percent before costs (positive: the idea pointed the right way), `net_pct`\n"
            "the same after costs.",
            markdown_table(table),
            "## Extra looks, added after seeing the table above",
            markdown_table(follow_up(data)),
            "## Election thermometer",
            "Rank correlation between the shares' moves on 24 April 2017 (relief) and\n"
            f"10 June 2024 (shock): {rank_correlation:.2f}. A stable France-risk ranking would\n"
            "be near -1.",
            markdown_table(
                (100 * reactions).sort_values("shock_2024").reset_index().rename_axis(None)
            ),
        ]
    )
    REPORT_PATH.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
