"""First screen of four trading ideas that use this project as a base.

    uv run python -m cac40_mood.trading.screen

Phase 9 showed that good news cannot be bought in time: the jump is over at the open. So none of
these ideas needs to be first to the news. The rules below were committed before any result was
seen. Each idea gets ONE main number; the four p-values are Holm-adjusted.

1. No-news reversal. A stock moves far from the other firms (3 times its usual daily distance)
   but the filings feed shows nothing for that session or the one before. Trade AGAINST the move:
   enter at the next open, leave at the close of the 5th session after the move. Published
   finding: moves without news tend to reverse, moves with news tend to go on (Savor 2012).
2. Results-day premium. Buy every firm at the close before its results, whatever they will say,
   and sell at the close of the results session. Dates are announced weeks ahead by the firms.
   Published finding: Barber et al. 2013 (monthly windows).
3. Overnight only. Hold the market from close to open and stay out during the day. Main number:
   what this earns more than simply holding, after costs.
4. Calmer when volatile. Hold less of the index after a volatile month and more after a calm one.
   Main number: yearly return beyond what the average exposure to the index explains (alpha).

Costs: shares 0.10% per side, plus 0.40% tax on French shares bought and kept overnight. Index
futures 0.01% per side, no such tax.
Nothing after the end of validation (June 2024) is loaded: the test period stays closed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

from cac40_mood.config import PROJECT_ROOT, RAW_DIR
from cac40_mood.dashboard_data import BUNDLE_DIR
from cac40_mood.data.filings import feed_is_observed
from cac40_mood.data.prices import INDEX_ID, load_raw_prices
from cac40_mood.splits import TRAIN_START, drop_test_period
from cac40_mood.trading.backtest import NOT_TAXED, markdown_table, round_trip_cost
from cac40_mood.vol.realized import parkinson_variance

LONG_PRICES_DIR: Path = RAW_DIR / "prices_long"
REPORT_PATH: Path = PROJECT_ROOT / "reports" / "10_idea_screen.md"

STOCK_COST_PER_SIDE: float = 0.0010
FUTURES_COST_PER_SIDE: float = 0.0001
SHOCK_SIZE: float = 3.0
USUAL_MOVE_DAYS: int = 60
REVERSAL_DAYS: int = 5
NEW_RESULTS_AFTER_DAYS: int = 40
RESULTS_TOPICS: tuple[str, ...] = ("results", "sales_update")
MONTH: int = 22
MAX_EXPOSURE: float = 1.5
SAMPLE_START: pd.Timestamp = pd.Timestamp(TRAIN_START)


def summary(returns: pd.Series, clusters: pd.Series) -> dict[str, float]:
    """Mean in percent; trades in the same cluster (week or day) count as related."""
    kept = returns.notna()
    y, groups = returns[kept], pd.factorize(clusters[kept])[0]
    fit = sm.OLS(y.to_numpy(), np.ones(len(y))).fit(cov_type="cluster", cov_kwds={"groups": groups})
    return row_from(fit.params[0], fit.bse[0], len(y))


def row_from(mean: float, error: float, count: int) -> dict[str, float]:
    """The columns every table shares."""
    return {
        "n": count,
        "mean_pct": 100 * mean,
        "ci_low_pct": 100 * (mean - 1.96 * error),
        "ci_high_pct": 100 * (mean + 1.96 * error),
        "p_value": 2 * norm.sf(abs(mean / error)),
    }


def on_index_sessions(prices: pd.DataFrame) -> pd.DataFrame:
    """Keep only days on which the index traded. Yahoo also lists shares on some holidays."""
    sessions = prices.loc[prices["firm_id"] == INDEX_ID, "date"]
    return prices[prices["date"].isin(sessions)]


def firm_days(prices: pd.DataFrame) -> pd.DataFrame:
    """Per firm and session: returns, the distance to the other firms, and the reversal trade.

    `usual_move` ends the day BEFORE the session, so the shock itself cannot widen it.
    `after` is what a buyer at the next open earns until the close 5 sessions after the move.
    """
    table = prices[prices["firm_id"] != INDEX_ID].sort_values(["firm_id", "date"]).copy()
    table["adj_open"] = table["open"] * table["adj_close"] / table["close"]
    by_firm = table.groupby("firm_id")
    table["day"] = table["adj_close"] / by_firm["adj_close"].shift(1) - 1
    table["night"] = table["adj_open"] / by_firm["adj_close"].shift(1) - 1
    table["session"] = table["adj_close"] / table["adj_open"] - 1
    table["after"] = by_firm["adj_close"].shift(-REVERSAL_DAYS) / by_firm["adj_open"].shift(-1) - 1
    for column in ("day", "after"):
        average = table.groupby("date")[column].transform("mean")
        table[f"{column}_excess"] = table[column] - average
    table["usual_move"] = table.groupby("firm_id")["day_excess"].transform(
        lambda moves: moves.rolling(USUAL_MOVE_DAYS).std().shift(1)
    )
    return table


def add_news_flag(days: pd.DataFrame, announcements: pd.DataFrame) -> pd.DataFrame:
    """`has_news`: a filing counts for this session or the previous one. Never a later one."""
    keys = announcements[["firm_id", "event_session"]].drop_duplicates()
    keys = keys.rename(columns={"event_session": "date"}).assign(filed=True)
    merged = days.merge(keys, on=["firm_id", "date"], how="left")
    merged["filed"] = merged["filed"].notna()
    before = merged.groupby("firm_id")["filed"].shift(1, fill_value=False)
    return merged.assign(has_news=merged["filed"] | before)


def reversal_trades(days: pd.DataFrame) -> pd.DataFrame:
    """Every shock with the gross and net return of trading against it."""
    observed = days[(days["date"] >= SAMPLE_START) & feed_is_observed(days["date"])]
    shocks = observed[observed["day_excess"].abs() >= SHOCK_SIZE * observed["usual_move"]].copy()
    direction = -np.sign(shocks["day_excess"])
    shocks["gross"] = direction * shocks["after_excess"]
    taxed = (direction > 0) & ~shocks["firm_id"].isin(NOT_TAXED)
    shocks["net"] = shocks["gross"] - round_trip_cost(STOCK_COST_PER_SIDE, taxed)
    shocks["week"] = shocks["date"].dt.to_period("W").astype(str)
    return shocks


def results_sessions(announcements: pd.DataFrame) -> pd.DataFrame:
    """First results or sales filing after at least 40 days without one, per firm.

    Later filings of the same season (the full report, a correction) are not the event.
    """
    chosen = announcements[announcements["topic"].isin(RESULTS_TOPICS)]
    sessions = chosen[["firm_id", "event_session"]].drop_duplicates()
    sessions = sessions.sort_values(["firm_id", "event_session"])
    gap = sessions.groupby("firm_id")["event_session"].diff().dt.days
    first = sessions[gap.isna() | (gap >= NEW_RESULTS_AFTER_DAYS)]
    return first.rename(columns={"event_session": "date"})


def results_trades(days: pd.DataFrame, announcements: pd.DataFrame) -> pd.DataFrame:
    """Return of holding each firm over its results session, minus the other firms."""
    trades = results_sessions(announcements).merge(days, on=["firm_id", "date"])
    taxed = ~trades["firm_id"].isin(NOT_TAXED)
    return trades.assign(
        gross=trades["day_excess"],
        net=trades["day_excess"] - round_trip_cost(STOCK_COST_PER_SIDE, taxed),
        net_no_tax=trades["day_excess"] - round_trip_cost(STOCK_COST_PER_SIDE),
    )


def night_and_day(days: pd.DataFrame) -> pd.DataFrame:
    """Equal-weighted market: night, trading day, and night-only minus simply holding.

    Single-stock opens are used because the index's own opening value is computed from old prices.
    """
    market = days.groupby("date")[["night", "session"]].mean().reset_index()
    market["better_than_holding"] = -market["session"] - round_trip_cost(FUTURES_COST_PER_SIDE)
    return market


def managed_index(index_prices: pd.DataFrame) -> pd.DataFrame:
    """Daily index return, and the return with exposure set by last month's volatility.

    Exposure = usual volatility so far / volatility of the last 22 sessions, at most 1.5. Both
    are known at the previous close, and it changes only every 22 sessions to save costs.
    """
    table = index_prices.sort_values("date").reset_index(drop=True)
    variance = parkinson_variance(table["high"], table["low"])
    recent = np.sqrt(variance.rolling(MONTH).mean())
    usual = np.sqrt(variance.expanding(12 * MONTH).mean())
    wanted = (usual / recent).clip(upper=MAX_EXPOSURE)
    rebalance = pd.Series(table.index % MONTH == 0, index=table.index)
    exposure = wanted.where(rebalance).ffill().shift(1)
    cost = exposure.diff().abs() * FUTURES_COST_PER_SIDE
    table["market"] = table["close"].pct_change()
    table["managed"] = exposure * table["market"] - cost
    return table[["date", "market", "managed"]].dropna()


def yearly_alpha(managed: pd.DataFrame) -> dict[str, float]:
    """Return per year that the average exposure does not explain (Newey-West errors)."""
    fit = sm.OLS(managed["managed"], sm.add_constant(managed["market"])).fit(
        cov_type="HAC", cov_kwds={"maxlags": MONTH}
    )
    return row_from(252 * fit.params["const"], 252 * fit.bse["const"], len(managed))


def holm(p_values: list[float]) -> list[float]:
    """Holm adjustment: smallest p-value times 4, next times 3, and so on, never decreasing."""
    order = np.argsort(p_values)
    adjusted, highest = [0.0] * len(p_values), 0.0
    for rank, position in enumerate(order):
        highest = max(highest, min(1.0, (len(p_values) - rank) * p_values[position]))
        adjusted[position] = highest
    return adjusted


def main() -> None:
    prices = on_index_sessions(drop_test_period(load_raw_prices(LONG_PRICES_DIR), "date"))
    news = pd.read_parquet(BUNDLE_DIR / "announcements.parquet")
    news = drop_test_period(news, "event_session")
    days = add_news_flag(firm_days(prices), news)

    shocks = reversal_trades(days)
    quiet, noisy = shocks[~shocks["has_news"]], shocks[shocks["has_news"]]
    observed_news = news[feed_is_observed(news["event_session"])]
    results = results_trades(days, observed_news)
    market = night_and_day(days)
    recent = market[market["date"] >= SAMPLE_START]
    older = market[market["date"] < SAMPLE_START]
    managed = managed_index(prices[prices["firm_id"] == INDEX_ID])
    new = managed[managed["date"] >= SAMPLE_START]
    old = managed[managed["date"] < SAMPLE_START]

    main_rows = pd.DataFrame(
        [
            {"idea": "1 no-news reversal, per trade", **summary(quiet["net"], quiet["week"])},
            {
                "idea": "2 results-day premium, per trade",
                **summary(results["net"], results["date"]),
            },
            {
                "idea": "3 overnight only vs holding, per day",
                **summary(recent["better_than_holding"], recent["date"]),
            },
            {"idea": "4 calmer when volatile, alpha per year", **yearly_alpha(managed)},
        ]
    )
    main_rows["holm_p"] = holm(main_rows["p_value"].tolist())
    up, down = quiet[quiet["day_excess"] > 0], quiet[quiet["day_excess"] < 0]
    details = pd.DataFrame(
        [
            {"what": "1 before costs", **summary(quiet["gross"], quiet["week"])},
            {"what": "1 before costs, after a rise", **summary(up["gross"], up["week"])},
            {"what": "1 before costs, after a fall", **summary(down["gross"], down["week"])},
            {"what": "1 before costs, moves WITH news", **summary(noisy["gross"], noisy["week"])},
            {"what": "2 before costs", **summary(results["gross"], results["date"])},
            {"what": "2 costs but no tax", **summary(results["net_no_tax"], results["date"])},
            {"what": "3 night, before costs", **summary(recent["night"], recent["date"])},
            {"what": "3 trading day, before costs", **summary(recent["session"], recent["date"])},
            {"what": "3 night, 2000 to 2018", **summary(older["night"], older["date"])},
            {"what": "3 trading day, 2000 to 2018", **summary(older["session"], older["date"])},
            {"what": "4 alpha, to 2018", **yearly_alpha(old)},
            {"what": "4 alpha, 2019 to mid-2024", **yearly_alpha(new)},
        ]
    )
    sharpe = managed[["market", "managed"]].mean() / managed[["market", "managed"]].std()
    text = "\n\n".join(
        [
            "# First screen of four trading ideas (data to June 2024)",
            "Rules: `src/cac40_mood/trading/screen.py`, committed before the first run. Simulated\n"
            "on daily Yahoo prices. Intervals are 95%. The test period was not used.",
            "## One main number per idea, after costs",
            markdown_table(main_rows),
            "## Details (exploratory, no adjustment for many looks)",
            markdown_table(details),
            f"Idea 4, return per unit of risk (yearly Sharpe ratio, no interest): index "
            f"{sharpe['market'] * 252**0.5:.2f}, managed {sharpe['managed'] * 252**0.5:.2f}.",
        ]
    )
    REPORT_PATH.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
