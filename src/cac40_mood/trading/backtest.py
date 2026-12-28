"""Would buying at the first price available AFTER an announcement have made money?

    uv run python -m cac40_mood.trading.backtest

The event study (phase 3) measures the whole day-0 return: previous close to close. Nobody who
reads the announcement can earn all of that. For news published while the exchange is closed,
the first possible purchase is the next opening price, so the day splits into two parts:

    previous close -> open    the jump. It is over before we can buy.
    open -> close             what is left for someone who reads the news and buys at the open.

Rules, written down before any result was seen (DECISIONS #72):
- only documents published while the market is closed, and at least 10 minutes before the
  opening. Documents published during trading hours need minute prices (see watch.py);
- one trade per firm and session; the scores of its documents are averaged with the model's
  confidence as weight. Documents that arrive after the opening are not used, because the
  buyer could not have read them;
- signal: tone >= 0.3. Buy at the open, sell at the close of the same session;
- the average return of all 36 firms over the same hours is subtracted, so that a rising
  market is not mistaken for skill;
- costs: 10 basis points (0.10%) per side. Shares held overnight also pay the French financial
  transaction tax of 0.40% on the purchase; a same-day round trip does not;
- train and validation periods only. The test period was used once, in phase 6.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cac40_mood.config import PROJECT_ROOT
from cac40_mood.dashboard_data import BUNDLE_DIR
from cac40_mood.data.build import PRICES_PATH
from cac40_mood.data.prices import INDEX_ID
from cac40_mood.data.universe import load_universe, main_analysis_firms
from cac40_mood.events.study import mean_car_by_group

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "09_trading_backtest.md"

ALLOWED_PERIODS: tuple[str, ...] = ("train", "validation")
LAST_USABLE_TIME: pd.Timedelta = pd.Timedelta(hours=8, minutes=50)
SIGNAL_THRESHOLD: float = 0.3
COST_PER_SIDE: float = 0.0010
FRENCH_TRANSACTION_TAX: float = 0.0040
HOLD_DAYS: int = 5
COSTS_SHOWN: tuple[float, ...] = (0.0, 0.0005, 0.0010, 0.0020)


def events_known_at_open(
    announcements: pd.DataFrame, evening_before_only: bool = False
) -> pd.DataFrame:
    """One row per firm and session, using only documents a buyer could read before the open.

    `evening_before_only` also drops documents published on the morning of the session. The
    official feed shows those only after the opening (reports/09_feed_lag.md), so this is the
    variant that a buyer who relies on the feed could really have traded.
    """
    documents = announcements[announcements["period"].isin(ALLOWED_PERIODS)].copy()
    published = pd.to_datetime(documents["published_paris"])
    on_session_day = published.dt.normalize() == documents["event_session"]
    too_late = on_session_day & (published - published.dt.normalize() > LAST_USABLE_TIME)
    unusable = on_session_day if evening_before_only else too_late
    documents = documents[~documents["intraday"] & ~unusable]
    rows = []
    for (firm_id, session), group in documents.groupby(["firm_id", "event_session"]):
        weights = group["confidence"].fillna(0.0).clip(lower=1e-6)
        rows.append(
            {
                "firm_id": firm_id,
                "event_session": session,
                "period": group["period"].iloc[0],
                "tone": np.average(group["tone"], weights=weights),
                "surprise": np.average(group["surprise"], weights=weights),
            }
        )
    return pd.DataFrame(rows)


def daily_parts(prices: pd.DataFrame) -> pd.DataFrame:
    """Per firm and day: the jump, the open-to-close return and the open-to-day-5 return.

    `adj_open` is the open on the same dividend-adjusted scale as `adj_close`, so a dividend
    paid overnight does not look like a loss. Each part also gets an `_excess` version: minus
    the average of all firms that day.
    """
    table = prices[prices["firm_id"] != INDEX_ID].sort_values(["firm_id", "date"]).copy()
    adj_open = table["open"] * table["adj_close"] / table["close"]
    by_firm = table.groupby("firm_id")["adj_close"]
    table["jump"] = adj_open / by_firm.shift(1) - 1
    table["day_trade"] = table["adj_close"] / adj_open - 1
    table["hold_5"] = by_firm.shift(-HOLD_DAYS) / adj_open - 1
    parts = ["jump", "day_trade", "hold_5"]
    for part in parts:
        table[f"{part}_excess"] = table[part] - table.groupby("date")[part].transform("mean")
    columns = ["firm_id", "date", *parts, *[f"{part}_excess" for part in parts]]
    return table[columns]


def round_trip_cost(per_side: float, pays_tax: pd.Series | bool = False) -> pd.Series | float:
    """Buying and selling once, plus the transaction tax where it applies."""
    return 2 * per_side + FRENCH_TRANSACTION_TAX * pays_tax


def select_signal(events: pd.DataFrame, signal: str) -> pd.DataFrame:
    """The events a rule would buy. Only `positive tone` is the main rule."""
    rules = {
        "positive tone (main rule)": events["tone"] >= SIGNAL_THRESHOLD,
        "positive surprise": events["surprise"] >= SIGNAL_THRESHOLD,
        "negative tone": events["tone"] <= -SIGNAL_THRESHOLD,
        "every announcement": pd.Series(True, index=events.index),
    }
    return events[rules[signal]]


SIGNALS: tuple[str, ...] = (
    "positive tone (main rule)",
    "positive surprise",
    "negative tone",
    "every announcement",
)


def mean_with_error(trades: pd.DataFrame, column: str) -> dict[str, float]:
    """Average of one return column; standard error clustered by session date."""
    if trades[column].notna().sum() == 0:
        return {"trades": 0, "mean_pct": np.nan, "ci_low_pct": np.nan, "ci_high_pct": np.nan}
    row = mean_car_by_group(trades.assign(_all="all"), "_all", column).iloc[0]
    return {
        "trades": int(row["events"]),
        "mean_pct": 100 * row["mean"],
        "ci_low_pct": 100 * (row["mean"] - 1.96 * row["std_error"]),
        "ci_high_pct": 100 * (row["mean"] + 1.96 * row["std_error"]),
        "t": row["t"],
    }


def results(trades: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The report's tables. `trades` has one row per event with its return parts."""
    parts, costs = [], []
    for signal in SIGNALS:
        chosen = select_signal(trades, signal)
        for part, label in (
            ("jump_excess", "previous close to open (missed)"),
            ("day_trade_excess", "open to close (tradable)"),
            ("hold_5_excess", "open to close 5 days later (tradable)"),
        ):
            parts.append({"signal": signal, "part": label, **mean_with_error(chosen, part)})
    main = select_signal(trades, SIGNALS[0])
    for per_side in COSTS_SHOWN:
        day = main.assign(net=main["day_trade_excess"] - round_trip_cost(per_side))
        hold = main.assign(net=main["hold_5_excess"] - round_trip_cost(per_side, main["pays_tax"]))
        # What the account would have shown: no market average subtracted.
        raw = main.assign(net=main["day_trade"] - round_trip_cost(per_side))
        for rule, table in (
            ("buy open, sell close", day),
            ("same, without subtracting the market", raw),
            ("buy open, sell 5 days later", hold),
        ):
            costs.append(
                {
                    "rule": rule,
                    "cost_per_side_pct": 100 * per_side,
                    **mean_with_error(table, "net"),
                }
            )
    by_period = [
        {"period": period, **mean_with_error(group, "day_trade_excess")}
        for period, group in main.groupby("period")
    ]
    return {
        "parts": pd.DataFrame(parts),
        "costs": pd.DataFrame(costs).sort_values(["rule", "cost_per_side_pct"]),
        "by_period": pd.DataFrame(by_period),
    }


def build_trades(
    announcements: pd.DataFrame, prices: pd.DataFrame, evening_before_only: bool = False
) -> pd.DataFrame:
    """Join events with their return parts; firms outside the main analysis are left out."""
    universe = load_universe()
    firms = main_analysis_firms(universe)
    parts = daily_parts(prices[prices["firm_id"].isin(firms)])
    trades = events_known_at_open(announcements, evening_before_only).merge(
        parts, left_on=["firm_id", "event_session"], right_on=["firm_id", "date"], how="inner"
    )
    # The tax covers companies with their head office in France: FR ISINs in our universe.
    is_french = universe.set_index("firm_id")["isin"].str.startswith("FR")
    return trades.assign(pays_tax=trades["firm_id"].map(is_french).astype(bool))


def markdown_table(table: pd.DataFrame) -> str:
    """A plain Markdown table with 3 decimals."""
    header = "| " + " | ".join(table.columns) + " |"
    rule = "|" + "---|" * len(table.columns)
    lines = [
        "| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |"
        for row in table.itertuples(index=False)
    ]
    return "\n".join([header, rule, *lines])


def write_report(
    tables: dict[str, pd.DataFrame],
    evening_tables: dict[str, pd.DataFrame],
    path: Path = REPORT_PATH,
) -> None:
    path.write_text(
        "# Trading backtest: buying after the announcement (train and validation)\n\n"
        "Simulated trades on daily prices. Rules were fixed before the run (DECISIONS #72).\n"
        "Returns are in percent, minus the 36-firm average over the same hours unless stated.\n"
        "Intervals are 95%, clustered by date. Optimistic on purpose: it assumes that every\n"
        "announcement was seen and scored before the open and filled at the opening price.\n\n"
        "## Where the return happens (before costs)\n\n"
        + markdown_table(tables["parts"])
        + "\n\n## Main rule after costs\n\nThe 5-day rule also pays the 0.40% French tax.\n\n"
        + markdown_table(tables["costs"])
        + "\n\n## Main rule by period, open to close, before costs\n\n"
        + markdown_table(tables["by_period"])
        + "\n\n## Only news from the evening before (added after seeing the tables above)\n\n"
        "The official feed shows morning announcements only after the opening\n"
        "(`reports/09_feed_lag.md`). This repeats the first table without them. Exploratory.\n\n"
        + markdown_table(evening_tables["parts"])
        + "\n"
    )


def main() -> None:
    announcements = pd.read_parquet(BUNDLE_DIR / "announcements.parquet")
    prices = pd.read_parquet(PRICES_PATH)
    write_report(
        results(build_trades(announcements, prices)),
        results(build_trades(announcements, prices, evening_before_only=True)),
    )
    print(REPORT_PATH.read_text())


if __name__ == "__main__":
    main()
