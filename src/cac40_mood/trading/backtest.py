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
  transaction tax of 0.40% on the purchase; a same-day round trip does not (docs/DATA_SOURCES.md
  section 13);
- train and validation periods only. The test period was used once, in phase 6.

The main number is the average net return of this rule. Everything else is exploratory.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from cac40_mood.analysis_documents import load_documents
from cac40_mood.config import PROJECT_ROOT, RAW_DIR
from cac40_mood.dashboard_data import BUNDLE_DIR
from cac40_mood.data.build import PRICES_PATH
from cac40_mood.data.filings import feed_is_observed
from cac40_mood.data.prices import INDEX_ID
from cac40_mood.data.universe import load_universe, main_analysis_firms
from cac40_mood.events.study import mean_car_by_group
from cac40_mood.multiple_tests import benjamini_hochberg
from cac40_mood.scoring.revenue import TABLE_PATH

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "09_trading_backtest.md"
SNAPSHOT_PATH: Path = RAW_DIR / "prices" / "snapshot.json"

ALLOWED_PERIODS: tuple[str, ...] = ("train", "validation")
LAST_USABLE_TIME: pd.Timedelta = pd.Timedelta(hours=8, minutes=50)
SIGNAL_THRESHOLD: float = 0.3
COST_PER_SIDE: float = 0.0010
FRENCH_TRANSACTION_TAX: float = 0.0040
# Head office outside France, so buying them is not taxed. All other firms of our universe are on
# the tax office's list of 1 December 2026. An ISIN is no guide: Eurofins has a French one.
NOT_TAXED: frozenset[str] = frozenset({"ENX", "ERF", "STMPA"})
HOLD_DAYS: int = 5
COSTS_SHOWN: tuple[float, ...] = (0.0, 0.0005, 0.0010, 0.0020)

# The 154 documents that only the local tables can identify are all older than this
# (docs/LIMITATIONS.md, item 11).
SIZE_PROBLEM_ENDS: pd.Timestamp = pd.Timestamp("2022-01-01")


def project_documents(announcements: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """The project's one document set (DECISIONS #28, #53), as far as this machine can apply it.

    With the local pipeline tables the set is exact. A fresh clone has only the public bundle.
    There, documents inside the spring-2020 feed hole can be left out, but not the 154 documents
    from 2019-2021 whose firm size was read from a later filing: the bundle does not mark them.
    The returned sentence tells the reader of the report which of the two happened.
    """
    tuning = announcements[announcements["period"].isin(ALLOWED_PERIODS)]
    if TABLE_PATH.exists():
        allowed, _ = load_documents()
        kept = tuning[tuning["doc_id"].isin(allowed["doc_id"])]
        return kept, f"{len(kept)} documents, exactly the project's analysis set (DECISIONS #53)."
    kept = tuning[feed_is_observed(pd.to_datetime(tuning["published_paris"]))]
    return kept, (
        f"{len(kept)} documents from the public bundle, without the {len(tuning) - len(kept)} "
        "inside the spring-2020\nfeed hole (DECISIONS #28). Still included: 154 documents from "
        "2019-2021 that\nDECISIONS #53 also leaves out. The bundle does not mark them, so an exact "
        'run needs the\nlocal tables. The row "2022 to mid-2024" contains none of them.'
    )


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


def add_p_values(table: pd.DataFrame) -> pd.DataFrame:
    """Two-sided p-values, plus the Benjamini-Hochberg version across the table's rows."""
    p_values = 2 * norm.sf(table["t"].abs())
    return table.assign(p_value=p_values, bh_p_value=benjamini_hochberg(p_values.tolist()))


def main_number(trades: pd.DataFrame) -> pd.DataFrame:
    """The one number fixed before the run: average net return of the main rule."""
    main = select_signal(trades, SIGNALS[0])
    net = main["day_trade_excess"] - round_trip_cost(COST_PER_SIDE)
    row = mean_with_error(main.assign(net=net), "net")
    return pd.DataFrame([{**row, "p_value": 2 * norm.sf(abs(row["t"]))}])


def results(trades: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The exploratory tables. `trades` has one row per event with its return parts."""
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
    samples = {
        "train": main[main["period"] == "train"],
        "validation": main[main["period"] == "validation"],
        "2022 to mid-2024": main[main["event_session"] >= SIZE_PROBLEM_ENDS],
    }
    by_period = [
        {"period": label, **mean_with_error(sample, "day_trade_excess")}
        for label, sample in samples.items()
    ]
    return {
        "parts": add_p_values(pd.DataFrame(parts)),
        "costs": pd.DataFrame(costs).sort_values(["rule", "cost_per_side_pct"]),
        "by_period": pd.DataFrame(by_period),
    }


def build_trades(
    announcements: pd.DataFrame, prices: pd.DataFrame, evening_before_only: bool = False
) -> pd.DataFrame:
    """Join events with their return parts; firms outside the main analysis are left out."""
    firms = main_analysis_firms(load_universe())
    parts = daily_parts(prices[prices["firm_id"].isin(firms)])
    trades = events_known_at_open(announcements, evening_before_only).merge(
        parts, left_on=["firm_id", "event_session"], right_on=["firm_id", "date"], how="inner"
    )
    return trades.assign(pays_tax=~trades["firm_id"].isin(NOT_TAXED))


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
    trades: pd.DataFrame,
    evening_trades: pd.DataFrame,
    documents_note: str,
    price_snapshot: str,
    path: Path = REPORT_PATH,
) -> None:
    """Write the Markdown report: the main number first, then everything exploratory."""
    tables = results(trades)
    sections = [
        "# Trading backtest: buying after the announcement (train and validation)",
        f"Simulated trades on daily prices (Yahoo Finance, snapshot {price_snapshot}).\n"
        "The rules were fixed before the first run (DECISIONS #72). Returns are in percent, minus\n"
        "the average of the 36 firms over the same hours unless stated. Intervals are 95%,\n"
        "clustered by date.",
        documents_note,
        "## Main number (fixed before the run)",
        "Buy at the open after news with tone of 0.3 or more, sell at the close, pay 0.10% per\n"
        "side.",
        markdown_table(main_number(trades)),
        "Everything below is exploratory.",
        "## Where the return happens, before costs",
        "`bh_p_value` is the Benjamini-Hochberg adjustment across the rows of the table.",
        markdown_table(tables["parts"]),
        "## Main rule with other costs and holding periods",
        "The 5-day rule also pays the French transaction tax: 0.40%, today's rate, in every year.",
        markdown_table(tables["costs"]),
        "## Main rule by period, open to close, before costs",
        markdown_table(tables["by_period"]),
        "## Only news from the evening before (added after seeing the tables above)",
        "The official feed shows morning announcements only after the opening\n"
        "(`reports/09_feed_lag.md`). This repeats the second table without them.",
        markdown_table(results(evening_trades)["parts"]),
        "## What to keep in mind",
        "- **Too optimistic:** every announcement counts as seen, scored and bought at the\n"
        "  opening price.\n"
        "- **Hindsight:** the language model may know what happened after a filing\n"
        "  (LIMITATIONS #10). That would flatter the results.\n"
        "- **Survivorship:** only today's CAC 40 members, without Airbus, ArcelorMittal,\n"
        "  Stellantis and URW (LIMITATIONS #1-#3). That flatters the rows that do not subtract\n"
        "  the market.\n"
        "- **Not covered:** announcements made during trading hours.",
    ]
    path.write_text("\n\n".join(sections) + "\n")


def main() -> None:
    announcements = pd.read_parquet(BUNDLE_DIR / "announcements.parquet")
    documents, documents_note = project_documents(announcements)
    prices = pd.read_parquet(PRICES_PATH)
    snapshot = json.loads(SNAPSHOT_PATH.read_text())["snapshot_utc"][:10]
    write_report(
        build_trades(documents, prices),
        build_trades(documents, prices, evening_before_only=True),
        documents_note,
        snapshot,
    )
    print(REPORT_PATH.read_text())


if __name__ == "__main__":
    main()
