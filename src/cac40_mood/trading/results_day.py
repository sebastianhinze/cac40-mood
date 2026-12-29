"""Second look at the results-day premium, on years nobody in this project has used.

    uv run python -m cac40_mood.trading.results_day

The first screen (screen.py) found that firms beat the other firms by about 0.5% on results
days, 2019 to mid-2024. A result picked out of four ideas needs a check on other data. The
filings feed also covers 2011 to mid-2018, before the project's sample.

Rules, committed before any return of the older years was computed:
- no language model: a filing is about results or sales if its TITLE says so (word list below).
  The same rule is applied to both samples, so they can be compared;
- the event is the first such filing after at least 40 days without one, as in screen.py;
- buy at the close before the results session, sell at that session's close, minus the average
  of all firms that day;
- main number of the check: the average for 2011 to mid-2018, before costs.

Bias to keep in mind: the firms are today's index members, and firms that kept delivering good
results are more likely to still be there. This is worse the further back we go.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from cac40_mood.config import PROJECT_ROOT, RAW_DIR
from cac40_mood.dashboard_data import BUNDLE_DIR
from cac40_mood.data.amf_api import read_raw_records
from cac40_mood.data.filings import build_filings, combine_sources, feed_is_observed, keep_documents
from cac40_mood.data.prices import INDEX_ID, load_raw_prices
from cac40_mood.data.sessions import trading_sessions
from cac40_mood.data.universe import all_isins, load_universe, main_analysis_firms
from cac40_mood.splits import VAL_END, drop_test_period
from cac40_mood.trading.backtest import NOT_TAXED, markdown_table, round_trip_cost
from cac40_mood.trading.screen import (
    LONG_PRICES_DIR,
    STOCK_COST_PER_SIDE,
    firm_days,
    on_index_sessions,
    results_sessions,
    summary,
)

OLD_FILINGS_DIR: Path = RAW_DIR / "amf_old_api"
LEFT_FILINGS_DIR: Path = RAW_DIR / "amf_left_api"
LEFT_PRICES_DIR: Path = RAW_DIR / "prices_left"
OLD_START: date = date(2011, 1, 1)
OLD_END: date = date(2018, 6, 30)
# Firms that were in the CAC 40 at some point since 2011, dropped out, and still trade. Adding
# them is the check on survivorship. Firms that were bought or delisted (EDF, Alcatel-Lucent,
# Natixis) have no Yahoo prices and are still missing.
LEFT_INDEX: dict[str, str] = {
    "FR0013506730": "VK",
    "FR0000120354": "VK",
    "FR0000121964": "LI",
    "FR0013176526": "FR",
    "FR0000130338": "FR",
    "FR0000121220": "SW",
    "FR0000051732": "ATO",
    "FR0011981968": "WLN",
    "FR0000127771": "VIV",
    "FR0010220475": "ALO",
    "FR0000051807": "TEP",
    "FR0010908533": "EDEN",
}
# The API alone has few filings between these dates; the project fills them from an archive.
THIN_FEED: tuple[str, str] = ("2018-07-01", "2020-06-30")
REPORT_PATH: Path = PROJECT_ROOT / "reports" / "10_results_day.md"

RESULTS_WORDS: str = (
    r"r[ée]sultat|results|chiffre d.affaires|revenue|\bsales\b|\bventes\b|earnings"
    r"|rapport financier semestriel|half.year|information financi[èe]re trimestrielle"
    r"|(?:premier|deuxi[èe]me|troisi[èe]me|quatri[èe]me|1er|2e|3e|4e) trimestre"
)
# "Résultat" is also the word for the outcome of a vote or an offer.
NOT_RESULTS_WORDS: str = r"vote|assembl[ée]e|offre|offer|general meeting|tender"


def about_results(titles: pd.Series) -> pd.Series:
    """True where the title announces results or sales figures."""
    text = titles.fillna("").str.lower()
    return text.str.contains(RESULTS_WORDS) & ~text.str.contains(NOT_RESULTS_WORDS)


def old_filings(sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Filings 2011 to mid-2018, processed by the same code as the project's own sample."""
    combined = combine_sources(read_raw_records(OLD_FILINGS_DIR), [])
    isins = all_isins(load_universe())
    filings = keep_documents(build_filings(combined, isins, sessions, OLD_START, OLD_END))
    return filings[~filings["is_admin"]]


def left_index_trades(prices: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """The same trade in firms that dropped out of the index, against all firms together."""
    left = drop_test_period(load_raw_prices(LEFT_PRICES_DIR), "date")
    days = firm_days(on_index_sessions(pd.concat([prices, left])))
    combined = combine_sources(read_raw_records(LEFT_FILINGS_DIR), [])
    filings = keep_documents(build_filings(combined, LEFT_INDEX, sessions, OLD_START, VAL_END))
    usable = ~filings["is_admin"] & ~filings["event_session"].between(*THIN_FEED)
    return trades_from(filings[usable], days, sorted(set(LEFT_INDEX.values())))


def trades_from(
    filings: pd.DataFrame, days: pd.DataFrame, firms: list[str] | None = None
) -> pd.DataFrame:
    """One trade per firm and results session, by default for the project's 36 firms."""
    firms = firms or main_analysis_firms(load_universe())
    chosen = filings[about_results(filings["title"]) & filings["firm_id"].isin(firms)]
    trades = results_sessions(chosen.assign(topic="results")).merge(days, on=["firm_id", "date"])
    taxed = ~trades["firm_id"].isin(NOT_TAXED)
    gross = trades["day_excess"]
    return trades.assign(
        gross=gross,
        net_no_tax=gross - round_trip_cost(STOCK_COST_PER_SIDE),
        net=gross - round_trip_cost(STOCK_COST_PER_SIDE, taxed),
    )


def main() -> None:
    prices = on_index_sessions(drop_test_period(load_raw_prices(LONG_PRICES_DIR), "date"))
    sessions = trading_sessions(prices[prices["firm_id"] == INDEX_ID])
    days = firm_days(prices)
    bundle = drop_test_period(
        pd.read_parquet(BUNDLE_DIR / "announcements.parquet"), "event_session"
    )
    bundle = bundle[feed_is_observed(bundle["event_session"])]
    old = trades_from(old_filings(sessions), days)
    new = trades_from(bundle, days)
    rows = []
    samples = (
        ("2011 to mid-2018", old),
        ("2019 to mid-2024", new),
        ("firms that left the index, 2011 to mid-2024", left_index_trades(prices, sessions)),
    )
    for label, trades in samples:
        for column, meaning in (
            ("gross", "before costs"),
            ("net_no_tax", "after 0.10% per side"),
            ("net", "after costs and 0.40% tax"),
        ):
            rows.append(
                {"sample": label, "what": meaning, **summary(trades[column], trades["date"])}
            )
    both = pd.concat([old, new])
    years = [
        {"year": year, **summary(group["gross"], group["date"])}
        for year, group in both.groupby(both["date"].dt.year)
    ]
    text = "\n\n".join(
        [
            "# Results-day premium: check on older years",
            "Rules: `src/cac40_mood/trading/results_day.py`, committed before the first run.\n"
            "Return on the results session minus the average firm. Intervals are 95%, clustered\n"
            "by day. The main number of the check is the first row. The test period was not used.",
            markdown_table(pd.DataFrame(rows)),
            "## By year, before costs (exploratory)",
            markdown_table(pd.DataFrame(years)),
        ]
    )
    REPORT_PATH.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
