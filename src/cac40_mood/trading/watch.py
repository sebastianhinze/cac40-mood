"""Watch the official feed for new announcements and keep a journal of SIMULATED trades.

    uv run python -m cac40_mood.trading.watch poll --no-score      # one look, no LLM cost
    uv run python -m cac40_mood.trading.watch loop --every 60      # keep looking (Ctrl-C stops)
    uv run python -m cac40_mood.trading.watch settle               # price the simulated trades

No order is ever sent: this module has no connection to a broker.

What it measures, per new announcement:
1. lag: minutes between the official publication time and the moment the feed showed it to us;
2. missed move: the price change between publication and the first price we could have bought;
3. result: from that first price to the close of the same session, minus costs.

Settling happens afterwards from one-minute prices, so Yahoo's quote delay does not matter: we
look up the price that was really traded after our decision. Yahoo keeps one-minute prices for
only a few days, so `settle` has to run at least once a week.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path

import anthropic
import pandas as pd
import yfinance as yf

from cac40_mood.config import DATA_DIR, PARIS_TZ, load_settings
from cac40_mood.data import amf_api
from cac40_mood.data.filings import (
    ADMIN_CLASSES,
    classify_type_code,
    conservative_timestamp,
)
from cac40_mood.data.pdf_text import extract_document
from cac40_mood.data.polite_http import PoliteSession, download_to_file
from cac40_mood.data.schema import PDF_BASE_URL
from cac40_mood.data.universe import all_isins, load_universe
from cac40_mood.scoring import revenue
from cac40_mood.scoring.run import LLM_CACHE_DIR, SPEND_LOG_PATH, bulk_config
from cac40_mood.scoring.scorer import score_document
from cac40_mood.scoring.spend import SpendLog
from cac40_mood.trading.backtest import COST_PER_SIDE, SIGNAL_THRESHOLD, round_trip_cost

PAPER_DIR: Path = DATA_DIR / "paper"
JOURNAL_PATH: Path = PAPER_DIR / "journal.jsonl"
TRADES_PATH: Path = PAPER_DIR / "trades.csv"

LOOK_BACK_DAYS: int = 3  # covers a weekend
MAX_ROWS: int = 100  # the API's page limit; about four normal days for our firms

# A session counts as over once we hold a bar this late (continuous trading ends at 17:30).
LAST_BARS_START: dt_time = dt_time(17, 25)

# These firms file in English only. For all others an English filing is a copy of a French one:
# it is timed but not scored, as in the research.
ENGLISH_FILERS: frozenset[str] = frozenset({"STMPA", "ERF", "ENX"})

Scorer = Callable[[dict], dict]


def recent_filings(session: PoliteSession, isins: list[str], now: datetime) -> list[dict[str, str]]:
    """The newest filings of our firms, newest first, as common filing records."""
    any_isin = " or ".join(f"{amf_api.ISIN_FIELD}='{isin}'" for isin in isins)
    since = (now - timedelta(days=LOOK_BACK_DAYS)).date().isoformat()
    response = session.get(
        f"{amf_api.API_DATASET_URL}/records",
        params={
            "where": f"({any_isin}) and {amf_api.DATE_FIELD}>=date'{since}'",
            "order_by": f"{amf_api.DATE_FIELD} desc",
            "limit": str(MAX_ROWS),
        },
    )
    response.raise_for_status()
    return [amf_api.normalise_api_row(row) for row in response.json()["results"]]


def read_journal(path: Path = JOURNAL_PATH) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_journal(entry: dict, path: Path = JOURNAL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def new_entries(
    records: list[dict[str, str]],
    known_ids: set[str],
    isin_to_firm: dict[str, str],
    seen_at: datetime,
    first_look: bool,
) -> list[dict]:
    """Journal entries for filings we have not seen before.

    On the very first look every filing is "new" to us although it may be days old. Those get
    `first_look=True` and no lag, and are never traded.
    """
    if not records:
        return []
    published = conservative_timestamp(pd.DataFrame(records))["ts_utc"]
    entries = []
    for record, published_at in zip(records, published, strict=True):
        if record["doc_id"] in known_ids or pd.isna(published_at):
            continue
        lag = (pd.Timestamp(seen_at) - published_at).total_seconds() / 60
        entries.append(
            {
                "doc_id": record["doc_id"],
                "firm_id": isin_to_firm[record["isin"]],
                "title": record["title"],
                "lang": record["lang"],
                "pdf_path": record["pdf_path"],
                "is_admin": classify_type_code(record["type_code"]) in ADMIN_CLASSES,
                "published_utc": published_at.isoformat(),
                "first_seen_utc": seen_at.isoformat(),
                "first_look": first_look,
                "lag_minutes": None if first_look else round(lag, 1),
            }
        )
    return entries


def should_buy(entry: dict) -> bool:
    """The backtest's main rule, applied to one announcement."""
    if entry["first_look"] or entry["is_admin"] or entry.get("tone") is None:
        return False
    return entry["tone"] >= SIGNAL_THRESHOLD


def make_scorer(session: PoliteSession) -> Scorer:
    """A function that downloads, reads and scores one announcement with the frozen prompt.

    It goes through the same cache and the same hard spending cap as the research runs.
    """
    settings = load_settings()
    client = anthropic.Anthropic()
    config = bulk_config()
    spend_log = SpendLog(SPEND_LOG_PATH, settings.llm_spend_cap_usd)
    sizes = pd.read_parquet(revenue.TABLE_PATH)
    names = load_universe().set_index("firm_id")["name"]

    def score(entry: dict) -> dict:
        pdf = PAPER_DIR / "pdf" / entry["pdf_path"]
        download_to_file(session, PDF_BASE_URL + entry["pdf_path"], pdf)
        extracted = extract_document(pdf)
        if extracted["text_quality"] != "ok":
            return {"tone": None, "problem": extracted["text_quality"]}
        published = pd.Timestamp(entry["published_utc"]).tz_convert(PARIS_TZ)
        document = pd.DataFrame([{"firm_id": entry["firm_id"], "ts_paris": published}])
        request = {
            "doc_id": entry["doc_id"],
            "issuer": names[entry["firm_id"]],
            "size": revenue.attach_size(document, sizes)["size"].iloc[0],
            "title": entry["title"],
            "text": extracted["text"],
        }
        answer = score_document(client, config, request, LLM_CACHE_DIR, spend_log)
        fields = ("tone", "surprise", "confidence", "topic", "rationale", "problem")
        return {field: answer.get(field) for field in fields}

    return score


def poll(session: PoliteSession, scorer: Scorer | None, journal: Path = JOURNAL_PATH) -> list[dict]:
    """One look at the feed. Returns the new journal entries."""
    known = {entry["doc_id"] for entry in read_journal(journal)}
    isin_to_firm = all_isins(load_universe())
    records = recent_filings(session, list(isin_to_firm), datetime.now(UTC))
    entries = new_entries(records, known, isin_to_firm, datetime.now(UTC), not journal.exists())
    # Create the journal even if the first look finds nothing: the next filing is then really new.
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.touch()
    for entry in entries:
        original = entry["lang"] == "fr" or entry["firm_id"] in ENGLISH_FILERS
        worth_scoring = original and not (entry["first_look"] or entry["is_admin"])
        if scorer is not None and worth_scoring:
            entry.update(scorer(entry))
        entry["decided_utc"] = datetime.now(UTC).isoformat()
        entry["buy"] = should_buy(entry)
        append_journal(entry, journal)
    return entries


def simulate_trade(entry: dict, bars: pd.DataFrame) -> dict | None:
    """Price one simulated trade from one-minute bars (index = bar start, UTC).

    Entry: the opening price of the first bar that STARTS after our decision. Exit: the last
    price of that session. Returns None while the session is not over or not available yet.
    """
    decided = pd.Timestamp(entry["decided_utc"])
    after = bars[bars.index >= decided]
    before_news = bars[bars.index < pd.Timestamp(entry["published_utc"]).floor("min")]
    if after.empty or before_news.empty:
        return None
    session_day = after.index[0].tz_convert(PARIS_TZ).date()
    days = pd.Index(after.index.tz_convert(PARIS_TZ).date)
    session = after[days == session_day]
    last_bar_time = session.index[-1].tz_convert(PARIS_TZ).time()
    session_is_over = days[-1] > session_day or last_bar_time >= LAST_BARS_START
    if not session_is_over:
        return None
    entry_price = float(session["open"].iloc[0])
    exit_price = float(session["close"].iloc[-1])
    price_before = float(before_news["close"].iloc[-1])
    gross = exit_price / entry_price - 1
    return {
        "doc_id": entry["doc_id"],
        "firm_id": entry["firm_id"],
        "buy": entry["buy"],
        "tone": entry.get("tone"),
        "lag_minutes": entry["lag_minutes"],
        "entry_utc": session.index[0].isoformat(),
        "exit_utc": session.index[-1].isoformat(),
        "price_before_news": price_before,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "missed_move": entry_price / price_before - 1,
        "gross_return": gross,
        "net_return": gross - round_trip_cost(COST_PER_SIDE),
    }


def minute_bars(ticker: str) -> pd.DataFrame:
    """Yahoo's one-minute prices of the last few sessions, indexed by bar start in UTC."""
    raw = yf.Ticker(ticker).history(period="7d", interval="1m", auto_adjust=False)
    bars = raw.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
    bars.index = pd.DatetimeIndex(bars.index).tz_convert("UTC")
    return bars


def settle(journal: Path = JOURNAL_PATH, trades_path: Path = TRADES_PATH) -> pd.DataFrame:
    """Price every journalled announcement that can be priced and is not settled yet.

    Announcements we did not buy are priced too (`buy` = False): without them we could not tell
    whether the signal picks better trades than chance.
    """
    done = pd.read_csv(trades_path) if trades_path.exists() else pd.DataFrame({"doc_id": []})
    tickers = load_universe().set_index("firm_id")["yahoo_ticker"]
    open_entries = [
        entry
        for entry in read_journal(journal)
        if not entry["first_look"]
        and not entry["is_admin"]
        and entry["doc_id"] not in set(done["doc_id"])
    ]
    bars = {firm: minute_bars(tickers[firm]) for firm in {e["firm_id"] for e in open_entries}}
    trades = [simulate_trade(entry, bars[entry["firm_id"]]) for entry in open_entries]
    fresh = pd.DataFrame([trade for trade in trades if trade is not None])
    table = pd.concat([done, fresh], ignore_index=True) if len(done) else fresh
    if len(table):
        table.to_csv(trades_path, index=False)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper trading on new announcements (no orders)")
    parser.add_argument("step", choices=["poll", "loop", "settle"])
    parser.add_argument("--every", type=int, default=60, help="seconds between looks (loop)")
    parser.add_argument("--no-score", action="store_true", help="only measure the feed's lag")
    arguments = parser.parse_args()
    if arguments.step == "settle":
        print(settle().to_string(index=False))
        return
    settings = load_settings()
    session = PoliteSession(settings.http_user_agent, settings.http_min_seconds_between_requests)
    scorer = None if arguments.no_score else make_scorer(session)
    while True:
        try:
            for entry in poll(session, scorer):
                action = "SIMULATED BUY" if entry["buy"] else "no trade"
                lag, title = entry["lag_minutes"], entry["title"][:70]
                print(f"{entry['firm_id']:6} lag={lag} min  {action}  {title}", flush=True)
        except RuntimeError as error:
            # The server is briefly unreachable. Note it and look again at the next turn.
            if arguments.step == "poll":
                raise
            print(f"skipped one look: {error}", flush=True)
        if arguments.step == "poll":
            return
        time.sleep(arguments.every)


if __name__ == "__main__":
    main()
