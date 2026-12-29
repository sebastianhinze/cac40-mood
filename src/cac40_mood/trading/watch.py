"""Watch the official feed for new announcements and keep a journal of SIMULATED trades.

    uv run python -m cac40_mood.trading.watch poll --no-score      # one look, no LLM cost
    uv run python -m cac40_mood.trading.watch loop                 # keep looking (Ctrl-C stops)
    uv run python -m cac40_mood.trading.watch settle               # price the simulated trades

No order is ever sent: this module has no connection to a broker.

What it measures, per new announcement:
1. lag: minutes between the official publication time and the moment the feed showed it to us;
2. missed move: the price change between publication and the first price we could have bought;
3. result: from that first price to the close of the same session, minus costs.

Settling happens afterwards from one-minute prices, so Yahoo's quote delay does not matter: we
look up the price that was really traded after our decision. Yahoo hands out about a week of
one-minute prices at a time, so `settle` has to run at least once a week.

Only filings that turn up WHILE we watch count. Whatever is already there when a watch starts,
or starts again after a break, is written down but gets no lag and is not traded.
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
import requests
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
from cac40_mood.scoring.spend import SpendCapExceededError, SpendLog
from cac40_mood.trading.backtest import COST_PER_SIDE, SIGNAL_THRESHOLD, round_trip_cost

PAPER_DIR: Path = DATA_DIR / "paper"

# The feed can stand still for days (docs/DATA_SOURCES.md section 12). Looking back too little
# would lose exactly the filings with the longest delay.
LOOK_BACK_DAYS: int = 14

# The feed is filled in batches about once an hour, so looking more often gains nothing.
SECONDS_BETWEEN_LOOKS: int = 300
# After a longer pause than this we were not watching any more (laptop closed, server down).
MAX_PAUSE: timedelta = timedelta(minutes=15)

# A session counts as over once we hold a bar this late (continuous trading ends at 17:30).
LAST_BARS_START: dt_time = dt_time(17, 25)

# Eurofins and Euronext file in English only. For the others an English filing is nearly always a
# copy of a French one, so it is timed but not scored. This misses the few announcements that
# they publish in English alone.
ENGLISH_FILERS: frozenset[str] = frozenset({"ERF", "ENX"})

Scorer = Callable[[dict], dict]


def read_journal(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_journal(entry: dict, path: Path) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def was_watching(last_look_path: Path, now: datetime) -> bool:
    """True if the previous look at the feed was recent enough to call this one watch."""
    if not last_look_path.exists():
        return False
    return now - datetime.fromisoformat(last_look_path.read_text()) <= MAX_PAUSE


def new_entries(
    records: list[dict[str, str]],
    known_ids: set[str],
    isin_to_firm: dict[str, str],
    seen_at: datetime,
    already_there: bool,
) -> list[dict]:
    """Journal entries for filings we have not seen before.

    `already_there` is True for the first look of a watch. Those filings may have been in the
    feed for hours or days, so their lag is unknown.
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
                "already_there": already_there,
                "lag_minutes": None if already_there else round(lag, 1),
            }
        )
    return entries


def should_buy(entry: dict) -> bool:
    """The backtest's main rule, applied to one announcement."""
    if entry["already_there"] or entry["is_admin"] or entry.get("tone") is None:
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


def poll(session: PoliteSession, scorer: Scorer | None, paper_dir: Path = PAPER_DIR) -> list[dict]:
    """One look at the feed. Returns the new journal entries.

    The first look of a watch needs the complete index. The API loses rows while it rebuilds
    its index; if we started then, old filings would turn up a little later and look new.
    """
    journal, last_look = paper_dir / "journal.jsonl", paper_dir / "last_look.txt"
    now = datetime.now(UTC)
    watching = was_watching(last_look, now)
    if not watching:
        amf_api.require_complete_index(session)
    isin_to_firm = all_isins(load_universe())
    since = (now - timedelta(days=LOOK_BACK_DAYS)).date()
    rows = amf_api.fetch_recent(session, list(isin_to_firm), since)
    records = [amf_api.normalise_api_row(row) for row in rows]
    known = {entry["doc_id"] for entry in read_journal(journal)}
    entries = new_entries(records, known, isin_to_firm, now, already_there=not watching)
    paper_dir.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        original = entry["lang"] == "fr" or entry["firm_id"] in ENGLISH_FILERS
        worth_scoring = original and not (entry["already_there"] or entry["is_admin"])
        if scorer is not None and worth_scoring:
            entry.update(scorer(entry))
        entry["decided_utc"] = datetime.now(UTC).isoformat()
        entry["buy"] = should_buy(entry)
        append_journal(entry, journal)
    last_look.write_text(now.isoformat())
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
    """Yahoo's one-minute prices of the last sessions, indexed by bar start in UTC.

    Empty if Yahoo has nothing for the ticker, so one bad ticker does not stop the others.
    """
    raw = yf.Ticker(ticker).history(period="7d", interval="1m", auto_adjust=False)
    if raw.empty:
        return pd.DataFrame(columns=["open", "close"], index=pd.DatetimeIndex([], tz="UTC"))
    bars = raw.rename(columns=str.lower)[["open", "close"]].dropna()
    return bars.set_index(pd.DatetimeIndex(bars.index).tz_convert("UTC"))


def settle(paper_dir: Path = PAPER_DIR) -> pd.DataFrame:
    """Price every journalled announcement that can be priced and is not settled yet.

    Announcements we did not buy are priced too (`buy` = False): without them we could not tell
    whether the signal picks better trades than chance.
    """
    trades_path = paper_dir / "trades.csv"
    done = pd.read_csv(trades_path) if trades_path.exists() else pd.DataFrame({"doc_id": []})
    settled_ids = set(done["doc_id"])
    waiting = [
        entry
        for entry in read_journal(paper_dir / "journal.jsonl")
        if not (entry["already_there"] or entry["is_admin"] or entry["doc_id"] in settled_ids)
    ]
    tickers = load_universe().set_index("firm_id")["yahoo_ticker"]
    bars = {firm: minute_bars(tickers[firm]) for firm in {entry["firm_id"] for entry in waiting}}
    priced = [simulate_trade(entry, bars[entry["firm_id"]]) for entry in waiting]
    fresh = pd.DataFrame([trade for trade in priced if trade is not None])
    print(f"{len(fresh)} newly priced, {len(waiting) - len(fresh)} still waiting for prices")
    if fresh.empty:
        return done
    table = pd.concat([done, fresh], ignore_index=True) if len(done) else fresh
    table.to_csv(trades_path, index=False)
    return table


def print_entries(entries: list[dict]) -> None:
    for entry in entries:
        action = "SIMULATED BUY" if entry["buy"] else "no trade"
        lag = "already there" if entry["already_there"] else f"{entry['lag_minutes']} min late"
        print(f"{entry['firm_id']:6} {lag:15} {action:14} {entry['title'][:70]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper trading on new announcements (no orders)")
    parser.add_argument("step", choices=["poll", "loop", "settle"])
    parser.add_argument("--no-score", action="store_true", help="only measure the feed's lag")
    arguments = parser.parse_args()
    if arguments.step == "settle":
        print(settle().to_string(index=False))
        return
    settings = load_settings()
    session = PoliteSession(settings.http_user_agent, settings.http_min_seconds_between_requests)
    scorer = None if arguments.no_score else make_scorer(session)
    if arguments.step == "poll":
        print_entries(poll(session, scorer))
        return
    while True:
        try:
            print_entries(poll(session, scorer))
        except SpendCapExceededError:
            raise  # no point in going on: the cap will not go away by waiting
        except (RuntimeError, requests.RequestException, anthropic.APIError) as error:
            # A server is briefly unreachable or the index is being rebuilt: look again later.
            print(f"skipped one look: {error}", flush=True)
        time.sleep(SECONDS_BETWEEN_LOOKS)


if __name__ == "__main__":
    main()
