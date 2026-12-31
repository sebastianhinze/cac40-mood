"""Real prices of put options on hyped shares: old ones and today's.

    uv run python -m cac40_mood.trading.put_prices --old      # about 20 minutes
    uv run python -m cac40_mood.trading.put_prices --options  # about 8 minutes
    uv run python -m cac40_mood.trading.put_prices --today    # only while the US market is open

A put is the right to sell a share at a fixed price (the strike) until a fixed day (the expiry).

Old prices: the public collection `post-no-preference/options` on dolthub.com holds the bid and the
ask at the end of the day since 2019, for about 1,500 mostly larger shares. It takes about 45
seconds per question, whatever the question. So one question asks for six cases, and three
questions run at a time.
Today's prices, and which shares have options at all: Yahoo Finance.

Everything lands in `data/raw/us_puts`. What is there is not asked for again, so a stopped run can
simply be started again.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from cac40_mood.config import RAW_DIR, load_settings
from cac40_mood.trading import hype
from cac40_mood.trading.us_prices import download_recent

PUTS_DIR: Path = RAW_DIR / "us_puts"
OLD_PATH: Path = PUTS_DIR / "old_quotes.json"
COVERED_PATH: Path = PUTS_DIR / "covered_shares.json"
SPLITS_PATH: Path = PUTS_DIR / "splits.json"
OPTIONS_PATH: Path = PUTS_DIR / "with_options.json"

COLLECTION_URL: str = "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master"
# One Wednesday per year. The shares in the collection hardly change within a year.
LIST_DAYS: dict[int, str] = {
    2019: "2019-06-19",
    2020: "2020-06-17",
    2021: "2021-06-16",
    2022: "2022-06-15",
    2023: "2023-06-14",
    2024: "2024-06-12",
    2025: "2025-06-18",
    2026: "2026-06-17",
}
ROWS_PER_ANSWER: int = 1000
CASES_PER_QUESTION: int = 6
QUESTIONS_AT_A_TIME: int = 3
SESSIONS_TO_TRY: int = 3  # in early years the collection has only three days a week
WANTED_DAYS: int = 28  # 20 sessions
FIRST_EXPIRY: int = 14
LAST_EXPIRY: int = 50
PAUSE_SECONDS: float = 0.25
SHARES_PER_CHECK: int = 25

# Shares that are "warm" now: a weaker version of the hype rule, to see enough prices.
WARM_CLOSES: int = 5
WARM_RUN_UP: float = 0.15
WARM_VOLUME_TIMES: float = 2.0
WARM_DOLLARS_A_DAY: float = 5e6


def load(path: Path) -> dict:
    """What earlier runs saved."""
    return json.loads(path.read_text()) if path.exists() else {}


def save(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content))


def ask_collection(question: str) -> list[dict[str, str]] | None:
    """One SQL question to the collection. None = no answer in time, so ask again later."""
    answer = requests.get(
        COLLECTION_URL,
        params={"q": question},
        headers={"User-Agent": load_settings().http_user_agent},
        timeout=90,
    ).json()
    return answer["rows"] if answer.get("query_execution_status") == "Success" else None


def ask_many(questions: list[str]) -> list[list[dict[str, str]] | None]:
    """Up to three questions at the same time."""
    with ThreadPoolExecutor(QUESTIONS_AT_A_TIME) as workers:
        return list(workers.map(ask_collection, questions))


def covered_shares() -> dict[str, list[str]]:
    """Per year, the shares in the collection."""
    known = load(COVERED_PATH)
    pages = {
        f"{year} page {page}": "SELECT act_symbol FROM volatility_history "
        f"WHERE date='{day}' ORDER BY act_symbol LIMIT {ROWS_PER_ANSWER} "
        f"OFFSET {page * ROWS_PER_ANSWER}"
        for year, day in LIST_DAYS.items()
        for page in (0, 1)
    }
    todo = [name for name in pages if name not in known]
    for start in range(0, len(todo), QUESTIONS_AT_A_TIME):
        names = todo[start : start + QUESTIONS_AT_A_TIME]
        for name, rows in zip(names, ask_many([pages[name] for name in names]), strict=True):
            if rows is not None:
                known[name] = [row["act_symbol"] for row in rows]
        save(COVERED_PATH, known)
    return {
        str(year): known.get(f"{year} page 0", []) + known.get(f"{year} page 1", [])
        for year in LIST_DAYS
    }


def session_after(day: pd.Timestamp, sessions: pd.DatetimeIndex, number: int) -> str:
    """The first, second or third session after a day. Never the day itself: no look-ahead."""
    return str(sessions[sessions > day][number - 1].date())


def question_for(keys: list[tuple[str, str]]) -> str:
    """Puts of up to six (share, day) pairs that expire in two to seven weeks."""
    wanted = [
        f"(act_symbol='{symbol}' AND date='{day}' AND expiration BETWEEN "
        f"'{(pd.Timestamp(day) + pd.Timedelta(days=FIRST_EXPIRY)).date()}' AND "
        f"'{(pd.Timestamp(day) + pd.Timedelta(days=LAST_EXPIRY)).date()}')"
        for symbol, day in keys
    ]
    return (
        "SELECT act_symbol, date, expiration, strike, bid, ask FROM option_chain "
        f"WHERE call_put='Put' AND ({' OR '.join(wanted)})"
    )


def first_prices(
    symbol: str, day: pd.Timestamp, sessions: pd.DatetimeIndex, known: dict
) -> tuple[str, list[dict[str, str]]]:
    """The first of the three sessions after the jump that has prices, or ("", [])."""
    for number in range(1, SESSIONS_TO_TRY + 1):
        quote_day = session_after(day, sessions, number)
        if known.get(f"{symbol} {quote_day}"):
            return quote_day, known[f"{symbol} {quote_day}"]
    return "", []


def download_old(cases: pd.DataFrame, sessions: pd.DatetimeIndex) -> None:
    """Ask for the first session after each jump, then for the next ones where nothing came."""
    known = load(OLD_PATH)
    for number in range(1, SESSIONS_TO_TRY + 1):
        keys = [
            (case.symbol, session_after(case.date, sessions, number))
            for case in cases.itertuples()
            if not first_prices(case.symbol, case.date, sessions, known)[1]
        ]
        keys = [key for key in keys if " ".join(key) not in known]
        groups = [
            keys[start : start + CASES_PER_QUESTION]
            for start in range(0, len(keys), CASES_PER_QUESTION)
        ]
        for start in range(0, len(groups), QUESTIONS_AT_A_TIME):
            now = groups[start : start + QUESTIONS_AT_A_TIME]
            answers = ask_many([question_for(group) for group in now])
            for group, rows in zip(now, answers, strict=True):
                if rows is None:
                    continue  # not saved, so the next run asks again
                for symbol, day in group:
                    known[f"{symbol} {day}"] = [
                        row for row in rows if (row["act_symbol"], row["date"]) == (symbol, day)
                    ]
            save(OLD_PATH, known)
            print(f"session {number}: {min(start + 3, len(groups))} of {len(groups)}", flush=True)


def download_splits(symbols: Iterable[str]) -> None:
    """Yahoo rescales old share prices after a split, but the old strikes stay as they were."""
    known = load(SPLITS_PATH)
    for symbol in sorted(set(symbols) - set(known)):
        splits = yf.Ticker(symbol).splits
        known[symbol] = {str(day.date()): float(ratio) for day, ratio in splits.items()}
        time.sleep(PAUSE_SECONDS)
    save(SPLITS_PATH, known)


def check_yahoo() -> None:
    """Stop if Yahoo has had enough. It then returns empty lists, which look like "no options".

    The fund IWM always has options, so an empty answer for IWM gives it away.
    """
    if not yf.Ticker("IWM").options:
        raise RuntimeError("Yahoo has stopped answering. Wait a while, then start again.")


def ask_yahoo(symbols: Iterable[str], question: Callable[[str], object], path: Path) -> dict:
    """The same question about every share. Every 25 answers are checked, then saved."""
    known = load(path)
    todo = sorted(set(symbols) - set(known))
    if todo:
        check_yahoo()
    for start in range(0, len(todo), SHARES_PER_CHECK):
        for symbol in todo[start : start + SHARES_PER_CHECK]:
            known[symbol] = question(symbol)
            time.sleep(PAUSE_SECONDS)
        check_yahoo()
        save(path, known)
    return known


def one_per_expiry(rows: list[dict[str, object]], price: float, day: date) -> pd.DataFrame:
    """For every expiry, the put with the strike closest to the share price."""
    puts = pd.DataFrame(rows)
    puts[["strike", "bid", "ask"]] = puts[["strike", "bid", "ask"]].astype(float)
    puts["days"] = (pd.to_datetime(puts["expiration"]) - pd.Timestamp(day)).dt.days
    puts["gap"] = (puts["strike"] - price).abs()
    return puts.sort_values(["days", "gap"]).drop_duplicates("days").reset_index(drop=True)


def warm_shares(measures: pd.DataFrame) -> pd.DataFrame:
    """The shares that were up on heavy trading at one of the last five closes.

    One line per share, with its features at the latest such close.
    """
    last_days = np.sort(measures["date"].unique())[-WARM_CLOSES:]
    last = measures[measures["date"].isin(last_days)]
    is_warm = (
        (last["run_up"] >= WARM_RUN_UP)
        & (last["volume_ratio"] >= WARM_VOLUME_TIMES)
        & (last["dollars_now"] >= WARM_DOLLARS_A_DAY)
    )
    warm = last[is_warm].sort_values("date").drop_duplicates("symbol", keep="last")
    return warm.sort_values("symbol").reset_index(drop=True)


def todays_puts(symbol: str, today: date) -> dict[str, object]:
    """Current bids and asks for the expiries right before and right after 28 days."""
    ticker = yf.Ticker(symbol)
    waits = {expiry: (date.fromisoformat(expiry) - today).days for expiry in ticker.options}
    before = [expiry for expiry, days in waits.items() if FIRST_EXPIRY <= days <= WANTED_DAYS]
    after = [expiry for expiry, days in waits.items() if WANTED_DAYS < days <= LAST_EXPIRY]
    answer = {"asked_at": datetime.now(UTC).isoformat(timespec="seconds"), "rows": []}
    for expiry in before[-1:] + after[:1]:
        chain = ticker.option_chain(expiry)
        answer["price"] = (chain.underlying or {}).get("regularMarketPrice")
        puts = chain.puts[["strike", "bid", "ask"]].fillna(0.0).assign(expiration=expiry)
        answer["rows"] += puts.to_dict("records")
    return answer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", action="store_true", help="old prices of the past cases")
    parser.add_argument("--options", action="store_true", help="which shares have options today")
    parser.add_argument("--today", action="store_true", help="current prices of warm shares")
    chosen = parser.parse_args()
    cases = pd.concat([hype.load_trades(), hype.load_trades(final=True)], ignore_index=True)
    if chosen.old:
        shares = covered_shares()
        covered = [
            case.symbol in shares.get(str(case.date.year), ()) for case in cases.itertuples()
        ]
        folders = (hype.US_PRICES_DIR, hype.FINAL_PRICES_DIR)
        sessions = [hype.load_prices(folder)[1].index for folder in folders]
        print(f"{sum(covered)} of {len(cases)} cases are in shares of the collection", flush=True)
        download_splits(cases.loc[covered, "symbol"])
        download_old(cases[covered], sessions[0].union(sessions[1]))
    if chosen.options:
        late = cases.loc[cases["date"] >= hype.MODEL_SPLIT, "symbol"]
        known = ask_yahoo(late, lambda symbol: bool(yf.Ticker(symbol).options), OPTIONS_PATH)
        print(f"{sum(known.values())} of {len(known)} shares have options today")
    if chosen.today:
        today = datetime.now(UTC).date()
        shares, _ = hype.load_prices(download_recent(today))
        warm = warm_shares(hype.add_measures(shares))
        PUTS_DIR.mkdir(parents=True, exist_ok=True)
        warm.to_parquet(PUTS_DIR / f"warm_{today}.parquet")
        path = PUTS_DIR / f"today_{today}.json"
        quotes = ask_yahoo(warm["symbol"], lambda symbol: todays_puts(symbol, today), path)
        with_puts = sum(bool(answer["rows"]) for answer in quotes.values())
        print(f"{len(warm)} warm shares, {with_puts} of them with puts")


if __name__ == "__main__":
    main()
