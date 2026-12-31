"""Daily prices of US shares for the hype check, from Yahoo Finance.

    uv run python -m cac40_mood.trading.us_prices           # 2018 to 2024, for building the model
    uv run python -m cac40_mood.trading.us_prices --final   # 2025 and 2026, for the one final test

`put_prices.py` also asks for the last months up to yesterday (`download_recent`).

The list of shares is Yahoo's ready-made screen "most shorted stocks". Despite its name it holds
every US share above 1 dollar with more than 200,000 shares traded a day: 3,787 of them on
29 December 2026. The list changes every day, so it is saved once and then reused. Batches that
are already on disk are not downloaded again, so a stopped run can simply be started again.

The two periods live in separate folders, so nobody loads the final one by accident.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import yfinance as yf
from curl_cffi import requests

from cac40_mood.config import RAW_DIR
from cac40_mood.trading.hype import FINAL_PRICES_DIR, US_PRICES_DIR

SCREEN_URL: str = "https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved"
PAGE_SIZE: int = 250
BATCH_SIZE: int = 120
MIN_SESSIONS: int = 100
PAUSE_SECONDS: float = 0.5
RECENT_DIR: Path = RAW_DIR / "us_prices_recent"
RECENT_DAYS: int = 160  # about 110 sessions, enough for the 60 "usual" ones and the jump


class Period(NamedTuple):
    """Where the prices of one period go. Four extra months give the "usual" sessions."""

    folder: Path
    first_day: str
    end: str  # not included


STUDY: Period = Period(US_PRICES_DIR, "2018-09-01", "2025-01-01")
FINAL: Period = Period(FINAL_PRICES_DIR, "2024-09-01", "2026-12-29")


def fetch_share_list() -> dict[str, dict[str, object]]:
    """Every share of the screen, page by page: {symbol: name, exchange, market value}."""
    # Yahoo turns away plain Python clients. yfinance uses the same browser-like session.
    session = requests.Session(impersonate="chrome")
    shares: dict[str, dict[str, object]] = {}
    start = 0
    while True:
        answer = session.get(
            SCREEN_URL,
            params={"scrIds": "most_shorted_stocks", "count": PAGE_SIZE, "start": start},
            timeout=20,
        )
        answer.raise_for_status()
        quotes = answer.json()["finance"]["result"][0]["quotes"]
        for quote in quotes:
            if quote.get("quoteType") == "EQUITY":
                shares[quote["symbol"]] = {
                    "name": quote.get("shortName"),
                    "exchange": quote.get("exchange"),
                    "cap": quote.get("marketCap"),
                }
        if len(quotes) < PAGE_SIZE:
            return shares
        start += PAGE_SIZE
        time.sleep(PAUSE_SECONDS)


def tidy_share(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """One share's Yahoo table with every price adjusted for dividends in the same way."""
    raw = raw.dropna(subset=["Close"])
    factor = raw["Adj Close"] / raw["Close"]
    return pd.DataFrame(
        {
            "symbol": symbol,
            "date": raw.index,
            "open": raw["Open"] * factor,
            "high": raw["High"] * factor,
            "low": raw["Low"] * factor,
            "close": raw["Adj Close"],
            "traded_close": raw["Close"],
            "volume": raw["Volume"],
        }
    )


def download_batch(symbols: list[str], period: Period = STUDY) -> pd.DataFrame:
    """Daily prices of some shares. Shares with too few sessions in the period are left out."""
    raw = yf.download(
        symbols,
        start=period.first_day,
        end=period.end,
        auto_adjust=False,
        group_by="ticker",
        progress=False,
    )
    found = [symbol for symbol in symbols if symbol in raw.columns.get_level_values(0)]
    tables = [tidy_share(raw[symbol], symbol) for symbol in found]
    return pd.concat([table for table in tables if len(table) >= MIN_SESSIONS], ignore_index=True)


def share_list() -> list[str]:
    """The saved list of symbols. Both periods use the same one."""
    path = US_PRICES_DIR / "universe.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(fetch_share_list()))
        snapshot = {"snapshot_utc": datetime.now(UTC).isoformat(timespec="seconds")}
        (US_PRICES_DIR / "snapshot.json").write_text(json.dumps(snapshot))
    return sorted(json.loads(path.read_text()))


def save_fund(period: Period) -> None:
    """Prices of the small-company fund IWM, which every trade is compared with."""
    period.folder.mkdir(parents=True, exist_ok=True)
    path = period.folder / "IWM.csv"
    if not path.exists():
        yf.download(
            "IWM",
            start=period.first_day,
            end=period.end,
            auto_adjust=False,
            progress=False,
            multi_level_index=False,
        ).to_csv(path)


def download(period: Period) -> int:
    """All shares of the list, batch by batch, and the fund IWM. Returns the number of shares."""
    symbols = share_list()
    save_fund(period)
    for start in range(0, len(symbols), BATCH_SIZE):
        path = period.folder / f"{start:05d}.parquet"
        if not path.exists():
            download_batch(symbols[start : start + BATCH_SIZE], period).to_parquet(path)
            print(f"{start + BATCH_SIZE} of {len(symbols)} shares asked for", flush=True)
            time.sleep(PAUSE_SECONDS)
    return len(symbols)


def download_recent(today: date) -> Path:
    """The last months up to yesterday's close. Each day has its own folder, so nothing is stale."""
    folder = RECENT_DIR / str(today)
    download(Period(folder, str(today - timedelta(days=RECENT_DAYS)), str(today)))
    return folder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="2025 and 2026 instead of 2018-2024")
    period = FINAL if parser.parse_args().final else STUDY
    print(f"{download(period)} shares on the list, prices in {period.folder}")


if __name__ == "__main__":
    main()
