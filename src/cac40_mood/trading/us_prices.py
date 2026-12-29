"""Daily prices of US shares for the hype check, from Yahoo Finance.

    uv run python -m cac40_mood.trading.us_prices

The list of shares is Yahoo's ready-made screen "most shorted stocks". Despite its name it holds
every US share above 1 dollar with more than 200,000 shares traded a day: 3,787 of them on
29 December 2026. The list changes every day, so it is saved once and then reused. Batches that
are already on disk are not downloaded again, so a stopped run can simply be started again.

Prices stop at December 2024 on purpose: 2025 and 2026 are kept for one final test.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime

import pandas as pd
import yfinance as yf
from curl_cffi import requests

from cac40_mood.trading.hype import US_PRICES_DIR

SCREEN_URL: str = "https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved"
PAGE_SIZE: int = 250
BATCH_SIZE: int = 120
FIRST_DAY: str = "2018-09-01"  # leaves 60 "usual" sessions before the first events of 2019
END: str = "2025-01-01"  # not included
MIN_SESSIONS: int = 100
PAUSE_SECONDS: float = 0.5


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


def download_batch(symbols: list[str]) -> pd.DataFrame:
    """Daily prices of some shares. Shares with too few sessions before 2025 are left out."""
    raw = yf.download(
        symbols,
        start=FIRST_DAY,
        end=END,
        auto_adjust=False,
        group_by="ticker",
        progress=False,
    )
    found = [symbol for symbol in symbols if symbol in raw.columns.get_level_values(0)]
    tables = [tidy_share(raw[symbol], symbol) for symbol in found]
    return pd.concat([table for table in tables if len(table) >= MIN_SESSIONS], ignore_index=True)


def main() -> None:
    US_PRICES_DIR.mkdir(parents=True, exist_ok=True)
    list_path = US_PRICES_DIR / "universe.json"
    if not list_path.exists():
        list_path.write_text(json.dumps(fetch_share_list()))
        snapshot = {"snapshot_utc": datetime.now(UTC).isoformat(timespec="seconds")}
        (US_PRICES_DIR / "snapshot.json").write_text(json.dumps(snapshot))
    symbols = sorted(json.loads(list_path.read_text()))
    fund_path = US_PRICES_DIR / "IWM.csv"
    if not fund_path.exists():
        yf.download(
            "IWM",
            start=FIRST_DAY,
            end=END,
            auto_adjust=False,
            progress=False,
            multi_level_index=False,
        ).to_csv(fund_path)
    for start in range(0, len(symbols), BATCH_SIZE):
        path = US_PRICES_DIR / f"{start:05d}.parquet"
        if not path.exists():
            download_batch(symbols[start : start + BATCH_SIZE]).to_parquet(path)
            print(f"{start + BATCH_SIZE} of {len(symbols)} shares asked for", flush=True)
            time.sleep(PAUSE_SECONDS)
    print(f"{len(symbols)} shares on the list, prices in {US_PRICES_DIR}")


if __name__ == "__main__":
    main()
