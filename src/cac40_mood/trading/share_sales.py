"""Which US companies filed the papers for selling new shares? From the SEC, the market authority.

    uv run python -m cac40_mood.trading.share_sales

A company needs two public papers to sell new shares: a registration, which is the permission,
and a prospectus, which sets up the sale. The SEC publishes one free list per quarter with every
filing of every company: company number, form type, date and link. This module downloads the lists
of 2018 to 2024 and keeps the lines of our shares. Form type and date are all we need, so no
document is opened.

The SEC only answers programs that name a contact email. It is read from `SEC_USER_AGENT` in
`.env`, so it never ends up in the public code. The SEC allows 10 requests a second, we send at
most 2. Lists that are already on disk are not downloaded again.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from cac40_mood.config import PROCESSED_DIR, RAW_DIR, load_settings
from cac40_mood.data.polite_http import PoliteSession, download_to_file
from cac40_mood.trading.us_prices import share_list

SEC_DIR: Path = RAW_DIR / "sec"
FILINGS_PATH: Path = PROCESSED_DIR / "us_filings.parquet"
COMPANIES_URL: str = "https://www.sec.gov/files/company_tickers.json"
LIST_URL: str = "https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{quarter}/master.gz"
YEARS: range = range(2018, 2025)  # the first cases of 2019 look back one year


def fetch(session: PoliteSession, url: str, path: Path) -> Path:
    """Download one file, or stop if the SEC refuses. A silent gap would look like "no sale"."""
    if download_to_file(session, url, path) == "missing":
        raise RuntimeError(f"The SEC did not hand out {url}. Is SEC_USER_AGENT in .env right?")
    return path


def company_numbers(path: Path, symbols: Iterable[str]) -> dict[int, list[str]]:
    """The SEC's number of each company with its symbols. Some companies have two share classes.

    The number stays the same when a company changes its name or ticker.
    """
    wanted = set(symbols)
    numbers: dict[int, list[str]] = {}
    for company in json.loads(path.read_text()).values():
        if company["ticker"] in wanted:
            numbers.setdefault(company["cik_str"], []).append(company["ticker"])
    return numbers


def read_list(path: Path, numbers: dict[int, list[str]]) -> list[dict[str, str]]:
    """The lines of our companies in one quarterly list."""
    rows = []
    with gzip.open(path, "rt", encoding="latin-1") as lines:
        for line in lines:
            # A line is number|company name|form|date|link. The text above the first one is skipped.
            parts = line.split("|")
            if len(parts) >= 5 and parts[0].isdigit():
                for symbol in numbers.get(int(parts[0]), []):
                    rows.append({"symbol": symbol, "form": parts[-3], "filed": parts[-2]})
    return rows


def main() -> None:
    settings = load_settings()
    if not settings.sec_user_agent:
        raise SystemExit("Set SEC_USER_AGENT in .env first. The SEC wants a contact email.")
    session = PoliteSession(settings.sec_user_agent, settings.http_min_seconds_between_requests)
    symbols = share_list()
    companies = fetch(session, COMPANIES_URL, SEC_DIR / "company_tickers.json")
    numbers = company_numbers(companies, symbols)
    rows = []
    for year in YEARS:
        for quarter in (1, 2, 3, 4):
            url = LIST_URL.format(year=year, quarter=quarter)
            rows += read_list(fetch(session, url, SEC_DIR / f"{year}_Q{quarter}.gz"), numbers)
        print(f"{year}: {len(rows):,} filings so far", flush=True)
    filings = pd.DataFrame(rows)
    filings["filed"] = pd.to_datetime(filings["filed"])
    FILINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    filings.to_parquet(FILINGS_PATH)
    print(f"{filings['symbol'].nunique()} of {len(symbols)} shares have at least one filing.")


if __name__ == "__main__":
    main()
