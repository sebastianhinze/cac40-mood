"""How often people mentioned a share on X in the month before its jump ended.

    uv run python -m cac40_mood.trading.post_counts --pilot   # 20 cases first, 20 cents
    uv run python -m cac40_mood.trading.post_counts           # the rest

X sells these numbers: one request gives up to 31 daily counts for one ticker and costs 1 cent.
The money is protected in three ways. Every answer is saved and never bought twice. Every request
is written to a spend log BEFORE it is sent, so even a crash cannot hide a cost. And nothing is
sent once the log would pass the cap (`X_SPEND_CAP_USD`). A second limit is set at X itself.

What is counted: posts with the cashtag (`$GME`), without reposts. The month ends at the New York
close of the jump's last day, so no count can contain a post written after the decision.
Two weak spots: posts that were deleted since are probably missing, and a share that had another
ticker at the time is counted under the wrong name.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from cac40_mood.config import CACHE_DIR, load_settings
from cac40_mood.scoring.spend import SpendLog
from cac40_mood.trading import hype

COUNTS_URL: str = "https://api.x.com/2/tweets/counts/all"
PRICE_PER_REQUEST_USD: float = 0.01  # X price page, copy of 27 October 2026
X_COUNTS_DIR: Path = CACHE_DIR / "x_counts"
SPEND_LOG_PATH: Path = X_COUNTS_DIR / "spend.jsonl"
DAYS_BEFORE: int = 30
NEW_YORK: str = "America/New_York"
PILOT_CASES: int = 20
FAMOUS: tuple[tuple[str, str], ...] = (("GME", "2021-01-13"), ("AMC", "2021-01-21"))
MAX_ATTEMPTS: int = 4
OUTAGE_WAIT_SECONDS: float = 10.0
LONGEST_WAIT_SECONDS: float = 16 * 60  # X counts its limit of 300 requests per 15 minutes


def month_before(day: pd.Timestamp) -> tuple[str, str]:
    """Start and end of the request, in UTC: 30 days back until the New York close of `day`."""
    start = day.tz_localize("UTC") - pd.Timedelta(days=DAYS_BEFORE)
    close = pd.Timestamp(f"{day.date()} 16:00", tz=NEW_YORK).tz_convert("UTC")
    return start.strftime("%Y-%m-%dT%H:%M:%SZ"), close.strftime("%Y-%m-%dT%H:%M:%SZ")


def answer_path(symbol: str, day: pd.Timestamp, folder: Path = X_COUNTS_DIR) -> Path:
    return folder / f"{symbol}_{day.date()}.json"


def book_request(log: SpendLog, label: str) -> None:
    """Refuse if the cap would be passed, otherwise write the cost down before sending."""
    log.check_can_spend(PRICE_PER_REQUEST_USD)
    entry = {
        "at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "case": label,
        "cost_usd": PRICE_PER_REQUEST_USD,
    }
    log.path.parent.mkdir(parents=True, exist_ok=True)
    with log.path.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")


def buy_counts(
    session: requests.Session, log: SpendLog, symbol: str, day: pd.Timestamp, folder: Path
) -> Path:
    """Buy one case unless it is on disk. Wait and try again when X is full (429) or down (5xx)."""
    path = answer_path(symbol, day, folder)
    if path.exists():
        return path
    start, end = month_before(day)
    params = {
        "query": f"${symbol.replace('-', '.')} -is:retweet",
        "start_time": start,
        "end_time": end,
        "granularity": "day",
    }
    for _ in range(MAX_ATTEMPTS):
        book_request(log, path.stem)
        response = session.get(COUNTS_URL, params=params, timeout=30)
        if response.status_code == 429:
            reset = float(response.headers.get("x-rate-limit-reset", time.time() + 60))
            time.sleep(min(max(reset - time.time(), 1.0), LONGEST_WAIT_SECONDS))
            continue
        if response.status_code >= 500:
            time.sleep(OUTAGE_WAIT_SECONDS)
            continue
        # Any other error (wrong key, no credit left) would hit every case, so stop here.
        if response.status_code != 200:
            raise RuntimeError(f"X answered {response.status_code}: {response.text[:300]}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(response.json()))
        return path
    raise RuntimeError(f"X kept refusing {path.stem} after {MAX_ATTEMPTS} attempts")


def read_counts(path: Path) -> pd.Series:
    """Posts per UTC day. X's own pages disagree on the field name, so both are accepted."""
    buckets = json.loads(path.read_text()).get("data", [])
    days = [pd.Timestamp(bucket["start"]).tz_convert("UTC").date() for bucket in buckets]
    posts = [bucket.get("tweet_count", bucket.get("post_count")) for bucket in buckets]
    counts = pd.Series(posts, index=pd.to_datetime(days), dtype=float)
    return counts.groupby(level=0).sum().sort_index()


def pick_pilot(cases: pd.DataFrame) -> pd.DataFrame:
    """Two famous cases, where we know what the numbers should look like, and 18 random ones."""
    names = list(zip(cases["symbol"], cases["date"].dt.strftime("%Y-%m-%d"), strict=True))
    famous = np.array([name in FAMOUS for name in names])
    drawn = cases[~famous].sample(PILOT_CASES - famous.sum(), random_state=0)
    return pd.concat([cases[famous], drawn])


def open_session() -> requests.Session:
    """On my computer the key comes from `.env`. In the cloud the network adds it by itself."""
    session = requests.Session()
    key = os.getenv("X_BEARER_TOKEN")
    if key:
        session.headers["Authorization"] = f"Bearer {key}"
    return session


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true", help="only 20 cases")
    parser.add_argument("--final", action="store_true", help="cases of 2025 and 2026")
    parser.add_argument("--at-most", type=int, help="stop early: X allows 300 per 15 minutes")
    arguments = parser.parse_args()
    settings = load_settings()
    cases = hype.load_trades(final=arguments.final)
    if arguments.pilot:
        cases = pick_pilot(cases)
    log = SpendLog(SPEND_LOG_PATH, settings.x_spend_cap_usd)
    missing = [
        (symbol, day)
        for symbol, day in zip(cases["symbol"], cases["date"], strict=True)
        if not answer_path(symbol, day).exists()
    ]
    print(
        f"{len(cases)} cases, {len(missing)} to buy for ${len(missing) * PRICE_PER_REQUEST_USD:.2f}"
        f". Spent so far ${log.total_spent():.2f} of at most ${log.cap_usd:.2f}.",
        flush=True,
    )
    session = open_session()
    for number, (symbol, day) in enumerate(missing[: arguments.at_most], start=1):
        buy_counts(session, log, symbol, day, X_COUNTS_DIR)
        if number % 50 == 0:
            print(f"{number} bought, ${log.total_spent():.2f} spent", flush=True)
        time.sleep(settings.http_min_seconds_between_requests)
    print(f"Done. ${log.total_spent():.2f} spent in total.")


if __name__ == "__main__":
    main()
