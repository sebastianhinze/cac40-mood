"""How late does the official feed deliver an announcement?

    uv run python -m cac40_mood.trading.feed_lag

The server records when each PDF was uploaded ("Last-Modified"). Upload time minus publication
time is the earliest moment we could have read the document from this source. The API's search
index follows later still, so the real delay is at least this long.

Caveat: a file that was uploaded again later shows the later time. The median is therefore a
better summary than the mean.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, time, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd

from cac40_mood.config import PARIS_TZ, PROJECT_ROOT, load_settings
from cac40_mood.data import amf_api
from cac40_mood.data.filings import ADMIN_CLASSES, classify_type_code, conservative_timestamp
from cac40_mood.data.polite_http import PoliteSession
from cac40_mood.data.schema import PDF_BASE_URL
from cac40_mood.data.universe import all_isins, load_universe
from cac40_mood.trading.backtest import markdown_table

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "09_feed_lag.md"
WINDOW_DAYS: int = 120
SAMPLE_SIZE: int = 150
SEED: int = 9


def part_of_day(published_paris: pd.Timestamp) -> str:
    """Before the open, during trading or after the close (weekday trading hours)."""
    clock = published_paris.time()
    if published_paris.weekday() >= 5 or clock >= time(17, 30):
        return "after the close or weekend"
    return "before the open" if clock < time(9, 0) else "during trading"


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    """Delay per part of day, and how often the file was there before the next opening."""
    rows = []
    for label, group in table.groupby("published"):
        quantiles = group["delay_minutes"].quantile([0.1, 0.5, 0.9])
        rows.append(
            {
                "published": label,
                "announcements": len(group),
                "delay_min_p10": float(quantiles[0.1]),
                "delay_min_median": float(quantiles[0.5]),
                "delay_min_p90": float(quantiles[0.9]),
                "uploaded_before_same_day_open": float(group["before_open"].mean()),
            }
        )
    return pd.DataFrame(rows)


def filings_since(session: PoliteSession, start: date) -> list[dict[str, str]]:
    """All filings of our firms since `start`, in one request."""
    isins = all_isins(load_universe())
    any_isin = " or ".join(f"{amf_api.ISIN_FIELD}='{isin}'" for isin in isins)
    where = f"({any_isin}) and {amf_api.DATE_FIELD}>=date'{start.isoformat()}'"
    response = session.get(f"{amf_api.API_DATASET_URL}/exports/jsonl", params={"where": where})
    response.raise_for_status()
    lines = [line for line in response.text.splitlines() if line.strip()]
    return [amf_api.normalise_api_row(json.loads(line)) for line in lines]


def main() -> None:
    settings = load_settings()
    session = PoliteSession(settings.http_user_agent, settings.http_min_seconds_between_requests)
    today = datetime.now(UTC).date()
    start: date = today - timedelta(days=WINDOW_DAYS)
    frame = pd.DataFrame(filings_since(session, start)).drop_duplicates("doc_id")
    frame = frame[~frame["type_code"].map(classify_type_code).isin(ADMIN_CLASSES)]
    newest = conservative_timestamp(frame)["ts_utc"].max()
    sample = frame.sample(min(SAMPLE_SIZE, len(frame)), random_state=SEED)
    sample = sample.join(conservative_timestamp(sample)).dropna(subset="ts_utc")

    rows = []
    for record in sample.itertuples(index=False):
        header = session.head(PDF_BASE_URL + record.pdf_path).headers.get("Last-Modified")
        if header is None:
            continue
        uploaded = pd.Timestamp(parsedate_to_datetime(header)).tz_convert(PARIS_TZ)
        published = record.ts_utc.tz_convert(PARIS_TZ)
        opening = published.normalize() + pd.Timedelta(hours=9)
        rows.append(
            {
                "published": part_of_day(published),
                "delay_minutes": (uploaded - published).total_seconds() / 60,
                "before_open": uploaded < opening,
            }
        )
    summary = summarise(pd.DataFrame(rows))
    REPORT_PATH.write_text(
        "# How late is the official feed?\n\n"
        f"Random sample of {len(rows)} non-administrative announcements of our firms from the "
        f"{len(frame)}\npublished since {start}. Delay = upload time of the PDF on the DILA "
        "server minus publication\ntime, in minutes. The last column is a share between 0 and 1 "
        "and only means something for\nannouncements made before the open.\n\n"
        + markdown_table(summary)
        + f"\n\nMeasured {datetime.now(UTC):%Y-%m-%d %H:%M} UTC. Newest announcement of our firms "
        f"in the API at that moment: {newest:%Y-%m-%d %H:%M} UTC.\n"
    )
    print(REPORT_PATH.read_text())


if __name__ == "__main__":
    main()
