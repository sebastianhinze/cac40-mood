"""How late does the official feed deliver an announcement?

    uv run python -m cac40_mood.trading.feed_lag

The server that the API links to records when each PDF was uploaded ("Last-Modified"). Upload
time minus publication time is the delay before anyone could read the document from this source.

Caveats: a file that was uploaded a second time shows the later time, so the median is a better
summary than the mean. The hourly raw bundles of the DILA archive were not measured.

Unlike a research snapshot, this does not need the API's complete index: a rebuild can shorten
the list we sample from, but it does not change how late the listed documents were.
"""

from __future__ import annotations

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
BATCH_MINUTES: int = 10  # "just after the full hour"


def part_of_day(published: pd.Timestamp) -> str:
    """Before the open, during trading or after the close, in Paris time, by weekday."""
    clock = published.time()
    if published.weekday() >= 5 or clock >= time(17, 30):
        return "after the close or weekend"
    return "before the open" if clock < time(9, 0) else "during trading"


def next_opening(published: pd.Timestamp) -> pd.Timestamp:
    """The first weekday 09:00 Paris time after publication. Exchange holidays are ignored.

    Calendar days are added, not 24 hours: across a clock change those differ by an hour.
    """
    opening = published.normalize().replace(hour=9)
    while opening <= published or opening.weekday() >= 5:
        opening += pd.DateOffset(days=1)
    return opening


def measure(session: PoliteSession, sample: pd.DataFrame) -> pd.DataFrame:
    """Ask the server for the upload time of each sampled PDF; one row per answer."""
    rows = []
    for record in sample.itertuples(index=False):
        header = session.head(PDF_BASE_URL + record.pdf_path).headers.get("Last-Modified")
        if header is None:
            continue
        uploaded = pd.Timestamp(parsedate_to_datetime(header)).tz_convert(PARIS_TZ)
        published = record.ts_utc.tz_convert(PARIS_TZ)
        rows.append(
            {
                "published": part_of_day(published),
                "delay_minutes": (uploaded - published).total_seconds() / 60,
                "in_time": uploaded < next_opening(published),
                "just_after_the_hour": uploaded.minute < BATCH_MINUTES,
            }
        )
    return pd.DataFrame(rows)


def summarise(measured: pd.DataFrame) -> pd.DataFrame:
    """Delay per part of day, and the share that was there before the next opening."""
    rows = []
    for label, group in [*measured.groupby("published"), ("all", measured)]:
        quantiles = group["delay_minutes"].quantile([0.1, 0.5, 0.9])
        rows.append(
            {
                "published": label,
                "documents": len(group),
                "delay_min_p10": float(quantiles[0.1]),
                "delay_min_median": float(quantiles[0.5]),
                "delay_min_p90": float(quantiles[0.9]),
                "share_there_by_next_opening": float(group["in_time"].mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    settings = load_settings()
    session = PoliteSession(settings.http_user_agent, settings.http_min_seconds_between_requests)
    start: date = datetime.now(UTC).date() - timedelta(days=WINDOW_DAYS)
    rows = amf_api.fetch_recent(session, list(all_isins(load_universe())), start)
    frame = pd.DataFrame([amf_api.normalise_api_row(row) for row in rows])
    # The API returns rows in changing order. Sorted, the same list always gives the same sample.
    frame = frame.drop_duplicates("doc_id").sort_values("doc_id").reset_index(drop=True)
    frame = frame[~frame["type_code"].map(classify_type_code).isin(ADMIN_CLASSES)]
    frame = frame.join(conservative_timestamp(frame)).dropna(subset="ts_utc")
    sample = frame.sample(min(SAMPLE_SIZE, len(frame)), random_state=SEED)
    measured = measure(session, sample)
    REPORT_PATH.write_text(
        "# How late is the official feed?\n\n"
        f"Random sample of {len(measured)} of the {len(frame)} non-administrative documents that "
        f"our firms\npublished since {start} (French and English versions count separately).\n"
        "Delay = upload time of the PDF on the server that the API links to, minus publication\n"
        "time, in minutes.\n\n"
        + markdown_table(summarise(measured))
        + f"\n\n{100 * measured['just_after_the_hour'].mean():.0f}% of the uploads happened in the "
        f"first {BATCH_MINUTES} minutes of an hour: the feed is filled in batches.\n\n"
        f"Measured {datetime.now(UTC):%Y-%m-%d %H:%M} UTC.\n"
    )
    print(REPORT_PATH.read_text())


if __name__ == "__main__":
    main()
