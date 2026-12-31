"""Follow-up look: must the half-day trade start at the very first price of the morning?

    uv run python -m cac40_mood.trading.half_days_hours

If the whole gain came in the first minutes, a trader who is a little late would get nothing, and
the opening price itself could be the reason for the result. Yahoo has hourly prices for the last
two years only, so this covers the half-days of 2025 and 2026 in Stockholm, London, Amsterdam and
New York. That is a small sample: the shape matters, not the exact numbers.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from cac40_mood.config import PROJECT_ROOT
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.half_day_trial import picks
from cac40_mood.trading.half_days import HALF_DAYS_DIR, MARKETS, real_sessions
from cac40_mood.trading.screen import summary

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "21_half_days_hours.md"
HOURS_DIR: Path = HALF_DAYS_DIR / "hours"
FIRST_DAY: pd.Timestamp = pd.Timestamp("2025-01-03")  # the oldest hourly prices at Yahoo
LATEST_ENTRY: int = 4  # hours after the opening


def hourly(symbols: list[str], day: pd.Timestamp, path: Path) -> pd.DataFrame:
    """Hourly prices of one day: symbol, time, open, close. Kept on disk."""
    if not path.exists():
        raw = yf.download(
            symbols,
            start=str(day.date()),
            end=str((day + pd.Timedelta(days=1)).date()),
            interval="60m",
            ignore_tz=True,
            auto_adjust=False,
            group_by="ticker",
            progress=False,
        )
        tables = [
            pd.DataFrame(
                {
                    "symbol": symbol,
                    "time": raw.index,
                    "open": raw[symbol]["Open"].to_numpy(),
                    "close": raw[symbol]["Close"].to_numpy(),
                }
            )
            for symbol in symbols
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(tables, ignore_index=True).to_parquet(path)
    return pd.read_parquet(path)


def earned_by_entry(table: pd.DataFrame, bars: pd.DataFrame) -> dict[int, float]:
    """The trade's result until the close, when it starts 0, 1, 2 ... hours after the opening."""
    opens = bars.pivot_table(index="time", columns="symbol", values="open")
    closes = bars.pivot_table(index="time", columns="symbol", values="close")
    last = closes.ffill().iloc[-1]
    sides = table.set_index("symbol")["side"]
    results = {}
    for hour in range(LATEST_ENTRY + 1):
        until_close = last / opens.bfill().iloc[hour] - 1
        average = until_close.groupby(sides).mean()
        results[hour] = (average["buy"] - average["short"]) / 2
    return results


def main() -> None:
    rows = []
    for city, market in MARKETS.items():
        shares = real_sessions(pd.read_parquet(HALF_DAYS_DIR / f"{city}.parquet"))
        sessions = pd.DatetimeIndex(sorted(shares["date"].unique()))
        for days in market.half_days(range(2024, 2027)).values():
            for half_day in sessions.intersection(pd.DatetimeIndex(days)):
                later = sessions[sessions > half_day]
                if len(later) == 0 or later[0] < FIRST_DAY:
                    continue
                table = picks(shares, half_day)
                path = HOURS_DIR / f"{city}_{later[0].date()}.parquet"
                bars = hourly(sorted(table["symbol"]), later[0], path)
                rows.append({"city": city, "date": later[0], **earned_by_entry(table, bars)})
    results = pd.DataFrame(rows)
    lines = [
        {
            "starts": "at the opening" if hour == 0 else f"{hour} h later",
            **summary(results[hour], results["date"].astype(str)),
            "wins_pct": 100 * (results[hour] > 0).mean(),
        }
        for hour in range(LATEST_ENTRY + 1)
    ]
    text = "\n\n".join(
        [
            "# Must the half-day trade start at the first price of the morning?",
            "Follow-up look with hourly prices, half-days of 2025 and 2026 in four cities, in\n"
            "percent per euro traded, before costs: `src/cac40_mood/trading/half_days_hours.py`.",
            markdown_table(pd.DataFrame(lines)),
        ]
    )
    REPORT_PATH.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
