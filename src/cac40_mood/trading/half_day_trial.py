"""The half-day trial with pretend money: whom to buy, whom to short, and what came of it.

    uv run python -m cac40_mood.trading.half_day_trial picks 2026-12-31 Paris London Amsterdam
    uv run python -m cac40_mood.trading.half_day_trial results 2026-12-31 Paris London Amsterdam

Rules, fixed on 31 December 2026 before the first trade (DECISIONS #100):
- after a half-day, each city gets five shares to buy (the biggest fallers) and five to short (the
  biggest risers), out of the 40 most traded. In Paris the 40 are the members of the CAC 40;
- everything is opened at the next session's opening price and closed at that day's closing price,
  with the same amount in each share;
- a round trip costs 0.20% of the money traded, as in the test;
- the picks are committed before the opening, and every result is reported.

A few trades cannot prove or disprove anything: a single one swings by about 0.7% either way,
twice the average gain. So the other exchanges of `half_days_world.py` run along without being
part of the trial, which triples the number of cases. The trial shows whether the routine works in
real time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from cac40_mood.config import PROJECT_ROOT
from cac40_mood.data.universe import load_universe
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.half_days import (
    COST,
    HALF_DAYS_DIR,
    fetch,
    moves_of_most_traded,
    real_sessions,
)
from cac40_mood.trading.half_days_world import WORLD_DIR

TRIAL_DIR: Path = PROJECT_ROOT / "reports" / "half_day_trial"
PER_SIDE: int = 5
# Members of the CAC 40 that the main project leaves out (DECISIONS #3).
FOREIGN_MEMBERS: dict[str, str] = {
    "AIR.PA": "Airbus",
    "MT.AS": "ArcelorMittal",
    "STLAP.PA": "Stellantis",
}
LOOK_BACK: pd.Timedelta = pd.Timedelta(days=150)  # enough for 60 sessions


def share_names(city: str) -> dict[str, str]:
    """{symbol: name} of the shares that can take part."""
    if city == "Paris":
        universe = load_universe()
        return dict(zip(universe["yahoo_ticker"], universe["name"], strict=True)) | FOREIGN_MEMBERS
    path = HALF_DAYS_DIR / f"{city}.json"
    if not path.exists():
        path = WORLD_DIR / f"{city}.json"
    return json.loads(path.read_text())["shares"]


def picks(shares: pd.DataFrame, half_day: pd.Timestamp) -> pd.DataFrame:
    """The five biggest fallers to buy and the five biggest risers to short."""
    moves = moves_of_most_traded(shares).loc[half_day].dropna().sort_values()
    chosen = pd.concat([moves.head(PER_SIDE), moves.tail(PER_SIDE)[::-1]])
    sides = ["buy"] * PER_SIDE + ["short"] * PER_SIDE
    return pd.DataFrame(
        {"side": sides, "symbol": chosen.index, "move_pct": 100 * chosen.to_numpy()}
    )


def save_picks(half_day: pd.Timestamp, city: str) -> None:
    """Write one city's picks to a file that is committed before the next opening."""
    names = share_names(city)
    shares = real_sessions(fetch(sorted(names), str((half_day - LOOK_BACK).date())))
    last = shares["date"].max()
    if last != half_day:
        raise RuntimeError(f"{city}: the last session is {last.date()}, not {half_day.date()}")
    table = picks(shares, half_day)
    table.insert(2, "name", table["symbol"].map(names))
    TRIAL_DIR.mkdir(parents=True, exist_ok=True)
    table.round(2).to_csv(TRIAL_DIR / f"{half_day.date()}_{city}.csv", index=False)
    print(f"\n{city}\n{table.round(2).to_string(index=False)}")


def result(table: pd.DataFrame, shares: pd.DataFrame, half_day: pd.Timestamp) -> pd.DataFrame:
    """Add what each pick did from the opening to the close of the next session."""
    next_day = shares.loc[shares["date"] > half_day, "date"].min()
    prices = shares[shares["date"] == next_day].set_index("symbol")
    open_to_close = 100 * (prices["close"] / prices["open"] - 1)
    return table.assign(
        traded_on=next_day.date(), open_to_close_pct=table["symbol"].map(open_to_close)
    )


def save_result(half_day: pd.Timestamp, city: str) -> dict[str, object]:
    """Complete one city's file and return the trade's line for the overview."""
    path = TRIAL_DIR / f"{half_day.date()}_{city}.csv"
    table = pd.read_csv(path)
    shares = fetch(sorted(table["symbol"]), str(half_day.date()))
    done = result(table[["side", "symbol", "name", "move_pct"]], shares, half_day)
    done.round(2).to_csv(path, index=False)
    average = done.groupby("side")["open_to_close_pct"].mean()
    earned = (average["buy"] - average["short"]) / 2
    return {
        "half_day": half_day.date(),
        "city": city,
        "bought_pct": average["buy"],
        "shorted_pct": average["short"],
        "earned_pct": earned,
        "after_costs_pct": earned - COST,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["picks", "results"])
    parser.add_argument("half_day", type=pd.Timestamp)
    parser.add_argument("cities", nargs="+")
    asked = parser.parse_args()
    if asked.step == "picks":
        for city in asked.cities:
            save_picks(asked.half_day, city)
    else:
        print(markdown_table(pd.DataFrame([save_result(asked.half_day, c) for c in asked.cities])))


if __name__ == "__main__":
    main()
