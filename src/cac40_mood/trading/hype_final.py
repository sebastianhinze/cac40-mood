"""The one final test of the hype short, on cases from 2025 and 2026.

    uv run python -m cac40_mood.trading.us_prices --final     # prices
    uv run python -m cac40_mood.trading.hype_final --check    # price errors, shows no result
    uv run python -m cac40_mood.trading.hype_final

Everything so far was chosen on cases up to 2024. The later prices are clean, and they stay clean
only until this runs, so these rules are committed before any price from 2025 on is loaded:
- model: price and trading volume only (`hype.py`), fitted again on all cases of 2019 to 2024.
  Posts on X (`hype_posts.py`) and sales of new shares (`hype_sales.py`) did not help, so both
  stay out. My first version of these rules would have let the posts in, because they ranked 0.2
  points more pairs correctly. I decided against that before the new prices were loaded;
- picks: a case is sold short when the model's probability of a fall reaches the level that cut
  off the top third of the cases of 2019 to 2024. The level is known before the test;
- trade and costs: as in `hype.py`. Short at the next open, buy back 5 sessions after the jump,
  minus the fund IWM, 0.50% for the round trip and a borrowing fee of 50% a year;
- price errors: cases with a price of zero are dropped, as in `hype.py`. A split that Yahoo forgot
  to adjust would look like a huge jump, so every one-day move above +400% or below -80% inside a
  case is looked up before the result is known. The case is dropped only if the move is such a
  split, and it is named in the report;
- the one main number: the average pick after costs. It WORKS if the whole 95% range is above
  zero, it is PROMISING if only the average is, and otherwise it DOES NOT WORK;
- everything else in the report is detail and cannot change that verdict.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cac40_mood.config import PROJECT_ROOT
from cac40_mood.trading import hype
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.hype_posts import SHORT, short_table

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "14_hype_final.md"
TOP_SHARE: float = 1 / 3
HUGE_RISE: float = 4.0  # +400% in a day
HUGE_FALL: float = -0.8
# (symbol, last day of the jump) of the cases with a split that Yahoo did not adjust.
FORGOTTEN_SPLITS: tuple[tuple[str, str], ...] = ()


def huge_moves(measures: pd.DataFrame, cases: pd.DataFrame) -> pd.DataFrame:
    """One-day moves inside the cases that are so large that they may be a price error."""
    rows = []
    for case in cases.itertuples():
        share = measures[measures["symbol"] == case.symbol].reset_index(drop=True)
        last_jump_day = int(share.index[share["date"] == case.date][0])
        first, last = last_jump_day - hype.RUN_DAYS + 1, last_jump_day + max(hype.HOLD_DAYS)
        inside = share.iloc[max(first, 0) : last + 1]
        huge = inside[(inside["day"] > HUGE_RISE) | (inside["day"] < HUGE_FALL)]
        rows += [
            {"symbol": case.symbol, "case": case.date, "day": move.date, "move": move.day}
            for move in huge.itertuples()
        ]
    return pd.DataFrame(rows, columns=["symbol", "case", "day", "move"])


def without_forgotten_splits(cases: pd.DataFrame) -> pd.DataFrame:
    """Drop the cases that the hand check found to be price errors."""
    named = [
        (case.symbol, str(case.date.date())) in FORGOTTEN_SPLITS for case in cases.itertuples()
    ]
    return cases[[not is_error for is_error in named]].reset_index(drop=True)


def pick(study: pd.DataFrame, final: pd.DataFrame) -> pd.DataFrame:
    """Score the final cases with a model and a level that come from the study cases alone."""
    model = hype.fit_fall_model(study)
    level = hype.score(model, study).quantile(1 - TOP_SHARE)
    probability = hype.score(model, final)
    return final.assign(fall_probability=probability, picked=probability >= level)


def verdict(row: dict[str, float], costs: float) -> str:
    """The rule from the top of this file. `row` holds the picks before costs, in percent."""
    if row["ci_low_pct"] - 100 * costs > 0:
        return "WORKS"
    return "PROMISING" if row["mean_after_costs_pct"] > 0 else "DOES NOT WORK"


def report(study: pd.DataFrame, final: pd.DataFrame, broken: int) -> str:
    """The verdict first, then the details that cannot change it."""
    scored = pick(study, final)
    picks = scored[scored["picked"]]
    fee = hype.cost(hype.MAIN_HOLD)
    main_row = hype.describe(picks[SHORT], picks["date"], fee)
    quality = hype.area_under_curve(scored["fall_probability"], scored[SHORT] > 0)
    errors = ", ".join(f"{symbol} {day}" for symbol, day in FORGOTTEN_SPLITS) or "none"
    return "\n\n".join(
        [
            "# Final test of the hype short, 2025 and 2026",
            "Rules: `src/cac40_mood/trading/hype_final.py`, committed before any price from 2025\n"
            "on was loaded. Simulated. Positive = the short made money.\n"
            f"Price-and-volume model, fitted on {len(study)} cases of 2019 to 2024. "
            f"Final cases: {len(final)}.\n"
            f"Dropped for a price of zero: {broken}. Dropped for a split that Yahoo did not "
            f"adjust: {errors}.",
            f"## {verdict(main_row, fee)}",
            f"Average pick after costs: {main_row['mean_after_costs_pct']:+.2f}% "
            f"({main_row['ci_low_pct'] - 100 * fee:+.2f} to "
            f"{main_row['ci_high_pct'] - 100 * fee:+.2f}), {main_row['trades']} trades.",
            "## Details",
            short_table(
                {"picks": picks, "not picked": scored[~scored["picked"]], "all cases": scored}
            ),
            f"Share of (faller, non-faller) pairs ranked correctly: {100 * quality:.0f}%. "
            "A coin gets 50%.",
            "Picks with other holding periods and with a stop at a 25% loss:",
            markdown_table(hype.follow_up_looks(picks)),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="only list possible price errors")
    only_check = parser.parse_args().check
    shares, fund = hype.load_prices(hype.FINAL_PRICES_DIR)
    measures = hype.add_measures(shares)
    everything = hype.trades_after_hype(measures, fund, hype.FIRST_FINAL_EVENT)
    final = hype.without_broken_prices(everything)
    if only_check:
        print(f"Cases: {len(final)}. One-day moves to look up:")
        print(huge_moves(measures, final).to_string())
        return
    text = report(
        hype.load_trades(), without_forgotten_splits(final), broken=len(everything) - len(final)
    )
    REPORT_PATH.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
