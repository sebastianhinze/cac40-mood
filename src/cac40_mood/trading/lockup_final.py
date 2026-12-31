"""The one final test of the lock-up short: trades that end in 2025 and 2026.

    uv run python -m cac40_mood.trading.lockup_final --lists   # filing lists of 2025 and 2026
    uv run python -m cac40_mood.trading.lockup_final --count   # how many trades, no results
    uv run python -m cac40_mood.trading.lockup_final --run     # once, only after Sebastian's OK

Rules, committed before any result of these trades was looked at:
- the trade and its filters are those of `lockup.py`. No model, because it did not help;
- trades: shares with an offering, listed from 5 July 2024 to 1 July 2026, so that their three
  weeks before day 180 end between January 2025 and December 2026. Listings of the second half of
  August 2024 are missing, because the two price downloads leave a gap there;
- two questions, both answered on these trades:
  1. Is the fall there again? The short in the window is compared with the same trade at other
     ages, with filters that only use the past (`lockup_checks.other_ages_gap`). Yes means above
     zero with a p-value below 0.05.
  2. Is anything left? The average after 0.50% costs and a borrowing fee of 30% a year, together
     2.2% per trade. The fee is a guess. Published examples of well-known new shares are 20 to 40%
     a year, some are above 100%. Yes means above zero;
- trades that start in the same month count as related, because a trade lasts three weeks;
- verdict: WORTH A TRIAL with pretend money if both answers are yes. UNCLEAR if both numbers are
  above zero but the first one is not significant. DROPPED otherwise. In no case is another
  window, filter or subgroup tried on these years;
- shown next to it, without a verdict: the result before the fee, large shares alone, other new
  shares on the same days, and all three periods together.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cac40_mood.config import PROJECT_ROOT
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.hype import FINAL_PRICES_DIR, ROUND_TRIP_COST, load_prices
from cac40_mood.trading.lockup import (
    WINDOW_DAYS,
    download_lists,
    new_shares,
    offering_trades,
    older_sample,
    study_sample,
)
from cac40_mood.trading.lockup_checks import other_ages_gap, same_day_gap, share_days
from cac40_mood.trading.screen import summary

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "26_lockup_final.md"
FIRST_LISTING: pd.Timestamp = pd.Timestamp("2024-07-05")
LAST_LISTING: pd.Timestamp = pd.Timestamp("2026-07-01")
FEE_PER_YEAR: float = 0.30
COSTS: float = ROUND_TRIP_COST + FEE_PER_YEAR * WINDOW_DAYS / 365


def final_prices() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prices of 2025 and 2026. The weeks before September 2024 come from the study's folder.

    They are only needed for the first trading day. No trade reaches across the two downloads.
    """
    early, _ = load_prices()
    late, fund = load_prices(FINAL_PRICES_DIR)
    before = early[early["date"] < late["date"].min()]
    return pd.concat([before, late], ignore_index=True).sort_values(["symbol", "date"]), fund


def by_month(returns: pd.Series, dates: pd.Series) -> dict[str, float]:
    """Mean with its interval. Trades that start in the same month count as related."""
    return summary(returns, dates.dt.strftime("%Y-%m"))


def rows(name: str, trade: pd.DataFrame) -> list[dict[str, object]]:
    """The average result after all costs, and before the borrowing fee."""
    dates = trade["date"]
    return [
        {
            "trades": name,
            "result": "after costs and fee",
            **by_month(trade["short"] - COSTS, dates),
        },
        {
            "trades": name,
            "result": "after costs, before the fee",
            **by_month(trade["short"] - ROUND_TRIP_COST, dates),
        },
    ]


def verdict(fall: dict[str, float], after_all_pct: float) -> str:
    """The rule of the docstring: is the fall there again, and is anything left of it?"""
    if fall["more_in_window_pct"] <= 0 or after_all_pct <= 0:
        return "DROPPED"
    return "WORTH A TRIAL" if fall["p_value"] < 0.05 else "UNCLEAR"


def dangers(trade: pd.DataFrame) -> pd.DataFrame:
    """How a single short can go: typical, best and worst result, and jumps on the way."""
    after = trade["short"] - COSTS
    return pd.DataFrame(
        [
            {
                "median_pct": 100 * after.median(),
                "wins_pct": 100 * (after > 0).mean(),
                "best_pct": 100 * after.max(),
                "worst_pct": 100 * after.min(),
                "rose_25_on_the_way_pct": 100 * (trade["highest"] > 0.25).mean(),
                "rose_100_on_the_way_pct": 100 * (trade["highest"] > 1.0).mean(),
            }
        ]
    )


def report() -> str:
    """The verdict first, then the two answers, then everything else."""
    shares, fund = final_prices()
    sample = new_shares(shares, fund, FIRST_LISTING, LAST_LISTING)
    final = offering_trades(sample)
    everything = pd.concat(
        [offering_trades(older_sample()), offering_trades(study_sample()), final]
    )
    fall, results = other_ages_gap(sample), rows("2025 and 2026", final)
    large = rows("2025 and 2026, over 20M dollars a day", final[final["dollars"] >= 20e6])
    days = share_days(shares[shares["symbol"].isin(sample[1])], fund)
    return "\n".join(
        [
            "# The final test of the lock-up short: 2025 and 2026",
            "",
            "Rules: `src/cac40_mood/trading/lockup_final.py`, committed before the run. Simulated,",
            "in percent per dollar traded, against the small-company fund.",
            "",
            f"**{verdict(fall, results[0]['mean_pct'])}**",
            "",
            "## 1. Is the fall there again? In the window against other ages, before costs",
            "",
            markdown_table(pd.DataFrame([fall])),
            "",
            "## 2. Is anything left? The first line decides",
            "",
            markdown_table(
                pd.DataFrame([*results, *large, *rows("all listings since 2000", everything)])
            ),
            "",
            "## Single trades, after costs and fee",
            "",
            markdown_table(dangers(final)),
            "",
            "## Against other new shares on the same days, per three weeks, before costs",
            "",
            markdown_table(pd.DataFrame([same_day_gap(days)])),
            "",
        ]
    )


def count() -> pd.Series:
    """How many trades start in each quarter. Results are thrown away unseen."""
    sample = new_shares(*final_prices(), FIRST_LISTING, LAST_LISTING)
    return offering_trades(sample)["date"].dt.to_period("Q").value_counts().sort_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    step = parser.add_mutually_exclusive_group(required=True)
    for name in ("lists", "count", "run"):
        step.add_argument(f"--{name}", action="store_true")
    asked = parser.parse_args()
    if asked.lists:
        download_lists(range(2025, 2027))
    elif asked.count:
        cases = count()
        print(f"{cases.to_string()}\n{cases.sum()} trades in all")
    elif REPORT_PATH.exists():
        print("The final test was already run. Its report stays as it is.")
    else:
        text = report()
        REPORT_PATH.write_text(text)
        print(text)


if __name__ == "__main__":
    main()
