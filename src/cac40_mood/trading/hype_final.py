"""The one final test of the hype short, on cases from 2025 and 2026.

    uv run python -m cac40_mood.trading.us_prices --final     # prices
    uv run python -m cac40_mood.trading.post_counts --final   # only if the model uses posts
    uv run python -m cac40_mood.trading.hype_final

Everything so far was chosen on cases up to 2024. The later prices are clean, and they stay clean
only until this runs, so these rules are committed before any price from 2025 on is loaded:
- model: with or without posts, whichever ranked more pairs of 2023 and 2024 correctly
  (`hype_posts.py`). It is fitted again on all cases of 2019 to 2024;
- picks: a case is sold short when the model's probability of a fall reaches the level that cut
  off the top third of the cases of 2019 to 2024. The level is known before the test;
- trade and costs: as in `hype.py`. Short at the next open, buy back 5 sessions after the jump,
  minus the fund IWM, 0.50% for the round trip and a borrowing fee of 50% a year;
- the one main number: the average pick after costs. It WORKS if the whole 95% range is above
  zero, it is PROMISING if only the average is, and otherwise it DOES NOT WORK;
- everything else in the report is detail and cannot change that verdict.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cac40_mood.config import PROJECT_ROOT
from cac40_mood.trading import hype, hype_posts
from cac40_mood.trading.backtest import markdown_table

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "13_hype_final.md"
TOP_SHARE: float = 1 / 3


def pick(study: pd.DataFrame, final: pd.DataFrame, features: tuple[str, ...]) -> pd.DataFrame:
    """Score the final cases with a model and a level that come from the study cases alone."""
    model = hype.fit_fall_model(study, features)
    level = hype.score(model, study).quantile(1 - TOP_SHARE)
    probability = hype.score(model, final)
    return final.assign(fall_probability=probability, picked=probability >= level)


def verdict(row: dict[str, float], costs: float) -> str:
    """The rule from the top of this file. `row` holds the picks before costs, in percent."""
    if row["ci_low_pct"] - 100 * costs > 0:
        return "WORKS"
    return "PROMISING" if row["mean_after_costs_pct"] > 0 else "DOES NOT WORK"


def main() -> None:
    study, final = hype.load_trades(), hype.load_trades(final=True)
    with_posts = hype_posts.usable(hype_posts.add_posts(study))
    features = hype_posts.better_features(with_posts)
    if features == hype_posts.ALL_FEATURES:
        study, final = with_posts, hype_posts.usable(hype_posts.add_posts(final))
    final = pick(study, final, features)
    fee = hype.cost(hype.MAIN_HOLD)
    picks = final[final["picked"]]
    groups = {
        "picks": picks,
        "all other cases": final[~final["picked"]],
    }
    main_row = hype.describe(picks[hype_posts.SHORT], picks["date"], fee)
    quality = hype.area_under_curve(final["fall_probability"], final[hype_posts.SHORT] > 0)
    text = "\n\n".join(
        [
            "# Final test of the hype short, 2025 and 2026",
            "Rules: `src/cac40_mood/trading/hype_final.py`, committed before any price from 2025\n"
            "on was loaded. Simulated. Positive = the short made money.\n"
            f"Model {'with' if features == hype_posts.ALL_FEATURES else 'without'} posts, "
            f"fitted on {len(study)} cases of 2019 to 2024. Final cases: {len(final)}.",
            f"## {verdict(main_row, fee)}",
            f"Average pick after costs: {main_row['mean_after_costs_pct']:+.2f}% "
            f"({main_row['ci_low_pct'] - 100 * fee:+.2f} to "
            f"{main_row['ci_high_pct'] - 100 * fee:+.2f}), {main_row['trades']} trades.",
            "## Details",
            hype_posts.short_table(groups),
            f"Share of (faller, non-faller) pairs ranked correctly: {100 * quality:.0f}%.",
            "Picks with other holding periods and with a stop at a 25% loss:",
            markdown_table(hype.follow_up_looks(picks)),
        ]
    )
    REPORT_PATH.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
