"""Do sales of new shares tell which hyped shares fall?

    uv run python -m cac40_mood.trading.share_sales   # the lists of filings
    uv run python -m cac40_mood.trading.hype_sales

The idea: a sudden jump is the best moment for a company to sell new shares, and more shares push
the price down. Companies that sold shares before are likely to do it again. To sell, a company
must publish a prospectus (form 424B). Before that it needs a registration (forms S-1 and S-3, or
F-1 and F-3 for foreign companies). Big holders who want to sell need the same papers.

Rules, committed before any list of filings was downloaded:
- cases: those of `hype.py`, 2019 to 2024. A case is left out if the company filed nothing at all
  in the 365 days up to the jump's last day. It then filed under another number at the time;
- only filings dated up to the jump's last day count. The SEC gives a paper that arrives after
  17:30 in New York the date of the next working day, so all of them were public hours before our
  trade at the next open;
- three numbers per case: a prospectus in the 7 days of the jump (is somebody selling into the
  hype?), how many came in the rest of the 365 days (is selling a habit?) and whether a
  registration was filed in the 365 days (are more sales allowed?);
- main number 1, nothing fitted: the 5-session short for companies with a prospectus in the 365
  days minus the short for all others;
- main number 2: the model of `hype.py` with the three numbers added against the model without
  them, both fitted on 2019 to 2022 and judged on the same cases of 2023 and 2024, exactly as in
  `hype_posts.py`;
- Holm over the two main numbers. All other tables are details. One of them looks into the future
  on purpose: it compares cases with and without a prospectus in the 7 days AFTER the jump. It
  shows whether the idea makes sense, but nobody can trade on it;
- this is the third model judged on 2023 and 2024, after price alone and posts. Every try makes a
  lucky hit more likely, so a good result here still has to pass the final test. What goes into
  that test is written down before any price from 2025 on is loaded.

The table under "Follow-up look" was added after the first results were seen. It explains them and
does not count as evidence of its own.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cac40_mood.config import PROJECT_ROOT
from cac40_mood.trading import hype
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.hype_posts import (
    JUMP_DAYS,
    most_likely_third,
    ranking_gain,
    short_gap,
    short_table,
)
from cac40_mood.trading.screen import holm
from cac40_mood.trading.share_sales import FILINGS_PATH

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "13_hype_share_sales.md"
LOOK_BACK_DAYS: int = 365
DAYS_AFTER: int = 7
PROSPECTUS: str = "424B"  # 424B1 to 424B8 are all kinds of prospectus
REGISTRATIONS: tuple[str, ...] = ("S-1", "S-3", "S-3ASR", "F-1", "F-3", "F-3ASR")
SALE_FEATURES: tuple[str, ...] = ("sells_into_jump", "log_sales_before", "registered")
ALL_FEATURES: tuple[str, ...] = (*hype.FEATURES, *SALE_FEATURES)


def filed_between(filings: pd.DataFrame, day: pd.Timestamp, first: int, last: int) -> pd.DataFrame:
    """Filings dated `first` to `last` days after `day`. Negative numbers are days before it."""
    distance = (filings["filed"] - day).dt.days
    return filings[distance.between(first, last)]


def prospectuses(filings: pd.DataFrame) -> int:
    """How many papers for selling shares are among these filings."""
    return int(filings["form"].str.startswith(PROSPECTUS).sum())


def sale_measures(day: pd.Timestamp, filings: pd.DataFrame) -> dict[str, float]:
    """The three numbers of one case. Filings dated after `day` are never looked at."""
    in_jump = filed_between(filings, day, 1 - JUMP_DAYS, 0)
    before = filed_between(filings, day, 1 - LOOK_BACK_DAYS, -JUMP_DAYS)
    year = pd.concat([before, in_jump])
    # "/A" marks a corrected version of the same form.
    registered = year["form"].str.removesuffix("/A").isin(REGISTRATIONS)
    return {
        "filings_past_year": len(year),
        "sells_into_jump": float(prospectuses(in_jump) > 0),
        "log_sales_before": np.log1p(prospectuses(before)),
        "registered": float(registered.any()),
        "sold_past_year": float(prospectuses(year) > 0),
    }


def add_sales(trades: pd.DataFrame, filings: pd.DataFrame) -> pd.DataFrame:
    """Join the sale numbers to every case. `sold_after` looks ahead and is never a feature."""
    by_symbol = dict(list(filings.groupby("symbol")))
    nothing = filings.iloc[:0]
    rows = []
    for trade in trades.to_dict("records"):
        own = by_symbol.get(trade["symbol"], nothing)
        after = filed_between(own, trade["date"], 1, DAYS_AFTER)
        measures = sale_measures(trade["date"], own)
        rows.append({**trade, **measures, "sold_after": float(prospectuses(after) > 0)})
    return pd.DataFrame(rows)


def usable(cases: pd.DataFrame) -> pd.DataFrame:
    """Without the companies that filed under another number at the time."""
    return cases[cases["filings_past_year"] > 0].reset_index(drop=True)


def gap_by_holding(cases: pd.DataFrame, sold: pd.Series) -> pd.DataFrame:
    """Does the difference grow if the short is held longer? New shares may weigh down slowly."""
    rows = []
    for hold in hype.HOLD_DAYS:
        gap = short_gap(cases, sold, f"short_{hold}")
        rows.append(
            {
                "hold_sessions": hold,
                "prospectus_mean_pct": 100 * cases.loc[sold, f"short_{hold}"].mean(),
                "others_mean_pct": 100 * cases.loc[~sold, f"short_{hold}"].mean(),
                "assumed_costs_pct": 100 * hype.cost(hold),
                "difference_points": gap["mean_pct"],
                "ci_low": gap["ci_low_pct"],
                "ci_high": gap["ci_high_pct"],
                "p_value": gap["p_value"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    trades = hype.load_trades()
    joined = add_sales(trades, pd.read_parquet(FILINGS_PATH))
    cases = usable(joined)
    sold, after = cases["sold_past_year"] == 1, cases["sold_after"] == 1
    early = cases["date"] < hype.MODEL_SPLIT
    first, second = short_gap(cases, sold), ranking_gain(cases, ALL_FEATURES)
    first["holm"], second["holm"] = holm([first["p_value"], second["p_value"]])
    text = "\n\n".join(
        [
            "# Hyped US shares: do sales of new shares tell which ones fall?",
            "Rules: `src/cac40_mood/trading/hype_sales.py`, committed before any list of filings\n"
            "was downloaded. Simulated, 2019 to 2024. Positive = the short made money.\n"
            f"Cases: {len(trades)}. Left out because the company filed under another number at "
            f"the time: {len(joined) - len(cases)}.",
            "## Two main numbers",
            "1. Short for companies with a prospectus in the past year minus all others: "
            f"{first['mean_pct']:+.2f} points "
            f"({first['ci_low_pct']:+.2f} to {first['ci_high_pct']:+.2f}), "
            f"p = {first['p_value']:.3f}, Holm p = {first['holm']:.3f}, {first['n']} cases.\n"
            f"2. Pairs ranked correctly in 2023 and 2024: {second['with']:.1f}% with share sales, "
            f"{second['without']:.1f}% without. Gain {second['gain']:+.1f} points "
            f"({second['ci_low']:+.1f} to {second['ci_high']:+.1f}), "
            f"p = {second['p_value']:.3f}, Holm p = {second['holm']:.3f}, {second['n']} cases.",
            "## Details",
            "By what the company had filed up to the jump's last day:",
            short_table(
                {
                    "prospectus in the past year": cases[sold],
                    "of these: during the jump": cases[cases["sells_into_jump"] == 1],
                    "registration only": cases[~sold & (cases["registered"] == 1)],
                    "neither": cases[~sold & (cases["registered"] == 0)],
                }
            ),
            "Prospectus in the past year, by period:",
            short_table(
                {
                    "2019 to 2022": cases[early & sold],
                    "2023 and 2024": cases[~early & sold],
                }
            ),
            "The third of 2023 and 2024 that each model is most sure about:",
            short_table(
                {
                    "without share sales": most_likely_third(cases, hype.FEATURES),
                    "with share sales": most_likely_third(cases, ALL_FEATURES),
                }
            ),
            "What the model with share sales learned from 2019 to 2022 (plus = a fall is more "
            "likely):",
            markdown_table(hype.model_weights(cases, ALL_FEATURES)),
            "## Does the idea make sense? (looks into the future, can't be traded)",
            f"A new prospectus within {DAYS_AFTER} days after the jump: "
            f"{100 * after[sold].mean():.0f}% of the companies that had one in the past year, "
            f"{100 * after[~sold].mean():.0f}% of the others.",
            short_table({"prospectus after the jump": cases[after], "none": cases[~after]}),
            "## Follow-up look (added after seeing the results above)",
            "Main number 1 for other holding periods:",
            markdown_table(gap_by_holding(cases, sold)),
        ]
    )
    REPORT_PATH.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
