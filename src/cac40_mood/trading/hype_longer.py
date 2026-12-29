"""Is it better to hold the hype short for two or four weeks? A follow-up after the final test.

    uv run python -m cac40_mood.trading.hype_longer

The verdict of the final test stands (`reports/14_hype_final.md`): held for 5 sessions, the picks
of 2025 and 2026 earned next to nothing after costs. But a detail table showed far better numbers
for 10 and 20 sessions, and the same had been seen for 2023 and 2024 before that test
(`reports/11_hype_short.md`). This module looks closer, only to decide whether new cases are worth
watching. It is no clean test, because I chose the question after seeing those numbers.

How to read it:
- picks of 2019 to 2022: the third that the model finds most likely to fall. The model was fitted
  on these years, so they flatter it. Picks of 2023 and 2024: the same model on years it had not
  seen. Picks of 2025 and 2026: those of the final test;
- trades that are held this long overlap, so all cases of the same month count as related;
- a short that doubles has lost the whole stake, and no broker waits longer than that. The rows
  "out if it doubles" buy back at twice the entry price, or at the open if the share jumps over it;
- a put option gains when the share falls and can never lose more than its price. The last table
  shows what a put at the entry price that runs for 20 sessions would have paid out. That is the
  most it may cost, because we have no old option prices;
- costs are guesses, as in `hype.py`: 0.50% for the round trip plus a borrowing fee of 50% a year.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from cac40_mood.config import PROJECT_ROOT
from cac40_mood.trading import hype, hype_final
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.screen import row_from, summary

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "15_hype_hold_longer.md"
LONG_HOLDS: tuple[int, ...] = (10, 20)
LONGEST: int = 20
PERIODS: tuple[tuple[str, str, str], ...] = (
    ("2019 to 2022", "2019-01-01", "2022-12-31"),
    ("2023 and 2024", "2023-01-01", "2024-12-31"),
    ("2025 and 2026", "2025-01-01", "2026-12-31"),
)


def paths(measures: pd.DataFrame, cases: pd.DataFrame) -> pd.DataFrame:
    """Per case, 20 sessions: the worst moment, the short that ends when it doubles, and a put."""
    own = measures[measures["symbol"].isin(cases["symbol"])]
    by_symbol = {symbol: share.reset_index(drop=True) for symbol, share in own.groupby("symbol")}
    rows = []
    for case in cases.itertuples():
        share = by_symbol[case.symbol]
        entry_day = int(share.index[share["date"] == case.date][0]) + 1
        held = share.iloc[entry_day : entry_day + LONGEST]
        entry = held["open"].iloc[0]
        doubled = np.flatnonzero(held["high"] >= 2 * entry)
        result = getattr(case, f"short_{LONGEST}")
        if len(doubled):
            result = -(max(2 * entry, held["open"].iloc[doubled[0]]) / entry - 1)
        rows.append(
            {
                "worst_moment_20": held["high"].max() / entry - 1,
                "short_20_out": result,
                "put_pays": max(0.0, 1 - held["close"].iloc[-1] / entry),
            }
        )
    return pd.DataFrame(rows, index=cases.index)


def top_third(scored: pd.DataFrame) -> pd.Series:
    """The third with the highest probability of a fall, as in report 11."""
    return scored["fall_probability"] > scored["fall_probability"].quantile(2 / 3)


def all_cases() -> pd.DataFrame:
    """Every case of all three periods with its pick flag and its path."""
    study, final = hype.load_trades(), hype.load_trades(final=True)
    early = study[study["date"] < hype.MODEL_SPLIT]
    early = early.assign(fall_probability=hype.score(hype.fit_fall_model(early), early))
    middle = hype.fall_probability(study)
    parts = [part.assign(picked=top_third(part)) for part in (early, middle)]
    study = pd.concat(parts, ignore_index=True)
    final = hype_final.pick(hype.load_trades(), hype_final.without_forgotten_splits(final))
    tables = []
    for cases, folder in ((study, hype.US_PRICES_DIR), (final, hype.FINAL_PRICES_DIR)):
        shares, _ = hype.load_prices(folder)
        measures = hype.add_measures(shares[shares["symbol"].isin(cases["symbol"])])
        tables.append(cases.join(paths(measures, cases)))
    return pd.concat(tables, ignore_index=True)


def months(cases: pd.DataFrame) -> pd.Series:
    """The month of each case, the unit that counts as related."""
    return cases["date"].dt.to_period("M").astype(str)


def row(name: str, cases: pd.DataFrame, column: str, hold: int) -> dict[str, object]:
    """One line of a table: the average short of a group, before and after assumed costs."""
    result = summary(cases[column], months(cases))
    return {
        "cases": name,
        "hold": hold,
        "trades": result["n"],
        "mean_pct": result["mean_pct"],
        "ci_low_pct": result["ci_low_pct"],
        "ci_high_pct": result["ci_high_pct"],
        "median_pct": 100 * cases[column].median(),
        "wins_pct": 100 * (cases[column] > 0).mean(),
        "worst_pct": 100 * cases[column].min(),
        "mean_after_costs_pct": result["mean_pct"] - 100 * hype.cost(hold),
        "break_even_fee_pct_a_year": 100
        * (result["mean_pct"] / 100 - hype.ROUND_TRIP_COST)
        * 252
        / hold,
    }


def picks_minus_others(name: str, cases: pd.DataFrame, hold: int) -> dict[str, object]:
    """Does the model add anything, or do all hyped shares fall when one waits long enough?"""
    picked = cases["picked"].astype(float).rename("picked")
    groups = pd.factorize(months(cases))[0]
    fit = sm.OLS(cases[f"short_{hold}"], sm.add_constant(picked)).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    gap = row_from(fit.params["picked"], fit.bse["picked"], len(cases))
    return {
        "period": name,
        "hold": hold,
        "difference_points": gap["mean_pct"],
        "ci_low": gap["ci_low_pct"],
        "ci_high": gap["ci_high_pct"],
        "p_value": gap["p_value"],
    }


def put_row(name: str, cases: pd.DataFrame) -> dict[str, object]:
    """What a put at the entry price would have paid on average, in percent of the share price."""
    result = summary(cases["put_pays"], months(cases))
    return {
        "cases": name,
        "trades": result["n"],
        "put_pays_pct": result["mean_pct"],
        "ci_low_pct": result["ci_low_pct"],
        "ci_high_pct": result["ci_high_pct"],
        "pays_nothing_pct": 100 * (cases["put_pays"] == 0).mean(),
    }


def main() -> None:
    cases = all_cases()
    periods = {name: cases[cases["date"].between(first, last)] for name, first, last in PERIODS}
    groups, gaps, closer, puts = [], [], [], []
    for name, part in periods.items():
        picks = part[part["picked"]]
        for hold in LONG_HOLDS:
            column = f"short_{hold}"
            groups += [
                row(f"picks, {name}", picks, column, hold),
                row(f"not picked, {name}", part[~part["picked"]], column, hold),
            ]
            gaps.append(picks_minus_others(name, part, hold))
        puts += [
            put_row(f"picks, {name}", picks),
            put_row(f"not picked, {name}", part[~part["picked"]]),
        ]
        without_best = picks.sort_values("short_20").iloc[:-5]
        closer += [
            row(f"picks, {name}, out if it doubles", picks, "short_20_out", LONGEST),
            row(f"picks, {name}, without the 5 best", without_best, "short_20", LONGEST),
        ]
    danger = [
        f"{name}: {100 * (part.loc[part['picked'], 'worst_moment_20'] >= 1).mean():.0f}%"
        for name, part in periods.items()
    ]
    text = "\n\n".join(
        [
            "# Hype short: is it better to hold for two or four weeks?",
            "A follow-up after the final test, so this is a hint and not a proof. The question\n"
            "was chosen after seeing the numbers. Rules: `src/cac40_mood/trading/hype_longer.py`.\n"
            "Simulated. Positive = the short made money. Ranges treat a month as one unit.",
            markdown_table(pd.DataFrame(groups)),
            "## Do the picks do better than the other cases?",
            markdown_table(pd.DataFrame(gaps)),
            "## A closer look at the picks, 20 sessions",
            markdown_table(pd.DataFrame(closer)),
            "Picks that at least doubled at some moment within the 20 sessions: "
            + ", ".join(danger)
            + ".",
            "## What a put at the entry price would have paid after 20 sessions",
            "In percent of the share price. A put that costs more than that loses on average.",
            markdown_table(pd.DataFrame(puts)),
        ]
    )
    REPORT_PATH.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
