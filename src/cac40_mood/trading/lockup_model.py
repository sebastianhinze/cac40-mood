"""Which new shares fall the most before their insiders may sell?

    uv run python -m cac40_mood.trading.lockup_model

`lockup.py` shorts every new share with an offering in the three weeks before day 180. A model
should tell which of them fall the most. It knows four things on the evening before the trade:
- since_listing: how much the share has moved since the close of its first day. Insiders who sit
  on a big gain have more reason to sell;
- month: how much it beat the small-company fund in the 20 sessions before. Others may already be
  selling ahead of the insiders;
- swing: its usual daily move. Wild shares attract gamblers, and gamblers leave;
- dollars: the money traded in it per day. Big shares are easy to short, so they may be priced
  better.
It is a plain linear regression of the short's result on these four numbers.

Rules, committed before the first fit:
- the model learns from the older listings (July 2000 to October 2018) and is judged on the later
  ones (November 2018 to 2024). It never sees those while learning, not even for the average and
  the spread that put the four numbers on one scale;
- results beyond 50% either way count as 50% while learning, so that single shares do not rule;
- main number: the later listings are split into two halves by the model's forecast. The model
  HELPS if the upper half makes more than the lower half with a p-value below 0.05. Trades that
  start in the same week count as related;
- a final test would use trades that start in 2025 and 2026. It waits for Sebastian's OK.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from cac40_mood.config import PROJECT_ROOT
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.lockup import detail_row, main_window, older_sample, study_sample

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "24_lockup_model.md"
FEATURES: list[str] = ["since_listing", "month", "swing", "dollars"]
MAX_RESULT: float = 0.50


def known_before(trade: pd.DataFrame) -> pd.DataFrame:
    """The four inputs. Money and price changes go in as logs, so that doubling counts the same."""
    return pd.DataFrame(
        {
            "since_listing": np.log1p(trade["since_listing"]),
            "month": np.log1p(trade["month"]),
            "swing": np.log(trade["swing"]),
            "dollars": np.log(trade["dollars"]),
        }
    )


def fit(trade: pd.DataFrame) -> tuple[sm.regression.linear_model.RegressionResults, pd.DataFrame]:
    """Regression of the result on the inputs, and the scale (average and spread) it was put on."""
    known = known_before(trade)
    scale = known.agg(["mean", "std"])
    inputs = sm.add_constant((known - scale.loc["mean"]) / scale.loc["std"])
    return sm.OLS(trade["short"].clip(-MAX_RESULT, MAX_RESULT), inputs).fit(), scale


def forecast(
    model: sm.regression.linear_model.RegressionResults, scale: pd.DataFrame, trade: pd.DataFrame
) -> pd.Series:
    """What the model expects the short to make, with the scale of the years it learned from."""
    inputs = (known_before(trade) - scale.loc["mean"]) / scale.loc["std"]
    return model.predict(sm.add_constant(inputs, has_constant="add"))


def halves(trade: pd.DataFrame, expected: pd.Series) -> pd.DataFrame:
    """Results of the two halves, and the gap between them with its p-value."""
    upper = expected > expected.median()
    weeks = pd.factorize(trade["date"].dt.strftime("%G-%V"))[0]
    gap = sm.OLS(trade["short"], sm.add_constant(upper.astype(float))).fit(
        cov_type="cluster", cov_kwds={"groups": weeks}
    )
    rows = pd.DataFrame(
        [
            detail_row("upper half (model expects more)", trade[upper]),
            detail_row("lower half", trade[~upper]),
        ]
    )
    rows["gap_pct"] = [100 * gap.params.iloc[1], np.nan]
    rows["gap_p_value"] = [gap.pvalues.iloc[1], np.nan]
    return rows


def weights(model: sm.regression.linear_model.RegressionResults) -> pd.DataFrame:
    """What one usual step (one standard deviation) of each input adds to the short, in percent."""
    return pd.DataFrame(
        {
            "input": model.params.index,
            "adds_pct": 100 * model.params.to_numpy(),
            "p_value": model.pvalues.to_numpy(),
        }
    )


def offering_trades(sample: tuple[pd.DataFrame, set[str]]) -> pd.DataFrame:
    """The trades of `lockup.py` in one sample."""
    trades, offerings = sample
    return main_window(trades[trades["symbol"].isin(offerings)]).reset_index(drop=True)


def main() -> None:
    older, later = offering_trades(older_sample()), offering_trades(study_sample())
    model, scale = fit(older)
    text = "\n".join(
        [
            "# Which new shares fall the most before their insiders may sell?",
            "",
            "Rules: `src/cac40_mood/trading/lockup_model.py`, committed before the first fit.",
            "Simulated, in percent per dollar traded, before the borrowing fee.",
            "",
            f"## What the model learned from {len(older)} listings of 2000 to 2018",
            "",
            markdown_table(weights(model)),
            "",
            f"## How well it sorted {len(later)} listings of November 2018 to 2024",
            "",
            markdown_table(halves(later, forecast(model, scale, later))),
            "",
            "## The same four inputs, fitted on the later listings (only to compare the signs)",
            "",
            markdown_table(weights(fit(later)[0])),
            "",
        ]
    )
    REPORT_PATH.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
