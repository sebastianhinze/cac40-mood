"""Do new shares fall before day 180, or did all new shares fall at that time?

    uv run python -m cac40_mood.trading.lockup_checks

Follow-up look, added after the results of `lockup.py` were seen. Many companies went public in
2020 and 2021, and new shares crashed together soon after. A short in any of them would have made
money then. So here every day compares the shares in their last three weeks before day 180 with
the other new shares on the SAME day. "Other" means day 54 to 347 without the windows right before
and right after. The same two filters apply each day, with what was known the evening before: 5
million dollars traded a day, and a usual daily swing of at least 1%.

The result is given per trade of 15 sessions, which is three weeks. Days in the same month count as
related, because the same shares are in their window for three weeks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from cac40_mood.config import PROJECT_ROOT
from cac40_mood.trading import lockup
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.hype import load_prices

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "25_lockup_checks.md"
SESSIONS: int = 15
FIRST_AGE, LAST_AGE = 54, 347
NEAR: tuple[int, int] = (138, 200)  # the window itself and its two neighbours


def share_days(shares: pd.DataFrame, fund: pd.DataFrame) -> pd.DataFrame:
    """Every tradable day of every share: its age, and its return beyond the fund's."""
    fund_return = fund["close"].pct_change(fill_method=None)
    tables = []
    for symbol, share in shares.groupby("symbol", sort=False):
        money = share["traded_close"] * share["volume"]
        swing = np.log(share["close"]).diff().rolling(lockup.USUAL_SESSIONS).std()
        table = pd.DataFrame(
            {
                "symbol": symbol,
                "date": share["date"],
                "age": (share["date"] - share["date"].iloc[0]).dt.days,
                "beyond": share["close"].pct_change(fill_method=None)
                - share["date"].map(fund_return),
                "dollars": money.rolling(lockup.USUAL_SESSIONS).median().shift(1),
                "swing": swing.shift(1),
            }
        )
        tables.append(table[table["age"].between(FIRST_AGE, LAST_AGE)])
    days = pd.concat(tables, ignore_index=True)
    tradable = (days["dollars"] >= lockup.MIN_DOLLARS_A_DAY) & (
        days["swing"] >= lockup.MIN_DAILY_SWING
    )
    return days[tradable & np.isfinite(days["beyond"])]


def same_day_gap(days: pd.DataFrame) -> dict[str, float]:
    """How much more a short makes in the window than in other new shares on the same day.

    Taking the day's average out of both sides leaves only the comparison within each day.
    """
    inside = days["age"].between(lockup.ENTRY_DAY, lockup.ENTRY_DAY + lockup.WINDOW_DAYS - 1)
    kept = days[inside | ~days["age"].between(*NEAR)].assign(inside=inside.astype(float))
    by_day = kept.groupby("date")
    result = -(kept["beyond"] - by_day["beyond"].transform("mean")) * SESSIONS
    flag = kept["inside"] - by_day["inside"].transform("mean")
    months = pd.factorize(kept["date"].dt.strftime("%Y-%m"))[0]
    fit = sm.OLS(result, flag.to_frame("inside")).fit(
        cov_type="cluster", cov_kwds={"groups": months}
    )
    low, high = fit.conf_int().loc["inside"]
    return {
        "share_days_in_window": int(kept["inside"].sum()),
        "more_than_others_pct": 100 * fit.params["inside"],
        "ci_low_pct": 100 * low,
        "ci_high_pct": 100 * high,
        "p_value": fit.pvalues["inside"],
    }


def sample_days(older: bool) -> pd.DataFrame:
    """Share-days of the offerings in one of the two samples of `lockup.py`."""
    shares, fund = load_prices(lockup.OLDER.folder) if older else load_prices()
    listed = lockup.first_days(shares)
    if older:
        listed = listed[
            (listed >= lockup.FIRST_OLDER_LISTING) & (listed < lockup.FIRST_STUDY_LISTING)
        ]
    else:
        listed = listed[listed >= lockup.FIRST_STUDY_LISTING]
    years = range(2000, 2019) if older else range(2018, 2025)
    offerings = lockup.had_offering(lockup.prospectus_days(years, list(listed.index)), listed)
    return share_days(shares[shares["symbol"].isin(offerings)], fund)


def main() -> None:
    table = pd.DataFrame(
        [
            {"listings": "July 2000 to October 2018", **same_day_gap(sample_days(older=True))},
            {"listings": "November 2018 to 2024", **same_day_gap(sample_days(older=False))},
        ]
    )
    text = "\n".join(
        [
            "# New shares before day 180 against other new shares on the same day",
            "",
            "Follow-up look: `src/cac40_mood/trading/lockup_checks.py`. What a short makes more",
            "than a short in other new shares on the same days, per three weeks, before costs.",
            "",
            markdown_table(table),
            "",
        ]
    )
    REPORT_PATH.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
