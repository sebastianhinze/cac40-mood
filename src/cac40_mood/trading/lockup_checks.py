"""Do new shares fall before day 180, or did all new shares fall at that time?

    uv run python -m cac40_mood.trading.lockup_checks

Follow-up looks, added after the results of `lockup.py` were seen.

1. Other new shares on the same day. Many companies went public in 2020 and 2021, and new shares
   crashed together soon after. A short in any of them would have made money then. So here every
   day compares the shares in their last three weeks before day 180 with the other new shares on
   the SAME day. "Other" means day 54 to 347 without the windows right before and right after. The
   result is given per trade of 15 sessions, which is three weeks.
2. The same trade at other ages. `lockup.py` compares each share with its own other windows, but
   the filter on money traded is applied on day 159, so the earlier windows know a little about
   the future. Here every window applies the filters on its own first day.

Trades and days in the same month count as related, because a trade lasts three weeks.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from cac40_mood import plotting
from cac40_mood.config import PROJECT_ROOT
from cac40_mood.trading import lockup
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.hype import load_prices

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "25_lockup_checks.md"
FIGURE_PATH: Path = PROJECT_ROOT / "reports" / "figures" / "25_lockup_by_age.png"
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


def tradable(sample: tuple[pd.DataFrame, set[str]]) -> pd.DataFrame:
    """The offerings' trades in every window that passed the filters on its own first day."""
    trades, offerings = sample
    return trades[
        trades["symbol"].isin(offerings)
        & (trades["dollars"] >= lockup.MIN_DOLLARS_A_DAY)
        & (trades["swing"] >= lockup.MIN_DAILY_SWING)
    ]


def other_ages_gap(sample: tuple[pd.DataFrame, set[str]]) -> dict[str, float]:
    """How much more the short makes in the window than at other ages, filters known each time."""
    kept = tradable(sample)
    kept = kept[~kept["entry_day"].isin(lockup.NEIGHBOURS)]
    inside = (kept["entry_day"] == lockup.ENTRY_DAY).astype(float).rename("inside")
    months = pd.factorize(kept["date"].dt.strftime("%Y-%m"))[0]
    fit = sm.OLS(kept["short"], sm.add_constant(inside)).fit(
        cov_type="cluster", cov_kwds={"groups": months}
    )
    low, high = fit.conf_int().loc["inside"]
    return {
        "trades": int(inside.sum()),
        "trades_at_other_ages": int((inside == 0).sum()),
        "short_at_other_ages_pct": 100 * fit.params["const"],
        "more_in_window_pct": 100 * fit.params["inside"],
        "ci_low_pct": 100 * low,
        "ci_high_pct": 100 * high,
        "p_value": fit.pvalues["inside"],
    }


def draw_ages(samples: dict[str, tuple[pd.DataFrame, set[str]]]) -> None:
    """One bar per three-week window: the short pays before day 180, and hardly at other ages."""
    plotting.apply_style()
    figure, panels = plt.subplots(len(samples), figsize=(7.2, 6.4), sharex=True, sharey=True)
    for axes, (name, sample) in zip(panels, samples.items(), strict=True):
        kept = tradable(sample)
        averages = 100 * kept.groupby("entry_day")["short"].mean()
        middle = averages.index + lockup.WINDOW_DAYS / 2
        colours = np.where(
            averages.index == lockup.ENTRY_DAY, plotting.SERIES[0], plotting.AXIS
        ).tolist()
        axes.bar(middle, averages, width=14, color=colours)
        main = averages[lockup.ENTRY_DAY]
        axes.annotate(
            f"{main:+.1f}%",
            (lockup.ENTRY_DAY + 3, main),
            xytext=(-4, 0),
            textcoords="offset points",
            ha="right",
            va="top",
            fontweight="bold",
        )
        axes.axhline(0, color=plotting.INK_MUTED, linewidth=0.8)
        axes.axvline(180, color=plotting.INK_SECONDARY, linewidth=1.2, linestyle=(0, (5, 3)))
        count = int((kept["entry_day"] == lockup.ENTRY_DAY).sum())
        axes.set_title(f"Listed {name}, {count} shares", fontsize=10.5)
        axes.yaxis.set_major_formatter(lambda value, _: f"{value:+.0f}%" if value else "0%")
    panels[0].annotate(
        "day 180: insiders may usually sell",
        (180, 0.89),
        xycoords=("data", "axes fraction"),
        xytext=(6, 0),
        textcoords="offset points",
        color=plotting.INK_SECONDARY,
        va="top",
    )
    panels[-1].set_ylim(-3.2, 6.6)
    panels[-1].set_xlabel("Days since the first trading day")
    panels[-1].set_xticks(range(60, 361, 60))
    figure.suptitle(
        "New US shares fall most just before their insiders may sell",
        x=0.012,
        ha="left",
        fontweight="bold",
        fontsize=13,
    )
    figure.text(
        0.012,
        0.925,
        "Average three-week short against the small-company fund, before costs and fees",
        color=plotting.INK_SECONDARY,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(FIGURE_PATH)
    plt.close(figure)


def both_samples() -> dict[str, tuple[tuple, tuple]]:
    """Prices and listing dates of the two samples of `lockup.py`."""
    day_before = lockup.FIRST_STUDY_LISTING - pd.Timedelta(days=1)
    return {
        "July 2000 to October 2018": (
            load_prices(lockup.OLDER.folder),
            (lockup.FIRST_OLDER_LISTING, day_before),
        ),
        "November 2018 to 2024": (
            load_prices(),
            (lockup.FIRST_STUDY_LISTING, pd.Timestamp("2024-12-31")),
        ),
    }


def main() -> None:
    same_day, other_ages, samples = [], [], {}
    for name, ((shares, fund), listed) in both_samples().items():
        sample = samples[name] = lockup.new_shares(shares, fund, *listed)
        days = share_days(shares[shares["symbol"].isin(sample[1])], fund)
        same_day.append({"listings": name, **same_day_gap(days)})
        other_ages.append({"listings": name, **other_ages_gap(sample)})
    text = "\n".join(
        [
            "# Do new shares fall before day 180, or did all new shares fall at that time?",
            "",
            "Follow-up looks: `src/cac40_mood/trading/lockup_checks.py`. Shorts, before costs.",
            "",
            "## Against other new shares on the same days, per three weeks",
            "",
            markdown_table(pd.DataFrame(same_day)),
            "",
            "## Against the same trade at other ages",
            "",
            markdown_table(pd.DataFrame(other_ages)),
            "",
            "![A three-week short by age of the share](figures/25_lockup_by_age.png)",
            "",
        ]
    )
    REPORT_PATH.write_text(text)
    draw_ages(samples)
    print(text)


if __name__ == "__main__":
    main()
