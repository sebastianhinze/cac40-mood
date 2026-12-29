"""Does the chatter on X help to tell which hyped shares fall?

    uv run python -m cac40_mood.trading.hype_posts

`hype.py` found that the typical hyped share falls, but that a few keep rising and eat the profit.
It only saw price and volume. This module adds how many people posted about the share.

Rules, committed before any count was bought:
- cases: those of `hype.py`, 2019 to 2024. A case with fewer than 10 posts in the week of the jump
  is left out. A share that rises 30% on more than 20 million dollars a day without ten posts most
  likely had another ticker at the time;
- three numbers per case, all known at the New York close of the jump's last day:
  the surge (posts a day in the 7 days of the jump against the 24 days before), the posts per
  million dollars traded (a crowd, or a few big investors?) and the share of the week's posts that
  came on the last day (is the chatter still growing?);
- main number 1, nothing fitted: the 5-session short in the third of cases with the strongest
  surge minus the third with the weakest. The borders of the thirds come from 2019 to 2022;
- main number 2: the model of `hype.py` with the three numbers added against the model without
  them, both fitted on 2019 to 2022 and judged on the same cases of 2023 and 2024. The number is
  the gain in correctly ranked pairs. Its range comes from redrawing whole weeks 2,000 times;
- Holm over the two main numbers. All other tables are details;
- the model that ranks more pairs correctly in 2023 and 2024 goes into the one final test on 2025
  and 2026. It is fitted again on 2019 to 2024 first. A tie goes to the model without posts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from cac40_mood.config import PROJECT_ROOT
from cac40_mood.trading import hype
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.post_counts import X_COUNTS_DIR, answer_path, read_counts
from cac40_mood.trading.screen import holm, row_from

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "12_hype_posts.md"
JUMP_DAYS: int = 7  # calendar days that hold the 5 sessions of the jump
USUAL_DAYS: int = 24  # the days before, back to the start of the 30-day window
FEWEST_POSTS: int = 10
REDRAWS: int = 2000
POST_FEATURES: tuple[str, ...] = ("log_surge", "log_posts_per_million", "last_day_posts")
ALL_FEATURES: tuple[str, ...] = (*hype.FEATURES, *POST_FEATURES)
SHORT: str = f"short_{hype.MAIN_HOLD}"
THIRDS: tuple[str, ...] = ("weakest surge", "middle", "strongest surge")


def post_measures(day: pd.Timestamp, counts: pd.Series, dollars_a_day: float) -> dict[str, float]:
    """The three numbers of one case. Days after `day` are never looked at."""
    jump_starts = day - pd.Timedelta(days=JUMP_DAYS - 1)
    week = counts.loc[jump_starts:day]
    usual = counts.loc[: jump_starts - pd.Timedelta(days=1)]
    week_posts = week.sum()
    # The 1 keeps a share that nobody mentioned before from getting an infinite surge.
    surge = (week_posts / JUMP_DAYS + 1) / (usual.sum() / USUAL_DAYS + 1)
    millions_traded = hype.RUN_DAYS * dollars_a_day / 1e6
    return {
        "week_posts": week_posts,
        "log_surge": np.log(surge),
        "log_posts_per_million": np.log((week_posts + 1) / millions_traded),
        "last_day_posts": counts.get(day, 0.0) / week_posts if week_posts else 0.0,
    }


def add_posts(trades: pd.DataFrame, folder: Path = X_COUNTS_DIR) -> pd.DataFrame:
    """Join the post numbers to every case that was bought."""
    rows = []
    for trade in trades.to_dict("records"):
        path = answer_path(trade["symbol"], trade["date"], folder)
        if path.exists():
            dollars_a_day = float(np.exp(trade["log_dollars"]))
            measures = post_measures(trade["date"], read_counts(path), dollars_a_day)
            rows.append({**trade, **measures})
    return pd.DataFrame(rows)


def usable(cases: pd.DataFrame) -> pd.DataFrame:
    """Without the shares that hardly anybody mentioned under today's ticker."""
    return cases[cases["week_posts"] >= FEWEST_POSTS].reset_index(drop=True)


def surge_third(cases: pd.DataFrame) -> pd.Series:
    """Which third a case belongs to. The borders come from the years before 2023."""
    early = cases.loc[cases["date"] < hype.MODEL_SPLIT, "log_surge"]
    borders = [-np.inf, early.quantile(1 / 3), early.quantile(2 / 3), np.inf]
    return pd.cut(cases["log_surge"], borders, labels=list(THIRDS))


def short_gap(cases: pd.DataFrame, in_group: pd.Series, column: str = SHORT) -> dict[str, float]:
    """How much more the short earns inside a group of cases than outside it."""
    group = in_group.astype(float).rename("group")
    weeks = cases["date"].dt.to_period("W").astype("category").cat.codes
    fit = sm.OLS(cases[column], sm.add_constant(group)).fit(
        cov_type="cluster", cov_kwds={"groups": weeks}
    )
    return row_from(fit.params["group"], fit.bse["group"], len(cases))


def strongest_minus_weakest(cases: pd.DataFrame) -> dict[str, float]:
    """Main number 1: how much more the short earns when the chatter surged most."""
    outer = cases[cases["third"] != "middle"]
    return short_gap(outer, outer["third"] == "strongest surge")


def ranking_gain(cases: pd.DataFrame, features: tuple[str, ...] = ALL_FEATURES) -> dict[str, float]:
    """Main number 2: correctly ranked pairs of 2023 and 2024 with the extra features minus without.

    "Without" is the price-and-volume model of `hype.py`, fitted and judged on the same cases.
    """
    plain = hype.fall_probability(cases)
    richer = hype.fall_probability(cases, features)
    late = pd.DataFrame(
        {
            "week": plain["date"].dt.to_period("W").astype(str),
            "fell": plain[SHORT] > 0,
            "without": plain["fall_probability"],
            "with": richer["fall_probability"],
        }
    )

    def quality(table: pd.DataFrame, model: str) -> float:
        return hype.area_under_curve(table[model], table["fell"])

    rng = np.random.default_rng(0)
    by_week = [part for _, part in late.groupby("week")]
    gains = []
    for _ in range(REDRAWS):
        drawn = pd.concat([by_week[i] for i in rng.integers(len(by_week), size=len(by_week))])
        gains.append(quality(drawn, "with") - quality(drawn, "without"))
    gains = np.array(gains)
    return {
        "n": len(late),
        "without": 100 * quality(late, "without"),
        "with": 100 * quality(late, "with"),
        "gain": 100 * (quality(late, "with") - quality(late, "without")),
        "ci_low": 100 * np.quantile(gains, 0.025),
        "ci_high": 100 * np.quantile(gains, 0.975),
        "p_value": min(1.0, 2 * min((gains <= 0).mean(), (gains >= 0).mean())),
    }


def better_features(cases: pd.DataFrame) -> tuple[str, ...]:
    """The model that goes into the final test. A tie goes to the simpler one."""
    return ALL_FEATURES if ranking_gain(cases)["gain"] > 0 else hype.FEATURES


def short_table(parts: dict[str, pd.DataFrame]) -> str:
    """The usual columns of the 5-session short for several groups of cases."""
    fee = hype.cost(hype.MAIN_HOLD)
    rows = [
        {"cases": name, **hype.describe(part[SHORT], part["date"], fee)}
        for name, part in parts.items()
    ]
    return markdown_table(pd.DataFrame(rows))


def most_likely_third(cases: pd.DataFrame, features: tuple[str, ...]) -> pd.DataFrame:
    """The cases of 2023 and 2024 that a model is most sure about."""
    late = hype.fall_probability(cases, features)
    return late[late["fall_probability"] >= late["fall_probability"].quantile(2 / 3)]


def main() -> None:
    trades = hype.load_trades()
    bought = add_posts(trades)
    cases = usable(bought)
    cases["third"] = surge_third(cases)
    first, second = strongest_minus_weakest(cases), ranking_gain(cases)
    first["holm"], second["holm"] = holm([first["p_value"], second["p_value"]])
    winner = "with" if second["gain"] > 0 else "without"
    early = cases["date"] < hype.MODEL_SPLIT
    text = "\n\n".join(
        [
            "# Hyped US shares: do posts on X tell which ones fall?",
            "Rules: `src/cac40_mood/trading/hype_posts.py`, committed before any count was\n"
            "bought. Simulated, 2019 to 2024. Positive = the short made money.\n"
            f"Cases: {len(trades)}. Bought: {len(bought)}. Left out for having fewer than "
            f"{FEWEST_POSTS} posts: {len(bought) - len(cases)}.",
            "## Two main numbers",
            "1. Short after the strongest surge minus the weakest: "
            f"{first['mean_pct']:+.2f} points "
            f"({first['ci_low_pct']:+.2f} to {first['ci_high_pct']:+.2f}), "
            f"p = {first['p_value']:.3f}, Holm p = {first['holm']:.3f}, {first['n']} cases.\n"
            f"2. Pairs ranked correctly in 2023 and 2024: {second['with']:.1f}% with posts, "
            f"{second['without']:.1f}% without. Gain {second['gain']:+.1f} points "
            f"({second['ci_low']:+.1f} to {second['ci_high']:+.1f}), "
            f"p = {second['p_value']:.3f}, Holm p = {second['holm']:.3f}, {second['n']} cases.",
            f"By the rule, the model **{winner} posts** goes into the final test.",
            "## Details",
            "By strength of the surge, all years:",
            short_table({name: cases[cases["third"] == name] for name in THIRDS}),
            "Strongest surge, by period:",
            short_table(
                {
                    "2019 to 2022": cases[early & (cases["third"] == "strongest surge")],
                    "2023 and 2024": cases[~early & (cases["third"] == "strongest surge")],
                }
            ),
            "The third of 2023 and 2024 that each model is most sure about:",
            short_table(
                {
                    "without posts": most_likely_third(cases, hype.FEATURES),
                    "with posts": most_likely_third(cases, ALL_FEATURES),
                }
            ),
            "What the model with posts learned from 2019 to 2022 (plus = a fall is more likely):",
            markdown_table(hype.model_weights(cases, ALL_FEATURES)),
        ]
    )
    REPORT_PATH.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
