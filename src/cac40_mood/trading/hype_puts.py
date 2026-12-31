"""Are put options on hyped shares cheap enough?

    uv run python -m cac40_mood.trading.put_prices --old --options
    uv run python -m cac40_mood.trading.put_prices --today    # while the US market is open
    uv run python -m cac40_mood.trading.hype_puts

A put gains when a share falls and can never lose more than its price. That would take the sting
out of the few rockets that spoiled the hype short (`hype_final.py`). But the seller of a put knows
that the share is wild, and asks for more. So the question is only: what does a put cost, and what
did it pay out?

What I had seen before writing these rules: the average payout of four-week puts on all cases
(`reports/15_hype_hold_longer.md`) and eleven put prices of 29 December 2026. I had not seen any
old put price, nor the payouts for the shares that have options. All cases up to 2026 were used
before, so this is no clean test. It only decides whether puts deserve a proper one.

Rules, committed before any price was compared:
- the trade: a put with the strike at the share price, bought on the session after the jump at the
  asking price, and held for four weeks (28 days, 20 sessions) until it expires;
- 1. real old trades: the public collection has old asking prices for some cases, mostly larger
  shares. Buy the put closest to 28 days and to the share price, wait until it expires;
- 2. a price rule for all others: a straight-line fit says how the asking price of those old puts
  follows from three things known at the time: how wild the share was before the jump, the size of
  the jump, and the money traded. The fit works on logarithms, so it is about percent changes;
- 3. the level: the picks are mostly small shares, whose puts may cost more. So the rule is
  multiplied by one number that makes it right on average for today's prices of all "warm" shares,
  large and small. Warm = up 15% in 5 sessions on twice the usual trading, with 5 million dollars
  traded a day, at one of the last five closes (first I wanted only the last close, but that
  leaves 21 shares; changed before any price was seen);
- a price counts only if there is a real market for it: the bid is at least half the ask, and the
  strike is within 15% of the share price;
- the main number: payout minus estimated price, in percent of the share price, average over the
  model's picks of 2023 to 2026 in shares that have options today. CHEAP ENOUGH if the whole 95%
  range is above zero, TOO EXPENSIVE if the average is zero or less, otherwise UNCLEAR;
- everything else in the report is detail and cannot change that verdict.

The follow-up looks were added after the first result, because two things were wrong with it: the
price rule gives impossible prices after the wildest jumps, and "has options today" may leave out
shares that lost their options because they crashed. They do not change the verdict either.
"""

from __future__ import annotations

from datetime import date
from math import log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

from cac40_mood.config import PROJECT_ROOT
from cac40_mood.trading import hype, hype_final, put_prices
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.hype_longer import all_cases, months
from cac40_mood.trading.screen import summary

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "16_hype_puts.md"
RULE_FEATURES: tuple[str, ...] = ("log_usual_volatility", "log_run_up", "log_dollars")
MAX_STRIKE_GAP: float = 0.15
MIN_BID_SHARE: float = 0.5
# Dollars traded a day before the jump. (name, from, up to)
TRADING_GROUPS: tuple[tuple[str, float, float], ...] = (
    ("below 1 million", 0, 1e6),
    ("1 to 5 million", 1e6, 5e6),
    ("above 5 million", 5e6, np.inf),
)
WILDEST: float = 20.0  # 2,000% a year, far above any real option


def put_value(price: float, strike: float, days: float, swing: float) -> float:
    """Textbook price of a put (Black-Scholes). `swing` = the yearly volatility people expect.

    Interest is left out, because it hardly matters over four weeks.
    """
    width = swing * sqrt(days / 365)
    distance = log(price / strike) / width + width / 2
    return strike * norm.cdf(width - distance) - price * norm.cdf(-distance)


def swing_in_price(paid: float, price: float, strike: float, days: float) -> float:
    """The volatility that makes the textbook price equal to the price paid, by halving."""
    low, high = 0.01, WILDEST
    if not put_value(price, strike, days, low) < paid < put_value(price, strike, days, high):
        return np.nan
    for _ in range(50):
        middle = (low + high) / 2
        if put_value(price, strike, days, middle) < paid:
            low = middle
        else:
            high = middle
    return low


def four_week_cost(puts: pd.DataFrame, price: float, any_market: bool = False) -> float:
    """What a put exactly at the share price with exactly 28 days would cost, as a share of it.

    Real strikes and expiries never fit exactly. So each put is translated into the volatility it
    stands for, and the value for 28 days lies on the line between the expiries around it.
    `any_market` also takes asking prices that nobody would come close to when buying it back.
    """
    is_real = (puts["bid"] > 0) & (puts["bid"] >= MIN_BID_SHARE * puts["ask"]) | any_market
    is_near = (puts["strike"] / price - 1).abs() <= MAX_STRIKE_GAP
    usable = puts[is_real & is_near]
    swings = [swing_in_price(put.ask, price, put.strike, put.days) for put in usable.itertuples()]
    found = np.isfinite(swings)
    if not found.any():
        return np.nan
    days = usable["days"].to_numpy()[found]
    swing = np.interp(put_prices.WANTED_DAYS, days, np.array(swings)[found])
    return put_value(1, 1, put_prices.WANTED_DAYS, swing)


def split_factor(splits: dict[str, float], day: str) -> float:
    """Old price in the shares of that time = Yahoo's rescaled price times this factor."""
    return float(np.prod([ratio for split_day, ratio in splits.items() if split_day > day]))


def old_trade(
    closes: pd.Series, day: pd.Timestamp, rows: list[dict[str, str]], splits: dict[str, float]
) -> dict[str, float]:
    """One real put: bought at the ask on `day` and held until it expires.

    `closes` are rescaled for later splits, strikes are not. The factor brings them together.
    """
    factor = split_factor(splits, str(day.date()))
    price = closes[day] * factor
    puts = put_prices.one_per_expiry(rows, price, day.date())
    trade = {"cost": four_week_cost(puts, price)}
    put = puts.loc[(puts["days"] - put_prices.WANTED_DAYS).abs().idxmin()]
    expiry = pd.Timestamp(put["expiration"])
    is_real = 0 < MIN_BID_SHARE * put["ask"] <= put["bid"]
    if is_real and abs(put["strike"] / price - 1) <= MAX_STRIKE_GAP and expiry <= closes.index[-1]:
        last_close = closes[:expiry].iloc[-1] * factor
        trade["paid"] = put["ask"] / price
        trade["paid_out"] = max(0.0, put["strike"] - last_close) / price
    return trade


def old_trades(cases: pd.DataFrame, closes: dict[str, pd.Series]) -> pd.DataFrame:
    """The cases with an old put price: what a four-week put cost, and how the real one ended."""
    known, splits = put_prices.load(put_prices.OLD_PATH), put_prices.load(put_prices.SPLITS_PATH)
    trades = {}
    for number, case in cases.iterrows():
        day, rows = put_prices.first_prices(
            case["symbol"], case["date"], closes["IWM"].index, known
        )
        if rows and pd.Timestamp(day) in closes[case["symbol"]].index:
            trades[number] = old_trade(
                closes[case["symbol"]], pd.Timestamp(day), rows, splits[case["symbol"]]
            )
    return cases.join(pd.DataFrame.from_dict(trades, orient="index"), how="inner")


def closes_by_share() -> dict[str, pd.Series]:
    """Daily closes of both periods, plus the fund IWM, whose dates are the trading calendar."""
    parts = [hype.load_prices(folder) for folder in (hype.US_PRICES_DIR, hype.FINAL_PRICES_DIR)]
    shares = pd.concat([part[0][["symbol", "date", "traded_close"]] for part in parts])
    shares = shares.drop_duplicates(["symbol", "date"]).sort_values("date")
    closes = {
        symbol: share.set_index("date")["traded_close"]
        for symbol, share in shares.groupby("symbol")
    }
    fund = pd.concat([part[1]["close"] for part in parts])
    return closes | {"IWM": fund[~fund.index.duplicated()].sort_index()}


def rule_input(cases: pd.DataFrame) -> pd.DataFrame:
    """The three things the price rule looks at. All are known when the put is bought."""
    features = cases[["log_run_up", "log_dollars"]].astype(float)
    features["log_usual_volatility"] = np.log(cases["usual_volatility"].astype(float))
    return sm.add_constant(features[list(RULE_FEATURES)], has_constant="add")


def fit_price_rule(quotes: pd.DataFrame) -> object:
    """How the cost of a put follows from the share's features, learned from real prices."""
    return sm.OLS(np.log(quotes["cost"]), rule_input(quotes)).fit()


def estimate(rule: object, cases: pd.DataFrame, level: float = 1.0) -> pd.Series:
    """The rule's cost of a four-week put at the share price, as a share of it."""
    return level * np.exp(rule.predict(rule_input(cases)))


def usual_dollars(cases: pd.DataFrame) -> pd.Series:
    """Money traded a day before the jump. Known at the time, unlike "has options today"."""
    return np.exp((cases["log_dollars"] - cases["log_volume_ratio"]).astype(float))


def by_usual_trading(cases: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Small, middle and large shares, measured before the jump."""
    dollars = usual_dollars(cases)
    return {name: cases[(dollars > low) & (dollars <= high)] for name, low, high in TRADING_GROUPS}


def verdict(row: dict[str, float]) -> str:
    """The rule from the top of this file."""
    if row["ci_low_pct"] > 0:
        return "CHEAP ENOUGH"
    return "UNCLEAR" if row["left_pct"] > 0 else "TOO EXPENSIVE"


def profit_row(name: str, trades: pd.DataFrame, paid: pd.Series, out: pd.Series) -> dict:
    """One line of a table: what puts cost, what they paid out and what is left."""
    left = summary(out - paid, months(trades))
    return {
        "puts on": name,
        "trades": left["n"],
        "cost_pct": 100 * paid.mean(),
        "paid_out_pct": 100 * out.mean(),
        "left_pct": left["mean_pct"],
        "ci_low_pct": left["ci_low_pct"],
        "ci_high_pct": left["ci_high_pct"],
        "left_per_100_spent": 100 * (out.sum() / paid.sum() - 1),
        "paid_nothing_pct": 100 * (out == 0).mean(),
    }


def groups_of(cases: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Picks and other cases of 2023 to 2026, and the picks year by year."""
    picks = cases[cases["picked"]]
    years = {f"picks of {year}": part for year, part in picks.groupby(picks["date"].dt.year)}
    return {"picks": picks, "not picked": cases[~cases["picked"]], **years}


def today_table(today: pd.DataFrame, rule: object) -> pd.DataFrame:
    """Today's prices against the rule from the old ones, for hyped and for merely warm shares."""
    is_hype = (
        (today["run_up"] >= hype.RUN_UP)
        & (today["volume_ratio"] >= hype.VOLUME_TIMES)
        & (today["dollars_now"] >= hype.MIN_DOLLARS_A_DAY)
    )
    parts = {
        "hyped, picked by the model": today[is_hype & today["picked"]],
        "hyped, not picked": today[is_hype & ~today["picked"]],
        "only warm": today[~is_hype],
        "all": today,
    }
    rows = []
    for name, part in parts.items():
        priced = part[part["cost"].notna()]
        rule_cost = estimate(rule, priced).mean() if len(priced) else np.nan
        rows.append(
            {
                "shares today": name,
                "shares": len(part),
                "with options": int(part["has_puts"].sum()),
                "with a real market": len(priced),
                "cost_pct": 100 * priced["cost"].mean(),
                "rule_from_old_prices_pct": 100 * rule_cost,
            }
        )
    return pd.DataFrame(rows)


def follow_up_looks(
    picks: pd.DataFrame, today: pd.DataFrame, rule: object, level: float, ceiling: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """No estimate above the highest real price, and groups that were known at the time."""

    def capped(cases: pd.DataFrame) -> pd.Series:
        return estimate(rule, cases, level).clip(upper=ceiling)

    groups = {"picks that have options today": picks[picks["with_options"]]}
    groups |= {
        f"all picks usually traded {name} dollars a day": part
        for name, part in by_usual_trading(picks).items()
    }
    past = [
        profit_row(name, part, capped(part), part["put_pays"])
        | {"have_options_today_pct": 100 * part["with_options"].mean()}
        for name, part in groups.items()
    ]
    asked = today[today["asking_cost"].notna()]
    now = [
        {
            "shares today, usually traded": f"{name} dollars a day",
            "shares": len(part),
            "asking_price_pct": 100 * part["asking_cost"].mean(),
            "estimate_pct": 100 * capped(part).mean(),
        }
        for name, part in by_usual_trading(asked).items()
    ]
    return pd.DataFrame(past), pd.DataFrame(now)


def report(cases: pd.DataFrame, old: pd.DataFrame, today: pd.DataFrame, asked_at: str) -> str:
    """The verdict first, then the details that cannot change it."""
    priced_old, priced_today = old[old["cost"].notna()], today[today["cost"].notna()]
    traded = old[old["paid"].notna()]
    rule = fit_price_rule(priced_old)
    level = priced_today["cost"].sum() / estimate(rule, priced_today).sum()
    late = cases[cases["date"] >= hype.MODEL_SPLIT]
    tradable = late[late["with_options"]]
    main_rows = [
        profit_row(name, part, estimate(rule, part, level), part["put_pays"])
        for name, part in groups_of(tradable).items()
    ]
    picks = tradable[tradable["picked"]]
    for change in (0.8, 1.2):
        name = f"picks, if puts cost {abs(change - 1):.0%} {'less' if change < 1 else 'more'}"
        cost = change * estimate(rule, picks, level)
        main_rows.append(profit_row(name, picks, cost, picks["put_pays"]))
    old_rows = [
        profit_row(name, part, part["paid"], part["paid_out"])
        for name, part in (
            ("all", traded),
            ("picks", traded[traded["picked"]]),
            ("not picked", traded[~traded["picked"]]),
        )
    ]
    weights = pd.DataFrame({"weight": rule.params, "p_value": rule.pvalues}).drop("const")
    error = (np.exp(np.abs(rule.resid)) - 1).median()
    all_picks = late[late["picked"]]
    ceiling = max(priced_old["cost"].max(), priced_today["cost"].max())
    too_high = (estimate(rule, picks, level) > ceiling).mean()
    past_looks, today_looks = follow_up_looks(all_picks, today, rule, level, ceiling)
    return "\n\n".join(
        [
            "# Are put options on hyped shares cheap enough?",
            "Rules: `src/cac40_mood/trading/hype_puts.py`, committed before any price was\n"
            "compared. No clean test: all these years were used before. Simulated. All numbers in\n"
            "percent of the share price unless stated. Ranges treat a month as one unit and leave\n"
            "out the uncertainty of the estimated prices.",
            f"## {verdict(main_rows[0])}",
            f"Four-week puts on the model's picks of 2023 to 2026: they paid out "
            f"{main_rows[0]['paid_out_pct']:.1f} on average and would have cost about "
            f"{main_rows[0]['cost_pct']:.1f}. Left: {main_rows[0]['left_pct']:+.1f} "
            f"({main_rows[0]['ci_low_pct']:+.1f} to {main_rows[0]['ci_high_pct']:+.1f}).",
            f"Picks in shares that have options today: {len(picks)} of {len(all_picks)}. Some of "
            "them may not have had any at the time.",
            "## Estimated prices, real payouts",
            markdown_table(pd.DataFrame(main_rows)),
            "## Real old prices, real payouts (2019 to 2026, mostly larger shares)",
            f"Cases with old prices: {len(old)}. With a real market and expired: {len(traded)}.",
            markdown_table(pd.DataFrame(old_rows)),
            "## The price rule",
            f"Learned from the {len(priced_old)} old prices. It explains "
            f"{100 * rule.rsquared:.0f}% of the differences, and half of its estimates are less "
            f"than {100 * error:.0f}% off. Today's prices are {level:.2f} times what it says, so "
            "all estimates above are multiplied by that.",
            markdown_table(weights.reset_index(names="feature")),
            "## Today's prices",
            f"Asked from {asked_at}.",
            markdown_table(today_table(today, rule)),
            "## Follow-up looks (added after the first result)",
            f"{100 * too_high:.0f}% of the estimates for the picks are higher than any real price "
            f"I saw ({100 * ceiling:.1f}). The rule goes wrong after the wildest jumps. The tables "
            "below use that price as a ceiling.",
            'A share that crashed may have lost its options since, so "has options today" may '
            "favour shares that held up. The last three rows use only what was known at the time, "
            "and treat every pick as if it had options.",
            markdown_table(past_looks),
            "For the smallest shares the estimate is too low. Their asking prices today, with or "
            "without a real market, against the estimate:",
            markdown_table(today_looks),
        ]
    )


def todays_cost(answer: dict[str, object], day: date, any_market: bool) -> float:
    """The cost of a four-week put from one answer of Yahoo. Missing if the share has no puts."""
    if not answer["rows"] or not answer["price"]:
        return np.nan
    puts = put_prices.one_per_expiry(answer["rows"], answer["price"], day)
    return four_week_cost(puts, answer["price"], any_market)


def load_today(study: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """The warm shares of the latest day with prices, and when the first price was asked."""
    warm = pd.read_parquet(max(put_prices.PUTS_DIR.glob("warm_*.parquet")))
    answers = put_prices.load(max(put_prices.PUTS_DIR.glob("today_*.json")))
    asked_at = min(answer["asked_at"] for answer in answers.values())
    day = pd.Timestamp(asked_at).date()
    warm["has_puts"] = [bool(answers[symbol]["rows"]) for symbol in warm["symbol"]]
    for column, any_market in (("cost", False), ("asking_cost", True)):
        warm[column] = [todays_cost(answers[symbol], day, any_market) for symbol in warm["symbol"]]
    return hype_final.pick(study, warm), asked_at


def main() -> None:
    cases = all_cases()
    has_options = put_prices.load(put_prices.OPTIONS_PATH)
    cases["with_options"] = [has_options.get(symbol, False) for symbol in cases["symbol"]]
    old = old_trades(cases, closes_by_share())
    today, asked_at = load_today(hype.load_trades())
    text = report(cases, old, today, asked_at)
    REPORT_PATH.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
