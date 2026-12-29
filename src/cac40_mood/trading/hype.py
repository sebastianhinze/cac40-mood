"""Shorting hyped shares: what happens in the weeks after a sudden, crowded jump?

    uv run python -m cac40_mood.trading.hype

My idea: shares that everybody suddenly posts about rise for some days and then fall back, so
sell them short. We have no history of post counts yet. This first look uses a stand-in that
leaves the same footprint: a big jump on far more trading than usual. It tells us whether the
"falls back after a week or so" part is true, and how dangerous the short is.

Rules, committed before the first run:
- shares: every US share above 1 dollar with more than 200,000 shares traded a day on 29 December
  2026 (`us_prices.py`), 3,787 in all, of which 2,608 have prices before 2025. Shares that were
  delisted, fell below 1 dollar or are hardly traded today are missing. Many of those crashed, so
  shorting probably did better than shown here. Shares that were bought up are missing too;
- hype: up 30% or more within 5 sessions, on at least 4 times the usual trading (the 60 sessions
  before the jump), with at least 20 million dollars traded a day. One event per 20 sessions;
- trade: sell short at the NEXT open, buy back at the close 5 sessions after the event day. The
  return of the small-company index fund IWM over the same hours is taken out;
- costs: 0.50% for the round trip plus a borrowing fee of 50% a year, a guess for hot shares;
- model: a logistic regression fitted on events of 2019 to 2022 says how likely a fall is. It is
  judged on events of 2023 and 2024 only. It uses price and volume, so it is the bar that a model
  with post counts has to beat;
- prices from 2025 on are not loaded. They stay untouched for the final check of a later model.

The tables under "Follow-up looks" were added after the first results were seen. They explain
those results and do not count as evidence of their own.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata

from cac40_mood.config import PROJECT_ROOT, RAW_DIR
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.screen import summary

US_PRICES_DIR: Path = RAW_DIR / "us_prices"
FINAL_PRICES_DIR: Path = RAW_DIR / "us_prices_final"  # 2025 and 2026, only for `hype_final.py`
REPORT_PATH: Path = PROJECT_ROOT / "reports" / "11_hype_short.md"

RUN_DAYS: int = 5
RUN_UP: float = 0.30
VOLUME_TIMES: float = 4.0
USUAL_DAYS: int = 60
MIN_DOLLARS_A_DAY: float = 20e6
QUIET_DAYS: int = 20
HOLD_DAYS: tuple[int, ...] = (1, 5, 10, 20)
MAIN_HOLD: int = 5
STOP_LOSS: float = 0.25
ROUND_TRIP_COST: float = 0.0050
BORROW_FEE_PER_YEAR: float = 0.50
FIRST_EVENT: pd.Timestamp = pd.Timestamp("2019-01-01")
FIRST_FINAL_EVENT: pd.Timestamp = pd.Timestamp("2025-01-01")
MODEL_SPLIT: pd.Timestamp = pd.Timestamp("2023-01-01")

FEATURES: tuple[str, ...] = (
    "log_run_up",  # size of the jump
    "log_volume_ratio",  # how crowded it is
    "last_day",  # return of the event day itself
    "close_in_range",  # 1 = closed at the day's high, 0 = at its low
    "before_run",  # return of the 60 sessions before the jump
    "usual_volatility",  # daily volatility before the jump
    "log_dollars",  # money traded a day
    "one_day_share",  # how much of the jump came in a single day (news) or bit by bit (crowd)
)


def add_measures(prices: pd.DataFrame) -> pd.DataFrame:
    """Per share and session: what the event rule and the model need, all known at the close."""
    table = prices.sort_values(["symbol", "date"]).reset_index(drop=True)
    by_share = table.groupby("symbol", sort=False)
    table["day"] = by_share["close"].pct_change(fill_method=None)
    table["run_up"] = by_share["close"].pct_change(RUN_DAYS, fill_method=None)
    # Yahoo rescales price and volume after a split, so their product is the money really traded.
    table["dollars"] = table["traded_close"] * table["volume"]

    def rolling(column: str, days: int, kind: str) -> pd.Series:
        windows = table.groupby("symbol", sort=False)[column].rolling(days)
        return getattr(windows, kind)().reset_index(level=0, drop=True)

    table["dollars_now"] = rolling("dollars", RUN_DAYS, "mean")
    table["dollars_usual"] = rolling("dollars", USUAL_DAYS, "mean")
    table["biggest_day"] = rolling("day", RUN_DAYS, "max")
    table["usual_volatility"] = rolling("day", USUAL_DAYS, "std")
    table["before_run"] = by_share["close"].pct_change(USUAL_DAYS, fill_method=None)
    # "Usual" means before the jump started, so these three step back over the jump.
    for column in ("dollars_usual", "usual_volatility", "before_run"):
        table[column] = table.groupby("symbol", sort=False)[column].shift(RUN_DAYS)
    table["volume_ratio"] = table["dollars_now"] / table["dollars_usual"]
    day_range = (table["high"] - table["low"]).where(table["high"] > table["low"])
    table["close_in_range"] = ((table["close"] - table["low"]) / day_range).fillna(0.5)
    table["log_run_up"] = np.log1p(table["run_up"])
    table["log_volume_ratio"] = np.log(table["volume_ratio"].where(table["volume_ratio"] > 0))
    table["log_dollars"] = np.log(table["dollars_now"].where(table["dollars_now"] > 0))
    table["last_day"] = table["day"]
    table["one_day_share"] = table["biggest_day"] / table["run_up"]
    return table


def first_in_a_while(positions: np.ndarray) -> list[int]:
    """Keep an event only if at least 20 sessions passed since the last one that was kept."""
    kept: list[int] = []
    for position in positions:
        if not kept or position - kept[-1] >= QUIET_DAYS:
            kept.append(int(position))
    return kept


def trades_after_hype(
    measures: pd.DataFrame, fund: pd.DataFrame, first_event: pd.Timestamp = FIRST_EVENT
) -> pd.DataFrame:
    """One row per event: features, the short's return for each holding period, and the danger."""
    is_hype = (
        (measures["run_up"] >= RUN_UP)
        & (measures["volume_ratio"] >= VOLUME_TIMES)
        & (measures["dollars_now"] >= MIN_DOLLARS_A_DAY)
        & (measures["date"] >= first_event)
    )
    rows = []
    for symbol, share in measures[measures["symbol"].isin(measures.loc[is_hype, "symbol"])].groupby(
        "symbol", sort=False
    ):
        hyped = np.flatnonzero(is_hype.loc[share.index].to_numpy())
        opens, highs, closes = (share[name].to_numpy() for name in ("open", "high", "close"))
        dates = pd.DatetimeIndex(share["date"])
        fund_open = fund["open"].reindex(dates).to_numpy()
        fund_close = fund["close"].reindex(dates).to_numpy()
        for event in first_in_a_while(hyped):
            if event + max(HOLD_DAYS) >= len(share):
                continue
            entry = opens[event + 1]
            row = {"symbol": symbol, "date": dates[event], **share.iloc[event][list(FEATURES)]}
            for hold in HOLD_DAYS:
                share_return = closes[event + hold] / entry - 1
                fund_return = fund_close[event + hold] / fund_open[event + 1] - 1
                row[f"short_{hold}"] = fund_return - share_return
            held = slice(event + 1, event + MAIN_HOLD + 1)
            row["worst_moment"] = highs[held].max() / entry - 1
            row["short_with_stop"] = row[f"short_{MAIN_HOLD}"]
            stopped = np.flatnonzero(highs[held] >= entry * (1 + STOP_LOSS))
            if len(stopped):
                # The stop order fills at its level, or at the open if the share jumps over it.
                exit_price = max(entry * (1 + STOP_LOSS), opens[event + 1 + stopped[0]])
                row["short_with_stop"] = -(exit_price / entry - 1)
            rows.append(row)
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def cost(hold: int) -> float:
    """Round trip plus the borrowing fee for the sessions held."""
    return ROUND_TRIP_COST + BORROW_FEE_PER_YEAR * hold / 252


def describe(returns: pd.Series, dates: pd.Series, costs: float) -> dict[str, float]:
    """Average, middle and worst trade. Trades of the same week are treated as related."""
    row = summary(returns, dates.dt.to_period("W").astype(str))
    return {
        "trades": row["n"],
        "mean_pct": row["mean_pct"],
        "ci_low_pct": row["ci_low_pct"],
        "ci_high_pct": row["ci_high_pct"],
        "median_pct": 100 * returns.median(),
        "wins_pct": 100 * (returns > 0).mean(),
        "worst_pct": 100 * returns.min(),
        "mean_after_costs_pct": row["mean_pct"] - 100 * costs,
    }


class FallModel(NamedTuple):
    """A fitted logistic regression and the scaling of the cases it was fitted on."""

    features: tuple[str, ...]
    centre: pd.Series
    spread: pd.Series
    fit: object


def scale(cases: pd.DataFrame, centre: pd.Series, spread: pd.Series) -> pd.DataFrame:
    """Extreme values are cut at 3 standard deviations, so one wild event cannot steer the fit."""
    scaled = ((cases[list(centre.index)] - centre) / spread).clip(-3, 3)
    return sm.add_constant(scaled, has_constant="add")


def fit_fall_model(cases: pd.DataFrame, features: tuple[str, ...] = FEATURES) -> FallModel:
    """Learn from past cases how likely it is that the share falls against the fund."""
    centre, spread = cases[list(features)].mean(), cases[list(features)].std()
    fell = (cases[f"short_{MAIN_HOLD}"] > 0).astype(float)
    return FallModel(
        features, centre, spread, sm.Logit(fell, scale(cases, centre, spread)).fit(disp=0)
    )


def score(model: FallModel, cases: pd.DataFrame) -> pd.Series:
    """The model's probability of a fall for each case."""
    return model.fit.predict(scale(cases, model.centre, model.spread))


def fall_probability(trades: pd.DataFrame, features: tuple[str, ...] = FEATURES) -> pd.DataFrame:
    """Fit on events before 2023, score the events after."""
    model = fit_fall_model(trades[trades["date"] < MODEL_SPLIT], features)
    late = trades[trades["date"] >= MODEL_SPLIT].copy()
    return late.assign(fall_probability=score(model, late))


def model_weights(trades: pd.DataFrame, features: tuple[str, ...] = FEATURES) -> pd.DataFrame:
    """What the model learned from the early events: plus = makes a fall more likely."""
    early = trades[trades["date"] < MODEL_SPLIT]
    names = list(features)
    scaled = ((early[names] - early[names].mean()) / early[names].std()).clip(-3, 3)
    weeks = early["date"].dt.to_period("W").astype("category").cat.codes
    fit = sm.Logit((early[f"short_{MAIN_HOLD}"] > 0).astype(float), sm.add_constant(scaled)).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": weeks}
    )
    table = pd.DataFrame({"weight": fit.params, "z": fit.tvalues, "p_value": fit.pvalues})
    return table.drop("const").reset_index(names="feature")


def follow_up_looks(top: pd.DataFrame) -> pd.DataFrame:
    """The cases a model is most sure about: other holding periods, a stop, and each year."""
    looks = {f"hold {hold}": (top, f"short_{hold}", hold) for hold in HOLD_DAYS}
    looks["hold 5, stop at 25% loss"] = (top, "short_with_stop", MAIN_HOLD)
    for year in sorted(top["date"].dt.year.unique()):
        looks[f"hold 5, only {year}"] = (top[top["date"].dt.year == year], "short_5", MAIN_HOLD)
    without_best = top.sort_values("short_5").iloc[:-5]
    looks["hold 5, without its 5 best trades"] = (without_best, "short_5", MAIN_HOLD)
    return pd.DataFrame(
        {"trade": name, **describe(part[column], part["date"], cost(hold))}
        for name, (part, column, hold) in looks.items()
    )


def break_even_fee(mean_return: float) -> float:
    """Yearly borrowing fee that would eat the whole average gain of a 5-session short."""
    return (mean_return - ROUND_TRIP_COST) * 252 / MAIN_HOLD


def area_under_curve(score: pd.Series, happened: pd.Series) -> float:
    """Chance that a randomly picked faller got a higher score than a random non-faller."""
    ranks = rankdata(score)
    positives, negatives = happened.sum(), (~happened).sum()
    return (ranks[happened.to_numpy()].sum() - positives * (positives + 1) / 2) / (
        positives * negatives
    )


def load_prices(folder: Path = US_PRICES_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily prices of the US shares and of the index fund. The usual folder ends in 2024."""
    shares = pd.concat([pd.read_parquet(path) for path in sorted(folder.glob("*.parquet"))])
    fund = pd.read_csv(folder / "IWM.csv", index_col=0, parse_dates=True)
    factor = fund["Adj Close"] / fund["Close"]
    return shares, pd.DataFrame({"open": fund["Open"] * factor, "close": fund["Adj Close"]})


def without_broken_prices(trades: pd.DataFrame) -> pd.DataFrame:
    """A few broken Yahoo rows have a price of zero, which gives infinite returns. Drop them."""
    complete = np.isfinite(trades.drop(columns=["symbol", "date"]).astype(float)).all(axis=1)
    return trades[complete].reset_index(drop=True)


def load_trades(final: bool = False) -> pd.DataFrame:
    """The clean list of cases, for the modules that build on this one. `final` = 2025 and 2026."""
    shares, fund = load_prices(FINAL_PRICES_DIR if final else US_PRICES_DIR)
    first_event = FIRST_FINAL_EVENT if final else FIRST_EVENT
    return without_broken_prices(trades_after_hype(add_measures(shares), fund, first_event))


def main() -> None:
    shares, fund = load_prices()
    all_trades = trades_after_hype(add_measures(shares), fund)
    trades = without_broken_prices(all_trades)
    dropped = len(all_trades) - len(trades)
    main_column = f"short_{MAIN_HOLD}"
    rows = [
        {
            "trade": f"hold {hold} sessions",
            **describe(trades[f"short_{hold}"], trades["date"], cost(hold)),
        }
        for hold in HOLD_DAYS
    ]
    rows.append(
        {
            "trade": f"hold {MAIN_HOLD}, stop at {STOP_LOSS:.0%} loss",
            **describe(trades["short_with_stop"], trades["date"], cost(MAIN_HOLD)),
        }
    )
    periods = [
        {"years": label, **describe(part[main_column], part["date"], cost(MAIN_HOLD))}
        for label, part in (
            ("2019 and 2020", trades[trades["date"] < "2021-01-01"]),
            ("2021", trades[trades["date"].dt.year == 2021]),
            ("2022 to 2024", trades[trades["date"] >= "2022-01-01"]),
        )
    ]
    late = fall_probability(trades)
    late["third"] = pd.qcut(
        late["fall_probability"], 3, labels=["least likely", "middle", "most likely"]
    )
    thirds = [
        {
            "model says a fall is": label,
            **describe(part[main_column], part["date"], cost(MAIN_HOLD)),
        }
        for label, part in late.groupby("third", observed=True)
    ]
    top = late[late["third"] == "most likely"]
    quality = area_under_curve(late["fall_probability"], late[main_column] > 0)
    text = "\n\n".join(
        [
            "# Shorting hyped US shares: first look with a price-and-volume stand-in",
            "Rules: `src/cac40_mood/trading/hype.py`, committed before the first run. Simulated\n"
            "on daily Yahoo prices, 2019 to 2024. Positive = the short made money. Returns are\n"
            "against the small-company fund IWM. The main number is the row for 5 sessions.\n"
            f"Shares with prices: {shares['symbol'].nunique()}. "
            f"Shares with at least one event: {trades['symbol'].nunique()}.\n"
            "Missing: shares that were delisted, fell below 1 dollar or hardly trade today. That\n"
            "probably hides some winning shorts, and a few losing ones that were bought up.\n"
            "Costs assumed: 0.50% for the round trip and a borrowing fee of 50% a year.",
            markdown_table(pd.DataFrame(rows)),
            f"Shares that rose at least 25% above the entry price within the 5 sessions: "
            f"{100 * (trades['worst_moment'] >= STOP_LOSS).mean():.0f}% of trades. "
            f"At least 100% above: {100 * (trades['worst_moment'] >= 1).mean():.1f}%. "
            f"Events dropped for broken prices: {dropped}.",
            "## By period, 5 sessions",
            markdown_table(pd.DataFrame(periods)),
            "## First simple model (price and volume only), judged on 2023 and 2024",
            f"Share of (faller, non-faller) pairs ranked correctly: {100 * quality:.0f}%.\n"
            "A coin gets 50%.",
            markdown_table(pd.DataFrame(thirds)),
            "## Follow-up looks (added after seeing the results above)",
            "The most likely fallers of 2023 and 2024:",
            markdown_table(follow_up_looks(top)),
            f"Of these trades, {100 * (top['worst_moment'] >= STOP_LOSS).mean():.0f}% rose at "
            f"least 25% above the entry price on the way, and "
            f"{100 * (top['worst_moment'] >= 1).mean():.0f}% at least doubled. A borrowing fee of "
            f"{100 * break_even_fee(top[main_column].mean()):.0f}% a year would eat the "
            "average gain.",
            "What the model learned from 2019 to 2022 (plus = a fall is more likely):",
            markdown_table(model_weights(trades)),
        ]
    )
    REPORT_PATH.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
