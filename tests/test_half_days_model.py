"""The half-day model: nothing from the next day in its inputs, and it finds a planted pattern."""

import numpy as np
import pandas as pd
import pytest

from cac40_mood.trading import half_days_model as model


def _shares(sessions: int = 100, number: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2010-01-04", periods=sessions)
    closes = 100 * np.exp(rng.normal(0, 0.02, (sessions, number)).cumsum(axis=0))
    opens = closes * np.exp(rng.normal(0, 0.01, (sessions, number)))
    return pd.DataFrame(
        {
            "date": np.repeat(days, number),
            "symbol": np.tile([f"S{share:02d}" for share in range(number)], sessions),
            "open": opens.ravel(),
            "close": closes.ravel(),
            "traded_close": closes.ravel(),
            "volume": rng.uniform(1e4, 1e5, sessions * number),
        }
    )


def test_inputs_do_not_change_when_the_next_day_changes():
    shares = _shares()
    days = pd.DatetimeIndex(sorted(shares["date"].unique()))
    half = days[[80]]
    before = model.cases(shares, half)
    after_half_day = shares["date"] > half[0]
    shares.loc[after_half_day, ["open", "close", "traded_close"]] *= 1.5
    shares.loc[after_half_day, "volume"] *= 3
    after = model.cases(shares, half)
    pd.testing.assert_frame_equal(before[model.FEATURES], after[model.FEATURES])


def test_inputs_are_compared_with_the_average_share():
    shares = _shares()
    days = pd.DatetimeIndex(sorted(shares["date"].unique()))
    table = model.cases(shares, days[[80, 90]])
    assert table["swing"].gt(0).all()
    assert (table["day"] * table["swing"]).groupby(level="date").mean().abs().max() < 1e-3


def _planted(rows: int, seed: int) -> pd.DataFrame:
    """The day's move turns back by a third, the overnight gap stays."""
    rng = np.random.default_rng(seed)
    table = pd.DataFrame(rng.normal(0, 1, (rows, 5)), columns=model.FEATURES)
    dates = pd.date_range("2001-01-01", "2016-12-31", periods=rows // 40)
    swing = 0.02
    target = -0.33 * table["day"] + rng.normal(0, 1, rows)
    return table.assign(
        date=np.repeat(dates.normalize(), 40)[:rows],
        city=np.where(np.arange(rows) < rows // 2, "Paris", "Tokyo"),
        swing=swing,
        target=target,
        later=target * swing,
        move=(table["gap"] + table["day"]) * swing,
    )


def test_model_finds_a_planted_pattern_and_beats_the_simple_rule():
    table = _planted(8000, seed=1)
    coefficients = model.fit(table).params
    assert coefficients["day"] == pytest.approx(-0.33, abs=0.05)
    assert coefficients["gap"] == pytest.approx(0, abs=0.05)
    table = table.assign(predicted=model.predicted_by_other_years(table))
    result = model.compare(table).set_index(["half-days", "rule"])
    simple, learned = (result.loc[("all exchanges", rule)] for rule in ("simple rule", "model"))
    # It takes more positions than ten a day, so the total counts and not the average.
    assert simple["mean_pct"] > 0
    assert learned["mean_pct"] > 0
    assert learned["mean_pct"] * learned["n"] > simple["mean_pct"] * simple["n"]
