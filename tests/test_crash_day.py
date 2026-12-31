"""The day after a crash: right day, right filters, and nothing from the future."""

import numpy as np
import pandas as pd

from cac40_mood.trading import crash_day

CRASH_DAY = 100


def _exchange(next_day_fall: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """20 calm shares. Share S0 falls 20% on day 100 and `next_day_fall` during the next day."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2012-01-02", periods=140)
    tables = []
    for number in range(20):
        night, day = rng.normal(0, 0.004, 140), rng.normal(0, 0.008, 140)
        if number == 0:
            day[CRASH_DAY] = -0.20
            day[CRASH_DAY + 1] = -next_day_fall
        close = 50 * np.cumprod((1 + night) * (1 + day))
        opening = close / (1 + day)
        tables.append(
            pd.DataFrame(
                {
                    "symbol": f"S{number}",
                    "date": days,
                    "open": opening,
                    "close": close,
                    "traded_close": close,
                    "volume": 1e5,
                }
            )
        )
    return pd.concat(tables, ignore_index=True)


def test_the_short_earns_the_fall_of_the_next_day():
    found = crash_day.crashes(_exchange(next_day_fall=0.03))
    assert list(found["symbol"]) == ["S0"]
    assert found["date"].iloc[0] == pd.bdate_range("2012-01-02", periods=140)[CRASH_DAY]
    assert abs(found["short"].iloc[0] - 0.03) < 0.01


def test_repeated_and_far_away_openings_are_left_out():
    shares = _exchange(next_day_fall=0.03)
    crash = shares.index[shares["symbol"] == "S0"][CRASH_DAY]
    repeated, far = shares.copy(), shares.copy()
    repeated.loc[crash + 1, "open"] = shares.loc[crash, "close"]
    far.loc[crash + 1, "open"] = shares.loc[crash, "close"] * 1.10
    assert crash_day.crashes(repeated).empty
    assert crash_day.crashes(far).empty


def test_choice_does_not_depend_on_what_happens_after_the_opening():
    """Same crash, very different days after it: the case is chosen in both worlds."""
    calm, wild = _exchange(next_day_fall=0.0), _exchange(next_day_fall=0.10)
    assert len(crash_day.crashes(calm)) == len(crash_day.crashes(wild)) == 1
    later = calm.copy()
    late = later["date"] > later["date"].unique()[CRASH_DAY + 1]
    later.loc[late, ["open", "close", "traded_close"]] *= 3
    pd.testing.assert_frame_equal(crash_day.crashes(later), crash_day.crashes(calm))


def test_verdict_needs_a_clear_gain_after_costs():
    assert crash_day.verdict({"mean_pct": 0.8, "p_value": 0.01}) == "HOLDS UP"
    assert crash_day.verdict({"mean_pct": 0.8, "p_value": 0.20}) == "DOES NOT HOLD UP"
    assert crash_day.verdict({"mean_pct": -0.8, "p_value": 0.01}) == "DOES NOT HOLD UP"
