"""The trial's picks and results on a small made-up exchange."""

import pandas as pd
import pytest

from cac40_mood.trading import half_day_trial


def _shares() -> tuple[pd.DataFrame, pd.Timestamp]:
    """Twelve flat shares. On day 70, share k moves by k - 5.5 percent; the next day all turn."""
    days = pd.bdate_range("2026-01-01", periods=72)
    rows = []
    for number in range(12):
        move = 1 + (number - 5.5) / 100
        for index, day in enumerate(days):
            close = 100.0 if index < 70 else 100.0 * move
            opening = close
            if index == 71:  # opens where the half-day ended, closes where it started
                close = 100.0
            rows.append((f"S{number:02d}", day, opening, close, close, 1000.0))
    columns = ["symbol", "date", "open", "close", "traded_close", "volume"]
    return pd.DataFrame(rows, columns=columns), days[70]


def test_picks_are_the_biggest_fallers_and_risers_of_the_half_day():
    shares, half_day = _shares()
    table = half_day_trial.picks(shares, half_day)
    assert list(table["symbol"][:5]) == ["S00", "S01", "S02", "S03", "S04"]
    assert list(table["symbol"][5:]) == ["S11", "S10", "S09", "S08", "S07"]
    assert table["move_pct"].iloc[0] == pytest.approx(-5.5)


def test_picks_do_not_change_when_the_next_day_is_known():
    shares, half_day = _shares()
    known_that_evening = shares[shares["date"] <= half_day]
    before = half_day_trial.picks(known_that_evening, half_day)
    pd.testing.assert_frame_equal(before, half_day_trial.picks(shares, half_day))


def test_result_runs_from_the_next_opening_to_that_close():
    shares, half_day = _shares()
    done = half_day_trial.result(half_day_trial.picks(shares, half_day), shares, half_day)
    assert done["open_to_close_pct"].iloc[0] == pytest.approx(100 * (100 / 94.5 - 1))
    assert (done.loc[done["side"] == "short", "open_to_close_pct"] < 0).all()
