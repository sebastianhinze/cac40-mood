"""The final test: its costs, its verdict, and that it cannot be run a second time by accident."""

import sys

import numpy as np
import pandas as pd

from cac40_mood.trading import lockup_final


def _trades(mean: float, cases: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-01-06", periods=cases, freq="W-MON"),
            "short": rng.normal(mean, 0.10, cases),
            "highest": 0.1,
        }
    )


def test_costs_are_half_a_percent_and_three_weeks_of_the_fee():
    assert np.isclose(lockup_final.COSTS, 0.005 + 0.30 * 21 / 365)


def test_verdict_needs_a_clear_fall_and_something_left():
    clear, unclear = (
        {"more_in_window_pct": 4.0, "p_value": 0.01},
        {
            "more_in_window_pct": 2.0,
            "p_value": 0.20,
        },
    )
    assert lockup_final.verdict(clear, after_all_pct=1.0) == "WORTH A TRIAL"
    assert lockup_final.verdict(unclear, after_all_pct=1.0) == "UNCLEAR"
    assert lockup_final.verdict(clear, after_all_pct=-0.1) == "DROPPED"
    wrong_way = {"more_in_window_pct": -4.0, "p_value": 0.01}
    assert lockup_final.verdict(wrong_way, after_all_pct=1.0) == "DROPPED"


def test_the_fee_is_the_only_difference_between_the_two_results():
    after_all, before_fee = lockup_final.rows("x", _trades(0.05))
    fee = 100 * 0.30 * 21 / 365
    assert np.isclose(before_fee["mean_pct"] - after_all["mean_pct"], fee)


def test_the_test_is_not_run_twice(tmp_path, monkeypatch, capsys):
    report = tmp_path / "report.md"
    report.write_text("the first result")
    monkeypatch.setattr(lockup_final, "REPORT_PATH", report)
    monkeypatch.setattr(sys, "argv", ["lockup_final", "--run"])
    lockup_final.main()
    assert report.read_text() == "the first result"
    assert "already run" in capsys.readouterr().out
