"""The final test: the model and its level come from the study cases, the verdict from the rule."""

import numpy as np
import pandas as pd

from cac40_mood.trading import hype, hype_final, hype_longer


def _cases(number: int, start: str, end: str, seed: int) -> pd.DataFrame:
    """Made-up cases in which a big last day makes a fall more likely."""
    rng = np.random.default_rng(seed)
    cases = pd.DataFrame({name: rng.normal(size=number) for name in hype.FEATURES})
    cases["date"] = pd.date_range(start, end, periods=number).normalize()
    cases["short_5"] = 0.05 * cases["last_day"] + rng.normal(0, 0.05, number)
    return cases


def test_picks_are_the_likely_fallers():
    study = _cases(600, "2019-01-01", "2024-12-01", seed=0)
    final = hype_final.pick(study, _cases(300, "2025-01-01", "2026-11-01", seed=1))
    picked = final["picked"]
    assert 0.2 < picked.mean() < 0.5
    assert final.loc[picked, "short_5"].mean() > final.loc[~picked, "short_5"].mean() + 0.03


def test_a_pick_does_not_depend_on_other_final_cases():
    study = _cases(600, "2019-01-01", "2024-12-01", seed=0)
    final = _cases(300, "2025-01-01", "2026-11-01", seed=1)
    all_at_once = hype_final.pick(study, final)
    alone = hype_final.pick(study, final.iloc[:10])
    pd.testing.assert_frame_equal(all_at_once.iloc[:10], alone)


def test_verdict():
    assert hype_final.verdict({"ci_low_pct": 3.0, "mean_after_costs_pct": 4.0}, 0.015) == "WORKS"
    promising = {"ci_low_pct": 1.0, "mean_after_costs_pct": 4.0}
    assert hype_final.verdict(promising, 0.015) == "PROMISING"
    losing = {"ci_low_pct": -4.0, "mean_after_costs_pct": -0.1}
    assert hype_final.verdict(losing, 0.015) == "DOES NOT WORK"


def test_only_huge_moves_inside_a_case_are_looked_up(monkeypatch):
    days = pd.bdate_range("2025-01-01", periods=60)
    measures = pd.DataFrame({"symbol": "ABC", "date": days, "day": 0.01})
    measures.loc[[10, 32, 59], "day"] = [6.0, -0.9, 6.0]  # before, inside and after the case
    cases = pd.DataFrame({"symbol": ["ABC"], "date": [days[30]]})
    moves = hype_final.huge_moves(measures, cases)
    assert moves["day"].tolist() == [days[32]]
    monkeypatch.setattr(hype_final, "FORGOTTEN_SPLITS", (("ABC", str(days[30].date())),))
    assert hype_final.without_forgotten_splits(cases).empty


def test_a_short_that_doubles_is_bought_back():
    days = pd.bdate_range("2025-01-01", periods=30)
    measures = pd.DataFrame({"date": days, "open": 10.0, "high": 11.0, "close": 9.0})
    calm = measures.assign(symbol="CALM")
    rocket = measures.assign(symbol="ROCKET")
    rocket.loc[7, ["open", "high"]] = [30.0, 40.0]  # opens at three times the entry price
    cases = pd.DataFrame({"symbol": ["CALM", "ROCKET"], "date": [days[4]] * 2, "short_20": 0.1})
    result = hype_longer.paths(pd.concat([calm, rocket]), cases)
    assert result["short_20_out"].tolist() == [0.1, -2.0]
    assert result["worst_moment_20"].round(6).tolist() == [0.1, 3.0]
    assert result["put_pays"].round(6).tolist() == [0.1, 0.1]
