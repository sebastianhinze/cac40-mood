"""The final test: the model and its level come from the study cases, the verdict from the rule."""

import numpy as np
import pandas as pd

from cac40_mood.trading import hype, hype_final


def _cases(number: int, start: str, end: str, seed: int) -> pd.DataFrame:
    """Made-up cases in which a big last day makes a fall more likely."""
    rng = np.random.default_rng(seed)
    cases = pd.DataFrame({name: rng.normal(size=number) for name in hype.FEATURES})
    cases["date"] = pd.date_range(start, end, periods=number).normalize()
    cases["short_5"] = 0.05 * cases["last_day"] + rng.normal(0, 0.05, number)
    return cases


def test_picks_are_the_likely_fallers():
    study = _cases(600, "2019-01-01", "2024-12-01", seed=0)
    final = hype_final.pick(study, _cases(300, "2025-01-01", "2026-11-01", 1), hype.FEATURES)
    picked = final["picked"]
    assert 0.2 < picked.mean() < 0.5
    assert final.loc[picked, "short_5"].mean() > final.loc[~picked, "short_5"].mean() + 0.03


def test_a_pick_does_not_depend_on_other_final_cases():
    study = _cases(600, "2019-01-01", "2024-12-01", seed=0)
    final = _cases(300, "2025-01-01", "2026-11-01", seed=1)
    all_at_once = hype_final.pick(study, final, hype.FEATURES)
    alone = hype_final.pick(study, final.iloc[:10], hype.FEATURES)
    pd.testing.assert_frame_equal(all_at_once.iloc[:10], alone)


def test_verdict():
    assert hype_final.verdict({"ci_low_pct": 3.0, "mean_after_costs_pct": 4.0}, 0.015) == "WORKS"
    promising = {"ci_low_pct": 1.0, "mean_after_costs_pct": 4.0}
    assert hype_final.verdict(promising, 0.015) == "PROMISING"
    losing = {"ci_low_pct": -4.0, "mean_after_costs_pct": -0.1}
    assert hype_final.verdict(losing, 0.015) == "DOES NOT WORK"
