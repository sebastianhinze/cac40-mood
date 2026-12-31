"""The lock-up model: it finds a planted reason and learns nothing from the cases it judges."""

import numpy as np
import pandas as pd

from cac40_mood.trading import lockup_model


def _trades(seed: int, cases: int, planted: float) -> pd.DataFrame:
    """Shorts that make more, the more the share has risen since its listing."""
    rng = np.random.default_rng(seed)
    since_listing = np.exp(rng.normal(0, 0.4, cases)) - 1
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2012-01-02", periods=cases, freq="W-MON"),
            "short": planted * np.log1p(since_listing) + rng.normal(0, 0.10, cases),
            "highest": 0.1,
            "dollars": np.exp(rng.normal(17, 1, cases)),
            "swing": np.exp(rng.normal(-3.3, 0.3, cases)),
            "since_listing": since_listing,
            "month": np.exp(rng.normal(0, 0.1, cases)) - 1,
        }
    )


def test_a_planted_reason_is_learned_and_sorts_new_cases():
    learned, new = _trades(1, 200, planted=0.2), _trades(2, 200, planted=0.2)
    model, scale = lockup_model.fit(learned)
    assert model.params["since_listing"] > 0.05
    table = lockup_model.halves(new, lockup_model.forecast(model, scale, new))
    assert table["gap_pct"].iloc[0] > 5
    assert table["gap_p_value"].iloc[0] < 0.01


def test_a_forecast_does_not_depend_on_the_other_new_cases():
    learned, new = _trades(1, 200, planted=0.2), _trades(2, 50, planted=0.2)
    model, scale = lockup_model.fit(learned)
    alone = lockup_model.forecast(model, scale, new.iloc[:1])
    together = lockup_model.forecast(model, scale, new)
    assert np.isclose(alone.iloc[0], together.iloc[0])
