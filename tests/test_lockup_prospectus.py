"""Reading a prospectus: the phrases that matter are found, and the split measures what it says."""

import numpy as np
import pandas as pd

from cac40_mood.trading import lockup_prospectus as prospectus

SUMMARY = (
    b"<p>Common stock offered by us</p><p>10,000,000 shares</p>"
    b"<p>Common stock to be outstanding after this offering</p><p>82,500,000 shares</p>"
)
LOCK_UP = (
    b"<p>Our directors and officers have agreed not to sell any shares for a period of "
    b"180&#160;days after the date of this prospectus.</p>"
)


def test_plain_case_is_read_correctly():
    found = prospectus.facts(prospectus.plain_text(SUMMARY + LOCK_UP))
    assert found == {
        "names_180_days": True,
        "early_release": False,
        "venture_capital": False,
        "shares_after": 82_500_000,
        "shares_offered": 10_000_000,
    }


def test_other_length_early_release_and_venture_funds():
    page = (
        b"for 90 days after the date of this prospectus. In an early release, 25% may be sold on "
        b"the second trading day. Holders include venture capital funds."
    )
    found = prospectus.facts(prospectus.plain_text(page))
    assert not found["names_180_days"]
    assert found["early_release"]
    assert found["venture_capital"]
    assert found["shares_after"] is None


def _trades(extra: float) -> tuple[pd.DataFrame, pd.Series]:
    """Two periods with a different level, and `extra` for every yes."""
    rng = np.random.default_rng(4)
    count = 400
    yes = pd.Series(rng.integers(0, 2, count).astype(float))
    later = np.arange(count) >= count // 2
    trades = pd.DataFrame(
        {
            "date": pd.date_range("2010-01-01", periods=count, freq="W"),
            "period": np.where(later, "2018 to 2024", "2000 to 2018"),
            "short": 0.05 * later + extra * yes + rng.normal(0, 0.05, count),
        }
    )
    return trades, yes


def test_split_finds_the_difference_and_ignores_unknown_answers():
    trades, yes = _trades(extra=0.06)
    yes.iloc[:10] = np.nan
    row = prospectus.split(trades, yes)
    assert row["yes"] + row["no"] == 390
    assert abs(row["difference_pct"] - 6) < 1.5
    assert row["p_value"] < 0.001
