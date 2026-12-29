"""Shorting hype and the wording ideas: right days, right sign, nothing from the future."""

import numpy as np
import pandas as pd
import pytest

from cac40_mood.trading import hype, wording


def _share(jump_at: int = 100, days: int = 140) -> pd.DataFrame:
    """A quiet share that doubles in one session on ten times the volume, then halves again."""
    rng = np.random.default_rng(0)
    close = 10 * np.exp(np.cumsum(rng.normal(0, 0.005, days)))
    close[jump_at:] *= 2
    close[jump_at + 6 :] /= 2
    volume = np.full(days, 5e6)
    volume[jump_at : jump_at + 5] = 1e8
    return pd.DataFrame(
        {
            "symbol": "HYPE",
            "date": pd.bdate_range("2021-01-04", periods=days),
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "traded_close": close,
            "volume": volume,
        }
    )


def _flat_fund(share: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"open": 100.0, "close": 100.0}, index=pd.DatetimeIndex(share["date"]))


def test_short_starts_at_the_next_open():
    share = _share()
    trades = hype.trades_after_hype(hype.add_measures(share), _flat_fund(share))
    assert len(trades) == 1
    event = share.index[share["date"] == trades["date"][0]][0]
    expected = -(share["close"][event + 5] / share["open"][event + 1] - 1)
    assert trades["short_5"][0] == pytest.approx(expected)


def test_hype_measures_ignore_the_future():
    share = _share()
    changed = share.copy()
    changed.loc[changed.index > 110, ["open", "high", "low", "close", "volume"]] *= 3
    names = ["run_up", "volume_ratio", *hype.FEATURES]
    before, after = hype.add_measures(share), hype.add_measures(changed)
    pd.testing.assert_frame_equal(before.loc[:110, names], after.loc[:110, names])


def test_stop_limits_the_loss():
    share = _share(jump_at=100)
    # After the jump the share runs up another 60%, slowly enough for a stop order to fill.
    share.loc[102:, ["open", "high", "low", "close"]] *= 1.6
    share.loc[102:, "low"] *= 0.7
    trades = hype.trades_after_hype(hype.add_measures(share), _flat_fund(share))
    assert trades["short_with_stop"].min() >= -0.65


def test_area_under_curve():
    score = pd.Series([0.1, 0.4, 0.35, 0.8])
    assert hype.area_under_curve(score, pd.Series([False, False, True, True])) == pytest.approx(
        0.75
    )


def test_vanished_sentences():
    kept = "Le groupe confirme son objectif de croissance organique pour cette année entière."
    dropped = "Nous sommes très confiants dans la forte progression de notre activité en Chine."
    added = (
        "Les tensions géopolitiques pèsent sur la demande de nos clients dans plusieurs régions."
    )
    result = wording.compare_years((f"{kept} {dropped}", f"{kept} {added}"))
    assert result["vanished"] == pytest.approx(0.5)
    assert result["lost_cheer"] > 0


def test_slip_line_is_fitted_on_train_only():
    rng = np.random.default_rng(1)
    english = rng.normal(1, 1, 200)
    table = pd.DataFrame(
        {
            "cheer_en": english,
            "cheer_fr": 0.2 + 0.5 * english,
            "words_fr": 500,
            "length_ratio": 1.1,
            "unmatched_numbers": 0.0,
            "split": ["train"] * 100 + ["val"] * 100,
        }
    )
    table.loc[table["split"] == "val", "cheer_fr"] -= 0.3  # gloomier French only in validation
    slip = wording.add_slip(table)["slip"]
    assert slip[:100].abs().max() < 1e-9
    assert slip[100:].tolist() == pytest.approx([-0.3] * 100)


def test_last_years_version_is_older_and_from_the_same_firm():
    same_text = "résultats annuels en hausse " * 5
    texts = pd.Series({"a21": same_text, "a22": same_text, "b21": same_text})
    documents = pd.DataFrame(
        {
            "doc_id": ["a21", "a22", "b21"],
            "firm_id": ["A", "A", "B"],
            "topic": "results",
            "event_session": pd.to_datetime(["2021-02-10", "2022-02-09", "2021-02-10"]),
        }
    )
    assert wording.last_years_version(documents, texts).to_dict() == {"a22": "a21"}


def test_forward_excess_enters_at_the_next_open():
    dates = pd.bdate_range("2021-01-04", periods=5)
    prices = pd.concat(
        pd.DataFrame(
            {"firm_id": firm, "date": dates, "open": opens, "close": closes, "adj_close": closes}
        )
        for firm, opens, closes in (
            ("A", [10, 10, 11, 12, 13.0], [10, 11, 12, 13, 14.0]),
            ("B", [5.0] * 5, [5.0] * 5),
        )
    )
    gain = wording.forward_excess(prices, 2).set_index(["firm_id", "event_session"])["excess"]
    # A: buy at 10 (second open), sell at 12 (third close) = +20%; the average of A and B is +10%.
    assert gain["A", dates[0]] == pytest.approx(0.10)
