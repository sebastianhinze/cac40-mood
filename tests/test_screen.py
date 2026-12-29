"""The idea screen must not use later information, and its arithmetic must be right."""

import numpy as np
import pandas as pd
import pytest

from cac40_mood.trading import results_day, screen


def _prices(days: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for firm in ("AA", "BB", "CC"):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, days)))
        open_ = close * np.exp(rng.normal(0, 0.002, days))
        frames.append(
            pd.DataFrame(
                {
                    "firm_id": firm,
                    "date": pd.bdate_range("2021-01-04", periods=days),
                    "open": open_,
                    "high": np.maximum(open_, close) * 1.002,
                    "low": np.minimum(open_, close) * 0.998,
                    "close": close,
                    "adj_close": close,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_trade_runs_from_next_open_to_fifth_close():
    prices = _prices()
    days = screen.firm_days(prices)
    aa_raw = prices[prices["firm_id"] == "AA"].reset_index(drop=True)
    aa = days[days["firm_id"] == "AA"].reset_index(drop=True)
    assert aa["after"][10] == pytest.approx(aa_raw["close"][15] / aa_raw["open"][11] - 1)


def test_signal_ignores_the_future():
    prices = _prices()
    changed = prices.copy()
    cut = prices["date"].unique()[80]
    later = changed["date"] > cut
    changed.loc[later, ["open", "close", "adj_close"]] *= 2
    columns = ["day_excess", "usual_move"]
    before, after = screen.firm_days(prices), screen.firm_days(changed)
    kept = before["date"] <= cut
    pd.testing.assert_frame_equal(before.loc[kept, columns], after.loc[kept, columns])


def test_news_flag_covers_today_and_yesterday_only():
    days = _prices(days=6)
    dates = days["date"].unique()
    news = pd.DataFrame({"firm_id": ["AA"], "event_session": [dates[2]]})
    flagged = screen.add_news_flag(days, news)
    assert flagged.loc[flagged["has_news"], "date"].tolist() == [dates[2], dates[3]]
    assert set(flagged.loc[flagged["has_news"], "firm_id"]) == {"AA"}


def test_first_filing_of_a_results_season():
    sessions = pd.to_datetime(["2021-02-10", "2021-03-01", "2021-04-28"])
    news = pd.DataFrame({"firm_id": "AA", "event_session": sessions, "topic": "results"})
    # 1 March is 19 days after the results; 28 April is a new season.
    expected = [pd.Timestamp("2021-02-10"), pd.Timestamp("2021-04-28")]
    assert screen.results_sessions(news)["date"].tolist() == expected


def test_exposure_uses_only_the_past():
    prices = _prices(days=400).query("firm_id == 'AA'")
    changed = prices.copy()
    cut = prices["date"].iloc[350]
    changed.loc[changed["date"] > cut, "high"] *= 3
    before, after = screen.managed_index(prices), screen.managed_index(changed)
    pd.testing.assert_frame_equal(before[before["date"] <= cut], after[after["date"] <= cut])


def test_holm():
    assert screen.holm([0.01, 0.04, 0.03, 0.5]) == pytest.approx([0.04, 0.09, 0.09, 0.5])


def test_title_rule_separates_results_from_votes():
    titles = pd.Series(
        [
            "Résultats annuels 2017",
            "Chiffre d'affaires du premier trimestre",
            "Résultat des votes de l'assemblée générale",
            "Résultat de l'offre publique",
            "Nouveau contrat au Brésil",
        ]
    )
    assert results_day.about_results(titles).tolist() == [True, True, False, False, False]
