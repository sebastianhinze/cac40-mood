"""Put options on hyped shares: buying after the jump, reading real prices, and the price rule."""

import json

import numpy as np
import pandas as pd
import pytest

from cac40_mood.trading import hype_puts, put_prices


def _rows(day: str, price: float, swing: float, waits: tuple[int, ...]) -> list[dict[str, str]]:
    """Made-up answers of the collection: strikes around the price, all with the same volatility."""
    rows = []
    for wait in waits:
        for strike in (0.9 * price, price, 1.1 * price):
            ask = hype_puts.put_value(price, strike, wait, swing)
            expiry = str((pd.Timestamp(day) + pd.Timedelta(days=wait)).date())
            rows.append(
                {"expiration": expiry, "strike": strike, "bid": str(0.9 * ask), "ask": str(ask)}
            )
    return rows


def test_textbook_price():
    # Rule of thumb for a put at the share price: 0.4 times volatility times the root of the time.
    assert hype_puts.put_value(100, 100, 365 / 4, 0.2) == pytest.approx(0.4 * 0.2 * 0.5 * 100, 0.01)
    assert hype_puts.put_value(50, 100, 1, 0.2) == pytest.approx(50)  # deep in the money


def test_volatility_is_read_back_from_the_price():
    for swing in (0.3, 1.5, 4.0):
        paid = hype_puts.put_value(10, 11, 30, swing)
        assert hype_puts.swing_in_price(paid, 10, 11, 30) == pytest.approx(swing, abs=1e-6)
    assert np.isnan(hype_puts.swing_in_price(0.5, 10, 11, 30))  # cheaper than its value today


def test_the_put_is_bought_after_the_jump():
    sessions = pd.DatetimeIndex(["2025-12-23", "2025-12-24", "2025-12-26", "2025-12-29"])
    jump = pd.Timestamp("2025-12-24")
    known = {
        "ABC 2025-12-24": [{"strike": "1"}],
        "ABC 2025-12-26": [],
        "ABC 2025-12-29": [{"strike": "2"}],
    }
    assert put_prices.session_after(jump, sessions, 1) == "2025-12-26"  # Christmas is no session
    assert put_prices.first_prices("ABC", jump, sessions, known) == (
        "2025-12-29",
        [{"strike": "2"}],
    )


def test_cost_lies_between_the_expiries_around_four_weeks():
    day = pd.Timestamp("2025-03-03")
    calm, wild = _rows(str(day.date()), 20.0, 1.0, (18,)), _rows(str(day.date()), 20.0, 2.0, (38,))
    puts = put_prices.one_per_expiry(calm + wild, 20.0, day.date())
    assert puts["strike"].tolist() == [20.0, 20.0]
    middle = hype_puts.put_value(1, 1, 28, 1.5)
    assert hype_puts.four_week_cost(puts, 20.0) == pytest.approx(middle, abs=1e-6)
    no_buyers = puts.assign(bid=0.0)
    assert np.isnan(hype_puts.four_week_cost(no_buyers, 20.0))
    assert hype_puts.four_week_cost(no_buyers, 20.0, any_market=True) == pytest.approx(middle)


def test_old_trade_with_a_later_split():
    """10 old shares became 1 in May: Yahoo shows 200 for the 20 dollars of March."""
    days = pd.bdate_range("2025-03-03", "2025-06-30")
    closes = pd.Series(200.0, index=days)
    closes[days >= "2025-03-20"] = 150.0
    rows = _rows("2025-03-04", 20.0, 1.0, (17, 31))
    trade = hype_puts.old_trade(closes, pd.Timestamp("2025-03-04"), rows, {"2025-05-01": 0.1})
    assert trade["paid"] == pytest.approx(hype_puts.put_value(20, 20, 31, 1.0) / 20)
    assert trade["paid_out"] == pytest.approx(0.25)
    still_running = hype_puts.old_trade(
        closes[:"2025-03-14"], pd.Timestamp("2025-03-04"), rows, {"2025-05-01": 0.1}
    )
    assert "paid" not in still_running and still_running["cost"] > 0


def test_price_rule_finds_what_was_put_in():
    rng = np.random.default_rng(0)
    cases = pd.DataFrame(
        {
            "usual_volatility": rng.uniform(0.02, 0.10, 400),
            "log_run_up": rng.uniform(0.26, 0.9, 400),
            "log_dollars": rng.uniform(17, 22, 400),
        }
    )
    noise = np.exp(rng.normal(0, 0.1, 400))
    cases["cost"] = (
        1.5 * cases["usual_volatility"] ** 0.7 * np.exp(0.5 * cases["log_run_up"]) * noise
    )
    rule = hype_puts.fit_price_rule(cases)
    assert rule.params["log_usual_volatility"] == pytest.approx(0.7, abs=0.03)
    assert rule.params["log_run_up"] == pytest.approx(0.5, abs=0.1)
    assert hype_puts.estimate(rule, cases).mean() == pytest.approx(cases["cost"].mean(), rel=0.02)
    twice = hype_puts.estimate(rule, cases, 2.0)
    assert np.allclose(twice, 2 * hype_puts.estimate(rule, cases))


def test_groups_by_trading_before_the_jump():
    now = np.log([50e6, 50e6, 50e6])
    cases = pd.DataFrame({"log_dollars": now, "log_volume_ratio": np.log([100.0, 20.0, 5.0])})
    groups = hype_puts.by_usual_trading(cases)
    assert [part.index.tolist() for part in groups.values()] == [[0], [1], [2]]


def test_verdict():
    assert hype_puts.verdict({"left_pct": 3.0, "ci_low_pct": 0.5}) == "CHEAP ENOUGH"
    assert hype_puts.verdict({"left_pct": 3.0, "ci_low_pct": -0.5}) == "UNCLEAR"
    assert hype_puts.verdict({"left_pct": -0.1, "ci_low_pct": -4.0}) == "TOO EXPENSIVE"


def test_answers_are_kept_and_not_asked_for_twice(monkeypatch, tmp_path):
    asked = []

    def fake(questions):
        asked.extend(questions)
        return [[{"act_symbol": "ABC", "date": "2025-01-03", "strike": "5"}] for _ in questions]

    monkeypatch.setattr(put_prices, "OLD_PATH", tmp_path / "old.json")
    monkeypatch.setattr(put_prices, "ask_many", fake)
    sessions = pd.bdate_range("2025-01-01", periods=10)
    cases = pd.DataFrame({"symbol": ["ABC"], "date": [pd.Timestamp("2025-01-02")]})
    put_prices.download_old(cases, sessions)
    put_prices.download_old(cases, sessions)
    assert len(asked) == 1
    assert "date='2025-01-03'" in asked[0] and "BETWEEN '2025-01-17' AND '2025-02-22'" in asked[0]
    assert list(json.loads((tmp_path / "old.json").read_text())) == ["ABC 2025-01-03"]


def test_warm_shares_of_the_last_five_closes():
    days = pd.bdate_range("2026-12-14", periods=8)
    calm = pd.DataFrame({"date": days, "run_up": 0.0, "volume_ratio": 1.0, "dollars_now": 9e6})
    hot = calm.assign(run_up=0.4, volume_ratio=5.0)
    twice = calm.copy()
    twice.loc[[4, 6], ["run_up", "volume_ratio"]] = [[0.2, 3.0], [0.3, 3.0]]
    too_old = calm.copy()
    too_old.loc[2, ["run_up", "volume_ratio"]] = [0.9, 9.0]
    shares = {"CALM": calm, "OLD": too_old, "TWICE": twice, "HOT": hot}
    measures = pd.concat([share.assign(symbol=name) for name, share in shares.items()])
    warm = put_prices.warm_shares(measures)
    assert warm["symbol"].tolist() == ["HOT", "TWICE"]
    assert warm["date"].tolist() == [days[7], days[6]]


def test_empty_answers_of_a_tired_yahoo_are_not_kept(monkeypatch, tmp_path):
    class Ticker:
        def __init__(self, symbol):
            self.options = ()

    monkeypatch.setattr(put_prices.yf, "Ticker", Ticker)
    monkeypatch.setattr(put_prices, "PAUSE_SECONDS", 0)
    path = tmp_path / "with_options.json"
    with pytest.raises(RuntimeError, match="stopped answering"):
        put_prices.ask_yahoo(["ABC"], lambda symbol: False, path)
    assert not path.exists()
