"""Phase 9: the trading rules may only use what a buyer knew, at prices they could get."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from cac40_mood.trading import backtest, watch

MONDAY = pd.Timestamp("2023-03-06")


def announcement(published: str, tone: float, intraday: bool = False, period: str = "validation"):
    return {
        "firm_id": "MC",
        "event_session": MONDAY,
        "published_paris": published,
        "intraday": intraday,
        "period": period,
        "tone": tone,
        "surprise": 0.0,
        "confidence": 0.8,
    }


def test_only_documents_readable_before_the_open_are_used() -> None:
    documents = pd.DataFrame(
        [
            announcement("2023-03-03 18:00", 0.4),  # Friday after the close: usable
            announcement("2023-03-06 08:50", 0.6),  # exactly the cut-off: usable
            announcement("2023-03-06 08:55", -1.0),  # five minutes before the open: too late
            announcement("2023-03-06 11:00", -1.0, intraday=True),  # after we bought
        ]
    )
    events = backtest.events_known_at_open(documents)
    assert len(events) == 1
    assert events["tone"].iloc[0] == pytest.approx(0.5)
    evening = backtest.events_known_at_open(documents, evening_before_only=True)
    assert evening["tone"].tolist() == [pytest.approx(0.4)]


def test_test_period_is_never_used() -> None:
    documents = pd.DataFrame(
        [
            announcement("2023-03-03 18:00", 0.4),
            {**announcement("2025-03-03 18:00", 0.9, period="test"), "firm_id": "OR"},
        ]
    )
    assert backtest.events_known_at_open(documents)["firm_id"].tolist() == ["MC"]


def test_jump_and_day_trade_split_the_day_and_ignore_dividends() -> None:
    dates = pd.bdate_range("2023-03-01", periods=2)
    prices = pd.DataFrame(
        {
            "firm_id": "MC",
            "date": dates,
            "open": [100.0, 104.0],
            "close": [100.0, 102.0],
            # A 2% dividend between the two days: the first adjusted close is lower.
            "adj_close": [98.0, 102.0],
        }
    )
    day = backtest.daily_parts(prices).iloc[1]
    assert day["jump"] == pytest.approx(104 / 98 - 1)
    assert day["day_trade"] == pytest.approx(102 / 104 - 1)
    assert (1 + day["jump"]) * (1 + day["day_trade"]) == pytest.approx(102 / 98)


def test_costs_and_tax() -> None:
    assert backtest.round_trip_cost(0.001) == pytest.approx(0.002)
    assert backtest.round_trip_cost(0.001, True) == pytest.approx(0.006)


def test_a_pure_opening_jump_earns_nothing() -> None:
    """If all of the reaction is in the opening price, the tradable part must be about zero."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2023-01-02", periods=300)
    frames = []
    for firm in ("MC", "OR", "AI", "BN"):
        jumps = rng.normal(0, 0.002, 300)
        if firm == "MC":
            jumps[10:290:7] += 0.03
        moves = rng.normal(0, 0.002, 300)
        close = 100 * np.cumprod((1 + jumps) * (1 + moves))
        columns = {"open": close / (1 + moves), "close": close, "adj_close": close}
        frames.append(pd.DataFrame({"firm_id": firm, "date": dates, **columns}))
    events = pd.DataFrame([announcement("2023-01-01 18:00", 0.8)] * 40)
    events["event_session"] = dates[10:290:7]
    trades = backtest.build_trades(events, pd.concat(frames))
    parts = backtest.results(trades)["parts"].set_index(["signal", "part"])["mean_pct"]
    main = parts["positive tone (main rule)"]
    assert main["previous close to open (missed)"] > 2.0
    assert abs(main["open to close (tradable)"]) < 0.15


def record(doc_id: str, published: str) -> dict[str, str]:
    return {
        "doc_id": doc_id,
        "isin": "FR0000121014",
        "title": "Résultats",
        "lang": "fr",
        "pdf_path": f"{doc_id}.pdf",
        "type_code": "001007",
        "ts_amf": published,
        "ts_market": "8888-01-01T00:00:00+00:00",
        "ts_emit": published,
    }


def test_lag_is_measured_only_for_filings_that_appear_while_watching() -> None:
    seen = datetime(2026, 12, 28, 10, 30, tzinfo=UTC)
    records = [record("OLD", "2026-12-28T09:00:00+00:00"), record("NEW", "2026-12-28T10:00:00Z")]
    firms = {"FR0000121014": "MC"}
    entries = watch.new_entries(records, {"OLD"}, firms, seen, first_look=False)
    assert [(e["doc_id"], e["lag_minutes"]) for e in entries] == [("NEW", 30.0)]
    first = watch.new_entries(records, set(), firms, seen, first_look=True)
    assert all(entry["lag_minutes"] is None for entry in first)
    assert not watch.should_buy({**first[0], "tone": 0.9})


def minute_table(start: str, prices: list[float]) -> pd.DataFrame:
    index = pd.date_range(start, periods=len(prices), freq="min", tz="UTC")
    return pd.DataFrame({"open": prices, "close": prices}, index=index)


def journal_entry(published: str, decided: str) -> dict:
    return {
        "doc_id": "NEW",
        "firm_id": "MC",
        "buy": True,
        "tone": 0.6,
        "lag_minutes": 2.0,
        "published_utc": published,
        "decided_utc": decided,
    }


def test_simulated_trade_buys_after_the_decision_and_reports_the_missed_move() -> None:
    # Winter: 15:55 UTC = 16:55 Paris. News at 15:57, price jumps at once, we decide at 15:59:20.
    prices = [100.0, 100.0, 103.0, 103.0, 103.0, 104.0, 104.0]
    bars = pd.concat(
        [minute_table("2026-01-05 15:55", prices), minute_table("2026-01-05 16:28", [104.0])]
    )
    trade = watch.simulate_trade(
        journal_entry("2026-01-05T15:57:00+00:00", "2026-01-05T15:59:20+00:00"), bars
    )
    assert trade["entry_utc"].startswith("2026-01-05T16:00")
    assert trade["price_before_news"] == 100.0
    assert trade["missed_move"] == pytest.approx(0.04)
    assert trade["gross_return"] == pytest.approx(0.0)
    assert trade["net_return"] == pytest.approx(-0.002)


def test_trade_after_the_close_waits_for_the_next_session() -> None:
    evening = journal_entry("2026-01-05T17:00:00+00:00", "2026-01-05T17:05:00+00:00")
    today = minute_table("2026-01-05 16:20", [100.0] * 5)
    assert watch.simulate_trade(evening, today) is None
    next_morning = minute_table("2026-01-06 08:00", [105.0, 106.0])
    assert watch.simulate_trade(evening, pd.concat([today, next_morning])) is None  # still open
    next_close = minute_table("2026-01-06 16:28", [107.0, 107.0])
    trade = watch.simulate_trade(evening, pd.concat([today, next_morning, next_close]))
    assert trade["entry_price"] == 105.0
    assert trade["exit_price"] == 107.0
    assert trade["missed_move"] == pytest.approx(0.05)


def test_first_empty_look_does_not_hide_the_next_filing(tmp_path, monkeypatch) -> None:
    journal = tmp_path / "journal.jsonl"
    monkeypatch.setattr(watch, "recent_filings", lambda *args: [])
    assert watch.poll(session=None, scorer=None, journal=journal) == []
    new = [record("NEW", "2026-12-28T10:00:00Z")]
    monkeypatch.setattr(watch, "recent_filings", lambda *args: new)
    entries = watch.poll(session=None, scorer=None, journal=journal)
    assert [entry["first_look"] for entry in entries] == [False]
    assert watch.poll(session=None, scorer=None, journal=journal) == []


def test_part_of_day_uses_paris_time() -> None:
    from cac40_mood.trading.feed_lag import part_of_day

    summer_morning = pd.Timestamp("2026-07-01 06:30", tz="UTC").tz_convert("Europe/Paris")
    assert part_of_day(summer_morning) == "before the open"
    assert part_of_day(pd.Timestamp("2026-07-01 17:30")) == "after the close or weekend"
