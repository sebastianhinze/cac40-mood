"""Phase 9: the trading rules may only use what a buyer knew, at prices they could get."""

import json
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cac40_mood.data import amf_api
from cac40_mood.scoring.scorer import ScoringConfig
from cac40_mood.trading import backtest, feed_lag, watch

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


def test_documents_follow_the_projects_own_rules(monkeypatch, tmp_path) -> None:
    documents = pd.DataFrame(
        [
            {**announcement("2020-04-01 18:00", 0.4, period="train"), "doc_id": "IN_FEED_HOLE"},
            {**announcement("2021-04-01 18:00", 0.4, period="train"), "doc_id": "SIZE_FROM_LATER"},
            {**announcement("2023-03-03 18:00", 0.4), "doc_id": "GOOD"},
            {**announcement("2025-03-03 18:00", 0.4, period="test"), "doc_id": "TEST_PERIOD"},
        ]
    )
    # Fresh clone: only the public bundle, so only the feed hole can be recognised.
    monkeypatch.setattr(backtest, "TABLE_PATH", tmp_path / "missing.parquet")
    kept, note = backtest.project_documents(documents)
    assert kept["doc_id"].tolist() == ["SIZE_FROM_LATER", "GOOD"]
    assert "without the 1 " in note
    # With the local tables: exactly the set that every other analysis uses.
    local_table = tmp_path / "firm_revenue.parquet"
    local_table.touch()
    monkeypatch.setattr(backtest, "TABLE_PATH", local_table)
    allowed = pd.DataFrame({"doc_id": ["GOOD"]})
    monkeypatch.setattr(backtest, "load_documents", lambda: (allowed, None))
    assert backtest.project_documents(documents)[0]["doc_id"].tolist() == ["GOOD"]


def test_tax_follows_the_head_office_not_the_isin() -> None:
    dates = pd.bdate_range("2023-03-01", periods=10)
    flat = {"open": 100.0, "close": 100.0, "adj_close": 100.0}
    prices = pd.concat([pd.DataFrame({"firm_id": f, "date": dates, **flat}) for f in ("MC", "ERF")])
    documents = pd.DataFrame([announcement("2023-03-03 18:00", 0.4)] * 2)
    documents["firm_id"] = ["MC", "ERF"]  # Eurofins: French ISIN, head office in Luxembourg
    trades = backtest.build_trades(documents, prices).set_index("firm_id")
    assert trades["pays_tax"].to_dict() == {"MC": True, "ERF": False}


def test_p_values_and_their_adjustment() -> None:
    table = backtest.add_p_values(pd.DataFrame({"t": [-1.96, 0.0, 4.0]}))
    assert table["p_value"].iloc[0] == pytest.approx(0.05, abs=1e-4)
    assert table["p_value"].iloc[1] == pytest.approx(1.0)
    assert (table["bh_p_value"] >= table["p_value"]).all()


def record(doc_id: str, published: datetime) -> dict[str, str]:
    """One filing as the API returns it (raw field names)."""
    return {
        "fichierdecontenu_inf_fic_nom": f"MKW/2026/12/{doc_id}.pdf",
        "identificationsociete_iso_cd_isi": "FR0000121014",  # LVMH
        "informationdeposee_inf_stp_pri": "001007",
        "informationdeposee_inf_lng_inf": "Fran\u00e7ais",
        "informationdeposee_inf_tit_inf": "R\u00e9sultats",
        "uin_dat_amf": published.isoformat(),
        "uin_dat_mar": "8888-01-01T00:00:00+00:00",
        "informationdeposee_inf_dat_emt": published.isoformat(),
    }


@pytest.fixture
def feed(monkeypatch):
    """A pretend feed: `rows` is what the API returns, `complete` the state of its index."""
    state = SimpleNamespace(rows=[], complete=True)

    def require_complete_index(session) -> None:
        if not state.complete:
            raise amf_api.IndexRebuildingError("index has 1 of 2 rows")

    monkeypatch.setattr(amf_api, "fetch_recent", lambda session, isins, since: state.rows)
    monkeypatch.setattr(amf_api, "require_complete_index", require_complete_index)
    return state


def positive_scorer(entry: dict) -> dict:
    return {"tone": 0.8}


def test_only_filings_that_appear_while_watching_get_a_lag_and_a_trade(feed, tmp_path) -> None:
    published = datetime.now(UTC) - timedelta(minutes=30)
    feed.rows = [record("OLD", published)]
    first = watch.poll(None, positive_scorer, tmp_path)
    assert [(e["already_there"], e["lag_minutes"], e["buy"]) for e in first] == [
        (True, None, False)
    ]

    feed.rows = [record("NEW", published), record("OLD", published)]
    second = watch.poll(None, positive_scorer, tmp_path)
    assert [e["doc_id"] for e in second] == ["NEW"]
    assert second[0]["lag_minutes"] == pytest.approx(30, abs=0.2)
    assert second[0]["buy"]
    assert watch.poll(None, positive_scorer, tmp_path) == []


def test_an_empty_first_look_still_starts_the_watch(feed, tmp_path) -> None:
    assert watch.poll(None, None, tmp_path) == []
    feed.rows = [record("NEW", datetime.now(UTC))]
    assert [e["already_there"] for e in watch.poll(None, None, tmp_path)] == [False]


def test_after_a_break_filings_count_as_already_there(feed, tmp_path) -> None:
    watch.poll(None, positive_scorer, tmp_path)
    long_ago = datetime.now(UTC) - watch.MAX_PAUSE - timedelta(minutes=1)
    (tmp_path / "last_look.txt").write_text(long_ago.isoformat())
    feed.rows = [record("MISSED", datetime.now(UTC) - timedelta(hours=9))]
    entry = watch.poll(None, positive_scorer, tmp_path)[0]
    assert entry["already_there"]
    assert not entry["buy"]


def test_a_watch_never_starts_on_an_incomplete_index(feed, tmp_path) -> None:
    feed.complete = False
    with pytest.raises(amf_api.IndexRebuildingError):
        watch.poll(None, None, tmp_path)
    assert not (tmp_path / "last_look.txt").exists()
    feed.complete = True
    watch.poll(None, None, tmp_path)
    feed.complete = False  # a rebuild DURING the watch is part of the feed's real delay
    assert watch.poll(None, None, tmp_path) == []


class FakeSession:
    """Returns canned JSON answers and remembers what was asked."""

    def __init__(self, *answers: object) -> None:
        self.answers = list(answers)
        self.asked: list[tuple[str, dict | None]] = []

    def get(self, url: str, params: dict | None = None) -> SimpleNamespace:
        self.asked.append((url, params))
        answer = self.answers.pop(0)
        return SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: answer, text=json.dumps(answer) + "\n"
        )


def test_recent_filings_are_one_request_filtered_by_isin() -> None:
    session = FakeSession({"uin_dat_amf": "x"})
    rows = amf_api.fetch_recent(session, ["FR1", "FR2"], date(2026, 12, 14))
    assert rows == [{"uin_dat_amf": "x"}]
    where = session.asked[0][1]["where"]
    assert where == (
        "(identificationsociete_iso_cd_isi='FR1' or identificationsociete_iso_cd_isi='FR2') "
        "and uin_dat_amf>=date'2026-12-14'"
    )


def test_incomplete_index_is_recognised() -> None:
    catalog = {"metas": {"default": {"records_count": 10}}}
    amf_api.require_complete_index(FakeSession({"total_count": 10}, catalog))
    with pytest.raises(amf_api.IndexRebuildingError):
        amf_api.require_complete_index(FakeSession({"total_count": 9}, catalog))


def test_scorer_sends_the_frozen_prompt_and_returns_the_scores(monkeypatch, tmp_path) -> None:
    answer = {
        "tone": 0.7,
        "surprise": 0.5,
        "uncertainty": 0.1,
        "topic": "results",
        "confidence": 0.9,
        "rationale": "Targets raised.",
    }
    sent: list[dict] = []

    def create(**request: object) -> SimpleNamespace:
        sent.append(request)
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=json.dumps(answer))],
            usage=SimpleNamespace(input_tokens=4000, output_tokens=125),
            model="claude-haiku-5-5",
        )

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    sizes = tmp_path / "firm_revenue.parquet"
    pd.DataFrame(
        {"firm_id": ["MC"], "fy": [2023], "revenue": [86153.0], "currency": ["EUR"]}
    ).to_parquet(sizes)
    monkeypatch.setattr(watch.anthropic, "Anthropic", lambda: client)
    monkeypatch.setattr(watch.revenue, "TABLE_PATH", sizes)
    monkeypatch.setattr(watch, "LLM_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(watch, "SPEND_LOG_PATH", tmp_path / "spend.jsonl")
    monkeypatch.setattr(watch, "PAPER_DIR", tmp_path)
    monkeypatch.setattr(
        watch, "bulk_config", lambda: ScoringConfig("claude-haiku-5-5", "low", 9000, 1000)
    )
    monkeypatch.setattr(watch, "download_to_file", lambda session, url, target: "downloaded")
    extracted = {"text": "Objectifs relev\u00e9s.", "text_quality": "ok"}
    monkeypatch.setattr(watch, "extract_document", lambda path: extracted)

    entry = {
        "doc_id": "NEW",
        "firm_id": "MC",
        "title": "R\u00e9sultats",
        "pdf_path": "MKW/2026/12/NEW.pdf",
        "published_utc": "2026-12-28T07:00:00+00:00",
    }
    result = watch.make_scorer(session=None)(entry)
    assert result["tone"] == 0.7
    assert result["problem"] == ""
    message = sent[0]["messages"][0]["content"]
    assert "Issuer: LVMH" in message
    assert "about EUR 86 billion" in message
    assert "2026" not in message  # the model is never told the date
    # A scan without text is not scored, so it can never be bought.
    extracted["text_quality"] = "empty"
    assert watch.make_scorer(session=None)(entry) == {"tone": None, "problem": "empty"}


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


def test_settle_prices_each_announcement_once(monkeypatch, tmp_path) -> None:
    prices = [100.0, 100.0, 103.0, 103.0]
    bars = pd.concat(
        [minute_table("2026-01-05 15:55", prices), minute_table("2026-01-05 16:28", [104.0])]
    )
    monkeypatch.setattr(watch, "minute_bars", lambda ticker: bars)
    base = {
        **journal_entry("2026-01-05T15:57:00+00:00", "2026-01-05T15:57:30+00:00"),
        "is_admin": False,
        "already_there": False,
    }
    later = {**base, "doc_id": "NOT_YET", "decided_utc": "2026-01-06T10:00:00+00:00"}
    old = {**base, "doc_id": "OLD", "already_there": True}
    for entry in (base, later, old):
        watch.append_journal(entry, tmp_path / "journal.jsonl")
    assert watch.settle(tmp_path)["doc_id"].tolist() == ["NEW"]
    assert watch.settle(tmp_path)["doc_id"].tolist() == ["NEW"]


@pytest.mark.parametrize(
    ("published", "opening"),
    [
        ("2026-12-15 07:00", "2026-12-15 09:00"),  # before the open: the same morning
        ("2026-12-15 11:00", "2026-12-16 09:00"),  # during trading: tomorrow
        ("2026-12-18 18:00", "2026-12-21 09:00"),  # Friday evening: Monday
        ("2026-10-23 18:00", "2026-10-26 09:00"),  # across the end of summer time: still 09:00
        ("2026-10-25 01:00", "2026-10-26 09:00"),  # on the day the clocks change
    ],
)
def test_next_opening(published: str, opening: str) -> None:
    paris = "Europe/Paris"
    expected = pd.Timestamp(opening, tz=paris)
    assert feed_lag.next_opening(pd.Timestamp(published, tz=paris)) == expected


def test_part_of_day_uses_paris_time() -> None:
    summer_morning = pd.Timestamp("2026-07-01 06:30", tz="UTC").tz_convert("Europe/Paris")
    assert feed_lag.part_of_day(summer_morning) == "before the open"
    assert feed_lag.part_of_day(pd.Timestamp("2026-07-01 17:30")) == "after the close or weekend"


def test_feed_lag_is_upload_time_minus_publication_time() -> None:
    sample = pd.DataFrame(
        {"pdf_path": ["a.pdf"], "ts_utc": [pd.Timestamp("2026-12-15 07:00", tz="UTC")]}
    )
    headers = {"Last-Modified": "Tue, 15 Dec 2026 10:00:45 GMT"}
    session = SimpleNamespace(head=lambda url: SimpleNamespace(headers=headers))
    row = feed_lag.measure(session, sample).iloc[0]
    assert row["published"] == "before the open"  # 08:00 in Paris
    assert row["delay_minutes"] == pytest.approx(180.75)
    assert not row["in_time"]
    assert row["just_after_the_hour"]
    table = feed_lag.summarise(pd.DataFrame([row, row]))
    assert table["published"].tolist() == ["before the open", "all"]
    assert table["documents"].tolist() == [2, 2]
