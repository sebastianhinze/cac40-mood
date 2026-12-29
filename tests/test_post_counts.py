"""Buying post counts: the cap holds, nothing is bought twice, nothing comes from the future."""

import json

import numpy as np
import pandas as pd
import pytest

from cac40_mood.scoring.spend import SpendCapExceededError, SpendLog
from cac40_mood.trading import hype_posts, post_counts

DAY = pd.Timestamp("2021-01-27")


class FakeAnswer:
    def __init__(self, status_code: int = 200, headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self.headers = headers or {}
        self.text = "no"

    def json(self) -> dict:
        return {"data": [{"start": "2021-01-27T00:00:00.000Z", "tweet_count": 7}]}


class FakeSession:
    """Stands in for X and remembers every request."""

    def __init__(self, answers: list[FakeAnswer]) -> None:
        self.answers = answers
        self.asked: list[dict[str, str]] = []

    def get(self, url: str, params: dict[str, str], timeout: float) -> FakeAnswer:
        self.asked.append(params)
        return self.answers.pop(0)


def test_the_month_ends_at_the_new_york_close():
    assert post_counts.month_before(DAY) == ("2020-12-28T00:00:00Z", "2021-01-27T21:00:00Z")
    # In summer New York is one hour closer to UTC.
    summer = post_counts.month_before(pd.Timestamp("2021-06-02"))
    assert summer == ("2021-05-03T00:00:00Z", "2021-06-02T20:00:00Z")


def test_a_case_is_bought_once(tmp_path):
    session = FakeSession([FakeAnswer(), FakeAnswer()])
    log = SpendLog(tmp_path / "spend.jsonl", cap_usd=1.0)
    path = post_counts.buy_counts(session, log, "GME", DAY, tmp_path)
    post_counts.buy_counts(session, log, "GME", DAY, tmp_path)
    assert len(session.asked) == 1
    assert session.asked[0]["query"] == "$GME -is:retweet"
    assert log.total_spent() == pytest.approx(0.01)
    assert post_counts.read_counts(path)[DAY] == 7


def test_nothing_is_sent_above_the_cap(tmp_path):
    session = FakeSession([FakeAnswer(), FakeAnswer(), FakeAnswer()])
    log = SpendLog(tmp_path / "spend.jsonl", cap_usd=0.02)
    post_counts.buy_counts(session, log, "GME", DAY, tmp_path)
    post_counts.buy_counts(session, log, "AMC", DAY, tmp_path)
    with pytest.raises(SpendCapExceededError):
        post_counts.buy_counts(session, log, "BB", DAY, tmp_path)
    assert len(session.asked) == 2


def test_a_refused_request_is_repeated_and_counted(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(post_counts.time, "sleep", waits.append)
    session = FakeSession([FakeAnswer(429, {"x-rate-limit-reset": "0"}), FakeAnswer()])
    log = SpendLog(tmp_path / "spend.jsonl", cap_usd=1.0)
    post_counts.buy_counts(session, log, "GME", DAY, tmp_path)
    assert waits == [1.0]
    assert log.total_spent() == pytest.approx(0.02)


def test_a_short_outage_does_not_stop_the_run(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(post_counts.time, "sleep", waits.append)
    session = FakeSession([FakeAnswer(503), FakeAnswer()])
    log = SpendLog(tmp_path / "spend.jsonl", cap_usd=1.0)
    path = post_counts.buy_counts(session, log, "GME", DAY, tmp_path)
    assert path.exists()
    assert waits == [post_counts.OUTAGE_WAIT_SECONDS]


def test_a_wrong_key_stops_the_run(tmp_path):
    log = SpendLog(tmp_path / "spend.jsonl", cap_usd=1.0)
    with pytest.raises(RuntimeError, match="401"):
        post_counts.buy_counts(FakeSession([FakeAnswer(401)]), log, "GME", DAY, tmp_path)


def test_both_field_names_are_read(tmp_path):
    path = tmp_path / "answer.json"
    path.write_text(json.dumps({"data": [{"start": "2021-01-26T00:00:00Z", "post_count": 3}]}))
    assert post_counts.read_counts(path).tolist() == [3.0]


def test_post_measures():
    days = pd.date_range(DAY - pd.Timedelta(days=30), DAY + pd.Timedelta(days=5))
    counts = pd.Series(10.0, index=days)
    counts[DAY - pd.Timedelta(days=6) : DAY] = 100.0
    counts[DAY] = 400.0
    measures = hype_posts.post_measures(DAY, counts, dollars_a_day=100e6)
    assert measures["week_posts"] == 1000
    assert measures["log_surge"] == pytest.approx(np.log((1000 / 7 + 1) / 11))
    assert measures["log_posts_per_million"] == pytest.approx(np.log(1001 / 500))
    assert measures["last_day_posts"] == pytest.approx(0.4)
    # Posts written after the decision change nothing.
    counts[days > DAY] = 1e6
    assert hype_posts.post_measures(DAY, counts, dollars_a_day=100e6) == measures


def _cases(number: int = 600) -> pd.DataFrame:
    """Made-up cases in which only the surge says anything about the fall."""
    rng = np.random.default_rng(0)
    names = hype_posts.ALL_FEATURES
    cases = pd.DataFrame({name: rng.normal(size=number) for name in names})
    cases["date"] = pd.date_range("2019-01-01", "2024-12-01", periods=number).normalize()
    cases["short_5"] = 0.05 * cases["log_surge"] + rng.normal(0, 0.05, number)
    return cases


def test_a_real_signal_in_the_posts_is_found():
    cases = _cases()
    cases["third"] = hype_posts.surge_third(cases)
    gap = hype_posts.strongest_minus_weakest(cases)
    assert gap["mean_pct"] > 5
    assert gap["p_value"] < 0.01
    gain = hype_posts.ranking_gain(cases)
    assert gain["gain"] > 10
    assert gain["ci_low"] > 0


def test_borders_of_the_thirds_ignore_later_years():
    cases = _cases()
    changed = cases.copy()
    late = changed["date"] >= "2023-01-01"
    changed.loc[late, "log_surge"] += 5
    before, after = hype_posts.surge_third(cases), hype_posts.surge_third(changed)
    assert before[~late].equals(after[~late])
