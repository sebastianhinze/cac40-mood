"""Share sales: the lists are read correctly and no filing from the future is used."""

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from cac40_mood.trading import hype, hype_posts, hype_sales, share_sales

DAY = pd.Timestamp("2021-06-02")

LIST = """Description:           Master Index of EDGAR Dissemination Feed
Last Data Received:    June 30, 2021

CIK|Company Name|Form Type|Date Filed|Filename
--------------------------------------------------------------------------------
1411579|AMC ENTERTAINMENT|424B5|2021-06-01|edgar/data/1411579/a.txt
1411579|AMC | ENTERTAINMENT|8-K|2021-06-02|edgar/data/1411579/b.txt
999|SOMEBODY ELSE|424B5|2021-06-02|edgar/data/999/c.txt
"""


def _filings(*papers: tuple[str, int]) -> pd.DataFrame:
    """Made-up filings of one company: form and days after the jump's last day."""
    return pd.DataFrame(
        [
            {"symbol": "AMC", "form": form, "filed": DAY + pd.Timedelta(days=days)}
            for form, days in papers
        ]
    )


def test_only_our_companies_are_read(tmp_path):
    companies = tmp_path / "companies.json"
    companies.write_text(
        json.dumps(
            {
                "0": {"cik_str": 1411579, "ticker": "AMC", "title": "AMC"},
                "1": {"cik_str": 999, "ticker": "ELSE", "title": "Somebody else"},
            }
        )
    )
    numbers = share_sales.company_numbers(companies, ["AMC", "GME"])
    assert numbers == {1411579: ["AMC"]}
    path = tmp_path / "2021_Q2.gz"
    path.write_bytes(gzip.compress(LIST.encode("latin-1")))
    assert share_sales.read_list(path, numbers) == [
        {"symbol": "AMC", "form": "424B5", "filed": "2021-06-01"},
        {"symbol": "AMC", "form": "8-K", "filed": "2021-06-02"},
    ]


def test_a_refusal_stops_the_download(tmp_path, monkeypatch):
    monkeypatch.setattr(share_sales, "download_to_file", lambda *_: "missing")
    with pytest.raises(RuntimeError, match="SEC_USER_AGENT"):
        share_sales.fetch(None, share_sales.COMPANIES_URL, tmp_path / "x")


def test_sale_measures():
    filings = _filings(("424B5", 0), ("424B3", -7), ("424B5", -100), ("S-3/A", -200), ("8-K", -3))
    measures = hype_sales.sale_measures(DAY, filings)
    assert measures["filings_past_year"] == 5
    assert measures["sells_into_jump"] == 1
    assert measures["log_sales_before"] == pytest.approx(np.log(3))
    assert measures["registered"] == 1
    assert measures["sold_past_year"] == 1


def test_later_filings_change_nothing():
    known = _filings(("8-K", -10))
    later = _filings(("8-K", -10), ("424B5", 1), ("S-3", 2))
    assert hype_sales.sale_measures(DAY, known) == hype_sales.sale_measures(DAY, later)


def test_the_window_covers_exactly_365_days():
    assert hype_sales.sale_measures(DAY, _filings(("424B5", -364)))["sold_past_year"] == 1
    assert hype_sales.sale_measures(DAY, _filings(("424B5", -365)))["sold_past_year"] == 0


def test_companies_without_filings_are_left_out():
    trades = pd.DataFrame({"symbol": ["AMC", "NEW"], "date": [DAY, DAY], "short_5": [0.1, 0.2]})
    joined = hype_sales.add_sales(trades, _filings(("8-K", -10), ("424B5", 3)))
    assert joined["sold_after"].tolist() == [1, 0]
    assert joined["sold_past_year"].tolist() == [0, 0]
    assert hype_sales.usable(joined)["symbol"].tolist() == ["AMC"]


def test_the_look_ahead_column_is_not_a_feature():
    assert "sold_after" not in hype_sales.ALL_FEATURES
    assert set(hype.FEATURES) < set(hype_sales.ALL_FEATURES)


def test_a_real_effect_of_share_sales_is_found():
    rng = np.random.default_rng(0)
    number = 600
    cases = pd.DataFrame({name: rng.normal(size=number) for name in hype_sales.ALL_FEATURES})
    cases["registered"] = rng.integers(0, 2, number).astype(float)
    cases["date"] = pd.date_range("2019-01-01", "2024-12-01", periods=number).normalize()
    cases["short_5"] = 0.05 * cases["registered"] + rng.normal(0, 0.05, number)
    gap = hype_posts.short_gap(cases, cases["registered"] == 1)
    assert gap["mean_pct"] == pytest.approx(5, abs=1.5)
    assert hype_posts.ranking_gain(cases, hype_sales.ALL_FEATURES)["ci_low"] > 0
