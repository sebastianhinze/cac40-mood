"""Does the fall before day 180 follow what the prospectus says about the insiders?

    uv run python -m cac40_mood.trading.lockup_prospectus --read   # about 6 minutes, resumable
    uv run python -m cac40_mood.trading.lockup_prospectus

Follow-up look on the known years, added after the results of `lockup.py` were seen. If the
insiders are the reason, the short should make
1. more when the prospectus names 180 days, less when insiders are locked in for another time;
2. less when it says that insiders may sell some shares earlier, for example after good results;
3. more when venture funds are among the owners, because they have to pay their investors back.
   Older studies found this;
4. more when many shares are locked in compared with the shares that were sold in the offering.
These four questions were written down before any answer was looked at. Each one splits the 328
trades into yes and no, takes out the difference between the two periods, and gets one p-value,
Holm-adjusted. Trades that start in the same month count as related.

The facts come from the final prospectus at the SEC, by searching for fixed phrases. That misses
some. Only numbers and yes or no are kept, no text.
"""

from __future__ import annotations

import argparse
import gzip
import html
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests
import statsmodels.api as sm

from cac40_mood.config import PROCESSED_DIR, PROJECT_ROOT, load_settings
from cac40_mood.multiple_tests import holm
from cac40_mood.trading import lockup
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.hype import load_prices
from cac40_mood.trading.share_sales import SEC_DIR, company_numbers

FACTS_PATH: Path = PROCESSED_DIR / "prospectus_facts.jsonl"
REPORT_PATH: Path = PROJECT_ROOT / "reports" / "27_lockup_prospectus.md"
ARCHIVE_URL: str = "https://www.sec.gov/Archives/"
MAX_BYTES: int = 6_000_000  # the text comes first, pictures follow
PAUSE_SECONDS: float = 0.4

# "180 days after the date of this prospectus"
LOCK_UP_LENGTH = re.compile(
    r"(\d{2,3})\s*(?:-day)?\s+days?\s+(?:after|from|following)\s+the\s+date\s+"
    r"(?:of|set forth on the (?:final )?cover of)\s+(?:this|the)\s+(?:final\s+)?prospectus",
    re.IGNORECASE,
)
# "early release", "the second trading day after we announce our earnings", and similar
EARLY_RELEASE = re.compile(
    r"early (?:lock-?up )?release|earlier release"
    r"|lock-?up (?:period )?(?:will|shall) (?:also )?(?:end|expire|terminate) early"
    r"|blackout[- ]related|released early"
    r"|trading day (?:immediately )?(?:after|following) (?:the date )?(?:on which )?"
    r"(?:we|our)[^.]{0,60}(?:earnings|results)",
    re.IGNORECASE,
)
NUMBER: str = r"([0-9]{1,3}(?:,[0-9]{3}){2,3})\s+"
# "82,255,863 shares to be outstanding after this offering", in the usual order of the summary page
SHARES_AFTER = re.compile(
    r"(?:to be )?outstanding\s+(?:immediately\s+)?(?:after|following)\s+"
    r"(?:the completion of\s+)?(?:this|the)\s+offering[^0-9]{0,120}?"
    + NUMBER
    + r"(?:shares|ordinary|common|ADS|class)",
    re.IGNORECASE,
)
SHARES_OFFERED = re.compile(
    r"(?:offered by us|offered by the selling|we are offering|are offering|offering of"
    r"|stock offered|shares offered|ADSs offered)[^0-9]{0,80}?"
    + NUMBER
    + r"(?:shares|ordinary|common|ADS|american|class)",
    re.IGNORECASE,
)


def plain_text(page: bytes) -> str:
    """The words of the document without its markup."""
    words = re.sub(r"<[^>]+>", " ", page.decode("latin-1"))
    return re.sub(r"\s+", " ", html.unescape(words))


def largest(pattern: re.Pattern[str], text: str, first: int) -> int | None:
    """The largest of the first few numbers. Companies with two share classes give the sum last."""
    found = [int(number.replace(",", "")) for number in pattern.findall(text)]
    return max(found[:first]) if found else None


def facts(text: str) -> dict[str, object]:
    """What the four questions need."""
    return {
        "names_180_days": "180" in LOCK_UP_LENGTH.findall(text),
        "early_release": bool(EARLY_RELEASE.search(text)),
        "venture_capital": "venture capital" in text.lower(),
        "shares_after": largest(SHARES_AFTER, text, first=3),
        "shares_offered": largest(SHARES_OFFERED, text, first=4),
    }


def prospectus_links(symbols: set[str], listed: pd.Series, years: range) -> dict[str, str]:
    """The address of the final prospectus near the first trading day, for every symbol."""
    numbers = company_numbers(SEC_DIR / "company_tickers.json", sorted(symbols))
    links: dict[str, str] = {}
    for year in years:
        for quarter in (1, 2, 3, 4):
            with gzip.open(SEC_DIR / f"{year}_Q{quarter}.gz", "rt", encoding="latin-1") as lines:
                for line in lines:
                    parts = line.rstrip("\n").split("|")
                    if len(parts) < 5 or parts[-3] not in lockup.FINAL_PROSPECTUS:
                        continue
                    for symbol in numbers.get(int(parts[0]), []):
                        distance = (pd.Timestamp(parts[-2]) - listed[symbol]).days
                        if -lockup.DAYS_EARLY <= distance <= lockup.DAYS_LATE:
                            links.setdefault(symbol, parts[-1])
    return links


def read_start(session: requests.Session, link: str) -> bytes:
    """The first megabytes of a filing. The rest is pictures."""
    with session.get(ARCHIVE_URL + link, stream=True, timeout=30) as answer:
        answer.raise_for_status()
        page = b""
        for piece in answer.iter_content(262_144):
            page += piece
            if len(page) > MAX_BYTES:
                break
    return page


def known_trades() -> pd.DataFrame:
    """The 328 trades of `lockup.py`, with their period."""
    older = lockup.offering_trades(lockup.older_sample()).assign(period="2000 to 2018")
    later = lockup.offering_trades(lockup.study_sample()).assign(period="2018 to 2024")
    return pd.concat([older, later], ignore_index=True)


def read_all() -> None:
    """Read every prospectus once and keep its facts. Can be stopped and started again."""
    trades = known_trades()
    prices = {"2000 to 2018": lockup.OLDER.folder, "2018 to 2024": None}
    years = {"2000 to 2018": range(2000, 2019), "2018 to 2024": range(2018, 2025)}
    have = set(load_facts()["symbol"]) if FACTS_PATH.exists() else set()
    session = requests.Session()
    session.headers["User-Agent"] = load_settings().sec_user_agent
    for period, group in trades.groupby("period"):
        folder = prices[period]
        shares, _ = load_prices(folder) if folder else load_prices()
        links = prospectus_links(set(group["symbol"]), lockup.first_days(shares), years[period])
        for symbol, link in sorted(links.items()):
            if symbol in have:
                continue
            row = {"symbol": symbol, **facts(plain_text(read_start(session, link)))}
            with FACTS_PATH.open("a") as file:
                file.write(json.dumps(row) + "\n")
            time.sleep(PAUSE_SECONDS)


def load_facts() -> pd.DataFrame:
    """One row per company that has been read."""
    return pd.DataFrame([json.loads(line) for line in FACTS_PATH.read_text().splitlines()])


def answers(trades: pd.DataFrame) -> pd.DataFrame:
    """The four questions as yes, no or unknown. "Many" means above the middle of the period."""
    locked = trades["shares_after"] / trades["shares_offered"]
    middle = locked.groupby(trades["period"]).transform("median")
    return pd.DataFrame(
        {
            "names 180 days": trades["names_180_days"].astype(float),
            "insiders may sell some earlier": trades["early_release"].astype(float),
            "venture funds named": trades["venture_capital"].astype(float),
            "many shares locked in": (locked > middle).astype(float).where(locked.notna()),
        }
    )


def split(trades: pd.DataFrame, answer: pd.Series) -> dict[str, float]:
    """The short for yes and for no, and the difference within the same period."""
    known = answer.notna()
    result, yes = trades.loc[known, "short"], answer[known]
    later = (trades.loc[known, "period"] == "2018 to 2024").astype(float)
    inputs = sm.add_constant(pd.DataFrame({"yes": yes, "later": later}))
    months = pd.factorize(trades.loc[known, "date"].dt.strftime("%Y-%m"))[0]
    fit = sm.OLS(result, inputs).fit(cov_type="cluster", cov_kwds={"groups": months})
    return {
        "yes": int(yes.sum()),
        "no": int((yes == 0).sum()),
        "short_yes_pct": 100 * result[yes == 1].mean(),
        "short_no_pct": 100 * result[yes == 0].mean(),
        "difference_pct": 100 * fit.params["yes"],
        "ci_low_pct": 100 * fit.conf_int().loc["yes", 0],
        "ci_high_pct": 100 * fit.conf_int().loc["yes", 1],
        "p_value": fit.pvalues["yes"],
    }


def question_table(trades: pd.DataFrame) -> pd.DataFrame:
    """All four questions with their adjusted p-values."""
    table = pd.DataFrame(
        [
            {"question": name, **split(trades, answer)}
            for name, answer in answers(trades).items()
            if answer.nunique() == 2
        ]
    )
    table["holm_p_value"] = holm(table["p_value"].tolist())
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--read", action="store_true", help="read the prospectuses at the SEC")
    if parser.parse_args().read:
        read_all()
        return
    trades = known_trades().merge(load_facts(), on="symbol", how="inner")
    text = "\n".join(
        [
            "# Does the fall before day 180 follow what the prospectus says?",
            "",
            "Follow-up look on the known years: `src/cac40_mood/trading/lockup_prospectus.py`.",
            f"{len(trades)} trades of 2000 to 2024. What a short makes, before costs and fees.",
            "",
            markdown_table(question_table(trades)),
            "",
        ]
    )
    REPORT_PATH.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
