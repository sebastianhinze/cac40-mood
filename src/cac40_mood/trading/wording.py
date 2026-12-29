"""Can the wording of a filing warn of a fall? Two ideas and their mix.

    uv run python -m cac40_mood.trading.wording

1. The translator's slip. Most filings come out in French and in English at the same minute. Is
   the French text gloomier than the English one? Then bet against the share.
2. What they stopped saying. Compare a results text with the same firm's text of a year before.
   Did many sentences vanish? US research found that firms which change their wording do worse
   for months afterwards (Cohen, Malloy and Nguyen 2020, "Lazy Prices").
3. The mix. The French text is gloomier AND last year's cheerful sentences are gone.

This first test needs no language model: words are counted with the project's own French and
English lists (scoring/lexicon.py). It is crude, but free, and says whether the idea is alive.

Rules, written before any return was computed (a style check held up the commit, so git shows
them together with the first result):
- documents: the project's analysis set (train and validation, 36 firms), one event per firm and
  session, scores averaged;
- slip: net cheer = (positive - negative words) per 100 words. A straight line fitted on the
  TRAIN period says how cheerful the French text should be, given the English one. The slip is
  the distance to that line, negative = French is gloomier. Pairs that do not belong together
  (very different length, or many different numbers) are left out;
- vanished: the share of last year's sentences without a similar sentence this year;
- lost cheer: net cheer of the vanished sentences minus net cheer of the new ones;
- mix: average of the two ranks, slip and lost cheer;
- trade: enter at the open of the session AFTER the event session. Buy the best fifth, sell the
  worst fifth short, with cut-offs from the train period. Hold 5 sessions (slip), 60 (vanished),
  20 (mix). The average of the 36 firms over the same time is taken out;
- three main numbers, Holm-adjusted. Everything else is exploratory.
"""

from __future__ import annotations

import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cac40_mood.analysis_documents import load_documents
from cac40_mood.config import PROCESSED_DIR, PROJECT_ROOT
from cac40_mood.data.build import FILINGS_PATH, PRICES_PATH, TEXTS_EN_PATH, TEXTS_PATH
from cac40_mood.data.prices import INDEX_ID
from cac40_mood.data.universe import load_universe, main_analysis_firms
from cac40_mood.scoring.lexicon import WORD, lexicon_scores
from cac40_mood.splits import drop_test_period
from cac40_mood.trading.backtest import markdown_table
from cac40_mood.trading.screen import RESULTS_TOPICS, holm, on_index_sessions, summary

REPORT_PATH: Path = PROJECT_ROOT / "reports" / "11_wording.md"
MEASURES_PATH: Path = PROCESSED_DIR / "wording_measures.parquet"

MAX_CHARACTERS: int = 60_000
NUMBER = re.compile(r"\d+(?:[.,\s\u00a0\u202f]\d+)*")
SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")
LENGTH_RATIO: tuple[float, float] = (0.85, 1.35)  # French characters / English characters
MAX_UNMATCHED_NUMBERS: float = 0.30
MIN_WORDS: int = 200
MIN_SENTENCE_WORDS: int = 8
SAME_SENTENCE: float = 0.5  # share of words in common (Jaccard) that makes two sentences "the same"
YEAR_BEFORE: tuple[int, int] = (330, 400)
MIN_LIKENESS: float = 0.6  # last year's text must be the same kind of document
FIFTH: float = 0.2
ROUND_TRIP_COST: float = 0.0040  # 0.10% per side; the bought half also pays the 0.40% tax


def numbers_in(text: str) -> set[str]:
    """All numbers, digits only, so "1 234,5" and "1,234.5" are the same."""
    return {re.sub(r"\D", "", number) for number in NUMBER.findall(text)}


def net_cheer(text: str, language: str) -> float:
    """(positive - negative words) per 100 words."""
    counts = lexicon_scores(text, language)
    words = counts["lex_words"]
    return 100 * (counts["lex_positive"] - counts["lex_negative"]) / words if words else 0.0


def compare_versions(texts: tuple[str, str]) -> dict[str, float]:
    """French against English version of one filing."""
    french, english = (text[:MAX_CHARACTERS] for text in texts)
    in_french, in_english = numbers_in(french), numbers_in(english)
    shared = len(in_french & in_english)
    return {
        "cheer_fr": net_cheer(french, "fr"),
        "cheer_en": net_cheer(english, "en"),
        "words_fr": len(WORD.findall(french.lower())),
        "length_ratio": len(french) / max(1, len(english)),
        "unmatched_numbers": 1 - shared / max(1, len(in_french), len(in_english)),
    }


def sentences_of(text: str) -> list[str]:
    """Sentences with at least 8 words. Digits do not count, so new figures are no new sentence."""
    joined = re.sub(r"\s+", " ", text[:MAX_CHARACTERS])
    parts = (part.lower() for part in SENTENCE_END.split(joined))
    return [part for part in parts if len(WORD.findall(part)) >= MIN_SENTENCE_WORDS]


def has_similar(sentences: list[str], others: list[str]) -> np.ndarray:
    """For each sentence: is there one in `others` that shares at least half of the words?"""
    if not sentences or not others:
        return np.zeros(len(sentences), dtype=bool)
    word_sets = [set(WORD.findall(sentence)) for sentence in [*sentences, *others]]
    column = {word: number for number, word in enumerate(sorted(set().union(*word_sets)))}
    table = np.zeros((len(word_sets), len(column)), dtype=np.float32)
    for row, words in enumerate(word_sets):
        table[row, [column[word] for word in words]] = 1
    mine, theirs = table[: len(sentences)], table[len(sentences) :]
    common = mine @ theirs.T
    either = mine.sum(axis=1)[:, None] + theirs.sum(axis=1)[None, :] - common
    return (common / either).max(axis=1) >= SAME_SENTENCE


def compare_years(texts: tuple[str, str]) -> dict[str, float]:
    """Last year's text against this year's: what vanished, and was it cheerful?"""
    old, new = sentences_of(texts[0]), sentences_of(texts[1])
    if not old or not new:
        return {"vanished": np.nan, "lost_cheer": np.nan}
    gone = [sentence for sentence, kept in zip(old, has_similar(old, new), strict=True) if not kept]
    added = [
        sentence for sentence, known in zip(new, has_similar(new, old), strict=True) if not known
    ]
    return {
        "vanished": len(gone) / len(old),
        "lost_cheer": net_cheer(" ".join(gone), "fr") - net_cheer(" ".join(added), "fr"),
    }


def likeness(first: Counter[str], second: Counter[str]) -> float:
    """Cosine similarity of two word counts: 1 = same words equally often, 0 = nothing shared."""
    shared = sum(count * second[word] for word, count in first.items())
    size = np.sqrt(sum(c * c for c in first.values()) * sum(c * c for c in second.values()))
    return shared / size if size else 0.0


def last_years_version(documents: pd.DataFrame, texts: pd.Series) -> pd.Series:
    """doc_id -> doc_id of the most similar results text of the same firm a year before."""
    chosen = documents[
        documents["topic"].isin(RESULTS_TOPICS) & documents["doc_id"].isin(texts.index)
    ]
    counts = {
        doc_id: Counter(WORD.findall(texts[doc_id][:MAX_CHARACTERS].lower()))
        for doc_id in chosen["doc_id"]
    }
    matches = {}
    for _, firm in chosen.groupby("firm_id"):
        for row in firm.itertuples():
            age = (row.event_session - firm["event_session"]).dt.days
            candidates = firm.loc[age.between(*YEAR_BEFORE), "doc_id"]
            scored = [(likeness(counts[row.doc_id], counts[old]), old) for old in candidates]
            if scored and max(scored)[0] >= MIN_LIKENESS:
                matches[row.doc_id] = max(scored)[1]
    return pd.Series(matches, dtype=object)


def measure(documents: pd.DataFrame) -> pd.DataFrame:
    """All wording measures, one row per document. Slow part, so the result is saved."""
    french = pd.read_parquet(TEXTS_PATH).query("text_quality == 'ok'").set_index("doc_id")["text"]
    english = (
        pd.read_parquet(TEXTS_EN_PATH).query("text_quality == 'ok'").set_index("doc_id")["text"]
    )
    language = pd.read_parquet(FILINGS_PATH).set_index("doc_id")["lang"]
    french = french[french.index.map(language) == "fr"]
    both = [doc for doc in documents["doc_id"] if doc in french.index and doc in english.index]
    previous = last_years_version(documents, french)
    with ProcessPoolExecutor() as workers:
        versions = list(
            workers.map(compare_versions, [(french[d], english[d]) for d in both], chunksize=50)
        )
        years = list(
            workers.map(
                compare_years, [(french[o], french[d]) for d, o in previous.items()], chunksize=10
            )
        )
    slip = pd.DataFrame(versions, index=both)
    change = pd.DataFrame(years, index=previous.index)
    return slip.join(change, how="outer").rename_axis("doc_id").reset_index()


def add_slip(table: pd.DataFrame) -> pd.DataFrame:
    """Distance of the French cheer to the line fitted on the train period. Negative = gloomier."""
    good = (
        table["length_ratio"].between(*LENGTH_RATIO)
        & (table["unmatched_numbers"] <= MAX_UNMATCHED_NUMBERS)
        & (table["words_fr"] >= MIN_WORDS)
    )
    train = table[good & (table["split"] == "train")]
    slope, start = np.polyfit(train["cheer_en"], train["cheer_fr"], 1)
    return table.assign(slip=(table["cheer_fr"] - start - slope * table["cheer_en"]).where(good))


def forward_excess(prices: pd.DataFrame, hold: int) -> pd.DataFrame:
    """Return from the NEXT open to the close `hold` sessions later, minus the average firm."""
    table = prices.sort_values(["firm_id", "date"]).copy()
    table["adj_open"] = table["open"] * table["adj_close"] / table["close"]
    by_firm = table.groupby("firm_id")
    table["gain"] = by_firm["adj_close"].shift(-hold) / by_firm["adj_open"].shift(-1) - 1
    table["excess"] = table["gain"] - table.groupby("date")["gain"].transform("mean")
    return table[["firm_id", "date", "excess"]].rename(columns={"date": "event_session"})


def best_against_worst(
    events: pd.DataFrame, score: str, prices: pd.DataFrame, hold: int
) -> pd.DataFrame:
    """Buy events in the best fifth of `score`, short those in the worst fifth."""
    usable = events.dropna(subset=[score])
    low, high = usable.loc[usable["split"] == "train", score].quantile([FIFTH, 1 - FIFTH])
    side = np.select([usable[score] <= low, usable[score] >= high], [-1, 1], 0)
    trades = usable.assign(side=side).merge(
        forward_excess(prices, hold), on=["firm_id", "event_session"]
    )
    trades = trades[trades["side"] != 0]
    return trades.assign(gross=trades["side"] * trades["excess"]).dropna(subset=["gross"])


def describe(trades: pd.DataFrame, hold: int) -> dict[str, float]:
    """Average trade before and after costs. Trades that overlap in time share a cluster."""
    # Clusters of calendar weeks for short holds, months for 20 sessions, quarters for 60.
    period = "W" if hold <= 5 else ("M" if hold <= 20 else "Q")
    row = summary(trades["gross"], trades["event_session"].dt.to_period(period).astype(str))
    wins = 100 * (trades["gross"] > 0).mean()
    return {**row, "wins_pct": wins, "net_pct": row["mean_pct"] - 100 * ROUND_TRIP_COST}


def build_events(documents: pd.DataFrame, measures: pd.DataFrame) -> pd.DataFrame:
    """One row per firm and session. Higher is better for every score."""
    table = add_slip(documents.merge(measures, on="doc_id"))
    columns = ["slip", "vanished", "lost_cheer"]
    events = table.groupby(["firm_id", "event_session", "split"])[columns].mean().reset_index()
    events["unchanged"] = -events["vanished"]
    events["kept_cheer"] = -events["lost_cheer"]
    # Ranks are taken against the train events only, so later events cannot move the scale.
    both = events[["slip", "kept_cheer"]].notna().all(axis=1)
    reference = events[both & (events["split"] == "train")]
    ranks = [
        np.searchsorted(np.sort(reference[name]), events[name]) / len(reference)
        for name in ("slip", "kept_cheer")
    ]
    events["mix"] = pd.Series((ranks[0] + ranks[1]) / 2, index=events.index).where(both)
    return events


MAIN: tuple[tuple[str, str, int], ...] = (
    ("1 translator's slip", "slip", 5),
    ("2 what they stopped saying", "unchanged", 60),
    ("3 mix", "mix", 20),
)


def main() -> None:
    documents, _ = load_documents()
    if not MEASURES_PATH.exists():
        measure(documents).to_parquet(MEASURES_PATH)
    events = build_events(documents, pd.read_parquet(MEASURES_PATH))
    firms = [*main_analysis_firms(load_universe()), INDEX_ID]
    prices = drop_test_period(pd.read_parquet(PRICES_PATH), "date")
    prices = on_index_sessions(prices[prices["firm_id"].isin(firms)])
    prices = prices[prices["firm_id"] != INDEX_ID]

    rows, details = [], []
    for name, score, hold in MAIN:
        rows.append(
            {
                "idea": name,
                "sessions": hold,
                **describe(best_against_worst(events, score, prices, hold), hold),
            }
        )
        for other in (5, 20, 60):
            trades = best_against_worst(events, score, prices, other)
            for label, part in (
                ("train", trades[trades["split"] == "train"]),
                ("validation", trades[trades["split"] == "val"]),
                ("only the short side", trades[trades["side"] < 0]),
            ):
                details.append(
                    {"idea": name, "sessions": other, "part": label, **describe(part, other)}
                )
    table = pd.DataFrame(rows)
    table["holm_p"] = holm(table["p_value"].tolist())
    text = "\n\n".join(
        [
            "# Wording: French against English, and this year against last year",
            "Rules: `src/cac40_mood/trading/wording.py`, written before the first run (the commit\n"
            "came right after it). Simulated, train and validation only (to June 2024). Buy the\n"
            "best fifth, short the worst fifth,\n"
            "from the open of the session after the filing. Positive = the idea was right.",
            f"Firm-sessions with a usable French and English pair: {events['slip'].notna().sum()}. "
            f"With last year's counterpart: {events['vanished'].notna().sum()}. "
            f"With both: {events['mix'].notna().sum()}.",
            "## Three main numbers",
            markdown_table(table),
            "## Details (exploratory)",
            markdown_table(pd.DataFrame(details)),
        ]
    )
    REPORT_PATH.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
