# Build Plan

Effort = focused working days (rough). Each phase ends with: stop, ≤10-bullet summary, DECISIONS.md updated, wait for OK.

| Phase | Effort | Status |
|-------|--------|--------|
| 0 Setup & planning | 0.5 | ✅ 2026-11-11 |
| 1 Data | 3–4 | ✅ 2026-11-11 |
| 2 Scoring | 3 | ✅ 2026-11-12: bulk run, baselines (incl. Loughran-McDonald on English versions), gold-set agreement, memory check |
| 3 Event study | 2 | ✅ train+validation results 2026-11-12 (`reports/03_event_study.md`) |
| 4 Volatility | 3 | ✅ B0/B1/M/M2 on validation, GARCH-X robustness 2026-11-12; freeze proposed (DECISIONS #63) |
| 5 Particle filter | 4 | ✅ linear mood (M2) and pre-registered nonlinear mood (M3) fitted on train and compared on validation 2026-11-12 |
| 6 Final test evaluation | 1 | ✅ 2026-11-12: run once on tag `phase6-freeze` (f939524); RQ3 and RQ4 not confirmed (`reports/06_test_results.md`, `docs/FINDINGS.md`) |
| 7 Dashboard | 2 | ✅ 2026-11-12: `app/main.py` on the public bundle (`public_data/`), ready for Streamlit Community Cloud (DECISIONS #66-#70) |
| 8 Write-up | 2 | 🟡 README rewritten, run guide, LICENSE, sharing check (2026-11-12); 2–4 page report and interview Q&A not started |
| 9 Trading check | 2 | ✅ 2026-12-29: no profit after costs on the exact data, official feed about two hours late (DECISIONS #74-#77). The watcher is written but has not been run over time |

## Phase 1: Data
- `universe.csv`: 37 firms → name, ticker, ISIN, LEI, index-entry date. Cross-check with Euronext.
- Ingest the AMF API (Jul 2020–Dec 2025) and the DILA tarballs (Jan 2019–Jun 2020) → one `filings.parquet` with a unified schema.
  Store raw responses and tarball manifests so the ingest can be re-run offline.
- Dedupe FR/EN pairs, tag admin types, pick the conservative timestamp, convert to Europe/Paris.
- Choose and implement the PDF text extractor (pypdf vs. pdfplumber vs. PyMuPDF; check the AGPL licence). Store `text_chars` and
  an extraction-quality flag.
- Prices: yfinance → `prices.parquet` (snapshot date recorded). Trading calendar from `^FCHI`.
- Event alignment: `ts_paris` → `event_session` (d0), `intraday` flag.
- **Done when:** tests cover pre-open / intraday / after-close / weekend / holiday / DST-switch mapping; per-firm-year count
  table looks sane with no hole in 2019–20; ≥95% of non-admin docs have usable text; a data-quality notebook is rendered.

## Phase 2: Scoring
- Pydantic schema + prompt v1. Disk cache, spend logger and hard cap (from `.env`). Dry-run cost estimator.
- Pilot on 20 docs. I review them, iterate the prompt, and re-pilot (each version is cached separately).
- Gold set: I hand-label about 50 docs blind. Measure agreement for the LLM and the baselines.
- Baselines: pick a French finance lexicon and a local multilingual model (adds torch/transformers deps).
- Bulk run via the Batches API, then QA: score distributions, missing or invalid outputs, cost report.
- **Done when:** every non-admin doc is scored once, spend is logged and under the cap, gold-set agreement is reported,
  and the baseline scores are stored alongside.

## Phase 3: Event study
- Market-model ARs, CAR[0], CAR[+1,+5], placebo CAR[−5,−1]. Tercile CAR-path plots by tone.
- Cross-sectional regressions with date-clustered SEs. Only train+val periods are used for exploration.
- Feed gap (DECISIONS #28): events inside 5 Mar – 15 Jun 2020 are left out. Robustness: sample from 2020-07-01. URW is out (#29).
- **Done when:** RQ1/RQ2 results tables + plots are generated from one script, with tests for the AR computation on synthetic data.

## Phase 4: Volatility
- Garman–Klass / Parkinson RV. HAR B0, B1 (+event dummies), M (+scores). GARCH-X robustness.
- Rolling out-of-sample on validation. QLIKE/MSE, DM tests, MZ regressions.
- Feed gap (#28): announcement features are MISSING in the window (not zero) and those days are left out of estimation and
  evaluation. Robustness: sample from 2020-07-01. 36 firms (#29).
- **Done when:** a validation-period comparison table B0/B1/M at h = 1, 5, 22 exists, the feature pipeline passes a
  "no future information" test (shifting the data by one day changes no past feature), and the config is frozen for phase 6.

## Phase 5: Particle filter
- Exact Kalman filter (reference) → bootstrap PF (NumPy, vectorised, systematic resampling, ESS-triggered).
- Tests: PF ≈ KF on linear-Gaussian simulated data; parameter recovery on simulated irregular observations;
  log-likelihood is stable across seeds.
- Market + firm structure (decide: joint PF vs. two-stage vs. Rao-Blackwellised). Robust observation model.
- Fit on train, filter through val. Mood features → HAR model M2.
- Feed gap (#28): the filter runs predict-only through the window (no observations, wider bands). Test this explicitly.
- **Done when:** the tests pass, the validation comparison M vs. M2 is reported, and runtime for the full panel is under a few minutes on the M3.

## Phase 6: Final test evaluation (one shot)
- Freeze config (git tag), run the primary hypotheses on the test set, apply Holm, and write down the results as they came out.
- **Done when:** a test-results table is committed with the tag hash, and nothing was changed after seeing it.

## Phase 7: Dashboard (Streamlit)
- Firm picker → filtered mood ± bands (smoothed shown separately, labelled), announcement list with scores and rationale, an
  event-study tab, and a model-comparison tab.
- **Done when:** `uv run streamlit run app/main.py` starts in < 10 s on processed data and shows no raw full texts.

## Phase 8: Write-up
- README (5-minute story), a 2–4 page report (method, results, biases, limitations), and an interview Q&A cheat sheet from DECISIONS.md.
- **Done when:** a fresh clone with the documented steps reproduces the figures.

## Phase 9: Trading check (simulated only)
- Backtest: buy at the first price available after the news, minus costs, on train and validation (`trading/backtest.py`).
- Watcher: how late does the official feed show a filing, how much of the move is missed, what is left (`trading/watch.py`).
- **Done when:** `reports/09_trading_backtest.md` exists and the feed's delay is measured (`reports/09_feed_lag.md`).

## Phase 10: Idea search (simulated only, in progress)
- Quick checks of many ideas (`trading/screen.py`, `trading/results_day.py`, `trading/wild_ideas.py`), rules committed first.
- **Focus (DECISIONS #81): shorting hyped US shares** (`trading/us_prices.py`, `trading/hype.py`). Post counts from X (#89)
  and sales of new shares (#91) do not help. The one final test on 2025 and 2026 came out at about zero after costs
  (`trading/hype_final.py`, #92, #93), because a few rockets eat the profit. Put options, which cannot lose more
  than their price, cost more than they paid out (`trading/hype_puts.py`, #94, #95). Waiting for my pick of what comes next.
- **First idea that holds up: Thin ice on half-days** (`trading/half_days.py`, #98 to #100). The biggest moves of a day on
  which the exchange closes early turn back the next day, in Stockholm, London, Amsterdam, New York and Paris. It is
  small (0.35% before costs) and comes about 10 times a year, on 7 dates. It does not work on other quiet days (#96, #97).
  In sixteen more countries it is there but too small to pay the costs, and Tel Aviv's short Fridays show nothing (#101, #102).
  A model that picks the moves does not beat the simple rule in its training years (#104, #105).
- **Best short so far: new US shares before their insiders may sell** (`trading/lockup.py`, #106 to #111). They fall in the
  three weeks before day 180. A short made +5.8% before costs on the listings of November 2018 to 2024, where the idea was
  found, and +2.3% on older listings, about 3% more than other new shares on the same days. A model does not help. The
  borrowing fee is the big unknown. The one final test on 117 trades of 2025 and 2026 is ready and waits for my OK.
  A second short, European shares on the day after a crash, failed on 2017 to 2026 (`trading/crash_day.py`, #114, #115).
- Trials with pretend money: half-days (4 and 7 January 2027, `trading/half_day_trial.py`) and the election trade
  (9 April 2027, #84). No sign of life: translator's slip and vanished sentences (#83).
- **Done when:** I have picked the ideas worth a proper test, or dropped them all.
