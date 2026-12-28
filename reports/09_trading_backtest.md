# Trading backtest: buying after the announcement (train and validation)

Simulated trades on daily prices (Yahoo Finance, snapshot 2026-12-28).
The rules were fixed before the first run (DECISIONS #72). Returns are in percent, minus
the average of the 36 firms over the same hours unless stated. Intervals are 95%,
clustered by date.

5393 documents from the public bundle, without the 27 inside the spring-2020
feed hole (DECISIONS #28). Still included: 154 documents from 2019-2021 that
DECISIONS #53 also leaves out. The bundle does not mark them, so an exact run needs the
local tables. The row "2022 to mid-2024" contains none of them.

## Main number (fixed before the run)

Buy at the open after news with tone of 0.3 or more, sell at the close, pay 0.10% per
side.

| trades | mean_pct | ci_low_pct | ci_high_pct | t | p_value |
|---|---|---|---|---|---|
| 782 | -0.105 | -0.250 | 0.039 | -1.426 | 0.154 |

Everything below is exploratory.

## Where the return happens, before costs

`bh_p_value` is the Benjamini-Hochberg adjustment across the rows of the table.

| signal | part | trades | mean_pct | ci_low_pct | ci_high_pct | t | p_value | bh_p_value |
|---|---|---|---|---|---|---|---|---|
| positive tone (main rule) | previous close to open (missed) | 782 | 0.524 | 0.381 | 0.667 | 7.172 | 0.000 | 0.000 |
| positive tone (main rule) | open to close (tradable) | 782 | 0.095 | -0.050 | 0.239 | 1.284 | 0.199 | 0.342 |
| positive tone (main rule) | open to close 5 days later (tradable) | 782 | 0.074 | -0.191 | 0.338 | 0.547 | 0.584 | 0.779 |
| positive surprise | previous close to open (missed) | 328 | 0.975 | 0.730 | 1.219 | 7.814 | 0.000 | 0.000 |
| positive surprise | open to close (tradable) | 328 | 0.220 | -0.028 | 0.467 | 1.741 | 0.082 | 0.163 |
| positive surprise | open to close 5 days later (tradable) | 328 | 0.369 | -0.042 | 0.779 | 1.759 | 0.079 | 0.163 |
| negative tone | previous close to open (missed) | 182 | -0.508 | -0.878 | -0.139 | -2.695 | 0.007 | 0.021 |
| negative tone | open to close (tradable) | 182 | 0.050 | -0.237 | 0.337 | 0.343 | 0.731 | 0.798 |
| negative tone | open to close 5 days later (tradable) | 182 | -0.047 | -0.646 | 0.552 | -0.154 | 0.878 | 0.878 |
| every announcement | previous close to open (missed) | 3685 | 0.108 | 0.067 | 0.149 | 5.170 | 0.000 | 0.000 |
| every announcement | open to close (tradable) | 3685 | 0.009 | -0.036 | 0.054 | 0.386 | 0.699 | 0.798 |
| every announcement | open to close 5 days later (tradable) | 3685 | 0.035 | -0.065 | 0.134 | 0.687 | 0.492 | 0.739 |

## Main rule with other costs and holding periods

The 5-day rule also pays the French transaction tax: 0.40%, today's rate, in every year.

| rule | cost_per_side_pct | trades | mean_pct | ci_low_pct | ci_high_pct | t |
|---|---|---|---|---|---|---|
| buy open, sell 5 days later | 0.000 | 782 | -0.288 | -0.553 | -0.023 | -2.133 |
| buy open, sell 5 days later | 0.050 | 782 | -0.388 | -0.653 | -0.123 | -2.873 |
| buy open, sell 5 days later | 0.100 | 782 | -0.488 | -0.753 | -0.223 | -3.612 |
| buy open, sell 5 days later | 0.200 | 782 | -0.688 | -0.953 | -0.423 | -5.092 |
| buy open, sell close | 0.000 | 782 | 0.095 | -0.050 | 0.239 | 1.284 |
| buy open, sell close | 0.050 | 782 | -0.005 | -0.150 | 0.139 | -0.071 |
| buy open, sell close | 0.100 | 782 | -0.105 | -0.250 | 0.039 | -1.426 |
| buy open, sell close | 0.200 | 782 | -0.305 | -0.450 | -0.161 | -4.135 |
| same, without subtracting the market | 0.000 | 782 | 0.244 | 0.070 | 0.419 | 2.742 |
| same, without subtracting the market | 0.050 | 782 | 0.144 | -0.030 | 0.319 | 1.620 |
| same, without subtracting the market | 0.100 | 782 | 0.044 | -0.130 | 0.219 | 0.498 |
| same, without subtracting the market | 0.200 | 782 | -0.156 | -0.330 | 0.019 | -1.745 |

## Main rule by period, open to close, before costs

| period | trades | mean_pct | ci_low_pct | ci_high_pct | t |
|---|---|---|---|---|---|
| train | 552 | 0.061 | -0.107 | 0.230 | 0.715 |
| validation | 230 | 0.175 | -0.103 | 0.453 | 1.232 |
| 2022 to mid-2024 | 402 | 0.017 | -0.192 | 0.226 | 0.158 |

## Only news from the evening before (added after seeing the tables above)

The official feed shows morning announcements only after the opening
(`reports/09_feed_lag.md`). This repeats the second table without them.

| signal | part | trades | mean_pct | ci_low_pct | ci_high_pct | t | p_value | bh_p_value |
|---|---|---|---|---|---|---|---|---|
| positive tone (main rule) | previous close to open (missed) | 313 | 0.430 | 0.200 | 0.661 | 3.656 | 0.000 | 0.003 |
| positive tone (main rule) | open to close (tradable) | 313 | 0.147 | -0.033 | 0.327 | 1.598 | 0.110 | 0.220 |
| positive tone (main rule) | open to close 5 days later (tradable) | 313 | -0.010 | -0.359 | 0.338 | -0.058 | 0.954 | 0.954 |
| positive surprise | previous close to open (missed) | 102 | 0.953 | 0.384 | 1.521 | 3.285 | 0.001 | 0.006 |
| positive surprise | open to close (tradable) | 102 | 0.339 | -0.060 | 0.739 | 1.665 | 0.096 | 0.220 |
| positive surprise | open to close 5 days later (tradable) | 102 | 0.522 | -0.206 | 1.250 | 1.406 | 0.160 | 0.274 |
| negative tone | previous close to open (missed) | 87 | -0.744 | -1.262 | -0.225 | -2.812 | 0.005 | 0.020 |
| negative tone | open to close (tradable) | 87 | 0.190 | -0.153 | 0.533 | 1.086 | 0.277 | 0.370 |
| negative tone | open to close 5 days later (tradable) | 87 | 0.473 | -0.366 | 1.313 | 1.105 | 0.269 | 0.370 |
| every announcement | previous close to open (missed) | 1989 | 0.054 | 0.002 | 0.105 | 2.043 | 0.041 | 0.123 |
| every announcement | open to close (tradable) | 1989 | 0.016 | -0.036 | 0.069 | 0.617 | 0.537 | 0.644 |
| every announcement | open to close 5 days later (tradable) | 1989 | -0.007 | -0.133 | 0.118 | -0.115 | 0.908 | 0.954 |

## What to keep in mind

- **Too optimistic:** every announcement counts as seen, scored and bought at the
  opening price.
- **Hindsight:** the language model may know what happened after a filing
  (LIMITATIONS #10). That would flatter the results.
- **Survivorship:** only today's CAC 40 members, without Airbus, ArcelorMittal,
  Stellantis and URW (LIMITATIONS #1-#3). That flatters the rows that do not subtract
  the market.
- **Not covered:** announcements made during trading hours.
