# Trading backtest: buying after the announcement (train and validation)

Simulated trades on daily prices (Yahoo Finance, snapshot 2026-11-11).
The rules were fixed before the first run (DECISIONS #72). Returns are in percent, minus
the average of the 36 firms over the same hours unless stated. Intervals are 95%,
clustered by date.

5239 documents, exactly the project's analysis set (DECISIONS #53).

## Main number (fixed before the run)

Buy at the open after news with tone of 0.3 or more, sell at the close, pay 0.10% per
side.

| trades | mean_pct | ci_low_pct | ci_high_pct | t | p_value |
|---|---|---|---|---|---|
| 764 | -0.087 | -0.233 | 0.060 | -1.160 | 0.246 |

Everything below is exploratory.

## Where the return happens, before costs

`bh_p_value` is the Benjamini-Hochberg adjustment across the rows of the table.

| signal | part | trades | mean_pct | ci_low_pct | ci_high_pct | t | p_value | bh_p_value |
|---|---|---|---|---|---|---|---|---|
| positive tone (main rule) | previous close to open (missed) | 764 | 0.522 | 0.376 | 0.669 | 7.009 | 0.000 | 0.000 |
| positive tone (main rule) | open to close (tradable) | 764 | 0.113 | -0.033 | 0.260 | 1.517 | 0.129 | 0.221 |
| positive tone (main rule) | open to close 5 days later (tradable) | 764 | 0.092 | -0.178 | 0.362 | 0.669 | 0.504 | 0.671 |
| positive surprise | previous close to open (missed) | 320 | 0.987 | 0.737 | 1.236 | 7.748 | 0.000 | 0.000 |
| positive surprise | open to close (tradable) | 320 | 0.228 | -0.024 | 0.480 | 1.772 | 0.076 | 0.162 |
| positive surprise | open to close 5 days later (tradable) | 320 | 0.373 | -0.046 | 0.792 | 1.745 | 0.081 | 0.162 |
| negative tone | previous close to open (missed) | 174 | -0.496 | -0.881 | -0.110 | -2.519 | 0.012 | 0.035 |
| negative tone | open to close (tradable) | 174 | 0.071 | -0.227 | 0.369 | 0.467 | 0.641 | 0.699 |
| negative tone | open to close 5 days later (tradable) | 174 | -0.014 | -0.628 | 0.601 | -0.043 | 0.966 | 0.966 |
| every announcement | previous close to open (missed) | 3577 | 0.109 | 0.067 | 0.151 | 5.069 | 0.000 | 0.000 |
| every announcement | open to close (tradable) | 3577 | 0.011 | -0.035 | 0.057 | 0.472 | 0.637 | 0.699 |
| every announcement | open to close 5 days later (tradable) | 3577 | 0.052 | -0.049 | 0.153 | 1.009 | 0.313 | 0.470 |

## Main rule with other costs and holding periods

The 5-day rule also pays the French transaction tax: 0.40%, today's rate, in every year.

| rule | cost_per_side_pct | trades | mean_pct | ci_low_pct | ci_high_pct | t |
|---|---|---|---|---|---|---|
| buy open, sell 5 days later | 0.000 | 764 | -0.270 | -0.540 | 0.001 | -1.956 |
| buy open, sell 5 days later | 0.050 | 764 | -0.370 | -0.640 | -0.099 | -2.681 |
| buy open, sell 5 days later | 0.100 | 764 | -0.470 | -0.740 | -0.199 | -3.406 |
| buy open, sell 5 days later | 0.200 | 764 | -0.670 | -0.940 | -0.399 | -4.856 |
| buy open, sell close | 0.000 | 764 | 0.113 | -0.033 | 0.260 | 1.517 |
| buy open, sell close | 0.050 | 764 | 0.013 | -0.133 | 0.160 | 0.178 |
| buy open, sell close | 0.100 | 764 | -0.087 | -0.233 | 0.060 | -1.160 |
| buy open, sell close | 0.200 | 764 | -0.287 | -0.433 | -0.140 | -3.838 |
| same, without subtracting the market | 0.000 | 764 | 0.260 | 0.083 | 0.437 | 2.874 |
| same, without subtracting the market | 0.050 | 764 | 0.160 | -0.017 | 0.337 | 1.766 |
| same, without subtracting the market | 0.100 | 764 | 0.060 | -0.117 | 0.237 | 0.659 |
| same, without subtracting the market | 0.200 | 764 | -0.140 | -0.317 | 0.037 | -1.556 |

## Main rule by period, open to close, before costs

| period | trades | mean_pct | ci_low_pct | ci_high_pct | t |
|---|---|---|---|---|---|
| train | 534 | 0.087 | -0.084 | 0.258 | 0.994 |
| validation | 230 | 0.175 | -0.103 | 0.453 | 1.232 |
| 2022 to mid-2024 | 402 | 0.017 | -0.192 | 0.226 | 0.158 |

## Only news from the evening before (added after seeing the tables above)

The official feed shows morning announcements only after the opening
(`reports/09_feed_lag.md`). This repeats the second table without them.

| signal | part | trades | mean_pct | ci_low_pct | ci_high_pct | t | p_value | bh_p_value |
|---|---|---|---|---|---|---|---|---|
| positive tone (main rule) | previous close to open (missed) | 306 | 0.428 | 0.193 | 0.663 | 3.570 | 0.000 | 0.004 |
| positive tone (main rule) | open to close (tradable) | 306 | 0.148 | -0.035 | 0.331 | 1.589 | 0.112 | 0.224 |
| positive tone (main rule) | open to close 5 days later (tradable) | 306 | -0.009 | -0.363 | 0.345 | -0.051 | 0.959 | 0.993 |
| positive surprise | previous close to open (missed) | 98 | 0.973 | 0.382 | 1.564 | 3.228 | 0.001 | 0.007 |
| positive surprise | open to close (tradable) | 98 | 0.338 | -0.074 | 0.749 | 1.609 | 0.108 | 0.224 |
| positive surprise | open to close 5 days later (tradable) | 98 | 0.496 | -0.250 | 1.241 | 1.303 | 0.193 | 0.330 |
| negative tone | previous close to open (missed) | 82 | -0.769 | -1.318 | -0.220 | -2.744 | 0.006 | 0.024 |
| negative tone | open to close (tradable) | 82 | 0.212 | -0.150 | 0.574 | 1.147 | 0.251 | 0.335 |
| negative tone | open to close 5 days later (tradable) | 82 | 0.508 | -0.349 | 1.365 | 1.163 | 0.245 | 0.335 |
| every announcement | previous close to open (missed) | 1924 | 0.054 | 0.001 | 0.107 | 2.008 | 0.045 | 0.134 |
| every announcement | open to close (tradable) | 1924 | 0.012 | -0.041 | 0.065 | 0.449 | 0.653 | 0.784 |
| every announcement | open to close 5 days later (tradable) | 1924 | 0.001 | -0.127 | 0.128 | 0.009 | 0.993 | 0.993 |

## What to keep in mind

- **Too optimistic:** every announcement counts as seen, scored and bought at the
  opening price.
- **Hindsight:** the language model may know what happened after a filing
  (LIMITATIONS #10). That would flatter the results.
- **Survivorship:** only today's CAC 40 members, without Airbus, ArcelorMittal,
  Stellantis and URW (LIMITATIONS #1-#3). That flatters the rows that do not subtract
  the market.
- **Not covered:** announcements made during trading hours.
