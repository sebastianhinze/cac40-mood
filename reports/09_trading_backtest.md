# Trading backtest: buying after the announcement (train and validation)

Simulated trades on daily prices. Rules were fixed before the run (DECISIONS #72).
Returns are in percent, minus the 36-firm average over the same hours unless stated.
Intervals are 95%, clustered by date. Optimistic on purpose: it assumes that every
announcement was seen and scored before the open and filled at the opening price.

## Where the return happens (before costs)

| signal | part | trades | mean_pct | ci_low_pct | ci_high_pct | t |
|---|---|---|---|---|---|---|
| positive tone (main rule) | previous close to open (missed) | 785 | 0.527 | 0.384 | 0.670 | 7.222 |
| positive tone (main rule) | open to close (tradable) | 785 | 0.087 | -0.057 | 0.232 | 1.184 |
| positive tone (main rule) | open to close 5 days later (tradable) | 785 | 0.068 | -0.196 | 0.331 | 0.503 |
| positive surprise | previous close to open (missed) | 330 | 0.969 | 0.726 | 1.212 | 7.819 |
| positive surprise | open to close (tradable) | 330 | 0.216 | -0.031 | 0.462 | 1.713 |
| positive surprise | open to close 5 days later (tradable) | 330 | 0.326 | -0.087 | 0.738 | 1.548 |
| negative tone | previous close to open (missed) | 196 | -0.439 | -0.789 | -0.089 | -2.459 |
| negative tone | open to close (tradable) | 196 | 0.007 | -0.282 | 0.296 | 0.048 |
| negative tone | open to close 5 days later (tradable) | 196 | -0.084 | -0.677 | 0.508 | -0.279 |
| every announcement | previous close to open (missed) | 3709 | 0.110 | 0.069 | 0.150 | 5.250 |
| every announcement | open to close (tradable) | 3709 | 0.003 | -0.042 | 0.049 | 0.147 |
| every announcement | open to close 5 days later (tradable) | 3709 | 0.029 | -0.071 | 0.129 | 0.572 |

## Main rule after costs

The 5-day rule also pays the 0.40% French tax.

| rule | cost_per_side_pct | trades | mean_pct | ci_low_pct | ci_high_pct | t |
|---|---|---|---|---|---|---|
| buy open, sell 5 days later | 0.000 | 785 | -0.306 | -0.570 | -0.042 | -2.272 |
| buy open, sell 5 days later | 0.050 | 785 | -0.406 | -0.670 | -0.142 | -3.015 |
| buy open, sell 5 days later | 0.100 | 785 | -0.506 | -0.770 | -0.242 | -3.757 |
| buy open, sell 5 days later | 0.200 | 785 | -0.706 | -0.970 | -0.442 | -5.243 |
| buy open, sell close | 0.000 | 785 | 0.087 | -0.057 | 0.232 | 1.184 |
| buy open, sell close | 0.050 | 785 | -0.013 | -0.157 | 0.132 | -0.171 |
| buy open, sell close | 0.100 | 785 | -0.113 | -0.257 | 0.032 | -1.525 |
| buy open, sell close | 0.200 | 785 | -0.313 | -0.457 | -0.168 | -4.235 |
| same, without subtracting the market | 0.000 | 785 | 0.239 | 0.065 | 0.414 | 2.691 |
| same, without subtracting the market | 0.050 | 785 | 0.139 | -0.035 | 0.314 | 1.566 |
| same, without subtracting the market | 0.100 | 785 | 0.039 | -0.135 | 0.214 | 0.442 |
| same, without subtracting the market | 0.200 | 785 | -0.161 | -0.335 | 0.014 | -1.806 |

## Main rule by period, open to close, before costs

| period | trades | mean_pct | ci_low_pct | ci_high_pct | t |
|---|---|---|---|---|---|
| train | 555 | 0.051 | -0.117 | 0.220 | 0.596 |
| validation | 230 | 0.175 | -0.103 | 0.453 | 1.232 |

## Only news from the evening before (added after seeing the tables above)

The official feed shows morning announcements only after the opening
(`reports/09_feed_lag.md`). This repeats the first table without them. Exploratory.

| signal | part | trades | mean_pct | ci_low_pct | ci_high_pct | t |
|---|---|---|---|---|---|---|
| positive tone (main rule) | previous close to open (missed) | 316 | 0.438 | 0.208 | 0.668 | 3.739 |
| positive tone (main rule) | open to close (tradable) | 316 | 0.128 | -0.053 | 0.309 | 1.386 |
| positive tone (main rule) | open to close 5 days later (tradable) | 316 | -0.025 | -0.370 | 0.320 | -0.142 |
| positive surprise | previous close to open (missed) | 102 | 0.953 | 0.384 | 1.521 | 3.285 |
| positive surprise | open to close (tradable) | 102 | 0.339 | -0.060 | 0.739 | 1.665 |
| positive surprise | open to close 5 days later (tradable) | 102 | 0.522 | -0.206 | 1.250 | 1.406 |
| negative tone | previous close to open (missed) | 93 | -0.651 | -1.149 | -0.154 | -2.565 |
| negative tone | open to close (tradable) | 93 | 0.075 | -0.287 | 0.437 | 0.404 |
| negative tone | open to close 5 days later (tradable) | 93 | 0.210 | -0.635 | 1.055 | 0.487 |
| every announcement | previous close to open (missed) | 1999 | 0.056 | 0.004 | 0.107 | 2.113 |
| every announcement | open to close (tradable) | 1999 | 0.008 | -0.045 | 0.060 | 0.283 |
| every announcement | open to close 5 days later (tradable) | 1999 | -0.025 | -0.151 | 0.101 | -0.390 |
