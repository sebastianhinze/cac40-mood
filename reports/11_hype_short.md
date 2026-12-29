# Shorting hyped US shares: first look with a price-and-volume stand-in

Rules: `src/cac40_mood/trading/hype.py`, committed before the first run. Simulated
on daily Yahoo prices, 2019 to 2024. Positive = the short made money. Returns are
against the small-company fund IWM. The main number is the row for 5 sessions.
Shares with prices: 2608. Shares with at least one event: 634.
Missing: shares that were delisted, fell below 1 dollar or hardly trade today. That
probably hides some winning shorts, and a few losing ones that were bought up.
Costs assumed: 0.50% for the round trip and a borrowing fee of 50% a year.

| trade | trades | mean_pct | ci_low_pct | ci_high_pct | median_pct | wins_pct | worst_pct | mean_after_costs_pct |
|---|---|---|---|---|---|---|---|---|
| hold 1 sessions | 1255 | 0.328 | -0.307 | 0.963 | 0.501 | 52.988 | -101.843 | -0.370 |
| hold 5 sessions | 1255 | 0.410 | -1.086 | 1.907 | 2.335 | 57.131 | -246.560 | -1.082 |
| hold 10 sessions | 1255 | 0.176 | -1.965 | 2.317 | 3.292 | 57.371 | -522.677 | -2.308 |
| hold 20 sessions | 1255 | 0.284 | -2.795 | 3.362 | 4.856 | 59.044 | -334.601 | -4.185 |
| hold 5, stop at 25% loss | 1255 | -0.421 | -1.534 | 0.692 | 1.039 | 52.590 | -98.198 | -1.913 |

Shares that rose at least 25% above the entry price within the 5 sessions: 23% of trades. At least 100% above: 3.2%. Events dropped for broken prices: 6.

## By period, 5 sessions

| years | trades | mean_pct | ci_low_pct | ci_high_pct | median_pct | wins_pct | worst_pct | mean_after_costs_pct |
|---|---|---|---|---|---|---|---|---|
| 2019 and 2020 | 345 | -0.657 | -3.260 | 1.946 | 1.868 | 54.203 | -246.560 | -2.149 |
| 2021 | 260 | 3.029 | -0.533 | 6.592 | 5.863 | 66.538 | -197.404 | 1.537 |
| 2022 to 2024 | 650 | -0.071 | -2.101 | 1.960 | 1.644 | 54.923 | -222.849 | -1.563 |

## First simple model (price and volume only), judged on 2023 and 2024

Share of (faller, non-faller) pairs ranked correctly: 58%.
A coin gets 50%.

| model says a fall is | trades | mean_pct | ci_low_pct | ci_high_pct | median_pct | wins_pct | worst_pct | mean_after_costs_pct |
|---|---|---|---|---|---|---|---|---|
| least likely | 169 | -1.783 | -4.786 | 1.220 | 0.178 | 50.296 | -92.128 | -3.275 |
| middle | 168 | -1.353 | -5.010 | 2.304 | 0.736 | 54.167 | -101.682 | -2.845 |
| most likely | 168 | 4.282 | -0.064 | 8.628 | 5.687 | 62.500 | -111.629 | 2.790 |

## Follow-up looks (added after seeing the results above)

The most likely fallers of 2023 and 2024:

| trade | trades | mean_pct | ci_low_pct | ci_high_pct | median_pct | wins_pct | worst_pct | mean_after_costs_pct |
|---|---|---|---|---|---|---|---|---|
| hold 1 | 168 | 1.297 | -0.751 | 3.345 | 1.473 | 55.357 | -67.574 | 0.599 |
| hold 5 | 168 | 4.282 | -0.064 | 8.628 | 5.687 | 62.500 | -111.629 | 2.790 |
| hold 10 | 168 | 8.198 | 2.674 | 13.721 | 8.536 | 63.095 | -84.918 | 5.714 |
| hold 20 | 168 | 9.783 | 0.004 | 19.563 | 13.880 | 64.881 | -252.406 | 5.315 |
| hold 5, stop at 25% loss | 168 | 0.592 | -2.488 | 3.672 | 1.731 | 52.976 | -39.535 | -0.900 |
| hold 5, only 2023 | 68 | 2.998 | -3.251 | 9.247 | 3.256 | 64.706 | -95.637 | 1.506 |
| hold 5, only 2024 | 100 | 5.155 | -0.842 | 11.152 | 8.692 | 61.000 | -111.629 | 3.663 |
| hold 5, without its 5 best trades | 163 | 2.609 | -1.425 | 6.643 | 4.571 | 61.350 | -111.629 | 1.117 |

Of these trades, 31% rose at least 25% above the entry price on the way, and 8% at least doubled. A borrowing fee of 191% a year would eat the average gain.

What the model learned from 2019 to 2022 (plus = a fall is more likely):

| feature | weight | z | p_value |
|---|---|---|---|
| log_run_up | -0.261 | -1.686 | 0.092 |
| log_volume_ratio | 0.073 | 0.569 | 0.570 |
| last_day | 0.412 | 2.209 | 0.027 |
| close_in_range | -0.151 | -1.810 | 0.070 |
| before_run | -0.129 | -1.214 | 0.225 |
| usual_volatility | 0.247 | 1.509 | 0.131 |
| log_dollars | 0.007 | 0.085 | 0.932 |
| one_day_share | -0.300 | -2.963 | 0.003 |
