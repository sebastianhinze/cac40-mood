# Are put options on hyped shares cheap enough?

Rules: `src/cac40_mood/trading/hype_puts.py`, committed before any price was
compared. No clean test: all these years were used before. Simulated. All numbers in
percent of the share price unless stated. Ranges treat a month as one unit and leave
out the uncertainty of the estimated prices.

## TOO EXPENSIVE

Four-week puts on the model's picks of 2023 to 2026: they paid out 16.0 on average and would have cost about 24.6. Left: -8.6 (-12.7 to -4.5).

Picks in shares that have options today: 347 of 573. Some of them may not have had any at the time.

## Estimated prices, real payouts

| puts on | trades | cost_pct | paid_out_pct | left_pct | ci_low_pct | ci_high_pct | left_per_100_spent | paid_nothing_pct |
|---|---|---|---|---|---|---|---|---|
| picks | 347 | 24.632 | 16.031 | -8.602 | -12.716 | -4.488 | -34.920 | 43.228 |
| not picked | 857 | 13.508 | 10.329 | -3.179 | -4.941 | -1.416 | -23.532 | 44.224 |
| picks of 2023 | 61 | 19.236 | 17.171 | -2.065 | -9.160 | 5.030 | -10.735 | 47.541 |
| picks of 2024 | 71 | 26.443 | 17.018 | -9.425 | -17.490 | -1.361 | -35.643 | 39.437 |
| picks of 2025 | 135 | 28.963 | 17.032 | -11.931 | -20.282 | -3.580 | -41.193 | 40.741 |
| picks of 2026 | 80 | 19.832 | 12.595 | -7.237 | -11.846 | -2.628 | -36.492 | 47.500 |
| picks, if puts cost 20% less | 347 | 19.706 | 16.031 | -3.675 | -7.381 | 0.031 | -18.650 | 43.228 |
| picks, if puts cost 20% more | 347 | 29.559 | 16.031 | -13.528 | -18.098 | -8.958 | -45.767 | 43.228 |

## Real old prices, real payouts (2019 to 2026, mostly larger shares)

Cases with old prices: 192. With a real market and expired: 168.

| puts on | trades | cost_pct | paid_out_pct | left_pct | ci_low_pct | ci_high_pct | left_per_100_spent | paid_nothing_pct |
|---|---|---|---|---|---|---|---|---|
| all | 168 | 9.520 | 8.540 | -0.980 | -3.111 | 1.150 | -10.299 | 39.881 |
| picks | 33 | 11.982 | 12.283 | 0.301 | -3.881 | 4.483 | 2.512 | 36.364 |
| not picked | 135 | 8.918 | 7.624 | -1.294 | -3.680 | 1.093 | -14.506 | 40.741 |

## The price rule

Learned from the 173 old prices. It explains 41% of the differences, and half of its estimates are less than 25% off. Today's prices are 1.19 times what it says, so all estimates above are multiplied by that.

| feature | weight | p_value |
|---|---|---|
| log_usual_volatility | 0.713 | 0.000 |
| log_run_up | 1.029 | 0.001 |
| log_dollars | -0.039 | 0.097 |

## Today's prices

Asked from 2026-12-31T15:12:33+00:00.

| shares today | shares | with options | with a real market | cost_pct | rule_from_old_prices_pct |
|---|---|---|---|---|---|
| hyped, picked by the model | 5 | 2 | 1 | 21.637 | 13.337 |
| hyped, not picked | 15 | 4 | 1 | 1.646 | 10.153 |
| only warm | 41 | 29 | 17 | 12.930 | 10.630 |
| all | 61 | 35 | 19 | 12.794 | 10.747 |

## Follow-up looks (added after the first result)

17% of the estimates for the picks are higher than any real price I saw (30.5). The rule goes wrong after the wildest jumps. The tables below use that price as a ceiling.

A share that crashed may have lost its options since, so "has options today" may favour shares that held up. The last three rows use only what was known at the time, and treat every pick as if it had options.

| puts on | trades | cost_pct | paid_out_pct | left_pct | ci_low_pct | ci_high_pct | left_per_100_spent | paid_nothing_pct | have_options_today_pct |
|---|---|---|---|---|---|---|---|---|---|
| picks that have options today | 347 | 19.485 | 16.031 | -3.454 | -6.327 | -0.582 | -17.729 | 43.228 | 100.000 |
| all picks usually traded below 1 million dollars a day | 191 | 23.678 | 31.508 | 7.830 | 4.424 | 11.236 | 33.069 | 20.419 | 37.173 |
| all picks usually traded 1 to 5 million dollars a day | 165 | 24.015 | 26.256 | 2.241 | -1.355 | 5.837 | 9.332 | 32.727 | 56.970 |
| all picks usually traded above 5 million dollars a day | 217 | 18.742 | 15.868 | -2.873 | -5.645 | -0.102 | -15.332 | 40.092 | 83.871 |

For the smallest shares the estimate is too low. Their asking prices today, with or without a real market, against the estimate:

| shares today, usually traded | shares | asking_price_pct | estimate_pct |
|---|---|---|---|
| below 1 million dollars a day | 3 | 32.498 | 14.205 |
| 1 to 5 million dollars a day | 6 | 16.141 | 12.400 |
| above 5 million dollars a day | 20 | 12.344 | 12.165 |
