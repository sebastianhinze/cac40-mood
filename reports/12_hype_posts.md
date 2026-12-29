# Hyped US shares: do posts on X tell which ones fall?

Rules: `src/cac40_mood/trading/hype_posts.py`, committed before any count was
bought. Simulated, 2019 to 2024. Positive = the short made money.
Cases: 1255. Bought: 1255. Left out for having fewer than 10 posts: 144.

## Two main numbers

1. Short after the strongest surge minus the weakest: +0.60 points (-3.20 to +4.41), p = 0.757, Holm p = 1.000, 766 cases.
2. Pairs ranked correctly in 2023 and 2024: 56.5% with posts, 56.4% without. Gain +0.2 points (-1.9 to +2.3), p = 0.862, Holm p = 1.000, 469 cases.

By the rule, the model **with posts** goes into the final test.

## Details

By strength of the surge, all years:

| cases | trades | mean_pct | ci_low_pct | ci_high_pct | median_pct | wins_pct | worst_pct | mean_after_costs_pct |
|---|---|---|---|---|---|---|---|---|
| weakest surge | 388 | -0.183 | -2.816 | 2.450 | 2.539 | 59.536 | -222.849 | -1.675 |
| middle | 345 | -0.208 | -2.495 | 2.080 | 1.559 | 55.072 | -111.629 | -1.700 |
| strongest surge | 378 | 0.419 | -2.461 | 3.299 | 2.453 | 55.556 | -246.560 | -1.073 |

Strongest surge, by period:

| cases | trades | mean_pct | ci_low_pct | ci_high_pct | median_pct | wins_pct | worst_pct | mean_after_costs_pct |
|---|---|---|---|---|---|---|---|---|
| 2019 to 2022 | 214 | -1.488 | -5.717 | 2.742 | 2.817 | 56.075 | -246.560 | -2.980 |
| 2023 and 2024 | 164 | 2.907 | -0.770 | 6.585 | 1.366 | 54.878 | -72.724 | 1.415 |

The third of 2023 and 2024 that each model is most sure about:

| cases | trades | mean_pct | ci_low_pct | ci_high_pct | median_pct | wins_pct | worst_pct | mean_after_costs_pct |
|---|---|---|---|---|---|---|---|---|
| without posts | 157 | 0.533 | -4.100 | 5.165 | 4.340 | 59.873 | -111.629 | -0.959 |
| with posts | 157 | 2.434 | -1.986 | 6.854 | 4.340 | 61.146 | -106.253 | 0.942 |

What the model with posts learned from 2019 to 2022 (plus = a fall is more likely):

| feature | weight | z | p_value |
|---|---|---|---|
| log_run_up | -0.246 | -1.604 | 0.109 |
| log_volume_ratio | 0.040 | 0.264 | 0.792 |
| last_day | 0.657 | 2.728 | 0.006 |
| close_in_range | -0.232 | -2.496 | 0.013 |
| before_run | -0.105 | -0.980 | 0.327 |
| usual_volatility | 0.307 | 1.726 | 0.084 |
| log_dollars | -0.138 | -1.241 | 0.214 |
| one_day_share | -0.341 | -2.997 | 0.003 |
| log_surge | -0.006 | -0.048 | 0.962 |
| log_posts_per_million | -0.147 | -1.158 | 0.247 |
| last_day_posts | -0.150 | -1.110 | 0.267 |
