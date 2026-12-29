# Hyped US shares: do sales of new shares tell which ones fall?

Rules: `src/cac40_mood/trading/hype_sales.py`, committed before any list of filings
was downloaded. Simulated, 2019 to 2024. Positive = the short made money.
Cases: 1255. Left out because the company filed under another number at the time: 22.

## Two main numbers

1. Short for companies with a prospectus in the past year minus all others: +1.64 points (-1.07 to +4.34), p = 0.236, Holm p = 0.473, 1233 cases.
2. Pairs ranked correctly in 2023 and 2024: 57.9% with share sales, 57.9% without. Gain +0.0 points (-2.4 to +2.2), p = 0.986, Holm p = 0.986, 504 cases.

## Details

By what the company had filed up to the jump's last day:

| cases | trades | mean_pct | ci_low_pct | ci_high_pct | median_pct | wins_pct | worst_pct | mean_after_costs_pct |
|---|---|---|---|---|---|---|---|---|
| prospectus in the past year | 651 | 1.152 | -0.854 | 3.157 | 3.307 | 59.293 | -222.849 | -0.340 |
| of these: during the jump | 86 | 0.095 | -5.525 | 5.714 | 1.873 | 59.302 | -150.145 | -1.397 |
| registration only | 112 | 2.046 | -1.662 | 5.754 | 4.282 | 60.714 | -68.006 | 0.554 |
| neither | 470 | -1.087 | -3.414 | 1.241 | 0.736 | 53.191 | -246.560 | -2.579 |

Prospectus in the past year, by period:

| cases | trades | mean_pct | ci_low_pct | ci_high_pct | median_pct | wins_pct | worst_pct | mean_after_costs_pct |
|---|---|---|---|---|---|---|---|---|
| 2019 to 2022 | 395 | 0.843 | -1.851 | 3.537 | 4.334 | 60.759 | -222.849 | -0.649 |
| 2023 and 2024 | 256 | 1.628 | -1.334 | 4.590 | 2.425 | 57.031 | -111.629 | 0.136 |

The third of 2023 and 2024 that each model is most sure about:

| cases | trades | mean_pct | ci_low_pct | ci_high_pct | median_pct | wins_pct | worst_pct | mean_after_costs_pct |
|---|---|---|---|---|---|---|---|---|
| without share sales | 168 | 3.332 | -1.037 | 7.700 | 5.559 | 61.310 | -111.629 | 1.839 |
| with share sales | 168 | 3.780 | -0.776 | 8.337 | 6.175 | 63.095 | -111.629 | 2.288 |

What the model with share sales learned from 2019 to 2022 (plus = a fall is more likely):

| feature | weight | z | p_value |
|---|---|---|---|
| log_run_up | -0.231 | -1.470 | 0.142 |
| log_volume_ratio | 0.040 | 0.297 | 0.766 |
| last_day | 0.434 | 2.289 | 0.022 |
| close_in_range | -0.161 | -1.877 | 0.061 |
| before_run | -0.089 | -0.877 | 0.381 |
| usual_volatility | 0.196 | 1.176 | 0.239 |
| log_dollars | -0.008 | -0.100 | 0.920 |
| one_day_share | -0.297 | -2.843 | 0.004 |
| sells_into_jump | 0.090 | 0.917 | 0.359 |
| log_sales_before | -0.014 | -0.125 | 0.900 |
| registered | 0.121 | 1.352 | 0.177 |

## Does the idea make sense? (looks into the future, can't be traded)

A new prospectus within 7 days after the jump: 17% of the companies that had one in the past year, 5% of the others.

| cases | trades | mean_pct | ci_low_pct | ci_high_pct | median_pct | wins_pct | worst_pct | mean_after_costs_pct |
|---|---|---|---|---|---|---|---|---|
| prospectus after the jump | 137 | -0.183 | -6.467 | 6.100 | 5.198 | 59.854 | -222.849 | -1.675 |
| none | 1096 | 0.450 | -1.099 | 1.999 | 2.128 | 56.752 | -246.560 | -1.042 |

## Follow-up look (added after seeing the results above)

Main number 1 for other holding periods:

| hold_sessions | prospectus_mean_pct | others_mean_pct | assumed_costs_pct | difference_points | ci_low | ci_high | p_value |
|---|---|---|---|---|---|---|---|
| 1 | 0.799 | -0.232 | 0.698 | 1.031 | -0.284 | 2.346 | 0.124 |
| 5 | 1.152 | -0.484 | 1.492 | 1.635 | -1.072 | 4.343 | 0.236 |
| 10 | 1.047 | -0.993 | 2.484 | 2.040 | -1.560 | 5.641 | 0.267 |
| 20 | 2.637 | -2.392 | 4.468 | 5.028 | 0.602 | 9.455 | 0.026 |
