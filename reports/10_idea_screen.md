# First screen of four trading ideas (data to June 2024)

Rules: `src/cac40_mood/trading/screen.py`, committed before the first run. Simulated
on daily Yahoo prices. Intervals are 95%. The test period was not used.

## One main number per idea, after costs

| idea | n | mean_pct | ci_low_pct | ci_high_pct | p_value | holm_p |
|---|---|---|---|---|---|---|
| 1 no-news reversal, per trade | 351 | -1.138 | -1.785 | -0.491 | 0.001 | 0.002 |
| 2 results-day premium, per trade | 692 | -0.103 | -0.350 | 0.144 | 0.413 | 0.826 |
| 3 overnight only vs holding, per day | 1409 | -0.042 | -0.089 | 0.006 | 0.086 | 0.257 |
| 4 calmer when volatile, alpha per year | 5994 | -0.631 | -3.125 | 1.863 | 0.620 | 0.826 |

## Details (exploratory, no adjustment for many looks)

| what | n | mean_pct | ci_low_pct | ci_high_pct | p_value |
|---|---|---|---|---|---|
| 1 before costs | 351 | -0.717 | -1.361 | -0.073 | 0.029 |
| 1 before costs, after a rise | 147 | -0.468 | -1.378 | 0.443 | 0.314 |
| 1 before costs, after a fall | 204 | -0.896 | -1.577 | -0.216 | 0.010 |
| 1 before costs, moves WITH news | 352 | 0.041 | -0.244 | 0.326 | 0.777 |
| 2 before costs | 692 | 0.473 | 0.226 | 0.719 | 0.000 |
| 2 costs but no tax | 692 | 0.273 | 0.026 | 0.519 | 0.030 |
| 3 night, before costs | 1409 | 0.037 | -0.003 | 0.077 | 0.067 |
| 3 trading day, before costs | 1409 | 0.022 | -0.026 | 0.069 | 0.371 |
| 3 night, 2000 to 2018 | 4886 | 0.013 | -0.013 | 0.038 | 0.340 |
| 3 trading day, 2000 to 2018 | 4887 | 0.158 | 0.092 | 0.224 | 0.000 |
| 4 alpha, to 2018 | 4586 | -1.002 | -3.903 | 1.898 | 0.498 |
| 4 alpha, 2019 to mid-2024 | 1408 | -0.513 | -4.313 | 3.287 | 0.791 |

Idea 4, return per unit of risk (yearly Sharpe ratio, no interest): index 0.16, managed 0.12.
