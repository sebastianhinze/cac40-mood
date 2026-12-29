# First screen of four trading ideas (data to June 2024)

Rules: `src/cac40_mood/trading/screen.py`, committed before the first run. Simulated
on daily Yahoo prices. Intervals are 95%. The test period was not used.

## One main number per idea, after costs

| idea | n | mean_pct | ci_low_pct | ci_high_pct | p_value | holm_p |
|---|---|---|---|---|---|---|
| 1 no-news reversal, per trade | 350 | -1.137 | -1.785 | -0.488 | 0.001 | 0.002 |
| 2 results-day premium, per trade | 692 | -0.103 | -0.350 | 0.144 | 0.413 | 0.826 |
| 3 overnight only vs holding, per day | 1408 | -0.042 | -0.089 | 0.006 | 0.086 | 0.257 |
| 4 calmer when volatile, alpha per year | 5994 | -0.631 | -3.125 | 1.863 | 0.620 | 0.826 |

## Details (exploratory, no adjustment for many looks)

| what | n | mean_pct | ci_low_pct | ci_high_pct | p_value |
|---|---|---|---|---|---|
| 1 before costs | 350 | -0.716 | -1.362 | -0.070 | 0.030 |
| 1 before costs, after a rise | 147 | -0.468 | -1.378 | 0.443 | 0.314 |
| 1 before costs, after a fall | 203 | -0.896 | -1.580 | -0.211 | 0.010 |
| 1 before costs, moves WITH news | 351 | 0.044 | -0.242 | 0.331 | 0.762 |
| 2 before costs | 692 | 0.473 | 0.226 | 0.719 | 0.000 |
| 2 costs but no tax | 692 | 0.273 | 0.026 | 0.519 | 0.030 |
| 3 night, before costs | 1408 | 0.037 | -0.003 | 0.077 | 0.067 |
| 3 trading day, before costs | 1408 | 0.022 | -0.026 | 0.069 | 0.371 |
| 3 night, 2000 to 2018 | 4851 | 0.055 | 0.034 | 0.076 | 0.000 |
| 3 trading day, 2000 to 2018 | 4852 | 0.004 | -0.030 | 0.038 | 0.823 |
| 4 alpha, to 2018 | 4586 | -1.002 | -3.903 | 1.898 | 0.498 |
| 4 alpha, 2019 to mid-2024 | 1408 | -0.513 | -4.313 | 3.287 | 0.791 |

Idea 4, return per unit of risk (yearly Sharpe ratio, no interest): index 0.16, managed 0.12.
