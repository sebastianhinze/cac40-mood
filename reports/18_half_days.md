# Thin ice on the half-days of other exchanges

Rules: `src/cac40_mood/trading/half_days.py`, committed before the prices were
downloaded. Simulated, in percent per euro traded. Buy the half-day's five biggest
fallers and short its five biggest risers, among the 40 most traded large shares.

| exchange | days | way | n | mean_pct | ci_low_pct | ci_high_pct | p_value | wins_pct | after_costs_pct | money_traded_pct_of_usual | holm_p_value | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stockholm | all half-days | next day, open to close | 117 | 0.356 | 0.228 | 0.484 | 0.000 | 67.521 | 0.156 | 57.705 | 0.000 | WORTH A TRIAL |
| London | all half-days | next day, open to close | 37 | 0.321 | 0.114 | 0.528 | 0.002 | 72.973 | 0.121 | 20.782 | 0.007 | WORTH A TRIAL |
| Amsterdam | all half-days | next day, open to close | 34 | 0.285 | 0.062 | 0.508 | 0.012 | 61.765 | 0.085 | 18.786 | 0.015 | WORTH A TRIAL |
| New York | all half-days | next day, open to close | 59 | 0.323 | 0.086 | 0.560 | 0.007 | 69.492 | 0.123 | 45.530 | 0.015 | WORTH A TRIAL |

## Details

| exchange | days | way | n | mean_pct | ci_low_pct | ci_high_pct | p_value | wins_pct | after_costs_pct | money_traded_pct_of_usual |
|---|---|---|---|---|---|---|---|---|---|---|
| Stockholm | all half-days | close to close | 117 | 0.503 | 0.362 | 0.644 | 0.000 | 75.214 | 0.303 | 57.705 |
| Stockholm | 2000 to 2012 | next day, open to close | 56 | 0.198 | 0.003 | 0.392 | 0.047 | 57.143 | -0.002 | 55.124 |
| Stockholm | 2013 to 2026 | next day, open to close | 61 | 0.502 | 0.341 | 0.663 | 0.000 | 77.049 | 0.302 | 58.306 |
| Stockholm | 5 January | next day, open to close | 18 | 0.148 | -0.133 | 0.430 | 0.302 | 55.556 | -0.052 | 51.802 |
| Stockholm | Maundy Thursday | next day, open to close | 27 | 0.289 | 0.073 | 0.504 | 0.009 | 62.963 | 0.089 | 52.369 |
| Stockholm | 30 April | next day, open to close | 19 | 0.452 | 0.053 | 0.851 | 0.026 | 73.684 | 0.252 | 71.075 |
| Stockholm | before Ascension Day | next day, open to close | 27 | 0.432 | 0.129 | 0.735 | 0.005 | 70.370 | 0.232 | 61.788 |
| Stockholm | before All Saints' Day | next day, open to close | 27 | 0.447 | 0.201 | 0.694 | 0.000 | 74.074 | 0.247 | 57.583 |
| Stockholm | all other days | next day, open to close | 6608 | -0.008 | -0.024 | 0.009 | 0.367 | 50.605 | -0.208 | 100.911 |
| London | all half-days | close to close | 37 | 0.526 | 0.363 | 0.690 | 0.000 | 83.784 | 0.326 | 20.782 |
| London | 2000 to 2012 | next day, open to close | 18 | 0.236 | -0.110 | 0.582 | 0.182 | 66.667 | 0.036 | 15.388 |
| London | 2013 to 2026 | next day, open to close | 19 | 0.402 | 0.163 | 0.641 | 0.001 | 78.947 | 0.202 | 23.353 |
| London | 24 December | next day, open to close | 19 | 0.588 | 0.323 | 0.853 | 0.000 | 89.474 | 0.388 | 19.770 |
| London | 31 December | next day, open to close | 18 | 0.040 | -0.231 | 0.311 | 0.772 | 55.556 | -0.160 | 22.156 |
| London | all other days | next day, open to close | 6751 | -0.030 | -0.049 | -0.011 | 0.002 | 50.422 | -0.230 | 100.138 |
| Amsterdam | all half-days | close to close | 34 | 0.493 | 0.225 | 0.761 | 0.000 | 76.471 | 0.293 | 18.786 |
| Amsterdam | 2000 to 2012 | next day, open to close | 16 | 0.442 | 0.062 | 0.822 | 0.022 | 68.750 | 0.242 | 14.255 |
| Amsterdam | 2013 to 2026 | next day, open to close | 18 | 0.146 | -0.099 | 0.391 | 0.242 | 55.556 | -0.054 | 22.871 |
| Amsterdam | 24 December | next day, open to close | 19 | 0.116 | -0.082 | 0.313 | 0.252 | 57.895 | -0.084 | 16.516 |
| Amsterdam | 31 December | next day, open to close | 15 | 0.500 | 0.077 | 0.924 | 0.021 | 66.667 | 0.300 | 21.524 |
| Amsterdam | all other days | next day, open to close | 6841 | -0.012 | -0.030 | 0.006 | 0.196 | 49.920 | -0.212 | 99.911 |
| New York | all half-days | close to close | 59 | 0.164 | -0.089 | 0.417 | 0.203 | 61.017 | -0.036 | 45.530 |
| New York | 2000 to 2012 | next day, open to close | 28 | 0.546 | 0.110 | 0.981 | 0.014 | 75.000 | 0.346 | 39.725 |
| New York | 2013 to 2026 | next day, open to close | 31 | 0.122 | -0.081 | 0.326 | 0.237 | 64.516 | -0.078 | 53.596 |
| New York | after Thanksgiving | next day, open to close | 27 | 0.461 | -0.012 | 0.933 | 0.056 | 70.370 | 0.261 | 44.698 |
| New York | 3 July | next day, open to close | 16 | 0.172 | -0.051 | 0.394 | 0.131 | 68.750 | -0.028 | 58.644 |
| New York | 24 December | next day, open to close | 16 | 0.243 | -0.042 | 0.527 | 0.094 | 68.750 | 0.043 | 36.723 |
| New York | all other days | next day, open to close | 6700 | 0.017 | -0.004 | 0.038 | 0.119 | 51.134 | -0.183 | 101.055 |
