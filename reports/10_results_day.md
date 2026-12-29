# Results-day premium: check on older years

Rules: `src/cac40_mood/trading/results_day.py`, committed before the first run.
Return on the results session minus the average firm. Intervals are 95%, clustered
by day. The main number of the check is the first row. The test period was not used.

| sample | what | n | mean_pct | ci_low_pct | ci_high_pct | p_value |
|---|---|---|---|---|---|---|
| 2011 to mid-2018 | before costs | 645 | 0.502 | 0.254 | 0.750 | 0.000 |
| 2011 to mid-2018 | after 0.10% per side | 645 | 0.302 | 0.054 | 0.550 | 0.017 |
| 2011 to mid-2018 | after costs and 0.40% tax | 645 | -0.066 | -0.314 | 0.182 | 0.605 |
| 2019 to mid-2024 | before costs | 665 | 0.378 | 0.146 | 0.610 | 0.001 |
| 2019 to mid-2024 | after 0.10% per side | 665 | 0.178 | -0.054 | 0.410 | 0.132 |
| 2019 to mid-2024 | after costs and 0.40% tax | 665 | -0.186 | -0.418 | 0.045 | 0.115 |
| firms that left the index, 2011 to mid-2024 | before costs | 303 | -0.056 | -0.823 | 0.712 | 0.887 |
| firms that left the index, 2011 to mid-2024 | after 0.10% per side | 303 | -0.256 | -1.023 | 0.512 | 0.514 |
| firms that left the index, 2011 to mid-2024 | after costs and 0.40% tax | 303 | -0.656 | -1.423 | 0.112 | 0.094 |

## By year, before costs (exploratory)

| year | n | mean_pct | ci_low_pct | ci_high_pct | p_value |
|---|---|---|---|---|---|
| 2011 | 80 | 0.166 | -0.693 | 1.025 | 0.705 |
| 2012 | 78 | -0.011 | -0.717 | 0.695 | 0.975 |
| 2013 | 96 | 0.820 | 0.158 | 1.482 | 0.015 |
| 2014 | 110 | 0.269 | -0.303 | 0.842 | 0.356 |
| 2015 | 101 | 1.000 | 0.383 | 1.616 | 0.001 |
| 2016 | 94 | 0.502 | -0.135 | 1.139 | 0.122 |
| 2017 | 63 | 0.351 | -0.358 | 1.060 | 0.331 |
| 2018 | 23 | 1.432 | 0.627 | 2.237 | 0.000 |
| 2019 | 129 | 0.184 | -0.470 | 0.838 | 0.581 |
| 2020 | 95 | 0.764 | 0.190 | 1.338 | 0.009 |
| 2021 | 125 | 0.535 | 0.157 | 0.913 | 0.006 |
| 2022 | 126 | 0.264 | -0.196 | 0.723 | 0.261 |
| 2023 | 127 | 0.361 | -0.158 | 0.881 | 0.172 |
| 2024 | 63 | 0.145 | -0.835 | 1.125 | 0.772 |
