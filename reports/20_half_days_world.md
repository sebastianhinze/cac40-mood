# Thin ice on the short trading days of seventeen more exchanges

Rules: `src/cac40_mood/trading/half_days_world.py`, committed before the prices were
downloaded. Simulated, in percent per euro traded. `extra` compares the trade with
the same trade on all other days of that exchange.

| exchange | days | n | trade_pct | after_costs_pct | extra_pct | ci_low_pct | ci_high_pct | p_value | wins_pct | holm_p_value | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sixteen exchanges | all short days | 485 | 0.148 | -0.052 | 0.203 | 0.108 | 0.299 | 0.000 | 56.907 | 0.000 | DOES NOT HOLD UP |
| Tel Aviv | Fridays of 2026 | 45 | 0.013 | -0.187 | 0.086 | -0.213 | 0.385 | 0.573 | 48.889 | 0.573 | DOES NOT HOLD UP |

## Details

| exchange | days | n | trade_pct | after_costs_pct | extra_pct | ci_low_pct | ci_high_pct | p_value | wins_pct |
|---|---|---|---|---|---|---|---|---|---|
| sixteen exchanges | last days of December | 346 | 0.151 | -0.049 | 0.220 | 0.107 | 0.334 | 0.000 | 58.671 |
| sixteen exchanges | all other dates | 139 | 0.141 | -0.059 | 0.161 | -0.016 | 0.338 | 0.075 | 52.518 |
| sixteen exchanges | 2000 to 2012 | 209 | -0.002 | -0.202 | 0.045 | -0.088 | 0.178 | 0.506 | 49.761 |
| sixteen exchanges | 2013 to 2026 | 276 | 0.262 | 0.062 | 0.323 | 0.202 | 0.444 | 0.000 | 62.319 |
| Tel Aviv | all short days | 45 | 0.013 | -0.187 | 0.086 | -0.213 | 0.385 | 0.573 | 48.889 |
| Toronto | all short days | 19 | -0.050 | -0.250 | -0.046 | -0.239 | 0.147 | 0.643 | 47.368 |
| Sydney | all short days | 53 | 0.303 | 0.103 | 0.300 | 0.126 | 0.473 | 0.001 | 66.038 |
| Wellington | all short days | 29 | 0.066 | -0.134 | 0.161 | -0.153 | 0.475 | 0.316 | 55.172 |
| Hong Kong | all short days | 40 | -0.152 | -0.352 | -0.136 | -0.507 | 0.235 | 0.474 | 52.500 |
| Singapore | all short days | 49 | -0.172 | -0.372 | -0.149 | -0.412 | 0.113 | 0.264 | 48.980 |
| Kuala Lumpur | all short days | 15 | 0.365 | 0.165 | 0.408 | 0.135 | 0.681 | 0.003 | 66.667 |
| Tokyo | all short days | 18 | 0.248 | 0.048 | 0.182 | -0.098 | 0.463 | 0.203 | 72.222 |
| Mumbai | all short days | 12 | -0.514 | -0.714 | -0.486 | -0.835 | -0.136 | 0.007 | 16.667 |
| Istanbul | all short days | 48 | 0.351 | 0.151 | 0.383 | 0.070 | 0.696 | 0.016 | 54.167 |
| Johannesburg | all short days | 37 | 0.162 | -0.038 | 0.322 | 0.015 | 0.628 | 0.040 | 43.243 |
| Oslo | all short days | 25 | 0.259 | 0.059 | 0.266 | -0.232 | 0.765 | 0.295 | 56.000 |
| Frankfurt | all short days | 26 | 0.524 | 0.324 | 0.532 | -0.018 | 1.081 | 0.058 | 73.077 |
| Madrid | all short days | 19 | 0.393 | 0.193 | 0.443 | 0.085 | 0.802 | 0.015 | 73.684 |
| Brussels | all short days | 33 | 0.323 | 0.123 | 0.396 | 0.144 | 0.648 | 0.002 | 66.667 |
| Lisbon | all short days | 30 | 0.001 | -0.199 | 0.232 | -0.041 | 0.504 | 0.096 | 53.333 |
| Dublin | all short days | 32 | 0.137 | -0.063 | 0.278 | -0.059 | 0.616 | 0.106 | 59.375 |
| Frankfurt | without 2000 to 2003 | 22 | 0.230 | 0.030 | 0.239 | -0.087 | 0.564 | 0.150 | 68.182 |
