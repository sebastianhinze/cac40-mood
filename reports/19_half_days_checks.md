# Could the half-day result be a mistake or luck?

Follow-up looks at `reports/18_half_days.md`, written down after that result was
known: `src/cac40_mood/trading/half_days_checks.py`. Buy the half-day's five biggest
fallers and short its five biggest risers at the next open, close both that evening.
In percent per euro traded, before costs.

## All exchanges together

| exchange | look | n | mean_pct | ci_low_pct | ci_high_pct | p_value | wins_pct |
|---|---|---|---|---|---|---|---|
| Paris | where the idea came from | 27 | 0.500 | 0.264 | 0.735 | 0.000 | 81.481 |
| all five | all half-days | 274 | 0.350 | 0.268 | 0.432 | 0.000 | 69.343 |
| all five | 2000 to 2012 | 131 | 0.348 | 0.214 | 0.483 | 0.000 | 65.649 |
| all five | 2013 to 2026 | 143 | 0.351 | 0.253 | 0.450 | 0.000 | 72.727 |
| the four new ones | 2013 to 2026 | 129 | 0.346 | 0.241 | 0.452 | 0.000 | 71.318 |

The average of the year's half-days was above zero in 24 of 27 years.

## One exchange at a time

| exchange | look | n | mean_pct | ci_low_pct | ci_high_pct | p_value | wins_pct |
|---|---|---|---|---|---|---|---|
| Stockholm | as tested | 117 | 0.356 | 0.228 | 0.484 | 0.000 | 67.521 |
| Stockholm | real openings only | 117 | 0.346 | 0.212 | 0.480 | 0.000 | 64.957 |
| Stockholm | last FULL day before a holiday | 124 | 0.099 | -0.033 | 0.231 | 0.140 | 58.065 |
| Stockholm | fallers against all | 117 | 0.288 | 0.146 | 0.430 | 0.000 | 66.667 |
| Stockholm | all against risers | 117 | 0.425 | 0.255 | 0.594 | 0.000 | 66.667 |
| Stockholm | 3 per side out of 40 | 117 | 0.465 | 0.295 | 0.635 | 0.000 | 70.940 |
| Stockholm | 10 per side out of 40 | 117 | 0.238 | 0.144 | 0.332 | 0.000 | 70.085 |
| Stockholm | 5 per side out of 20 | 116 | 0.200 | 0.095 | 0.305 | 0.000 | 68.966 |
| London | without 2003 to 2006 | 33 | 0.337 | 0.109 | 0.566 | 0.004 | 72.727 |
| London | as tested | 37 | 0.321 | 0.114 | 0.528 | 0.002 | 72.973 |
| London | real openings only | 37 | 0.323 | 0.101 | 0.546 | 0.004 | 72.973 |
| London | last FULL day before a holiday | 128 | 0.051 | -0.056 | 0.158 | 0.352 | 55.469 |
| London | fallers against all | 37 | 0.271 | -0.025 | 0.568 | 0.073 | 67.568 |
| London | all against risers | 37 | 0.371 | 0.122 | 0.620 | 0.003 | 67.568 |
| London | 3 per side out of 40 | 37 | 0.333 | 0.041 | 0.625 | 0.025 | 70.270 |
| London | 10 per side out of 40 | 37 | 0.262 | 0.117 | 0.408 | 0.000 | 70.270 |
| London | 5 per side out of 20 | 37 | 0.282 | 0.102 | 0.463 | 0.002 | 75.676 |
| Amsterdam | as tested | 34 | 0.285 | 0.062 | 0.508 | 0.012 | 61.765 |
| Amsterdam | real openings only | 34 | 0.230 | -0.021 | 0.482 | 0.073 | 55.882 |
| Amsterdam | last FULL day before a holiday | 63 | -0.123 | -0.291 | 0.045 | 0.152 | 47.619 |
| Amsterdam | fallers against all | 34 | 0.307 | 0.075 | 0.538 | 0.009 | 73.529 |
| Amsterdam | all against risers | 34 | 0.264 | -0.008 | 0.536 | 0.057 | 58.824 |
| Amsterdam | 3 per side out of 40 | 34 | 0.269 | -0.065 | 0.602 | 0.114 | 67.647 |
| Amsterdam | 10 per side out of 40 | 34 | 0.205 | 0.037 | 0.373 | 0.017 | 67.647 |
| Amsterdam | 5 per side out of 20 | 34 | 0.322 | 0.102 | 0.542 | 0.004 | 82.353 |
| New York | as tested | 59 | 0.323 | 0.086 | 0.560 | 0.007 | 69.492 |
| New York | real openings only | 59 | 0.308 | 0.073 | 0.544 | 0.010 | 67.797 |
| New York | last FULL day before a holiday | 216 | -0.009 | -0.128 | 0.111 | 0.886 | 57.870 |
| New York | fallers against all | 59 | 0.256 | 0.002 | 0.510 | 0.048 | 66.102 |
| New York | all against risers | 59 | 0.391 | 0.079 | 0.702 | 0.014 | 66.102 |
| New York | 3 per side out of 40 | 59 | 0.316 | 0.050 | 0.582 | 0.020 | 64.407 |
| New York | 10 per side out of 40 | 59 | 0.200 | 0.011 | 0.389 | 0.038 | 55.932 |
| New York | 5 per side out of 20 | 59 | 0.265 | 0.050 | 0.479 | 0.016 | 57.627 |
