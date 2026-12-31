# Thin ice on other quiet days

Rules: `src/cac40_mood/trading/quiet_days.py`, committed before the first run.
Simulated, in percent per euro traded. Buy the quiet day's five biggest fallers and
short its five biggest risers.

## NOT WORTH A TRIAL

| days | way | n | mean_pct | ci_low_pct | ci_high_pct | p_value | wins_pct | after_costs_pct | holm_p_value |
|---|---|---|---|---|---|---|---|---|---|
| all quiet days | in at the close, out at the next | 281 | 0.041 | -0.043 | 0.125 | 0.340 | 56.584 | -0.359 | 0.471 |
| all quiet days | next day, open to close | 281 | 0.134 | -0.087 | 0.355 | 0.236 | 53.737 | -0.066 | 0.471 |

## Details, 2000 to June 2024

| days | way | n | mean_pct | ci_low_pct | ci_high_pct | p_value | wins_pct | after_costs_pct |
|---|---|---|---|---|---|---|---|---|
| French holiday | in at the close, out at the next | 133 | 0.085 | -0.033 | 0.203 | 0.160 | 56.391 | -0.315 |
| French holiday | next day, open to close | 133 | 0.231 | -0.221 | 0.683 | 0.317 | 51.880 | 0.031 |
| New York closed | in at the close, out at the next | 153 | 0.006 | -0.110 | 0.122 | 0.922 | 57.516 | -0.394 |
| New York closed | next day, open to close | 153 | 0.044 | -0.063 | 0.151 | 0.420 | 56.209 | -0.156 |
| quiet, 2000 to 2012 | in at the close, out at the next | 144 | -0.007 | -0.145 | 0.132 | 0.926 | 55.556 | -0.407 |
| quiet, 2000 to 2012 | next day, open to close | 144 | 0.176 | -0.249 | 0.601 | 0.417 | 50.694 | -0.024 |
| quiet, 2013 to June 2024 | in at the close, out at the next | 137 | 0.091 | -0.001 | 0.182 | 0.053 | 57.664 | -0.309 |
| quiet, 2013 to June 2024 | next day, open to close | 137 | 0.090 | 0.005 | 0.174 | 0.037 | 56.934 | -0.110 |
| all other days | in at the close, out at the next | 5977 | 0.022 | 0.001 | 0.042 | 0.039 | 52.016 | -0.378 |
| all other days | next day, open to close | 5977 | -0.031 | -0.057 | -0.005 | 0.021 | 49.690 | -0.231 |

## All days by how much was really traded

Money traded in all firms against the middle of the 60 sessions before.

| days | way | n | mean_pct | ci_low_pct | ci_high_pct | p_value | wins_pct | after_costs_pct |
|---|---|---|---|---|---|---|---|---|
| quietest fifth | in at the close, out at the next | 1240 | 0.055 | 0.013 | 0.096 | 0.010 | 53.468 | -0.345 |
| quietest fifth | next day, open to close | 1240 | 0.025 | -0.063 | 0.112 | 0.583 | 51.210 | -0.175 |
| second | in at the close, out at the next | 1240 | 0.034 | -0.008 | 0.075 | 0.116 | 53.468 | -0.366 |
| second | next day, open to close | 1240 | 0.008 | -0.031 | 0.046 | 0.693 | 53.226 | -0.192 |
| third | in at the close, out at the next | 1240 | -0.026 | -0.068 | 0.017 | 0.237 | 50.161 | -0.426 |
| third | next day, open to close | 1240 | -0.046 | -0.083 | -0.008 | 0.017 | 48.145 | -0.246 |
| fourth | in at the close, out at the next | 1240 | 0.007 | -0.038 | 0.053 | 0.749 | 50.242 | -0.393 |
| fourth | next day, open to close | 1240 | -0.045 | -0.085 | -0.004 | 0.032 | 46.774 | -0.245 |
| busiest fifth | in at the close, out at the next | 1239 | 0.053 | 0.004 | 0.103 | 0.034 | 54.237 | -0.347 |
| busiest fifth | next day, open to close | 1239 | -0.011 | -0.058 | 0.036 | 0.653 | 50.525 | -0.211 |

## The 11 quiet days of 2026

Not seen before for this idea.

| days | way | n | mean_pct | ci_low_pct | ci_high_pct | p_value | wins_pct | after_costs_pct |
|---|---|---|---|---|---|---|---|---|
| quiet days of 2026 | in at the close, out at the next | 11 | -0.121 | -0.576 | 0.335 | 0.603 | 45.455 | -0.521 |
| quiet days of 2026 | next day, open to close | 11 | -0.131 | -0.523 | 0.262 | 0.514 | 54.545 | -0.331 |
