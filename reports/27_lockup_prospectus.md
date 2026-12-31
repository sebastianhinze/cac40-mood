# Does the fall before day 180 follow what the prospectus says?

Follow-up look on the known years: `src/cac40_mood/trading/lockup_prospectus.py`.
328 trades of 2000 to 2024. What a short makes, before costs and fees.

| question | yes | no | short_yes_pct | short_no_pct | difference_pct | ci_low_pct | ci_high_pct | p_value | holm_p_value |
|---|---|---|---|---|---|---|---|---|---|
| names 180 days | 307 | 21 | 3.829 | 10.183 | -5.626 | -14.454 | 3.201 | 0.212 | 0.754 |
| insiders may sell some earlier | 89 | 239 | 3.852 | 4.379 | -2.227 | -5.547 | 1.093 | 0.189 | 0.754 |
| venture funds named | 200 | 128 | 4.803 | 3.349 | 0.988 | -1.901 | 3.876 | 0.503 | 1.000 |
| many shares locked in | 146 | 147 | 4.780 | 4.173 | 0.617 | -2.577 | 3.811 | 0.705 | 1.000 |
