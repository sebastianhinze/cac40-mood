# Can a model tell which half-day moves turn back?

Training years 2000 to 2016 only. Every year is predicted by a model that was fitted
on the other years. Rules: `src/cac40_mood/trading/half_days_model.py`.

## What the model learned

| part of the move | coefficient | p_value |
|---|---|---|
| gap | -0.129 | 0.000 |
| day | -0.019 | 0.373 |
| week | -0.014 | 0.357 |
| gap x busy | 0.000 | 0.989 |
| day x busy | -0.006 | 0.759 |

## Result per position after costs, in percent

| half-days | rule | dates | n | mean_pct | ci_low_pct | ci_high_pct | p_value |
|---|---|---|---|---|---|---|---|
| all exchanges | simple rule | 211 | 4522 | -0.064 | -0.135 | 0.008 | 0.081 |
| all exchanges | model | 172 | 1285 | -0.072 | -0.266 | 0.121 | 0.463 |
| first five cities | simple rule | 123 | 1720 | 0.108 | 0.001 | 0.215 | 0.048 |
| first five cities | model | 91 | 366 | 0.309 | -0.056 | 0.673 | 0.097 |
| the other seventeen | simple rule | 114 | 2802 | -0.169 | -0.267 | -0.071 | 0.001 |
| the other seventeen | model | 102 | 919 | -0.224 | -0.448 | -0.001 | 0.049 |
