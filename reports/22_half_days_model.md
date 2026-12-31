# Can a model tell which half-day moves turn back?

Training years 2000 to 2016 only. Every year is predicted by a model that was fitted
on the other years. Rules: `src/cac40_mood/trading/half_days_model.py`.

## What the model learned

| part of the move | coefficient | p_value |
|---|---|---|
| gap | -0.095 | 0.000 |
| day | -0.029 | 0.154 |
| week | -0.013 | 0.370 |
| gap x busy | 0.010 | 0.636 |
| day x busy | -0.016 | 0.364 |

## Result per position after costs, in percent

| half-days | rule | dates | n | mean_pct | ci_low_pct | ci_high_pct | p_value |
|---|---|---|---|---|---|---|---|
| all exchanges | simple rule | 211 | 4442 | -0.078 | -0.148 | -0.008 | 0.030 |
| all exchanges | model | 155 | 830 | -0.176 | -0.409 | 0.057 | 0.140 |
| first five cities | simple rule | 123 | 1680 | 0.110 | 0.001 | 0.220 | 0.048 |
| first five cities | model | 75 | 240 | 0.266 | -0.150 | 0.682 | 0.210 |
| the other seventeen | simple rule | 114 | 2762 | -0.192 | -0.286 | -0.099 | 0.000 |
| the other seventeen | model | 97 | 590 | -0.355 | -0.615 | -0.095 | 0.007 |
