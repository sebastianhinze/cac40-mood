# Wording: French against English, and this year against last year

Rules: `src/cac40_mood/trading/wording.py`, written before the first run (the commit
came right after it). Simulated, train and validation only (to June 2024). Buy the
best fifth, short the worst fifth,
from the open of the session after the filing. Positive = the idea was right.

Firm-sessions with a usable French and English pair: 3484. With last year's counterpart: 670. With both: 598.

## Three main numbers

| idea | sessions | n | mean_pct | ci_low_pct | ci_high_pct | p_value | wins_pct | net_pct | holm_p |
|---|---|---|---|---|---|---|---|---|---|
| 1 translator's slip | 5 | 1428 | -0.150 | -0.290 | -0.010 | 0.036 | 47.689 | -0.550 | 0.109 |
| 2 what they stopped saying | 60 | 245 | 0.074 | -1.149 | 1.297 | 0.906 | 47.755 | -0.326 | 0.906 |
| 3 mix | 20 | 215 | -0.824 | -1.826 | 0.178 | 0.107 | 46.977 | -1.224 | 0.214 |

## Details (exploratory)

| idea | sessions | part | n | mean_pct | ci_low_pct | ci_high_pct | p_value | wins_pct | net_pct |
|---|---|---|---|---|---|---|---|---|---|
| 1 translator's slip | 5 | train | 984 | -0.125 | -0.297 | 0.047 | 0.155 | 48.272 | -0.525 |
| 1 translator's slip | 5 | validation | 444 | -0.205 | -0.446 | 0.035 | 0.094 | 46.396 | -0.605 |
| 1 translator's slip | 5 | only the short side | 682 | -0.124 | -0.370 | 0.121 | 0.320 | 48.240 | -0.524 |
| 1 translator's slip | 20 | train | 984 | -0.250 | -0.629 | 0.128 | 0.195 | 47.967 | -0.650 |
| 1 translator's slip | 20 | validation | 426 | -0.012 | -0.530 | 0.507 | 0.965 | 48.826 | -0.412 |
| 1 translator's slip | 20 | only the short side | 673 | -0.096 | -0.619 | 0.426 | 0.718 | 49.629 | -0.496 |
| 1 translator's slip | 60 | train | 984 | -0.632 | -1.293 | 0.028 | 0.061 | 47.663 | -1.032 |
| 1 translator's slip | 60 | validation | 365 | -0.169 | -1.365 | 1.026 | 0.782 | 51.507 | -0.569 |
| 1 translator's slip | 60 | only the short side | 648 | -0.367 | -1.539 | 0.804 | 0.539 | 50.000 | -0.767 |
| 2 what they stopped saying | 5 | train | 166 | 0.014 | -0.422 | 0.450 | 0.949 | 44.578 | -0.386 |
| 2 what they stopped saying | 5 | validation | 98 | 0.084 | -0.366 | 0.534 | 0.714 | 50.000 | -0.316 |
| 2 what they stopped saying | 5 | only the short side | 110 | 0.020 | -0.528 | 0.568 | 0.943 | 43.636 | -0.380 |
| 2 what they stopped saying | 20 | train | 166 | -0.195 | -1.177 | 0.786 | 0.696 | 45.181 | -0.595 |
| 2 what they stopped saying | 20 | validation | 96 | 0.071 | -0.716 | 0.858 | 0.859 | 47.917 | -0.329 |
| 2 what they stopped saying | 20 | only the short side | 110 | 0.022 | -1.396 | 1.440 | 0.976 | 41.818 | -0.378 |
| 2 what they stopped saying | 60 | train | 166 | 0.306 | -0.981 | 1.592 | 0.641 | 47.590 | -0.094 |
| 2 what they stopped saying | 60 | validation | 79 | -0.413 | -3.358 | 2.533 | 0.784 | 48.101 | -0.813 |
| 2 what they stopped saying | 60 | only the short side | 107 | 0.649 | -1.984 | 3.282 | 0.629 | 51.402 | 0.249 |
| 3 mix | 5 | train | 149 | 0.128 | -0.414 | 0.669 | 0.644 | 51.007 | -0.272 |
| 3 mix | 5 | validation | 66 | -0.483 | -1.022 | 0.055 | 0.078 | 39.394 | -0.883 |
| 3 mix | 5 | only the short side | 116 | 0.222 | -0.266 | 0.711 | 0.372 | 48.276 | -0.178 |
| 3 mix | 20 | train | 149 | -0.912 | -2.206 | 0.382 | 0.167 | 46.980 | -1.312 |
| 3 mix | 20 | validation | 66 | -0.625 | -2.113 | 0.863 | 0.410 | 46.970 | -1.025 |
| 3 mix | 20 | only the short side | 116 | -0.226 | -1.402 | 0.950 | 0.707 | 47.414 | -0.626 |
| 3 mix | 60 | train | 149 | -0.807 | -2.238 | 0.624 | 0.269 | 48.993 | -1.207 |
| 3 mix | 60 | validation | 57 | 0.274 | -3.076 | 3.625 | 0.872 | 52.632 | -0.126 |
| 3 mix | 60 | only the short side | 110 | -0.259 | -1.530 | 1.012 | 0.689 | 51.818 | -0.659 |
