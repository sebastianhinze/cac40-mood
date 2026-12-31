# Must the half-day trade start at the first price of the morning?

Follow-up look with hourly prices, half-days of 2025 and 2026 in four cities, in
percent per euro traded, before costs: `src/cac40_mood/trading/half_days_hours.py`.

| starts | n | mean_pct | ci_low_pct | ci_high_pct | p_value | wins_pct |
|---|---|---|---|---|---|---|
| at the opening | 20 | 0.172 | -0.114 | 0.459 | 0.238 | 50.000 |
| 1 h later | 20 | 0.017 | -0.176 | 0.210 | 0.861 | 35.000 |
| 2 h later | 20 | 0.073 | -0.101 | 0.248 | 0.410 | 45.000 |
| 3 h later | 20 | 0.106 | -0.037 | 0.250 | 0.146 | 55.000 |
| 4 h later | 20 | 0.135 | 0.006 | 0.265 | 0.040 | 70.000 |
