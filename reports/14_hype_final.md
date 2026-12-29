# Final test of the hype short, 2025 and 2026

Rules: `src/cac40_mood/trading/hype_final.py`, committed before any price from 2025
on was loaded. Simulated. Positive = the short made money.
Price-and-volume model, fitted on 1255 cases of 2019 to 2024. Final cases: 1060.
Dropped for a price of zero: 2. Dropped for a split that Yahoo did not adjust: none.

## PROMISING

Average pick after costs: +0.19% (-5.03 to +5.42), 405 trades.

## Details

| cases | trades | mean_pct | ci_low_pct | ci_high_pct | median_pct | wins_pct | worst_pct | mean_after_costs_pct |
|---|---|---|---|---|---|---|---|---|
| picks | 405 | 1.686 | -3.536 | 6.908 | 8.872 | 66.667 | -348.107 | 0.194 |
| not picked | 655 | 2.053 | -0.221 | 4.326 | 3.090 | 58.626 | -212.980 | 0.560 |
| all cases | 1060 | 1.912 | -0.696 | 4.521 | 5.185 | 61.698 | -348.107 | 0.420 |

Share of (faller, non-faller) pairs ranked correctly: 54%. A coin gets 50%.

Picks with other holding periods and with a stop at a 25% loss:

| trade | trades | mean_pct | ci_low_pct | ci_high_pct | median_pct | wins_pct | worst_pct | mean_after_costs_pct |
|---|---|---|---|---|---|---|---|---|
| hold 1 | 405 | -0.355 | -4.198 | 3.487 | 1.546 | 55.802 | -672.283 | -1.054 |
| hold 5 | 405 | 1.686 | -3.536 | 6.908 | 8.872 | 66.667 | -348.107 | 0.194 |
| hold 10 | 405 | 7.034 | 1.202 | 12.865 | 14.791 | 68.889 | -532.082 | 4.550 |
| hold 20 | 405 | 10.872 | 4.697 | 17.047 | 20.876 | 71.358 | -698.650 | 6.404 |
| hold 5, stop at 25% loss | 405 | 1.395 | -1.598 | 4.388 | 1.615 | 53.086 | -78.661 | -0.097 |
| hold 5, only 2025 | 209 | 0.616 | -6.132 | 7.365 | 7.314 | 65.550 | -319.359 | -0.876 |
| hold 5, only 2026 | 196 | 2.826 | -5.416 | 11.069 | 9.292 | 67.857 | -348.107 | 1.334 |
| hold 5, without its 5 best trades | 400 | 0.680 | -4.606 | 5.966 | 8.619 | 66.250 | -348.107 | -0.812 |
