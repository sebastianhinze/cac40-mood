# Hype short: is it better to hold for two or four weeks?

A follow-up after the final test, so this is a hint and not a proof. The question
was chosen after seeing the numbers. Rules: `src/cac40_mood/trading/hype_longer.py`.
Simulated. Positive = the short made money. Ranges treat a month as one unit.

| cases | hold | trades | mean_pct | ci_low_pct | ci_high_pct | median_pct | wins_pct | worst_pct | mean_after_costs_pct | break_even_fee_pct_a_year |
|---|---|---|---|---|---|---|---|---|---|---|
| picks, 2019 to 2022 | 10 | 250 | 1.940 | -2.634 | 6.514 | 9.016 | 64.000 | -239.093 | -0.544 | 36.287 |
| not picked, 2019 to 2022 | 10 | 500 | -1.637 | -5.105 | 1.831 | 1.096 | 54.000 | -409.463 | -4.121 | -53.848 |
| picks, 2019 to 2022 | 20 | 250 | 2.594 | -3.449 | 8.637 | 13.227 | 64.800 | -251.419 | -1.874 | 26.383 |
| not picked, 2019 to 2022 | 20 | 500 | -2.011 | -6.880 | 2.859 | 2.806 | 55.800 | -275.661 | -6.479 | -31.636 |
| picks, 2023 and 2024 | 10 | 168 | 8.198 | 2.972 | 13.424 | 8.536 | 63.095 | -84.918 | 5.714 | 193.984 |
| not picked, 2023 and 2024 | 10 | 337 | -2.441 | -7.414 | 2.533 | 1.919 | 54.599 | -522.677 | -4.925 | -74.111 |
| picks, 2023 and 2024 | 20 | 168 | 9.783 | -4.380 | 23.947 | 13.880 | 64.881 | -252.406 | 5.315 | 116.971 |
| not picked, 2023 and 2024 | 20 | 337 | -2.762 | -9.860 | 4.337 | 2.922 | 56.677 | -334.601 | -7.230 | -41.096 |
| picks, 2025 and 2026 | 10 | 405 | 7.034 | 1.265 | 12.802 | 14.791 | 68.889 | -532.082 | 4.550 | 164.649 |
| not picked, 2025 and 2026 | 10 | 655 | 3.424 | 0.249 | 6.598 | 4.925 | 60.305 | -397.340 | 0.939 | 73.673 |
| picks, 2025 and 2026 | 20 | 405 | 10.872 | 4.500 | 17.244 | 20.876 | 71.358 | -698.650 | 6.404 | 130.686 |
| not picked, 2025 and 2026 | 20 | 655 | 0.077 | -8.986 | 9.140 | 7.143 | 63.053 | -2374.982 | -4.391 | -5.330 |

## Do the picks do better than the other cases?

| period | hold | difference_points | ci_low | ci_high | p_value |
|---|---|---|---|---|---|
| 2019 to 2022 | 10 | 3.577 | -2.829 | 9.982 | 0.274 |
| 2019 to 2022 | 20 | 4.605 | -1.505 | 10.714 | 0.140 |
| 2023 and 2024 | 10 | 10.639 | 6.038 | 15.239 | 0.000 |
| 2023 and 2024 | 20 | 12.545 | 3.060 | 22.030 | 0.010 |
| 2025 and 2026 | 10 | 3.610 | -1.496 | 8.716 | 0.166 |
| 2025 and 2026 | 20 | 10.795 | 0.887 | 20.703 | 0.033 |

## A closer look at the picks, 20 sessions

| cases | hold | trades | mean_pct | ci_low_pct | ci_high_pct | median_pct | wins_pct | worst_pct | mean_after_costs_pct | break_even_fee_pct_a_year |
|---|---|---|---|---|---|---|---|---|---|---|
| picks, 2019 to 2022, out if it doubles | 20 | 250 | -0.006 | -5.472 | 5.461 | 12.321 | 63.600 | -119.316 | -4.474 | -6.375 |
| picks, 2019 to 2022, without the 5 best | 20 | 245 | 1.077 | -5.094 | 7.247 | 12.446 | 64.082 | -251.419 | -3.392 | 7.265 |
| picks, 2023 and 2024, out if it doubles | 20 | 168 | 1.488 | -8.271 | 11.246 | 10.693 | 60.119 | -103.935 | -2.980 | 12.448 |
| picks, 2023 and 2024, without the 5 best | 20 | 163 | 7.503 | -6.818 | 21.824 | 12.854 | 63.804 | -252.406 | 3.035 | 88.235 |
| picks, 2025 and 2026, out if it doubles | 20 | 405 | 3.022 | -3.885 | 9.929 | 18.359 | 66.420 | -504.126 | -1.446 | 31.777 |
| picks, 2025 and 2026, without the 5 best | 20 | 400 | 9.895 | 3.341 | 16.450 | 20.631 | 71.000 | -698.650 | 5.427 | 118.378 |

Picks that at least doubled at some moment within the 20 sessions: 2019 to 2022: 10%, 2023 and 2024: 14%, 2025 and 2026: 15%.

## What a put at the entry price would have paid after 20 sessions

In percent of the share price. A put that costs more than that loses on average.

| cases | trades | put_pays_pct | ci_low_pct | ci_high_pct | pays_nothing_pct |
|---|---|---|---|---|---|
| picks, 2019 to 2022 | 250 | 16.455 | 13.299 | 19.611 | 38.000 |
| not picked, 2019 to 2022 | 500 | 9.991 | 7.586 | 12.396 | 47.400 |
| picks, 2023 and 2024 | 168 | 21.801 | 17.631 | 25.972 | 36.310 |
| not picked, 2023 and 2024 | 337 | 9.907 | 7.199 | 12.614 | 45.104 |
| picks, 2025 and 2026 | 405 | 25.015 | 21.606 | 28.424 | 29.383 |
| not picked, 2025 and 2026 | 655 | 14.057 | 11.463 | 16.650 | 38.168 |
