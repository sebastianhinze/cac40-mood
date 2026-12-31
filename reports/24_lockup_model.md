# Which new shares fall the most before their insiders may sell?

Rules: `src/cac40_mood/trading/lockup_model.py`, committed before the first fit.
Simulated, in percent per dollar traded, before the borrowing fee.

## What the model learned from 147 listings of 2000 to 2018

| input | adds_pct | p_value |
|---|---|---|
| const | 2.277 | 0.014 |
| since_listing | -1.403 | 0.165 |
| month | 0.453 | 0.655 |
| swing | 2.769 | 0.003 |
| dollars | -0.485 | 0.604 |

## How well it sorted 181 listings of November 2018 to 2024

| group | n | mean_pct | ci_low_pct | ci_high_pct | p_value | median_pct | wins_pct | worst_pct | rose_50_pct | fee_that_eats_it_pct | gap_pct | gap_p_value |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| upper half (model expects more) | 90 | 6.324 | 2.833 | 9.815 | 0.000 | 6.354 | 71.111 | -45.180 | 4.444 | 101.224 | 0.989 | 0.658 |
| lower half | 91 | 5.335 | 2.214 | 8.456 | 0.001 | 7.623 | 65.934 | -36.429 | 1.099 | 84.040 | nan | nan |

## The same four inputs, fitted on the later listings (only to compare the signs)

| input | adds_pct | p_value |
|---|---|---|
| const | 5.628 | 0.000 |
| since_listing | 0.490 | 0.672 |
| month | 2.495 | 0.031 |
| swing | 1.796 | 0.085 |
| dollars | -0.003 | 0.998 |
