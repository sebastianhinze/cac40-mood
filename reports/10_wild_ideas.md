# Wild ideas: one quick number each

Rules: `src/cac40_mood/trading/wild_ideas.py`, committed before the first run. A
filter for what to look at next, not evidence of profit. `mean_pct` is the average
trade in percent before costs (positive: the idea pointed the right way), `net_pct`
the same after costs.

| idea | n | mean_pct | ci_low_pct | ci_high_pct | p_value | wins_pct | net_pct | bh_p_value |
|---|---|---|---|---|---|---|---|---|
| December dustbin | 23 | -0.225 | -2.619 | 2.170 | 0.854 | 30.435 | -0.825 | 0.854 |
| Turn of the month | 293 | 0.206 | -0.093 | 0.504 | 0.178 | 56.314 | 0.186 | 0.445 |
| Thin ice (24 and 31 December) | 26 | 0.609 | 0.348 | 0.869 | 0.000 | 92.308 | 0.209 | 0.000 |
| Full moon | 303 | 0.107 | -0.314 | 0.528 | 0.619 | 52.145 | 0.067 | 0.798 |
| Football hangover | 15 | 0.453 | -0.171 | 1.076 | 0.155 | 46.667 | 0.433 | 0.445 |
| Luxury before Chinese New Year | 24 | 2.106 | -0.002 | 4.215 | 0.050 | 66.667 | 1.506 | 0.377 |
| Magnet Friday | 997 | 0.022 | -0.056 | 0.101 | 0.575 | 51.354 | -0.178 | 0.798 |
| Dior against LVMH | 45 | 0.078 | -0.306 | 0.461 | 0.692 | 51.111 | -0.322 | 0.798 |
| Gap without news | 265 | 0.194 | -0.155 | 0.543 | 0.276 | 56.981 | -0.006 | 0.591 |
| Happy against grumpy firms | 271 | 0.035 | -0.118 | 0.189 | 0.652 | 50.554 | -0.365 | 0.798 |
| Boasting titles | 91 | 0.156 | -0.352 | 0.663 | 0.549 | 50.549 | -0.044 | 0.798 |
| Friday-night dump | 222 | 0.066 | -0.374 | 0.506 | 0.769 | 54.505 | -0.134 | 0.824 |
| Late homework | 324 | -0.325 | -0.690 | 0.040 | 0.081 | 45.679 | -0.725 | 0.407 |
| First hour, last half hour | 248 | -0.015 | -0.037 | 0.006 | 0.168 | 45.565 | -0.035 | 0.445 |
| Ripple to the siblings | 154 | 0.031 | -0.113 | 0.174 | 0.674 | 51.299 | -0.169 | 0.798 |

## Extra looks, added after seeing the table above

| look | n | mean_pct | ci_low_pct | ci_high_pct | p_value | wins_pct |
|---|---|---|---|---|---|---|
| Thin ice: 24 December | 14 | 0.745 | 0.376 | 1.113 | 0.000 | 92.857 |
| Thin ice: 31 December | 12 | 0.449 | 0.089 | 0.810 | 0.015 | 91.667 |
| Thin ice: every other day | 6232 | 0.020 | 0.000 | 0.040 | 0.050 | 52.054 |
| Thin ice: enter at the next open, leave at its close | 26 | 0.511 | 0.267 | 0.754 | 0.000 | 80.769 |
| Same day trade after every other day | 6232 | -0.026 | -0.053 | 0.001 | 0.063 | 49.743 |
| Luxury: any 15 sessions | 417 | 0.225 | -0.152 | 0.601 | 0.242 | 49.880 |

## Election thermometer

Rank correlation between the shares' moves on 24 April 2017 (relief) and
10 June 2024 (shock): -0.39. A stable France-risk ranking would
be near -1.

| firm_id | relief_2017 | shock_2024 |
|---|---|---|
| GLE | 5.633 | -5.819 |
| FGR | 3.454 | -3.845 |
| DG | 2.820 | -3.735 |
| BNP | 3.286 | -3.124 |
| EN | 0.313 | -2.000 |
| ACA | 6.631 | -1.949 |
| ENGI | 0.776 | -1.563 |
| RMS | -3.400 | -1.180 |
| CS | 2.303 | -0.925 |
| MC | -0.460 | -0.487 |
| HO | -1.817 | -0.243 |
| CA | -1.468 | -0.180 |
| VIE | -0.700 | -0.108 |
| RI | -2.969 | 0.037 |
| ERF | -1.752 | 0.180 |
| AI | 0.498 | 0.383 |
| ORA | 0.802 | 0.424 |
| BN | -1.817 | 0.504 |
| CAP | 0.024 | 0.510 |
| ENX | 1.861 | 0.519 |
| DSY | -2.215 | 0.641 |
| SAN | -1.219 | 0.693 |
| LR | -0.543 | 0.886 |
| PUB | -1.707 | 0.960 |
| OR | -1.603 | 1.022 |
| SGO | 2.481 | 1.044 |
| BVI | -2.460 | 1.141 |
| EL | 0.204 | 1.158 |
| STMPA | -0.897 | 1.239 |
| AC | -0.169 | 1.303 |
| SAF | -1.368 | 1.493 |
| KER | -0.755 | 1.591 |
| TTE | -1.336 | 2.053 |
| SU | 0.869 | 2.166 |
| RNO | -1.048 | 2.457 |
| ML | -2.249 | 2.753 |
