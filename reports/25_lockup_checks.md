# Do new shares fall before day 180, or did all new shares fall at that time?

Follow-up looks: `src/cac40_mood/trading/lockup_checks.py`. Shorts, before costs.

## Against other new shares on the same days, per three weeks

| listings | share_days_in_window | more_than_others_pct | ci_low_pct | ci_high_pct | p_value |
|---|---|---|---|---|---|
| July 2000 to October 2018 | 2170 | 2.612 | 0.190 | 5.034 | 0.035 |
| November 2018 to 2024 | 2587 | 2.805 | 0.074 | 5.536 | 0.044 |

## Against the same trade at other ages

| listings | trades | trades_at_other_ages | short_at_other_ages_pct | more_in_window_pct | ci_low_pct | ci_high_pct | p_value |
|---|---|---|---|---|---|---|---|
| July 2000 to October 2018 | 147 | 1981 | -0.678 | 2.955 | 1.093 | 4.816 | 0.002 |
| November 2018 to 2024 | 181 | 2047 | 0.710 | 5.117 | 3.113 | 7.120 | 0.000 |

![A three-week short by age of the share](figures/25_lockup_by_age.png)
