# New shares before day 180 against other new shares on the same day

Follow-up look: `src/cac40_mood/trading/lockup_checks.py`. What a short makes more
than a short in other new shares on the same days, per three weeks, before costs.

| listings | share_days_in_window | more_than_others_pct | ci_low_pct | ci_high_pct | p_value |
|---|---|---|---|---|---|
| July 2000 to October 2018 | 2170 | 2.612 | 0.190 | 5.034 | 0.035 |
| November 2018 to 2024 | 2587 | 2.805 | 0.074 | 5.536 | 0.044 |
