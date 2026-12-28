# How late is the official feed?

Random sample of 150 of the 497 non-administrative documents that our firms
published since 2026-08-30 (French and English versions count separately).
Delay = upload time of the PDF on the server that the API links to, minus publication
time, in minutes.

| published | documents | delay_min_p10 | delay_min_median | delay_min_p90 | share_there_by_next_opening |
|---|---|---|---|---|---|
| after the close or weekend | 61 | 75.433 | 106.533 | 126.250 | 0.951 |
| before the open | 69 | 89.513 | 120.450 | 180.923 | 0.000 |
| during trading | 20 | 88.293 | 133.267 | 180.698 | 1.000 |
| all | 150 | 75.580 | 120.325 | 180.488 | 0.520 |

100% of the uploads happened in the first 10 minutes of an hour: the feed is filled in batches.

Measured 2026-12-28 16:40 UTC.
