# TabArena downstream timing

The frozen long-table policy from 15471 reduced loss by 4.21% across
816 corrupted cases. This misses 5%. On seed zero its pooled warm p95
was **5.215 s vs 4.030 s native**, or **1.294×** (paired dataset
bootstrap 95% interval 1.036–2.897×). This passes the pooled 3×
target. [Ten of 34 tables exceeded 3× individually](panel_times.csv).
The maximum ratio was 3.735× on students_dropout_and_academic_success.
The slowest policy p95 was 14.44 s on customer_satisfaction_in_airline.

| Table | Native p95 | Policy p95 | Ratio |
| --- | ---: | ---: | ---: |
| HIVA | 4.16 s | 7.10 s | 1.71× |
| KDD | 5.29 s | 7.70 s | 1.46× |

Each of four single-H100 Studio runs at f89e675 covers two shifts
on all 34 datasets. Jobs 15591, 15593, 15595 and 15597 correspond to
panel_warm0 through panel_warm3 in the [ledger](receipts.tsv).
The [runner](panel_warm.py) alternates arm order, shares a per-table
model cache and times routing, preprocessing, fit, prediction, scoring
and GPU synchronization. Data loading, mask generation and the first
call are excluded. The 272 pairs reproduced the frozen losses on the
same device model, splits and masks. Each arm contributes 5,440 warm
samples. We pool these samples before computing p95 and resample
whole tables 10,000 times for the interval.

These times cover downstream prediction with missing inputs. They
exclude full cell reconstruction. Later block, voting and batch
adjustments need separate measurements. With the verified Studio
outputs in experiments/runs, regenerate the table from the repo root.

```bash
python -m experiments.imputation.panel_report --export
```
