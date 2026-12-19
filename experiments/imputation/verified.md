# Verified H100 development results

Job 14505, commit 0873c77, request ecc5034e3b5343bea0b0011391f90dae,
Studio node-04. Fetch the complete studio.log and check SHA-256
`e93c92a9175e986ada4b96d508328eaa36303e8042248f3cd021552eb57043ba`
against the Studio manifest. All 180 records matched the independent CPU
baseline by dataset, seed, rate, table hash and mask hash. Each method
completed 90/90 conditions. Accuracy covers the seven mixed tables.

| Members | MCAR | NRMSE | Accuracy | Mean seconds |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 10% | 0.53018 | 65.80% | 2.445 |
| 1 | 30% | 0.63817 | 63.04% | 1.998 |
| 1 | 50% | 0.73704 | 58.84% | 1.937 |
| 8 | 10% | 0.52773 | 65.86% | 2.630 |
| 8 | 30% | 0.63611 | 63.29% | 2.623 |
| 8 | 50% | 0.73614 | 58.98% | 2.540 |

The eight-member model met the numeric 10% target and mean latency target
(2.598 s, one member 2.127 s). Its NRMSE missed by 0.00611 at 30% and
0.00614 at 50%. Categorical accuracy missed by 1.14, 1.71 and 2.02
percentage points. One-member 10% NRMSE exceeded 0.530 before rounding.
Mean times include fitting, inference, observed-cell checks and scoring.
The two methods were interleaved in a single process on the same GPU, one
member first. Cold starts are order-dependent. Process startup, downloads
and mask generation are excluded. No warm p95 gate is evaluated here.

Next compare conditional means from discrete classes for low-cardinality
numeric targets and rescale class probabilities using training frequencies.
These are development ablations on the same masks. Evaluate any selected
method separately for timing.
