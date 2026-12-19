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

## MissBench pilot

Job 14504, commit ca3d41a, request f01790543dae430f82cf4bebfc2ecc40,
H100 node-04. The log SHA-256 was
`973e9ba70f101c898b8f2607572d6cfbc58976fc462efcf26acb97d06b42879e`.
All 224 records matched table and mask hashes from the CPU reconstruction.
Each method covered 8 × 4 conditions at p=0.4. Elapsed allocation was
25 min 29 s (0.425 GPU hours). Timings include first fits and validation.

| Method | NRMSE | Mean seconds |
| --- | ---: | ---: |
| Median | 1.23600 | 0.005 |
| MICE | 1.09336 | 0.089 |
| MissForest | 1.16286 | 5.291 |
| TabSil | 1.10590 | 2.159 |
| Chained | 0.95110 | 18.141 |
| Chained with estimator reuse | 0.95110 | 2.400 |
| Observed only | 0.94168 | 17.166 |

Observed minus chained mean NRMSE was −0.00943, with paired dataset
bootstrap 95% interval [−0.04934, 0.03457] over 10,000 resamples. Reuse
matched all 32 chained scores exactly. The full 42-table baseline gate
still needs both numeric comparators and all 11 patterns. At the measured
rate, 430 remaining MissForest, MICE and TabSil triples would need about
0.90 GPU hours assuming equal per-condition costs. Larger widths may
increase this. The warm comparison runs 20 additional repetitions per
condition after initial measurement with shared estimators across tables.
