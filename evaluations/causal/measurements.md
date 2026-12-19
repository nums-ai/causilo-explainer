# Causilo 1.5 causal direction measurements

The frozen regressor uses one ensemble member. Synthetic tests use independent context and query samples. These are pairwise direction experiments. No graph-level claim follows.

All quality columns are percentages. Accuracy forces a direction with half credit for ties. AUDRC averages accuracy over retained fractions. Top half retains the most confident half. Coverage uses the method's fixed decision rule. Risk is the error rate among decisions. Wrong / all divides incorrect decisions by all eligible cases. Swap requires a reversed sign and unchanged abstention after refitting. Intervals resample mechanism and seed together, keeping shifts paired. Secondary analyses are exploratory.

## Studio timings

|Job|Device|Elapsed s|Calls|First s|Warm p50 ms|Warm p95 ms|CUDA elapsed s|Peak GiB|Failed %|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|A-full-128|NVIDIA H100 80GB HBM3|201.8|2800|9.98|62.1|64.0|185.1|1.17|0.0|
|A-full-512|NVIDIA H100 80GB HBM3|299.7|2800|10.07|63.2|66.0|188.0|1.20|0.0|
|B-full-128|NVIDIA H100 80GB HBM3|615.3|9800|10.31|60.4|62.0|603.8|1.17|0.0|
|B-full-512|NVIDIA H100 80GB HBM3|817.8|12600|10.02|62.0|68.0|805.9|1.20|0.0|
|MSS-v2-full-128|cpu|30.7|—|—|—|—|—|—|—|

Elapsed time includes Python setup, testing and all method variants within the runner. CUDA event intervals can include idle time. A includes both input orders, all bootstraps and permutation tests. B shares curves between M3 and M4. Timings do not establish a speed ratio against Loscar.

## A · n = 128

|Method|Valid|Accuracy|AUDRC|Top half|Coverage|Risk|Wrong / all|Swap|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 90 | 65.6|81.0|80.0|45.6|12.2|5.6|100.0 |
| M1 | 90 | 73.3|85.0|82.2|46.7|19.0|8.9|100.0 |
| M2 | 90 | 71.1|82.2|77.8|81.1|27.4|22.2|100.0 |
| M2-gated | 90 | 71.1|82.2|77.8|42.2|15.8|6.7|100.0 |

* M1 vs M0 +7.8 pp (95% CI -2.2 to +17.8, 90 SCMs)
* M2 vs M1 -2.2 pp (95% CI -8.9 to +4.4, 90 SCMs)

### Correct forced decisions per 10 seeds

|Mechanism|M0|M1|M2|
|---|---:|---:|---:|
|cubic|7|9|7|
|exponential|8|4|5|
|heteroscedastic|1|6|6|
|linear_nongaussian|7|7|7|
|mlp|9|7|7|
|multiplicative|5|9|8|
|post_nonlinear|2|4|4|
|quadratic|10|10|10|
|sine|10|10|10|

Linear Gaussian control decision rates are M0 30.0%, M1 30.0%, M2 80.0%, M2-gated 30.0%.

## A · n = 512

|Method|Valid|Accuracy|AUDRC|Top half|Coverage|Risk|Wrong / all|Swap|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 90 | 63.3|79.8|75.6|55.6|16.0|8.9|100.0 |
| M1 | 90 | 74.4|92.2|97.8|48.9|15.9|7.8|100.0 |
| M2 | 90 | 75.6|91.3|95.6|88.9|22.5|20.0|100.0 |
| M2-gated | 90 | 75.6|91.3|95.6|47.8|16.3|7.8|100.0 |

* M1 vs M0 +11.1 pp (95% CI +1.1 to +21.1, 90 SCMs)
* M2 vs M1 +1.1 pp (95% CI -2.2 to +4.4, 90 SCMs)

### Correct forced decisions per 10 seeds

|Mechanism|M0|M1|M2|
|---|---:|---:|---:|
|cubic|10|9|9|
|exponential|10|7|7|
|heteroscedastic|0|10|10|
|linear_nongaussian|6|6|6|
|mlp|10|9|9|
|multiplicative|1|4|4|
|post_nonlinear|0|2|3|
|quadratic|10|10|10|
|sine|10|10|10|

Linear Gaussian control decision rates are M0 20.0%, M1 30.0%, M2 90.0%, M2-gated 30.0%.

## B · n = 128 · cause shifts

|Method|Valid|Accuracy|AUDRC|Top half|Coverage|Risk|Wrong / all|Swap|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3 | 150 | 66.7|72.4|66.7|78.7|36.4|28.7|— |
| M4 | 150 | 68.0|74.7|65.3|58.0|34.5|20.0|— |
| MSS-FisherZ-hard | 150 | 63.7|79.4|77.3|31.3|6.4|2.0|— |
| MSS-FisherZ-soft | 150 | 63.3|77.4|74.7|100.0|36.7|36.7|— |
| MSS-KCI-hard | 150 | 72.3|86.6|92.4|52.7|7.6|4.0|— |
| MSS-KCI-soft | 150 | 82.0|92.6|92.0|100.0|18.0|18.0|— |

* M4 vs MSS-KCI-soft -14.0 pp (95% CI -22.7 to -5.3, 50 SCMs)
* M4 vs M3 +1.3 pp (95% CI -4.7 to +8.0, 50 SCMs)
* M3 vs MSS-KCI-soft -15.3 pp (95% CI -24.7 to -6.0, 50 SCMs)

### Shift sensitivity

|Shift|M3 accuracy|M4 accuracy|KCI soft accuracy|M3 coverage|M4 coverage|KCI soft coverage|
|---|---:|---:|---:|---:|---:|---:|
|mean|92.0|94.0|84.0|86.0|68.0|100.0|
|variance|52.0|50.0|82.0|82.0|58.0|100.0|
|distribution|56.0|60.0|80.0|68.0|48.0|100.0|
|none|46.0|38.0|58.0|46.0|38.0|100.0|
|noise|80.0|70.0|48.0|90.0|82.0|100.0|
|function|30.0|2.0|98.0|96.0|98.0|100.0|
|both|44.0|34.0|40.0|98.0|92.0|8.0|

No shift is a negative control. Function and noise shifts violate conditional invariance. Joint shifts also violate sparsity.

### Support and ablations

|Method|Valid|Accuracy|AUDRC|Top half|Coverage|Risk|Wrong / all|Swap|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3-agreement | 150 | 66.7|72.4|66.7|44.0|15.2|6.7|— |
| M3-common | 150 | 85.3|91.7|89.3|66.7|12.0|8.0|— |
| M3-outside | 114 | 44.7|48.1|43.9|96.5|54.5|52.6|— |
| M3-relative | 150 | 66.0|55.7|60.0|96.7|34.5|33.3|— |
| M4-agreement | 150 | 68.0|74.7|65.3|35.3|13.2|4.7|— |
| M4-common | 150 | 80.0|87.9|85.3|49.3|13.5|6.7|— |
| M4-outside | 114 | 43.9|45.8|42.1|90.4|57.3|51.8|— |
| M4-relative | 150 | 62.7|59.5|68.0|92.0|35.5|32.7|— |
| recovery | 150 | 67.0|74.7|72.4|83.3|29.6|24.7|— |

Common and outside use the intersection of observed context input ranges and its complement. Empty strata are omitted. Agreement requires both target environments to give the same direction beyond the threshold. Relative divides excess by own-environment loss. Recovery compares sustained recovery counts.

## Request ledger

|Task|Studio ID|Request ID|Revision|
|---|---|---|---|
|J0-v3|14480|f5c4078e9cf94143b059147b37943e41|8b7490bca985|
|J1-v2|14478|fbd328b60f814ac59e34fa6de6cc9946|00ab7492b4c1|
|A-v2|14475|e8b3649bae3a4df497e9f339ec3da014|00ab7492b4c1|
|B-v2|14477|60f3917f7f2249e5a87f3f60afb5ffc6|00ab7492b4c1|
|A-full-128|14486|266931f204b54c398ab2879e05d729d8|2d33e01b8c48|
|A-full-512|14490|a0776fed063d4f3eabf77f3d4d8b8db4|2d33e01b8c48|
|B-full-128|14488|2c2e9a7c6de0478fa2dfbcb50b705664|2d33e01b8c48|
|B-full-512|14491|decf2fe266074cc0beb89e916d11e900|2d33e01b8c48|
|MSS-v2-full-128|14492|66c8d8aa490843bc964fbcfbeba1e3b9|1e84dee90ea3|
