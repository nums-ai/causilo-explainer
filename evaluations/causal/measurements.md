# Causilo 1.5 causal direction measurements

The frozen Causilo regressor uses one ensemble member. Synthetic tests use independent context and query samples. These are pairwise direction experiments. No graph-level claim follows.

All quality columns are percentages. Accuracy forces a direction with half credit for ties. AUDRC averages accuracy over retained fractions. Top half retains the most confident half. Coverage uses the method's fixed decision rule. Risk is the error rate among decisions. Wrong / all divides incorrect decisions by all eligible cases. Swap requires a reversed sign and unchanged abstention after refitting. Intervals resample mechanism and seed together, keeping shifts paired. Secondary analyses are exploratory.

## Studio timings

|Job|Device|Elapsed s|Calls|First s|Warm p50 ms|Warm p95 ms|CUDA elapsed s|Peak GiB|Failed %|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|A-full-128|NVIDIA H100 80GB HBM3|201.8|2800|9.98|62.1|64.0|185.1|1.17|0.0|
|A-full-512|NVIDIA H100 80GB HBM3|299.7|2800|10.07|63.2|66.0|188.0|1.20|0.0|
|B-full-128|NVIDIA H100 80GB HBM3|615.3|9800|10.31|60.4|62.0|603.8|1.17|0.0|
|B-full-512|NVIDIA H100 80GB HBM3|817.8|12600|10.02|62.0|68.0|805.9|1.20|0.0|
|MSS-v2-full-128|cpu|30.7|—|—|—|—|—|—|—|
|MSS-v2-full-512|cpu|1758.1|—|—|—|—|—|—|—|
|CONF-support|NVIDIA H100 80GB HBM3|363.9|4000|9.70|59.6|62.4|249.9|1.17|0.0|
|CONF-replication|NVIDIA H100 80GB HBM3|1855.8|24000|10.22|60.0|67.8|1504.3|1.17|0.0|
|HYBRID-validation|NVIDIA H100 80GB HBM3|1206.5|13600|9.57|60.0|63.3|834.7|1.17|0.0|
|EXT-all|NVIDIA H100 80GB HBM3|593.5|5798|10.18|62.8|66.2|387.2|2.44|0.0|

Elapsed time includes Python setup and all method variants within the runner. CUDA event intervals can include idle time. A includes both input orders, all bootstraps and permutation tests. B shares curves between M3 and M4. The matched comparison below uses separate per-pair timers.

### J1 throughput · H100

|Rows|Output|Mode|Warm p50 ms|Warm p95 ms|Tables/s|Max abs difference|
|---:|---|---|---:|---:|---:|---:|
|128|Mean|Sequential|239.0|242.8|16.72|0.0|
|128|Mean|Batched|239.9|241.6|16.70|0.0|
|128|Quantiles|Sequential|241.4|242.9|16.63|0.0|
|128|Quantiles|Batched|237.7|248.9|16.61|0.0|
|512|Mean|Sequential|237.1|238.2|16.85|0.0|
|512|Mean|Batched|237.8|238.8|16.83|0.0|
|512|Quantiles|Sequential|237.7|239.1|16.80|0.0|
|512|Quantiles|Batched|238.3|239.5|16.77|0.0|

Each measured pass covers four tables. The first cold pass took 10.25 seconds. Five warm passes per setting support a throughput check only.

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

## B · n = 512 · cause shifts

|Method|Valid|Accuracy|AUDRC|Top half|Coverage|Risk|Wrong / all|Swap|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3 | 150 | 72.7|79.4|69.3|74.7|26.8|20.0|— |
| M4 | 150 | 82.0|87.7|84.0|42.7|15.6|6.7|— |
| MSS-FisherZ-hard | 150 | 65.3|82.1|80.7|33.3|4.0|1.3|— |
| MSS-FisherZ-soft | 150 | 63.3|77.2|74.7|100.0|36.7|36.7|— |
| MSS-KCI-hard | 150 | 82.3|95.1|98.0|67.3|2.0|1.3|— |
| MSS-KCI-soft | 150 | 88.0|97.1|98.7|100.0|12.0|12.0|— |

* M4 vs MSS-KCI-soft -6.0 pp (95% CI -14.7 to +4.0, 50 SCMs)
* M4 vs M3 +9.3 pp (95% CI +4.0 to +15.3, 50 SCMs)
* M3 vs MSS-KCI-soft -15.3 pp (95% CI -24.7 to -5.3, 50 SCMs)

### Shift sensitivity

|Shift|M3 accuracy|M4 accuracy|KCI soft accuracy|M3 coverage|M4 coverage|KCI soft coverage|
|---|---:|---:|---:|---:|---:|---:|
|mean|98.0|100.0|90.0|84.0|66.0|100.0|
|variance|52.0|68.0|86.0|66.0|40.0|100.0|
|distribution|68.0|78.0|88.0|74.0|22.0|100.0|
|none|54.0|46.0|44.0|20.0|12.0|100.0|
|noise|88.0|84.0|94.0|86.0|60.0|100.0|
|function|26.0|0.0|100.0|96.0|98.0|100.0|
|both|52.0|42.0|50.0|98.0|100.0|0.0|

No shift is a negative control. Function and noise shifts violate conditional invariance. Joint shifts also violate sparsity.

### Support and ablations

|Method|Valid|Accuracy|AUDRC|Top half|Coverage|Risk|Wrong / all|Swap|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3-agreement | 150 | 72.7|79.4|69.3|46.0|7.2|3.3|— |
| M3-common | 150 | 90.0|96.8|97.3|66.0|5.1|3.3|— |
| M3-outside | 97 | 59.8|61.2|53.1|96.9|39.4|38.1|— |
| M3-relative | 150 | 69.3|62.0|64.0|98.0|29.3|28.7|— |
| M4-agreement | 150 | 82.0|87.7|84.0|30.0|2.2|0.7|— |
| M4-common | 150 | 88.7|93.9|89.3|35.3|3.8|1.3|— |
| M4-outside | 97 | 66.0|64.6|63.3|85.6|32.5|27.8|— |
| M4-relative | 150 | 73.3|74.9|76.0|92.7|25.2|23.3|— |
| recovery | 150 | 78.7|89.3|91.9|81.3|14.8|12.0|— |

Common and outside use the intersection of observed context input ranges and its complement. Empty strata are omitted. Agreement requires both target environments to give the same direction beyond the threshold. Relative divides excess by own-environment loss. Recovery compares sustained recovery counts.

## Independent confirmation · n = 128 · seeds 10–29

### cause

|Method|Valid|Accuracy|AUDRC|Top half|Coverage|Risk|Wrong / all|Swap|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3-all | 300 | 74.0|79.8|74.0|81.0|24.3|19.7|— |
| M3-directional | 300 | 87.0|94.6|94.0|70.3|9.5|6.7|— |
| M3-shared | 300 | 79.7|88.8|85.3|66.0|15.2|10.0|— |
| MSS-KCI-soft | 300 | 83.0|93.2|94.0|100.0|17.0|17.0|— |

* M3-directional vs MSS-KCI-soft +4.0 pp (95% CI -1.7 to +10.0, 100 SCMs)
* M3-shared vs MSS-KCI-soft -3.3 pp (95% CI -9.7 to +3.3, 100 SCMs)
* M3-all vs MSS-KCI-soft -9.0 pp (95% CI -15.3 to -2.3, 100 SCMs)

### none

|Method|Valid|Accuracy|AUDRC|Top half|Coverage|Risk|Wrong / all|Swap|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3-all | 100 | 52.0|53.4|52.0|45.0|46.7|21.0|— |
| M3-directional | 100 | 49.0|49.9|46.0|46.0|50.0|23.0|— |
| M3-shared | 100 | 49.0|55.7|46.0|40.0|50.0|20.0|— |
| MSS-KCI-soft | 100 | 53.0|59.2|66.0|100.0|47.0|47.0|— |

### function

|Method|Valid|Accuracy|AUDRC|Top half|Coverage|Risk|Wrong / all|Swap|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3-all | 100 | 27.0|26.8|22.0|97.0|73.2|71.0|— |
| M3-directional | 100 | 10.0|2.9|2.0|93.0|92.5|86.0|— |
| M3-shared | 100 | 18.0|6.2|2.0|94.0|83.0|78.0|— |
| MSS-KCI-soft | 100 | 100.0|100.0|100.0|100.0|0.0|0.0|— |

## Independent replication · seeds 200–299

|Method|Valid|Accuracy|AUDRC|Top half|Coverage|Risk|Wrong / all|Swap|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3-all | 1500 | 71.0|77.4|70.3|79.9|27.9|22.3|— |
| M3-directional | 1500 | 84.4|92.3|89.9|71.4|13.1|9.3|— |
| M3-shared | 1500 | 78.4|86.7|82.4|61.9|18.6|11.5|— |
| M3-half | 1500 | 76.7|87.3|83.2|71.5|18.3|13.1|— |
| MSS-KCI-soft | 1500 | 84.1|93.1|93.7|100.0|15.9|15.9|— |

* M3-directional vs MSS-KCI-soft +0.3 pp (95% CI -2.3 to +2.9, 500 SCMs)
* M3-half vs MSS-KCI-soft -7.4 pp (95% CI -10.2 to -4.6, 500 SCMs)
* M3-shared vs MSS-KCI-soft -5.7 pp (95% CI -8.5 to -2.9, 500 SCMs)
* M3-all vs MSS-KCI-soft -13.1 pp (95% CI -16.0 to -10.3, 500 SCMs)

M3-half uses 64 context and 64 test rows per environment. Its reference uses 128 of each. The directional mask uses each regression's input range. The shared mask uses the same query rows in both directions.

## Cross-fitted environment information · seeds 300–399

|Method|Valid|Accuracy|AUDRC|Top half|Coverage|Risk|Wrong / all|Swap|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3-directional | 1500 | 84.9|93.2|92.8|73.7|11.4|8.4|— |
| G8 | 1500 | 84.5|95.2|96.8|78.2|9.0|7.1|— |
| M3-G8 | 1500 | 88.1|96.4|97.3|87.0|8.7|7.6|— |
| MSS-KCI-soft | 1500 | 81.2|91.2|92.3|100.0|18.8|18.8|— |
| MSS-KCI-hard | 1500 | 74.1|89.8|97.0|51.3|3.0|1.5|— |
| MSS-FisherZ-soft | 1500 | 63.9|76.9|72.8|100.0|36.1|36.1|— |
| MSS-FisherZ-hard | 1500 | 62.8|78.5|75.5|29.1|6.2|1.8|— |

* M3-G8 vs MSS-KCI-soft +6.9 pp (95% CI +3.9 to +9.9, 500 SCMs)
* M3-G8 vs M3-directional +3.2 pp (95% CI +1.5 to +5.0, 500 SCMs)
* M3-G8 vs G8 +3.5 pp (95% CI +1.9 to +5.2, 500 SCMs)

|Shift|M3|G8|M3-G8|KCI soft|M3-G8 coverage|M3-G8 risk|
|---|---:|---:|---:|---:|---:|---:|
|mean|96.2|94.4|96.2|88.6|95.8|2.7|
|variance|81.4|73.4|81.0|75.0|83.8|15.3|
|distribution|77.0|85.8|87.0|80.0|81.4|9.1|
|none|54.0|58.0|53.0|40.0|60.0|41.7|
|function|9.0|1.0|2.0|100.0|100.0|98.0|

G8 is the difference in two-fold environment prediction gains. The combined rule adds G8 to directional M3. No-shift and function diagnostics use seeds 300–319 only. Each group includes the same information for all methods.

## External in-sample evaluation

|Group|Pairs|Accuracy|AUDRC|
|---|---:|---:|---:|
|Tuebingen|99|80.0|76.2|
|SIM|100|75.0|86.7|
|SIMc|100|82.0|93.9|
|SIMln|100|79.0|93.0|
|SIMG|100|75.0|90.3|
|AN|100|100.0|100.0|
|ANs|100|100.0|100.0|
|LS|100|100.0|100.0|
|LSs|100|99.0|100.0|
|MNU|100|99.0|100.0|
|ANs-med|200|99.0|100.0|
|ANs-str|200|99.5|100.0|
|ANs-ext|100|100.0|100.0|
|LSs-med|200|99.5|100.0|
|LSs-str|200|93.0|99.2|
|LSs-ext|100|93.0|99.2|
|Cha|300|75.3|75.7|
|Multi|300|87.3|96.3|
|Net|300|86.0|97.2|
|Macro|2899|90.6|95.1|

Bandwidth fallback affected 1 pair. The fallback uses an evenly spaced subsample when the first 100 values are constant.

## Default comparison · 1 vs 8 · 2899 pairs

|Model|Accuracy %|AUDRC %|Top half %|Total s|First pair s|Warm p50 s|Warm p95 s|
|---|---:|---:|---:|---:|---:|---:|---:|
|Causilo 1.5|90.61|95.14|96.35|492.17|5.86|0.149|0.173|
|TabPFN-3|89.71|94.58|95.47|4422.91|2.36|1.458|1.729|

Causilo minus TabPFN-3 accuracy +0.90 pp (95% interval -0.34 to +2.74). Speed ratio 8.99× (95% interval 7.64 to 9.83). Intervals resample paired benchmark groups 5,000 times.

This job records configured ensemble sizes only. Both providers use the same GPU within this job. Timings include fit, prediction and blocked HSIC in both directions. They exclude provisioning.

Each Causilo pair score exactly matched the independent run 14498. Each row below shows Causilo then TabPFN-3. The weighted top half rounds up.

|Group|Accuracy %|AUDRC %|Top half %|Seconds|
|---|---:|---:|---:|---:|
|Tuebingen|79.96 / 79.64|76.18 / 81.46|82.04 / 83.94|58.79 / 210.00|
|SIM|75.00 / 77.00|86.73 / 86.47|90.00 / 88.00|14.90 / 149.11|
|SIMc|82.00 / 80.00|93.86 / 93.33|96.00 / 96.00|14.71 / 146.79|
|SIMln|79.00 / 64.00|93.05 / 81.45|96.00 / 82.00|14.80 / 146.73|
|SIMG|75.00 / 75.00|90.30 / 91.84|94.00 / 94.00|14.80 / 146.97|
|AN|100.00 / 100.00|100.00 / 100.00|100.00 / 100.00|14.88 / 147.11|
|ANs|100.00 / 100.00|100.00 / 100.00|100.00 / 100.00|14.89 / 146.99|
|LS|100.00 / 100.00|100.00 / 100.00|100.00 / 100.00|14.94 / 147.35|
|LSs|99.00 / 99.00|99.98 / 99.98|100.00 / 100.00|14.84 / 147.86|
|MNU|99.00 / 100.00|99.98 / 100.00|100.00 / 100.00|14.96 / 148.03|
|ANs-med|99.00 / 98.50|99.99 / 99.92|100.00 / 100.00|29.74 / 293.45|
|ANs-str|99.50 / 98.50|99.99 / 99.96|100.00 / 100.00|29.92 / 294.23|
|ANs-ext|100.00 / 99.00|100.00 / 99.99|100.00 / 100.00|14.91 / 147.42|
|LSs-med|99.50 / 98.00|99.99 / 99.91|100.00 / 100.00|29.48 / 289.51|
|LSs-str|93.00 / 96.50|99.20 / 99.28|100.00 / 100.00|29.45 / 289.65|
|LSs-ext|93.00 / 94.00|99.22 / 98.19|100.00 / 100.00|14.61 / 145.46|
|Cha|75.33 / 74.00|75.66 / 73.40|76.00 / 74.67|50.99 / 476.39|
|Multi|87.33 / 86.33|96.35 / 95.06|96.67 / 96.00|50.75 / 476.12|
|Net|86.00 / 85.00|97.19 / 96.74|100.00 / 99.33|49.81 / 473.75|

## Stratified control · 1 vs 1 · 190 pairs

|Model|Accuracy %|AUDRC %|Top half %|Total s|First pair s|Warm p50 s|Warm p95 s|
|---|---:|---:|---:|---:|---:|---:|---:|
|Causilo 1.5|89.06|93.75|94.78|46.55|5.94|0.145|0.274|
|TabPFN-3|88.89|94.99|95.01|177.59|1.71|0.845|1.066|

Causilo minus TabPFN-3 accuracy +0.17 pp (95% interval -1.77 to +2.11). Speed ratio 3.81× (95% interval 2.49 to 5.80). Intervals resample paired benchmark groups 5,000 times.

Each fitted ensemble had one member. The control uses ten pairs per group selected by a frozen hash. The interval describes group composition and includes cold-start variability across sampled groups.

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
|MSS-v2-full-512|14493|df10b05e7f81498aae1ab597687b2776|1e84dee90ea3|
|CONF-support|14499|da6c67cd975447e28817ca154f248a74|063486b092a8|
|CONF-replication|14510|46020419d71b49b8afb06b553b1a6cdb|9e17fe595422|
|HYBRID-validation|14523|28def05ddac2407792c429de682fb3e5|4939ea1962d8|
|EXT-all|14498|c36bcb08903d41ea9a6ddeacc65f1fb8|9aa8b69c9cbc|
|MATCH-all|14506|c169d7832db941638bf82aae12aff04d|ac40ec05c51f|
|SINGLE-control|14511|a6b2305c1cd3465a8a2e84f61e2868cf|9e17fe595422|
