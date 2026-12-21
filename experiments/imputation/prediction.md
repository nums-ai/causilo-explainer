# New predictor experiments

Use `python -m experiments.imputation.latent_report` for the shared
latent model and append `residual` for the second pair. Both use
the same verified table or split hashes, masks and H100 model as
the prior references. Each downstream screen uses 192 corrupted
pilot conditions. Neither revisits the 26-task holdout. Query labels
are only passed to the scorer. Reconstruction sees predictors alone.

## Latent class posterior

Fit six mixtures in parallel to observed training values. Use up to
64 components per initialization, 36 EM iterations, quantile bins
for continuous predictors and frequency-capped categorical levels.
Missing cells contribute zero log evidence. Posterior component
means and class frequencies give simultaneous imputations. For
downstream prediction, include the response during training only.
The direct path caps fitting at 8192 sampled rows and 128 predictors.

Job 14878 (aa99d77) ran 90/90 OpenML conditions. Mean 2.196 s includes
all three scores and the two-member Causilo pass. The mixed tables
supply seven accuracy means at each MCAR rate.

| Latent weight | NRMSE at 10 / 30 / 50% | Accuracy in percent |
| --- | --- | --- |
| 20% | .54079 / .64297 / .73921 | 65.73 / 63.14 / 58.81 |
| 50% | .58733 / .67508 / .75886 | 64.94 / 62.46 / 58.15 |
| 100% | .70316 / .76865 / .82394 | 60.92 / 59.10 / 55.53 |

Job 14876 scored all 192 downstream cases. The latent stage averaged
.026 s. Used alone it increased loss by 22.90%. At 5% weight its
gain over native was 2.98%, with 21/192 harms over 1%. At 20%
weight the gain fell to 1.51%. The original router gained 3.16%.
The hindsight oracle across these predictions and native reached
3.57%. Do not promote.

Studio log SHA-256 for jobs 14878 and 14876 respectively

* `ba736745d68f9c1142ed3910692e1393b676c80d1181a832028181c546e4ebe0`
* `7b427ef0bb16b5e11016cce6412160108aac71eb553b364ebf13b29d44b2533a`

## Residual prediction

Job 14903 (575b50f) used leave-one-out ridge predictions from
non-target features as additional features and learned the remaining
numerical errors. Exact diagonal subtraction excludes the row's own
response with a fixed design. On 90/90 conditions mean time was
2.414 s. NRMSE rose to .61231/.72918/.85021. Accuracy fell to
61.92/58.35/54.09%. Reject.

Job 14897 used a bounded 30% training holdout with additional
mask thinning for the local error model. It fit a residual correction
on up to 768 held-out examples using predictions from a separate
training subset of up to 1536 rows. The correction stage averaged
.087 s. At quarter strength the gain was 3.01% with 26/192 harms
over 1%. Full correction increased loss by .13%, and the negative
quarter control gained 2.59%. Original to MCAR30 improved from
6.67% to 7.44% at quarter strength. The matched shifts deteriorated.
Even retrospective selection among tested strengths and native
gained 3.70%. Reject. Across both jobs the largest relative drift
in the recomputed router loss was below 1.1e-7.

Studio log SHA-256 for jobs 14903 and 14897 respectively

* `f4690d06cee40d732ae93950c02cded8ecfe404085971ce4454517b35a8cdb3b`
* `817fa7a7caf45d0c699867f46ea2b218da373952b7ecd58303d7428be712f733`

## Binary likelihood refinement and mixed retrieval

14905 failed Studio controller verification without a downloadable
log. The empty attempt is retained. 14925 (0f8e8a0) ran both wide
development conditions. All variants preserve observed query cells.
Adding flags for missing neighbours and two interaction terms to a
sparse diagonal-free binary model gave HIVA F1 .96183. Three rounds
of confidence-weighted updates on missing cells gave .96808 in
10.95 model seconds. KDD used a broader 800-query regression pass
and deeper categorical trees. NRMSE .52859 and F1 .59425 in 46.88 s
including scoring both missed the accuracy screens.

14931 (00d387f) matched the same masks, device and splits and
reproduced .96808. Take the gradient of the visible-cell log
likelihood with respect to missing probabilities. Add one quarter
of the clipped gradient to the missing logits, then average over
the three checkpoints. HIVA F1 reached .97154 vs observed-only
.98103, a .949 point gap at MCAR10 seed zero. The full gradient
fell to .96339. The sweep took 11.08 model seconds, 24.26 s with
all three scores and .66 GB peak CUDA allocation. This is a selected
development result. KDD reciprocal matching hurt macro-F1 (.43656),
and fitting 1280 context rows for 416 queries gave NRMSE .52328
in 51.69 s. Reject both mixed changes.

Studio log SHA-256 for 14925 and 14931 respectively

* `6a67ab3820f719678be6a7ef2ff6e4f56c8d25aa980362ca671452a77d806b09`
* `5231d3c785b9aa576fefc6f74e1b2542699c3960f2182770074ebc35c6fbc0a3`

For the frozen follow-up pass `reverse=True` to `bounded.reconstruct`.
When a repeated block is detected from query masks, keep the earlier
projection. Test only the nine non-block conditions, including one
reproduction, and reuse the three identical projected block decisions.
The mixed path remains unchanged.

14938 at 4d8172a repeated MCAR10 seed zero exactly at .971538 and
15.82 s with scoring. The other eight non-block conditions improved
from .93252 to .94884 mean F1. All nine runs returned complete
predictions, preserved visible cells, took at most 16.32 s including
scoring and used at most 655,726,080 allocated CUDA bytes.
Studio log SHA-256
`075ab4d6d418a52099d86fd153cc53bf542eba3adff5047bb7941f54bdcbb804`.

| HIVA, three seeds | Frozen 14739 | Updated |
| --- | ---: | ---: |
| MCAR10 | .96205 | .97044 |
| MCAR30 | .92720 | .94666 |
| MAR30 | .91778 | .93700 |
| Block30, reused 14764 | .72050 | .93583 |

Run `python -m experiments.imputation.reverse_report` for the
split, mask and device joins. All twelve scores improved on 14739.
These are development data. The observed-only reference exists on
one of these masks, so the one-point F1 gate can be checked only
there. The prior 408-case report remains frozen.

## Mixed prediction on KDD

The original sparse correction covers 128 of 172 scored numeric
targets. Use a CPU worker for categories and denser numeric columns
while four GPU batches predict the sparse targets. Each sparse fit
uses up to 1,024 contexts, 48 other predictors and 512 query cells.
All three methods see only masked predictors. The target column is
excluded from each feature set.

* 14978 (6a615f7) added binned likelihood ratios, prior adjustment
  and shallow boosted classification trees. F1 rose from .62398
  to .65144 on the development mask. Shrinking numeric deviations
  from the median by 20% raised NRMSE from .52321 to .56787.
  Expanding by 12% also hurt (.53357). Time including three scores
  was 55.22 s.
* 14991 (4f8ca26) used 38 trees and up to 24,576 rows for the
  category correction. It combined the initial numeric predictions
  equally with boosted regression on columns with over 20% training
  coverage (42 trees and up to 18,000 rows). The run updated 13
  nominal and 42 numeric columns alongside 65,536 sparse predictions.
  It used 1.81 GB peak CUDA allocation and took 50.66 s for prediction
  and 51.19 s including scoring. Visible cells were unchanged.

On MCAR10 seed zero, 14991 scored .51083 NRMSE and .66206 F1.
The matched observed-only baseline took 13,286 s and scored .50269
and .66574. Both differences (+1.62% and −.37 points) pass the
development limits (+2% and −1 point). No chained KDD result exists.

Studio log SHA-256 for jobs 14978 and 14991 respectively

* `4eb8bfd6d5a3ec645a58df5d9a5ea0f000eb93bab50e8b1b1481604cf36c9624`
* `184df5a53e28329211b3e43e977336ea0e3b5481c5ab3289ab7356eb5e9d5ae3`

## Integrating downstream predictions over training donors

14970 (cdfa3d1) formed four views using the first, third, seventh
and fifteenth closest training rows. Compare ranks or nominal
matches on shared observations and penalize unavailable predictors.
Use at most 2,048 donors, 64 predictors and 2,048 incomplete
queries, with one extra Causilo prediction over the stacked views.
Donor search never sees responses.

Run `python -m experiments.imputation.latent_report donor`.
All 192 pilot masks matched, with maximum relative router drift
1.1e-7. Donors alone increased loss 4.80%. Blending at 15% gained
3.25% vs native (dataset bootstrap CI 1.45–5.18%, 12 harms over
1%, none over 5%, seven dataset wins out of eight). The router
gained 3.16% and a half blend 1.84%. Even retrospective selection
reached only 3.67%. The first warm p95 across 64 seed-zero cases
was .366 s vs .098 s (3.73×), above the time limit. No expansion.

Studio log SHA-256
`0ce8c07864555260a2319b60a9be61af440fa6e653d896aa9ba409b471a080b7`.

## Frozen mixed replay

15016 (24c931a) completed all 12 KDD conditions, preserving every
visible value. MCAR10 seed zero reproduced .510830 and .662063 in
52.02 s with scoring. Model time was at most 51.42 s, wall time at
most 80.26 s per child and CUDA peak 1.884 GB. The sparse path used
127 targets twice and 128 otherwise. The CPU path boosted 2–19
nominal and 38–42 numeric targets. No soft or hard time limit was
exceeded. All F1 scores improved. Excluding the development condition,
mean NRMSE increased from .82306 to .87183 while F1 rose from .51310
to .53819. The block regression accounts for the numerical loss.

| Three KDD seeds | 14743 NRMSE | 15016 NRMSE | 14743 F1 | 15016 F1 |
| --- | ---: | ---: | ---: | ---: |
| MCAR10 | .49610 | .48201 | .62077 | .66225 |
| MCAR30 | .75816 | .74684 | .54499 | .56958 |
| MAR30 | 1.09452 | 1.08154 | .54583 | .57051 |
| Block30 | .84351 | 1.05659 | .37777 | .39171 |

Run `python -m experiments.imputation.updated` to rebuild
[24 matched rows](updated_results.csv). Combined with the previous
32 tasks, the update reached .65400 vs 1.05873 median NRMSE (347
pairs on 29 tasks) and .54340 vs .25132 mode F1 (401 pairs on 34
tasks). All 408 conditions paired. This replaces neither the original
frozen evaluation nor the missing slow references.

Studio log SHA-256
`3f17e498b32a09312784f903dd20c6964f6214c1c2cd7aee81b132253b4c840b`.

## Mask-augmented boosting downstream

15032 (1054fd1) used 96 depth-five boosted trees and up to 8192
training rows. Append rows changed by resampling query masks and
thinning for the existing training gaps. Exclude the query values
from context construction. Run `python -m experiments.imputation.latent_report bag`
for all 192 matched pilot cases. The added stage averaged .0484 s.
First warm p95 for the whole sweep was .300 s on 64 cases.

At 15% mixture weight the gain was 2.82% (95% CI 1.18–4.47%),
with 27 harms over 1%, one over 5% and seven dataset wins out of
eight. At one third it gained only 1.50%. The supervised peer alone
raised loss 11.90%. The hindsight oracle including native and the
router gained 3.54%. Original to MCAR30 improved from 6.67 to 7.23%
at 15% weight, but every matched shift deteriorated. Reject.

Studio log SHA-256
`84c099eef34a721afc3fbd3f817ef7821c62d31b3104540707d28302d5ba2f6a`.

## Weighted repetition on OpenML-10

15037 (a8ee034) aggregated donors agreeing on at least two visible
features. Weight by the inverse frequency of the matching values,
cap each contribution at five log units and penalize mismatches
and the number of candidate donors. A missing target contributes
no vote to its own match. This quadratic computation is restricted
to at most 2048 rows and 64 columns. The four-member baseline and
three corrections together averaged 2.500 s per condition. All 90
table and mask pairs matched and observed entries were preserved.
Run `python -m experiments.imputation.latent_report repeated`.

| Candidate | NRMSE 10 / 30 / 50% | Accuracy in percent |
| --- | --- | --- |
| Four members | .52874 / .63603 / .73603 | 65.87 / 63.33 / 58.94 |
| Exact | .54429 / .64419 / .73843 | 65.84 / 63.54 / 59.24 |
| Tolerant | .55330 / .64560 / .73867 | 65.83 / 63.54 / 59.24 |
| Strong prior against reuse | .53494 / .63882 / .73634 | 65.87 / 63.48 / 59.05 |

All variants increased numeric error. The small categorical gains
at the two higher mask rates are insufficient. Reject.

Studio log SHA-256
`c34caa42e5553ca856f3429a969f08499e7cb9e4d6116c03b1193e8e0099daac`.

## Guard against shared training gaps

15048 (5be9333) reran only three affected KDD conditions. For
columns with training missingness strictly between 10% and 80%,
count identical missing masks. If at least three columns share a
mask, bypass the dense regression correction. Retain category
boosting and sparse prediction. This is a development change made
after observing the regressions. No scenario ID, test value or
label is used for the decision.

The largest groups on the affected training sets contained 21, 18
and 22 columns. The other nine training masks had no repeated
columns in this range. Use `python -m experiments.imputation.updated --guard`
for the [replay](guarded_results.csv), reusing unchanged predictions
from 15016, 14938 and 14764. Times for reused conditions exclude
the new training-mask check. No extra slow reference was run.

| Block seed | NRMSE before | After | F1 unchanged | Seconds with scoring |
| --- | ---: | ---: | ---: | ---: |
| 0 | .82881 | .71480 | .45052 | 41.97 |
| 1 | 1.05512 | .81374 | .34012 | 32.68 |
| 2 | 1.28585 | 1.00198 | .38448 | 34.26 |

Mean block error returned to .84351. Over the 11 KDD conditions
excluding the first development mask, NRMSE was .81372 vs .82306
on 14743, and F1 .53819 vs .51310. All 24 wide results preserved
observations. Across the 408 paired conditions, NRMSE on 29 tasks
was .65217 vs 1.05873 (difference CI −.47931 to −.33320). F1 on
34 tasks was .54340 vs .25132 (difference CI .22902 to .36115).
Comparator is training median or mode. Intervals resample datasets.

Studio log SHA-256
`419f26453d161cf88e54bd04d0ac19590e9a3cb7e69aebea39f300f952ad9a1e`.

## Subgroup prediction and retrospective selection

Jobs 15057 and 15055 (ba9f4bb) split well-supported training classes
along a power-iteration direction on observed predictor ranks and
modal indicators. Marginalize subgroup probabilities back to the
original labels. For continuous targets, predict up to 16 quantile
bins and average within-bin training means by predicted probability.
For the reconstruction peer only, use exact classes for numeric
targets with at most ten distinct values. Each reconstruction
context excludes the target input. Downstream projection uses
training and query missingness alone. Run
`python -m experiments.imputation.latent_report subgroup`.

* OpenML 90/90, 5.229 s on average across the combined sweep.
  Mixing at 20% yielded .52985/.63710/.73648 and
  65.75/63.15/58.87%. Equal weights yielded .53590/.63985/.73833
  and 65.42/63.14/58.82%. Using the peer alone yielded
  .55555/.65290/.74767 and 65.23/62.83/58.48%. Reject.
* Downstream 192/192. Mixing at 15% gained 3.19% (CI 1.49–5.03%),
  with 14 harms over 1%, none over 5% and seven dataset wins out of
  eight. Equal weights gained 2.59%, the peer alone .12%. First
  warm p95 across 64 cases was .950 s. Reject.

Studio log SHA-256 for 15057 and 15055 respectively

* `824e469cd9c7b69f1af042df5636d52874aa93e5871a99e3c5e0bafe627bbd28`
* `793d20757f08c1b9dbae68d208818749013b5cb6d33bd40dbec4ed5e693f3fc8`

Run `python -m experiments.imputation.headroom` for a diagnostic
with access to test scores. Choose independently for each metric.
These hindsight choices are unusable in deployment. They bound
selection among the listed predictions only. No runtime filter is
applied. Each column below uses all 34 recorded arms, including
repeated controls, per table and mask. Numeric coverage is 90,
categorical coverage 63. Selection by table also knows the mask rate.

| Selection | NRMSE 10 / 30 / 50% | Accuracy in percent |
| --- | --- | --- |
| Fixed per rate | .52773 / .63515 / .73534 | 65.98 / 63.59 / 59.24 |
| Per table and rate | .52595 / .63269 / .73302 | 66.27 / 63.76 / 59.38 |
| Per table, rate and seed | .52368 / .63198 / .73252 | 66.65 / 64.05 / 59.50 |

On the eight downstream pilot tasks, retrospective selection over
native, router and 15 arms from the five paired predictor screens
reached 4.1625% gain. The highest fixed gain was 3.2538%. On the
three matched shifts even retrospective selection gained only
.42–.66%. These diagnostics motivate new within-case predictions.

## RQ2 fixed comparator coverage for the 14722 router

Run `python -m experiments.imputation.fixed_report`. Join the corrected
eight pilot tasks and 17 regular tasks on dataset, seed, shift, split,
mask and H100 device. The first 116 pilot conditions logged the device
once at process start. For the 464 affected scores, verify the device
line in the original log and match each original record before adding
its device. Verify all 625 native losses against the independent router
controls, then exclude the 25 uncorrupted controls. Reuse no scores
from cancelled jobs in the primary analysis.

| Scope | Paired | Gain vs best fixed | Wins | Harms >1% / >5% | Expanded regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verified complete tasks | 600 | 3.46% [1.93%, 5.31%] | 23/25 | 23 / 2 | 1.69% [.60%, 3.20%] |
| Including completed tasks from cancelled snapshots | 648 | 3.80% | 25/27 | 23 / 2 | 1.79% |
| Including incomplete tasks from those snapshots | 686 | 3.52% | 26/30 | 23 / 2 | 1.62% |

Use relative loss averaged within each dataset, then equal weight
per dataset. Native won the fixed comparison in all three scopes.
Relative losses on verified tasks were 1.144 for median/mode, 1.105
with indicators, 1.115 for PR12 and 1.065 for multiple imputation.
The signed regret against the five fixed methods was −2.15%. The
expanded oracle also considers augmented contexts, adaptive and the
router itself. Divide each loss difference by the per-case minimum.
No minimum was zero. Intervals resample datasets 10,000 times.

The last two rows are sensitivity analyses. Validate the snapshot
SHA-256 against the saved cancellation report. No completion manifest
is available for those jobs. Including these snapshots yields 816
native, 695 median, 695 indicator, 693 PR12 and 690 multiple scores.
Only 686 conditions have all methods together. No claim about the
best fixed method or regret on all 816 follows from these subsets.

## Observed conditional contrasts

15095 (238ae8c) added up to six differences between observed
predictor ranks or nominal indicators and their conditional ridge
estimates. Estimate covariance on jointly observed training rows,
stabilize the inverse with diagonal shrinkage, and retain columns
with at least 5% apparent variance reduction. Every prediction
excludes its target before computing the auxiliary inputs. Skip
this transformation above 48 predictors or 16,384 training rows.

All 90 OpenML conditions matched. The new model averaged 2.759 s
before scoring. The paired run including the four-member control
averaged 4.509 s. Repeated controls matched 14520. Across 648
numeric column scores and 405 categorical column scores, even
retrospective selection between both arms for each individual
column missed both higher-rate NRMSE and all accuracy goals.

| MCAR | NRMSE | Accuracy | Column oracle NRMSE | Column oracle accuracy |
| --- | ---: | ---: | ---: | ---: |
| 10% | .53561 | 65.60% | .52632 | 66.34% |
| 30% | .64339 | 62.94% | .63465 | 63.55% |
| 50% | .74239 | 58.47% | .73520 | 59.08% |

15090 failed before execution during Studio controller verification,
with no saved files. 15105 (9197fe7) recovered 192/192 downstream
conditions. The extra model increased loss by 6.06% over native.
Blending 20% gained 2.61% [1.14%, 4.03%], with 13 harms over
1%, one over 5% and 6/8 dataset wins. First warm p95 .341 s.
After the predictions, group query rows into complete, (0,25%],
(25%,50%] and over 50% missing. The extra model beat the router on
47.0%, 41.0%, 38.6% and 38.6% of classification rows and 47.1%,
43.1%, 40.7% and 44.3% of regression rows. Count every evaluation
of a row under a different mask separately. Choosing the lower
summed log loss or squared error per bucket with test outcomes
would gain only 3.52% overall. Reject.

Run `python -m experiments.imputation.contrast_report` and
`python -m experiments.imputation.latent_report contrast`.
Studio log SHA-256 for 15095 and 15105 respectively

* `f34bd894b380aa69a54d632ff50b6df172004c12d33e99d299f27de96e8209cb`
* `6ad337dd87558e42fe72b0b186da2e92c9f0afed0e2a387032f224c715f569d0`

## Calibrating repeated measurements

15107 (dbf3635) estimated the odds of pairwise predictor agreement
given equal versus distinct observed target values. Exclude each
target's own equality and inequality evidence. Split rows into two
halves and learn on donor pairs in one half. Calibrate vote strength
on observed targets in the other half. Swap roles and combine votes.
Limit this quadratic search to 2048 rows and 32 columns.

Run `python -m experiments.imputation.latent_report repetition`.
All 90 conditions matched. The four scores together averaged 2.480 s.
The strict variant improved MCAR50 NRMSE .00014 over the four-member
control, but worsened MCAR10 and MCAR30. Reject.

| Rule | NRMSE 10 / 30 / 50% | Accuracy in percent |
| --- | --- | --- |
| Strict | .52955 / .63658 / .73589 | 65.83 / 63.33 / 58.93 |
| Soft | .53517 / .63803 / .73668 | 65.80 / 63.28 / 58.91 |
| Pooled | .53239 / .63692 / .73625 | 65.80 / 63.28 / 58.91 |

Studio log SHA-256
`38b2d04b84b2a9dbe0ef037799079185b5c35a3688c0563468f4fb57ea7fb64c`.

## Probability mass on observed levels

15116 (eb7478a) used a Causilo regressor for 127 conditional
quantiles per query. Assign each quantile to the nearest training
level. Order nominal levels along the leading axis of shrunken
predictor centroids learned from observed training rows. An exploratory
rule for designs with less than 4% repeated pairs downweights occupied
pairs by a factor of .05. The screen requires at least 100 pairs,
three observations per group on average and 8% grid coverage.
This assumption can fail on naturally sparse tables. No row order or
table identity is used to detect repeated designs. Combine the
posterior with two-member discrete Causilo. Recheck the target
exclusion in `support.impute` before changing the coding.

All 90 cases paired. Run `python -m experiments.imputation.latent_report support`.
The joint sweep averaged 3.779 s. Even the equal blend, which gave
the best MCAR10 numeric result here, missed the other quality goals.

| Posterior weight | NRMSE 10 / 30 / 50% | Accuracy in percent |
| --- | --- | --- |
| 20% | .52801 / .63604 / .73571 | 65.82 / 63.25 / 58.92 |
| 50% | .52753 / .63623 / .73580 | 65.72 / 63.14 / 58.96 |
| 100% | .52855 / .63812 / .73696 | 65.69 / 62.94 / 58.65 |

Studio log SHA-256
`43a37fe56e7738f5e9d17bc7d901414a8b858435086d0cfecd191191e644b27a`.

## Covering influential missing predictors

15112 (85d54d3) ranked inputs with 16 shallow extra trees on up
to 4096 training rows. Discount importance by training availability.
Among the top eight, consider groups of one to three columns absent
together on at least 5% of query rows. Greedily maximize covered
importance by selecting at most two groups. Apply only to queries
missing the selected columns, with disjoint assignment to the stronger
group. The existing block decision remains unchanged. Above 128
features, retain the router. Only masks enter batch decisions.

Run `python -m experiments.imputation.latent_report cover`. All 192
conditions matched. Selected groups covered 55,706 query evaluations
across 147 cases. The 50% blend improved on the router in aggregate
on all four shifts where the router always predicted native. Across
the pilot it gained 3.661% [1.76%, 5.66%] over native. Gains at
25% and 100% were 3.49% and 3.56%. The router gained 3.155%.
Full projection won eight datasets but caused 11 harms over 1%.
The equal blend won seven with five harms and none over 5%.
The case oracle including native gained 3.984%. Four calls were
needed in 48 cases. First warm p95 over 64 seed-zero conditions was
.401 s vs .098 s native, or 4.09×. This screen missed both speed
and native gain goals.

15118 (3e2ce2c) changed only the 48 diffuse shift cases that
required four calls. Use one full native prediction and split
the query into two groups by missing signal. Omit the selected
missing columns only for the affected group. In each group, add
a mask-resampled training copy of half the changed training rows.
The 144 unchanged predictions are from the prior equal blend.
Match all mask, split and device keys, checking replay markers
against the device in the job log. Run
`python -m experiments.imputation.targeted`.

| Weight on conditional predictions | Gain over native | Harms over 1% / 5% | Dataset wins |
| --- | ---: | ---: | ---: |
| .5 | 3.53% | 7 / 0 | 7/8 |
| .8 | 3.74% | 11 / 0 | 7/8 |
| 1 | 3.42% | 18 / 1 | 7/8 |

The .8 blend gained 8.87% on original to MCAR30, but only 4.70%
on original to MNAR30. Aggregate gain CI 1.67–6.04%.
All 48 used three calls. First warm p95 on the 16 changed seed-zero
cases was .343 s vs .096 s native (3.59×). These are cross-job
screens. Neither qualifies as full repeated timing.

Studio log SHA-256 for 15112 and 15118 respectively

* `f9c687cea04aec12f68b5086548d05b753825ff4c5a697d06e68ce9f5e1c5d84`
* `8bf1529ba4b69d63b7361722318f25ff8446312c1ba8340444f5c49c2c093fd9`

15126 (42e3855) limited those 48 changes to two calls. One uses
all features with a random quarter of the half-augmented training
copies. The other uses the projected group with half augmentation.
Run `python -m experiments.imputation.targeted pair`. Every changed
case used two calls. The equal blend gained 3.512% [1.45%, 5.70%]
across the 192 pilot conditions, with 16 harms over 1%, none over
5% and seven dataset wins. It gained 8.96% on original to MCAR30
and 2.77% on original to MNAR30. The two shifts respond differently
to less context. The .8 and 1.0 weights yielded 3.49% and 3.43%.

First warm p95 on the 16 changed seed-zero samples fell from
.343 to .243 s vs native .096 s, or 2.54×. When pooling with the
48 unchanged warm samples from 15112, p95 was .300 s vs .098 s
(3.06×). The corresponding three-call policy measured .317 s
(3.24×). These screens include scoring all variants and reuse prior
measurements. Neither is a full repeated timing run.

Native was best of the five fixed arms across all 192 pilot cases.
The expanded oracle includes these arms, adaptive, augmented, and
the individual candidate being assessed. Relative regret averaged
.56% for 15112 at half strength, .48% for 15118 at .8 strength,
and .72% for 15126 at half strength, without zero-best exclusions.
The native gain and pooled timing targets remain unmet.

Studio log SHA-256
`0c122454b0f9f61f0318fc631562543430ec88b8f9ed58220ffb51c3b0c52cfd`.

## Point masses and long class lists

15139 (3775405) split long categorical targets into a frequent-level
head and conditional tail classifiers. For numeric targets with more
than ten levels and at least 75% mass on one value, it separated that
value and used up to nine quantile bins for the rest. Each bin predicts
its observed mean. All four-member heads exclude the target from their
inputs. All 90 OpenML cases matched the reference table and mask hashes
and passed the visible-cell check. Mean H100 time was 2.533 s.

| MCAR | NRMSE | Tree accuracy | Prior tilt | Marginal correction |
| --- | ---: | ---: | ---: | ---: |
| 10% | .52850 | .65845 | .65911 | .65966 |
| 30% | .63486 | .63281 | .63267 | .63278 |
| 50% | .73531 | .59002 | .58873 | .58950 |

The point-mass branch fired on two columns each in Adult and Bank
Marketing. Relative to 14514 discrete, absolute NRMSE changed by
−.00166 and +.00181 respectively across their nine masks. The changes
largely cancel. No categorical target passed at the panel level.
Run `python -m experiments.imputation.latent_report hierarchy`.

Studio log SHA-256
`d539aaed25299c59f013228982ddd501960b71cb5aa6809571fc321b7af84f0f`.

## Overlap and projected context batching

15135 (9426e59) prepared projections on one CPU thread while computing
the base prediction. On 64 seed-zero pilot cases the losses reproduced
15112 half and 15118 strong exactly. Native was remeasured on the same
device, alternating execution order. All 128 records succeeded. Five
warm repeats each gave pooled p95 .30415 vs .09749 s (3.12×), with
peak allocated memory 2.337 GB. For 48 cases with two extra contexts
the median wait for CPU preparation was only six microseconds on the
first call. Those cases took 3.20× native at warm p95. Further CPU
overlap has little opportunity here. This is a screen, with fewer than
the 20 warm repeats required for confirmation.
Run `python -m experiments.imputation.overlap_report`.

Studio log SHA-256
`3ce45e000e8a428a55f2b6df5a48a5056f3b3e4b1cbcd4a67277a055a2468136`.

## Mask correlation sensitivity

15141 and 15142 (dbdde61) tested opposing rank assumptions. The
selection input comprises the training features and query mask.
The alignment score is the inner product of upper-triangular
Spearman training correlations and corresponding missing-indicator
correlations, scaled by sqrt(query rows − 1) and divided by the
training vector norm floored at one. This is a heuristic score.
Scores above one progressively redistribute the new numeric gaps
by noisy training rank, reaching full strength at three. Column totals
are conserved before subsampling the changed rows. The query
features enter prediction only. The sign is **unidentified** from
the mask. These are sensitivity results on exposed tasks.

Each run measured all 48 diffuse cases and replayed 144 unchanged
15112 losses. The gate activated in 11/24 original to MNAR30 and
1/24 original to MCAR30 cases. For MNAR30 the .8 blend gained
5.35% with high-rank deletion and 3.89% with low-rank deletion vs
4.70% with random deletion. Across all 192 cases, native was the
best fixed arm. Results use dataset bootstrap intervals.

| Direction | Gain (95% CI) | Harms >1%, >5% | Wins | Regret | First warm ratio |
| --- | --- | --- | --- | --- | --- |
| High | 3.83% (1.77–6.11%) | 8, 0 | 7/8 | .43% | 3.26× |
| Low | 3.64% (1.55–5.92%) | 11, 2 | 7/8 | .54% | 3.25× |

Neither meets the gain or latency threshold. No zero-best exclusions.
Reproduce with `python -m experiments.imputation.targeted tilt`
or replace `tilt` with `reverse`. Studio log SHA-256 in that order

* `14492dba31c5a5ef3b16200b764f56f2914a87f2e69101ea8c1267b9b3273d9e`
* `02fc74835ca3868af5a5c1cb1f5fcc5c8172a714f504266cc80d228e6d79b14f`

## Inverse-transform conditional means

15146 (f942794) used two-member models, centered continuous targets
at their observed median and divided by the larger of IQR/1.349 and
one tenth of the observed standard deviation before applying asinh.
It integrated 127 predicted quantiles after inversion, clipping to
observed support. On 90/90 matched cases, mean time was 2.156 s.
NRMSE was .52911/.63581/.73578 with accuracy .65658/.63270/.58983.
Blending a quarter median on heavy-tailed targets gave
.52933/.63624/.73649. Using only medians gave .53685/.64649/.75173.
No improvement over 15139. Model size also differs.
Run `python -m experiments.imputation.latent_report tails`.

Studio log SHA-256
`061b337855d153fceadd954a1779a1db51ac36280af83708087c5e31cde217bf`.

## Retrospective ceiling through 15146

Run `python -m experiments.imputation.headroom --extended`. This
selects separately per metric and case with access to test scores,
without any runtime filter. The 49 OpenML arms yield .52256/.63159/.73200
on 90 numeric cases and .66791/.64069/.59636 on 63 categorical cases.
The 35 downstream arms yield 4.655% across 192 pilot cases. The
three matched shifts and MCAR10 to MCAR50 yield just .71–1.29%
even with hindsight. This limits selection among these stored losses
only. It says nothing about new predictions or row-level mixtures.

## Batch timing control

15147 (67dd847) grouped the post-native predictions in `fit_batched`.
All 128 scores were present. Maximum relative loss drift vs the
sequential policy was 1.03e-7 or less. Two extra contexts now take
one batched estimator call, but p95 over five warm repeats on each
of 64 cases was .31374 vs .09673 s (3.24×). Peak GPU allocation
was 2.337 GB. Do not promote. Run
`python -m experiments.imputation.overlap_report packed`.

Studio log SHA-256
`297f9e2f9e6d880ffb72a2f879ccd12e161eafb038241d1e12423a2c5ccf0ebc`.

## Cross-fitted evidence

The two pilots at ad18bcd and 2832d2e used the same encoder. For
each input, form up to 16 numeric bins or use categorical levels
seen in training. Pool the first two moments of regression responses
or class frequencies, adding 16 prior observations per bin. Average
the summaries across predictors and include mean inverse square root
of smoothed support. Use the other two folds for every training row
and all training rows for queries. Folds use a fixed random permutation
independent of labels. Use a common training class vocabulary. Skip
summaries beyond 64 inputs, outside 30–16,384 training rows or above
ten response classes. RQ1 drops the column before encoding and uses
only that column's observed entries as responses. No downstream label
enters the imputer. RQ2 uses the training task labels and compares with
the same additional seed without summaries on the native route.

15153 measured 192/192 cases. The additional prediction ran on
99 cases, including all matched shifts, MCAR10 to MCAR50 and three
MAR30 to block cases. The alternate seed alone produced the same
losses as the router (3.16% gain). At 20% weight the encoded peer
gave 2.76% gain (CI 1.21–4.27%), 32 harms above 1%, three above
5% and seven dataset wins. Equal weighting gave 1.52%, and full
replacement on active rows increased overall loss by 1.82%. Even
with hindsight this comparison reached just 3.34%. Reject.
Run `python -m experiments.imputation.latent_report evidence`.

Studio log SHA-256
`559b7c8380b28896b40e07b1af6d75cd1fe6d1fec3f5bbcfb9d1775dbadc6b5f`.

15160 measured 90/90 OpenML cases. The same two-member estimator
without summaries gave .52875/.63631/.73590 and .65677/.63270/.58930.
Adding summaries worsened both metrics at every rate, to
.61392/.67895/.77839 and .64947/.62483/.57878. Mean times were
2.142 and 1.721 s within a 3.865 s combined sweep, always running
control first with a shared cache. These times cannot establish a
speedup. Excluding a row from its own summaries still permits its
response to affect summaries in other folds. This dependence between
context rows is absent for queries. The comparison does not isolate
that effect from feature scaling or the added dimensions. Reject.

Studio log SHA-256
`73ca021305192d2d9dc99ece8c0871f998d8a6c30bcd9e39184e18c0821452f9`.

## Disjoint evidence bank

15168 and 15169 (6b4cf0e) reserved a random third of training rows
for all response statistics. They used the remaining rows for both
the augmented predictor and a reduced-context control. Training
feature bins still use all observed training predictors. Skip the
split below 90 rows, outside the encoder limits or when either part
would drop a class. A regression test changes every context response
and verifies that all evidence features remain unchanged.
Run `python -m experiments.imputation.latent_report disjoint`.

* OpenML 90/90. Control .54329/.65093/.74774 and .64396/.62618/.58593.
  With summaries .55076/.65909/.75780 and .64081/.61939/.58322.
  Mean times were 2.354 and 1.930 s in fixed order, 4.286 s combined.
  The smaller gap vs control cannot establish causality since context
  size and support for the statistics changed simultaneously.
* Downstream 192/192. With 20% blending, 2.98% gain (CI 1.33–4.76%),
  30 harms above 1%, none above 5%, seven wins. The reduced-context
  control gained 3.11% with 13 harms above 1%. Both trail the 3.16%
  reference. Even hindsight choice among these arms and native only
  reached 3.42%. Do not expand this approach.

Studio log SHA-256 for 15168 and 15169 respectively

* `87bde3033ece8087ab999124e3fdc6bac04f2176e4d066eba196b3c04f78dd69`
* `80e6ad7ae9d5800cb9831e56e5df4127ad8038dab58c0b1b44e6a6ded56d63bf`

## Predictor geometry without target statistics

15182 (43290d7) and 15188 (77dc8ab) built a joint histogram on
training predictors only. Each level's profile describes the other
features and excludes its own column. Numeric axes combine empirical
rank and cumulative distance between adjacent profiles. Nominal
levels are ordered along the first singular vector. Skip beyond 32
features or 16,384 rows. This changes no feature count. RQ1 excludes
each imputation target before fitting the map. RQ2 changes only the
projected contexts of 15112 and leaves routing and native unchanged.

Run `python -m experiments.imputation.geometry_report` and
`python -m experiments.imputation.latent_report geometry`.
All masks, source hashes, devices and estimator call counts matched
14514 and 15112 respectively. Projected row counts also matched.

* OpenML 90/90, 2.621 s mean, 3.624 GB peak allocation. The discrete
  rule gave .53386/.64393/.74130 and .65935/.63538/.58784. Mean
  NRMSE increased .00682 (95% dataset CI .00276–.01208), worsening on
  nine of ten tables. Mean accuracy increased .039 percentage points
  (CI −.040 to .164), with only seven scorable tables.
* TabArena pilot 192/192. Equal blending yielded 3.55% gain over
  native (CI 1.74–5.41%), five harms above 1%, none above 5% and
  seven dataset wins. This lost .113 points relative to the same
  projections on the original features (CI −.322 to .048). Pooled
  first warm p95 on 64 cases was .434 vs .098 s, or 4.43×. Reject.

Studio log SHA-256 for 15182 and 15188 respectively

* `4a21435c7c5f8c96ba8f8d2077e486bf48eaa99b1c55af4a68e0f852fa4021eb`
* `5eaa41c2e3dd031e55c8785b9d8207d1ed7330031c825b85ba64f4bb9bc91643`

## One-member TabSil companion

Use official Causilo as the primary estimator. The experimental peer
uses the same TabSil source and model revision as 14496, one member
rather than eight. In OpenML, pool probabilities on the sorted observed
support for nominal targets and up to ten-level numeric targets. For
a regressor predicting classes, reassign bucket mass to its nearest
observed level. Otherwise pool the clipped numeric means. Predictions
never receive downstream labels. Run
`python -m experiments.imputation.latent_report companion`,
`python -m experiments.imputation.latent_report guard` and
`python -m experiments.imputation.companion_report`.

15192 (720c0fe) finished 90/90. Pair with the two-member Causilo
control from 15160. Weighting TabSil at 20% decreased mean NRMSE
.00130 (95% dataset CI .00014–.00254) and increased accuracy .074
points (CI .015–.135). Across all 90 runs the mean was 3.0085 s
including the first checkpoint load. The 3 s gate fails. Excluding
the first case would give 2.824 s, which is not the gate.

15200 (51786b9) reduced Causilo to one member and completed 90/90.
Limit the companion weight to .40, falling by half at a disagreement
of .35 observed standard deviations for continuous means or .25 total
variation for probabilities. The geometric variant retains the mean
rule and uses normalized probability products with powers .65 and
.35. Its mean NRMSE changed by −.00205 (CI −.00303 to −.00115)
against the one-member control, accuracy by +.162 percentage points
(CI −.010 to .375). The joint sweep averaged 2.914 s, peaking at
4.715 GB. Both sweeps include model load in the first observation.
All controls use identical masks and preserve visible cells.

| Job and blend | NRMSE 10 / 30 / 50 | Accuracy 10 / 30 / 50 |
| --- | --- | --- |
| 15192 light | .52805/.63457/.73444 | .65764/.63336/.59000 |
| 15192 equal | .53099/.63497/.73500 | .65631/.63419/.59065 |
| 15200 control | .52925/.63777/.73690 | .65801/.63039/.58843 |
| 15200 fixed 25% | .52851/.63527/.73505 | .65922/.63286/.59056 |
| 15200 adaptive | .52749/.63570/.73494 | .65674/.63276/.59115 |
| 15200 geometric | .52754/.63557/.73466 | .65645/.63410/.59115 |

15196 (720c0fe) added the peer only on the native route for inputs
with at most 8192 training rows and 64 predictors, active on 99 of
192 cases. Equal weighting gained 3.57% over native (CI 1.65–5.60%),
14 harms over 1%, one over 5%, seven wins and first warm p95
.227 vs .098 s (2.32×). The three matched shifts gained .81%, .66%
and .89% for MCAR10, MCAR30 and MAR30. MCAR10 to MCAR50 gained 1.10%.

Development replay preserves those 99 cases, uses 15141 strong on
48 disjoint diffuse masks and retains the router on the remaining
45. Cases were selected from mask-only execution flags, without
choosing from test losses. The direction of rank dependence is still
an assumption. The replay gained 3.98% over native, the best fixed
arm (CI 1.87–6.28%), 11 harms above 1%, one above 5%, seven wins
and .47% expanded regret with no zero denominators. Replacing rank
tilt with random deletion yielded 3.89% and with reverse tilt 3.79%.
First warm p95 replay was 3.18× for high-rank tilt. This mixes times
from different jobs and cannot confirm deployment latency.

Studio log SHA-256 for 15192, 15200 and 15196 respectively

* `f3be66ef325f75244bf114328fcb4efaa279848e892c18839767dc84cf27e23d`
* `79325d2f1a0a36193afa46890f5ac5adcb8da689de864359bc23bd69b5306072`
* `986d0fe07500f8ca32a615e63cbfafba77d69849d482365cba204141c9da25c0`

## Fixed-size companion freeze for the 26 remaining tasks

Freeze before inspecting results. Use the 15221 asymmetric rule
with 15196 equal on unshifted routes. Add one TabSil member only
for at most 8192 training rows, 64 predictors and ten response
classes, with at least one query gap. Preserve 14722 on larger
tables, complete queries and common block projections. No new
training on wide panels. Use query masks only for adaptation.
Keep the positive rank assumption explicitly as a sensitivity.
Verify the existing split, feature mask and device on every case
before replay. Report unchanged decisions separately. Evaluate
26 original controls and 624 corrupted conditions. Treat this
as development validation because older methods saw these tasks.
Stop after 290 seconds per dataset or 2400 seconds overall and
report failures. Do not substitute previous scores for failures.

## Fixed-size companion results on the pilot

15207 (fd3d56e) used two calls on each of 192 conditions. When
query gaps were diffuse and the context nearly complete, the second
model received extra rows with thinned query masks and the positive
rank tilt from 15141. It used two TabSil members. On the other active
cases it received original features. On common block projections
retain the router. The asymmetric blend gave the peer 75% on diffuse
cases and 50% elsewhere. Gain was 3.96% (95% CI 1.79–6.32%),
15 harms above 1%, one above 5%, seven wins and .52% expanded
regret. First warm p95 .410 s vs .098 s (4.19×). Reject on cost.

15221 (5486a55) kept one TabSil member and applied the masking
rule to a random third of the training rows in place. No labels were
duplicated. Only the 48 diffuse cases needed new inference. The other
144 decisions reused 15196 equal with matching masks and split hashes.
The same asymmetric weights gave 4.09% gain (CI 2.03–6.39%), eight
harms above 1%, one above 5%, eight dataset wins and .42% expanded
regret. Zero denominators excluded none. Native was best fixed.
The increment over 14722 was .94 percentage points in native units
(CI .48–1.39). Against 15112 half the increment was .43 points
(CI −.02 to .87). First warm p95 .214 vs .098 s (2.19×). The
number of members and the masking strategy both changed, so the
comparison cannot isolate the effect of removing extra rows.

15229 (64e71b9) re-ran the policy and native on 64 seed-zero cases,
alternating order and repeating each case 20 times on H100.
All 128 records matched. Maximum relative loss drift for the
candidate was zero. Pooled warm p95 .20104 vs .09789 s, or
2.054× (95% paired dataset bootstrap CI 1.963–2.109).
Peak allocations were 3.068 vs 3.013 GB and median first-call
fit times .0386 vs .0061 s. The first call per dataset starts
with an empty shared cache. The first arm can pay for checkpoint
loading for both methods, so their cold times are not independent.

Run `python -m experiments.imputation.companion_report` and
`python -m experiments.imputation.companion_audit`.
Studio log SHA-256 for 15207, 15221 and 15229 respectively

* `bf8a84f099e07d8b72883b7897e91fd6aa6ae312191eda9764f0ce1388f63015`
* `51481542d5fb982fae39d86a207886ed822c61e5c091f02e2e5be15c7b38a652`
* `a4f3a3ae45d7b4af5a3c7bb051a5e8ee46844a520f2a0676f17290e9798655ee`

## Precision weighting and remaining headroom

15231 (e9d26a0) combined one member per model using Gini impurity
for discrete responses and conditional interquartile widths for
continuous means. The latter used 127 Causilo quantiles and
attenuated large disagreements. The more precise blend scored
.52675/.63458/.73416 and .65576/.63410/.59143. Reversing the
weight preference gave .53759/.63918/.73905 and .65648/.63402/.59073.
All 90 cases matched, but mean time rose to 3.228 s. Run
`python -m experiments.imputation.latent_report precision`.
The column-wise hindsight diagnostic in `companion_audit` compares
the four outputs of 15231 and both of 15095. Even choosing by true
score per column yielded .51891/.62929/.73023 and
.66735/.63977/.59494. Rounded column scores are used for this
diagnostic only. It cannot inform deployment choices.

Use `python -m experiments.imputation.headroom --latest` for
the case-level hindsight diagnostic through 15207. The 64 OpenML
arms still miss all three accuracy targets and the 30% and 50%
numeric targets even under perfect case selection. The 58 downstream
arms reach 5.004% only with hindsight. This is not a policy result.

Studio log SHA-256 for 15231
`8db97595937b93f43f2a18b7b94290766ef42896710d4b334c2ccb3bc8c84a93`.

## Full development panel and external replication

15241 (1de9f18) measured 164 decisions and preserved 486 previously
verified router decisions. Of 624 corrupted conditions on 26 tasks,
163 used the new companion on nine tasks. No eligibility extension
was made to force coverage. The 17 other tasks used the existing
router, including HIVA and KDD. 15244 (a51a42c) covered eight pilot
original controls (seven verified replays, one measurement), 150
external panel conditions and 60 external natural conditions.
Run `python -m experiments.imputation.frozen_peer_report`. Keys
include dataset, shift, seed, split, mask and device. The bootstrap
resamples datasets. The 26 validation tasks were used by earlier
methods and are not fresh independent evidence.

| Population | Gain vs native (95% CI) | >1% / >5% harm | Dataset wins |
| --- | --- | --- | --- |
| Remaining 624 | 4.03% (2.12–6.27%) | 25 / 7 | 25/26 |
| Combined 816 | 4.04% (2.50–5.83%) | 33 / 8 | 33/34 |
| Original 34 | −.09% (−.28 to .01%) | 1 / 0 | 1/34 |
| Five fixed arms available, 600 | 4.10% (2.29–6.24%) | 30 / 8 | 24/25 |

On 816 cases the difference vs 14722 in native units was +.472
percentage points (CI .148–.835). Arithmetic means of the official
losses by metric changed from .31668 to .29737 (log loss), .18765
to .18471 (1 − ROC AUC) and 22905.14 to 17479.71 (RMSE across
heterogeneous units). The primary comparison remains relative log
loss or RMSE per case. On 600 cases native won the five fixed arms
and expanded relative regret was 1.31% (CI .43–2.54%, no zero
exclusions). Neither regret vs all fixed arms nor repeated timing
has been established for all 34. Earlier expensive cancellations
remain excluded from complete fixed comparisons.

Previously exposed external panels, five seeds per dataset

| Population | Gain vs native (95% CI) | >1% / >5% harm | Wins |
| --- | --- | --- | --- |
| Original CC18 panel, 75 | 10.79% (6.07–16.84%) | 2 / 0 | 14/15 |
| Second CC18 panel, 75 | 17.18% (10.43–25.12%) | 2 / 0 | 15/15 |
| Original natural, 50 | −35.05% (−105.86 to .98%) | 20 / 11 | 4/10 |
| Second natural, 10 | −.04% (−.09 to .01%) | 1 / 0 | 1/2 |

The original panel gained .81% vs QDMAC-aligned Causilo (CI −1.30
to 2.65%). Native was best fixed except on the second natural set,
where indicator beat the policy by 2.02% in indicator units. Dataset
24 had mean log loss about .000005 for native vs .000023 after
blending. The small denominator drives a −352.4% relative gain for
this dataset. Keep all five observations and unmodified denominators.
The other nine datasets also include losses, notably 6332 (−3.56%).
The two panel lists are disjoint from each other, but the original
roster includes the previously disclosed overlap at ID 46.

Studio log SHA-256 for 15241 and 15244 respectively

* `842f21eff4f88215bc5eb317a025c638e1eda9516ce02d27075a0fed9bad2a8c`
* `4c7874736e6a2cdb3f7e8e5823e28d2bca2bdcd6bcbd9afcb9693b070691dcac`

## Wide and natural-gap safety checks

Run `python -m experiments.imputation.peer_safety_report` from the project root.
15256 (12e3fe4) paired all 8 seed-zero masks to the prior native losses.
The additional classifier used logistic regression on leave-one-out Tanimoto
neighbor votes for sparse binary inputs and 128 boosted trees on mixed
inputs. The blend left rows above .999 native confidence unchanged.
With a 25% peer weight, HIVA lost .009–.310% on all four masks. KDD
gained .032/.145/.102% on matched MCAR10/30 and MAR30, losing .319%
on MCAR10 to 50. Retain the router for these tables. Maximum first
times were 15.86/14.66 s, including .80–1.54 s extra. Single MCAR10
warm measurements were 4.58/6.57 s. Peak allocation reached 52.75 GB.

15258 (bc18012) repeated 60 exposed natural-gap cases. Use the same-run
base for small denominators. This affects ties relative to the earlier
cross-run table. ID 24 now ties under protection. All cases remain.

| First 50 | Gain vs base, paired 95% CI | Harms >1% / >5% | Wins |
| --- | --- | --- | --- |
| Original | −35.05% (−105.87 to .98%) | 20 / 11 | 4/10 |
| Protect confident | .21% (−.84 to 1.20%) | 15 / 6 | 4/10 |
| Also require row gaps | .03% (−.80 to .84%) | 15 / 3 | 5/10 |

The second 10 cases had gains of −.046/−.046/−.390%, one harm above
1% each and zero dataset wins. Protection alone misses the harm goal.
These results are exploratory and leave the frozen policy unchanged.

Studio log SHA-256 for 15256 and 15258 respectively

* `d0e3a09ab9f3fd24b85d136a193b74ccd2ea6584e3e3ae455708006d2a4609ad`
* `0146c87ccd459d60d78df15960d5584e9970a27bb9df0f0782a1f60613930d8d`

## Skipping sparse familiar gaps

`python -m experiments.imputation.sparse_guard` recomputes the masks for
active routes using the original manifests and verifies split and mask
hashes before replay. Suppress the peer if mean positive excess is
below .05 and either both gap rates are below .05 or fewer than half
the predictors have at least 1% missing in either sample. This changes
only two original TabArena controls. All 34 then tie native and all
816 corrupted decisions remain unchanged. The two 75-case CC18 panels
are unchanged. The guard fires on 30/50 and 7/10 natural cases,
including already inactive cases. Gains vs historical native become
+.028% (CI −.91 to .86%, 6 harms above 1%, 4 above 5%, 2/10 wins)
and −.130% (CI −.27 to .01%, 1 and 0 harms, 1/2 wins). These are
replays after exposure. The first harm rate remains above 10%.

## Marginal transport under MCAR

15269 (d98b00e) compared three-member Causilo outputs with transport
of pooled predictive quantiles to the observed empirical marginal.
Tied ranks use a common midpoint. For discrete outputs, eight iterations
rescale columns to match observed frequencies and normalize each row.
Reproduce with `python -m experiments.imputation.latent_report transport`.
90/90 inputs and masks paired to the same H100 controls, averaging
2.239 seconds including scoring. Soft transport blends halfway.
The contrast uses signal-weighted transport and sharpened discrete
probabilities. Retain the unadjusted predictions.

| Variant | NRMSE 10 / 30 / 50 | Accuracy 10 / 30 / 50 |
| --- | --- | --- |
| Raw | .52790/.63562/.73524 | .65653/.63196/.58884 |
| Soft | .53490/.63791/.73705 | .65680/.63189/.58777 |
| Balanced | .55157/.64341/.74044 | .65491/.63063/.58667 |
| Contrast | .54810/.64165/.73815 | .65203/.63185/.58819 |

Studio log SHA-256
`bd3542cadc754d3d348fa2d5200cc076a13d96674076a5dee161dc41196915ed`.

## Long-table contexts

15267 (008baaf) evaluated 30 seed-zero conditions on five tables with
8,456 to 35,960 training rows. Sample 6,144 rows without replacement,
stratifying by class for classification. Use 4,096-row query batches
with a single TabSil member and the full native Causilo fit. Blend
only below .999 native confidence for classification. As for 15221,
modify one third of the sampled context on the diffuse excess route.
The first four-batch limit blocked all six diamonds cases, leaving
24/30. 15272 (ef1c81a) allowed a fifth batch for the 17,980 queries,
recovering just these six without changing the 290 s timeout. All
30 native losses agree with the previous H100 controls. Run
`python -m experiments.imputation.tall_report` to verify pairs.

| Peer weight | Gain vs native | Gain vs prior router (95% CI) | Harms >1% vs native |
| --- | ---: | ---: | ---: |
| .25 | .56% | −1.26% (−2.34 to −.23%) | 2 |
| .50 | .37% | −1.43% (−3.55 to .16%) | 5 |
| 1 unprotected | −2.98% | −4.82% (−11.59 to −.18%) | 17 |

Maximum first 18.65 s, single warm samples 1.17–1.90 s, peak 8.45 GB.
The largest loss came from Amazon employee access. Preserve the old
route. The next arm uses full training with bounded categorical boosting.
It keeps the original control and blend weights.

Studio log SHA-256 for 15267 and 15272 respectively

* `2c7f9452b16baa248d47b6b58036fe6f2fd7f386179504f5e6be67684d65b907`
* `6d9dba2da984b87a7db95a2db3a2271553acd7e0471b95c070f33ef32b8fb657`

## Centered predictor features

The training empirical rank is split into positive and negative parts.
For nominal predictors use up to six frequent-level indicators. Center
on observed training rows and assign the zero vector for missing or
unknown levels. The reconstruction path drops the target before fitting
the transform. Downstream uses the same mask-aware TabSil context size
as the raw model and preserves the projected predictor.

15270 (0663aa8) paired all 192 pilot conditions. The quarter and half
blends gained 2.23% and 1.78% vs native, with 28 and 54 harms above
1%, respectively. Equal blending lost 2.04% vs its raw counterpart
(CI −3.24 to −.92%). First warm p95 .254 s. Peak 3.74 GB. Reject.
Run `python -m experiments.imputation.basis_report`.

Studio log SHA-256
`9515f28eaad54ea1f9431e663b3c0594c5fd1c9429a01931034754745c6ad360`.

15271 (0663aa8) covered 90/90 OpenML cases in 2.600 s on average.
The discrete three-member path scored .54492/.65753/.75504 NRMSE
and .65207/.62342/.58086 accuracy. Every rate deteriorated vs the
raw control in 15269. Run `python -m experiments.imputation.latent_report basis`.
Studio log SHA-256
`33bdc1b8f1d6d9bb155bf7931872e4ba4a6517829ea1cf1436b59dcf2bee5c0f`.

## Shared mixed denoiser

15277 (d49d265) used a single two-hidden-layer network with standardized
numeric targets and centered indicators for nominal or low-cardinality
targets. Each minibatch hides 20% of the observed entries independently.
Only these entries contribute squared error. Masked inputs use zero
and a visibility flag. The network averages checkpoints at 120, 240
and 360 steps, checking a three-second training budget after each.
The full path includes two-member Causilo and scoring, subject to the
same 290 s alarm. All 90 OpenML masks matched, preserving observed
values. Mean 2.610 s, peak 3.03 GB. Run
`python -m experiments.imputation.latent_report mixed`.

| Variant | NRMSE 10 / 30 / 50 | Accuracy 10 / 30 / 50 |
| --- | --- | --- |
| Control | .52875/.63631/.73590 | .65677/.63270/.58930 |
| Fixed 25% | .54226/.64513/.74127 | .65787/.63267/.58865 |
| Adaptive | .53225/.63875/.73756 | .65805/.63242/.58778 |
| Geometric | .53227/.63905/.73795 | .65769/.63137/.58732 |

Reject all three blends. Studio log SHA-256
`5d420e2e53c57594ec9093c733fa5a0a0732669071b5f637048adf6282611f8d`.

## Categorical boosting on all training rows

15279 (32d87c6) paired 30/30 seed-zero conditions with 15267 and
15272. CatBoost 1.2.8 ran with 180 depth-six iterations on four CPU
threads alongside the H100 native model. Only training rows define
categorical codes. No test counts enter the boosting fit. Retain
the same training-mask augmentation and confidence protection.
The 25% blend gained .42% over native but lost 1.42% against the
router (CI −2.36 to −.48%), with two harms over 1% vs native.
The 50% blend lost .23% vs native, with 11 harms. Standalone boosting
lost 4.79%. Max first 14.32 s, warm single observations 1.69–3.01 s,
GPU peak 7.47 GB. No adoption. Run
`python -m experiments.imputation.tall_report --ordered`.

Studio log SHA-256
`588fd1150e5cdc62a49b63b92d27feb097b5e6c0a40a93e835cca3e035a59f9a`.

## Stable target marginals, transductive sensitivity only

15288 (d2a1afc) freezes the mask-based predictions and adjusts the batch
using training labels and query predictions. This assumes stable label
marginals across the split. It may erase real distribution shifts.
Classification uses 12 iterative column rescalings and row normalizations.
Soft correction weights the target prior by mean predictive impurity
divided by prior impurity, capped at .8. For regression the soft offset
removes only the mean difference beyond one standard error and caps
the correction at two standard errors. No query labels enter this step.
Report separately because predictions depend on other queries.

All 192 exposed pilot cases reproduced the previous raw losses. The
soft variant gained 4.27% vs native (CI 2.17–6.65%), won on eight tasks,
had six harms above 1%, one above 5%, and .36% expanded regret. Gain
over the prior companion was .204% (CI .077–.349%). Half and full
correction both gave 4.26% vs native. No claim of independent validation
or a 5% gain. Run `python -m experiments.imputation.latent_report prior`.

Studio log SHA-256
`5354954c962e18eecbdaaed4a52e07fad40fde837cc6006093767f775966cd30`.

## Distortion-based reconstruction

15291 (c6dca9d) greedily splits the observed numeric support into up to
ten groups by maximal reduction in within-group squared error, with at
least three samples on each side. A classifier predicts group probabilities
and returns their weighted mean of observed centers. For nominal targets,
replace two frequent classes in the auxiliary classifier with independent
binary estimates before renormalization. 15299 (4b280bb) retains only the
most frequent binary head for multiclass targets, rescaling other primary
probabilities proportionally. The auxiliary classifier always excludes
the target. Run `python -m experiments.imputation.latent_report codes`
and replace `codes` with `single` for the compact variant.

| H100 sweep | Cases | Mean s | Fixed 25% NRMSE | Accuracy |
| --- | ---: | ---: | --- | --- |
| Full | 90/90 | 3.785 | .52861/.63625/.73604 | .66003/.63073/.58830 |
| Compact | 90/90 | 2.875 | .52861/.63625/.73604 | .65832/.63151/.58892 |

The compact path saves 24% of mean elapsed time in separate sweeps.
Neither meets the quality gates. Preserve 15200 as the review candidate.

Studio log SHA-256 for 15291 and 15299 respectively

* `e79d4aba7f88d2b1785e4ad8c4e1c182706a1a7e90fdedc2978bb888a8244df8`
* `262ecff11b95c6c8d570a4c1f38623117f2ee564c36b48e8fc8eb5100c939914`

## Logarithmic pooling

15301 (ab2616f) evaluated 74 changed classification cases. The other
118 pilot outcomes are matched replays of 15288. At each eligible
classification decision normalize the product of native and peer
probabilities raised to the existing blend weights. The peer weight
is .75 on diffuse excess and .50 otherwise. The model sees training
features and labels and the query mask when constructing its context.
The separate batch arm uses the soft marginal adjustment above.

The ordinary pool gained 4.16% vs native (CI 2.04–6.55%, 8 harms over
1%, one over 5%, 8/8 wins, .41% expanded regret). With batch calibration
on the full pilot it gained 4.32% (CI 2.17–6.76%, 6 harms above 1%, one
above 5%, 8/8 wins, .35% regret). Extra weight on shared evidence,
discordance shrinkage, softening and sharpening gave 4.08%, 4.02%,
3.85% and 4.11% respectively before batch adjustment. Run
`python -m experiments.imputation.consensus_report`.

For the 34-task comparison, restrict both adjustments to exactly
the eligible, non-projected classification decisions on corrupted
conditions. In particular omit the regression offsets from both arms.
Keep the original controls unchanged. These previously evaluated
datasets support exploration only.

Studio log SHA-256 for 15301
`86955ceb4ee63b0ac6d11c927f612a28f424e405d6ca2b283f5c453ccf46c5b3`.

15311 (bbd4171) measured 163 changed cases on the 26 remaining tables,
verifying 487 preserved cases including the original controls. All
remeasured base losses in both jobs reproduced the prior companion
within tolerance. No wide reconstruction was needed. Use
`python -m experiments.imputation.pooled_report`.

| Eligible-classification adjustment | Pilot 192 | Other 624 | Combined gain vs native (95% CI) | Harms >1% / >5% | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logarithmic | 4.16% | 4.11% | 4.12% (2.48–6.03%) | 32 / 8 | 32/34 |
| Plus batch prior | 4.25% | 4.16% | 4.18% (2.53–6.12%) | 31 / 8 | 32/34 |

Relative gains vs the earlier companion were .124% (CI −.063 to .390%)
and .195% (−.010 to .495%). Both miss the 5% target and neither
establishes an incremental gain. On 600 complete cases native was
best fixed. Respective gains were 4.20/4.29%, expanded regret 1.19/1.16%
and no exclusions for zero-best loss. Mean official losses on the
816 conditions for native, log pool and batch log pool respectively
were .316676/.296576/.296140 log loss, .187647/.184945/.184945
one minus AUROC, and 22905.14/17479.71/17479.71 RMSE. These raw
means mix task scales. No full warm p95 or new independent validation.

Studio log SHA-256 for 15311
`f7f0a5efcb8341eb6a88feebf02f5120eeb9baad8d7850275d20c4efffb213e7`.

## Familiar-mask log loss limit

For each eligible query, let p be native probabilities and r the
logarithmic pool. On batches with mean positive column gap excess
below .05, set lower bounds to p raised elementwise to 1.009. Distribute
remaining probability proportional to the positive part of r minus
these lower bounds. Because the lower bounds sum to at most one,
every true class with positive native mass has negative log probability
at most 1.009 times its native loss in real arithmetic. This argument
applies only where protection runs. Unchanged references and shifted
contexts may be different from native. Verify realized losses separately.

15328 (9ecf26c) measured 165 active conditions and preserved 45.
`python -m experiments.imputation.risk_report` checks the prior
predictions and loss bound before scoring the exposed panels. The
protected policy retained +11.53% and +17.54% on the two 75-case CC18
panels with 2/75 harms above 1% each. It gained 1.88% vs aligned
Causilo on the first (95% CI .28–3.38%). On the 50 and 10 natural
cases, unprotected log pooling lost 15.89% and .039%, with 21 and
one harms. Protecting familiar masks gained .064% and .023% against
historical native, with zero harms above 1%. The second natural panel
still lost 1.95% to indicators. These data informed method development.
Studio log SHA-256
`080e92b2b2f74888897824b6be12b39a0659a875053fc4b2bcebf2a11cc4dd88`.

## New natural-gap validation protocol

Freeze the familiar-mask rule before scoring [ten additional public
OpenML classification datasets](transfer_manifest.json). These are
outside the previous CC18, TabArena, MissBench and OpenML-10 panels.
Selection uses metadata and missingness, without performance screening.
Require complete targets. Exclude declared identifier fields. The
primary panel has five stratified 75/25 splits per dataset, seeds 20–24,
with no synthetic corruption. Report a secondary comparison for the
six tasks with at least ten predictors using the same five-group
dropout as the earlier panels. No selection on query labels or injected
signatures. The QDMAC control alone gets injected signatures.

Keep the 5% gain and 10% harm thresholds, 65% dataset wins, and
warm p95 at most 3× native. Score log loss relative to native within
each split, then average within datasets, with a paired dataset
bootstrap. Report the three low-cost fixed arms separately from the
full historical five-arm gate. Time 20 warm repetitions at seed 20 on
each task and condition. Expect 200 natural and 150 dropout scores.
Enforce 290 s per condition and 1,800 s for the job loop. Retain failures.

## Conditional Gaussian predictor completion

15332 (1eb64ac) excluded each response and fit four Gaussian EM steps
on the remaining numeric predictors of its training context. Estimate
conditional mean and variance with a shared linear solve for each mask.
Fill gaps below half the marginal variance, clipping predictions to
observed training bounds. Leave other gaps for the model. The path
skips transformations above 16 usable numeric columns, 32 columns
total or 8192 rows on either side. The primary imputer has no access
to downstream labels. All 90 OpenML cases matched. The two-member
discrete path averaged 2.301 s and scored .53698/.64336/.74190 NRMSE
and .65964/.62934/.58664 accuracy. All three numeric targets missed.

15336 (f0863ef) altered inputs on only 54/192 downstream conditions.
Replay the original asymmetric blend for the 138 unchanged conditions.
For the other 54, transform only the companion inputs, preserving
the native prediction. With unchanged blend weights, the full pilot
gained 3.76% (95% CI 1.67–6.07%) and had 11 harms above 1%, one
above 5% and eight wins. This lost .34% vs the raw companion.
Reject. Run `python -m experiments.imputation.latent_report em`.

Studio log SHA-256 for 15332 and 15336 respectively

* `e11b0ff0dcede844c16b4c1b9df23a7a43959727ca4fac14d37fc93b98b9112e`
* `8018be3f2576fc901a96645874f88ddd739a52a3f0e0c6d7605032d998ae4746`

### Prospective results

15345 (c5982aa) completed 350/350 scores on H100, verifying target
removal, a common train/query mask and split hash per condition, and
20 warm samples per method on the first split. Run
`python -m experiments.imputation.transfer_report`. The [OpenML
records](https://docs.openml.org/concepts/data/) are pinned in the
transfer manifest. This panel is separate from the CC18 replications.

| Condition | Cases | Gain vs native (paired 95% CI) | Harms >1% / >5% | Wins | Regret | Warm p95 ratio (95% CI) |
| --- | ---: | --- | --- | --- | ---: | --- |
| Natural | 50 | .66% (.12–1.50%) | 0 / 0 | 9/10 | 2.79% | 2.23× (1.89–2.24×) |
| Added panel dropout | 30 | 11.78% (5.69–17.88%) | 1 / 0 | 6/6 | .10% | 2.20× (1.98–2.23×) |

Native was best among native, median/mode and indicator. Regret uses
these three arms plus the policy, with zero exclusions. The secondary
dropout comparison gained .10% vs QDMAC-aligned Causilo (CI −3.35 to
3.36%). No evidence of superiority to that control. Natural gains
miss both the 5% and 2% targets. All 47 active natural cases used the
bound. Three cases used the reference route. All 30 added-dropout
cases used the uncapped pool. Maximum policy calls were two. Peak
allocation was 2.69 GB vs 2.32 GB native. Natural p95 times were
.181/.081 s and dropout .182/.083 s, policy/native. Maximum first
time including model loading was 4.68 s policy and 11.09 s native
under alternating order, with shared caches. These are not full
TabArena latency measurements.

Studio log SHA-256
`bbb89d46da3b8464f5a98ee830c7964818dca095a4b8ea7624b6c0cc8708e214`.

## Joint rank-Gaussian reconstruction

15349 (d8ab087) fits one covariance with three EM updates on the
masked table. Continuous values use empirical normal scores. All
indicators for an unobserved class stay missing. The joint model
reuses conditional solves across repeated masks. The conditional
mean on the original scale uses 24-point Hermite quadrature through
the inverse empirical distribution. The CPU reference and torch
path agreed within 5e-6 in a 400 by 23 synthetic smoke check with
both executed on CPU. H100 ran the torch path on all 90 cases.
Peak allocation was 3.03 GB and mean time 2.166 s including
two-member Causilo and scoring. Run
`python -m experiments.imputation.latent_report gaussian`.

| Blend | NRMSE 10 / 30 / 50 | Accuracy 10 / 30 / 50 |
| --- | --- | --- |
| Control | .52875/.63631/.73590 | .65677/.63270/.58930 |
| Fixed 25% | .54317/.64442/.73959 | .65740/.63245/.58746 |
| Adaptive | .53156/.63769/.73601 | .65816/.63227/.58765 |
| Geometric | .53143/.63773/.73604 | .65772/.63050/.58731 |

Reject the three blends. Studio log SHA-256
`aae99f2b229cd5d4d3fbc63cf4a688fb47787a5e1a74a5985fd04c825d630f0d`.

## Specializing one missing subset in the logarithmic pool

15353 (a4abae1) kept the full TabSil companion and projected the
primary Causilo context for one group missing an influential subset
identified by 16 shallow training trees. Only query masks enter group
selection. Exclude jointly absent predictors for affected rows. Apply
the same third-row mask alignment on diffuse excess. The half variant
averages this specialized pool with the unmodified pool. The 147
measurements and 45 unchanged cases reproduce both prior controls
under the same seed, mask, split and device keys. Run
`python -m experiments.imputation.latent_report specialized`.

On 192 cases the full projection gained 4.24% vs native and the half
variant gained 4.25% (95% CI 2.09–6.66%). The latter won 8/8 with
8 harms above 1%, none above 5% and expanded regret .40%. Gain
relative to the plain logarithmic pool was .101% (CI .030–.183%).
The screen used up to three calls, affecting 36,688 query rows.
First warm p95 was .333 vs .098 s or 3.40×. This combines timing
from separate jobs. Do not promote on this evidence.

Studio log SHA-256
`b3bd5c1a0fae97eef8029c9180cad69f149ce777c761eb7f55bfa58244d9ca05`.

### Joint primary batch (15362)

Combining full and restricted contexts in one Causilo batch while
preparing a full peer reduced calls to two on the 64 seed-zero cases.
Maximum relative loss drift from the frozen specialization was
5.46e-10. Gain was 4.818% on this subset. For 20 warm repeats on
H100 the p95 was .306 vs .099 s, 3.091× (dataset bootstrap
2.993–3.175×), above the 3× limit. All 128 records verified via
`python -m experiments.imputation.companion_audit --jointpool`.
Log SHA-256 `7d84484fd966e8a28b733c81fcb7a5b890757dc0e40edff22c47409894356ed2`.

## Projected mixture extension

15378 (d099e0f) froze the half blend before extending it to the other
26 development datasets. Of 650 keys including original controls,
163 changed and 487 pointed to preserved predictions. The 163 changes
plus the 147 from 15353 are disjoint. Recheck the control losses,
then compute the paired dataset bootstrap with
`python -m experiments.imputation.pooled_report --special`.

| Development panel | Gain vs native (95% CI) | Harms >1% / >5% | Wins |
| --- | --- | --- | --- |
| Pilot 192 | 4.247% (2.09–6.66%) | 8 / 0 | 8/8 |
| Extension 624 | 4.126% (2.09–6.55%) | 24 / 7 | 24/26 |
| Combined 816 | 4.154% (2.51–6.08%) | 32 / 7 | 32/34 |

Relative improvement over the logarithmic pool was .0445%
(.0169–.0771%). On the complete 600-case comparison the best fixed
arm was native, gain 4.251%, expanded regret 1.175%. Full projection
gained 4.157% overall but had 36 harms above 1%. This is still a
development panel. The 5% target remains open.

15376 (db18b42) ran the two models on separate CUDA streams.
Although 128/128 records were present and warm p95 fell to .276
vs .098 s (2.82×), 39/64 losses exceeded the replay tolerance.
Maximum relative drift .0445%. Reject the implementation.
`python -m experiments.imputation.companion_audit --streams`
intentionally fails at the parity check. The peer temporarily
changes the attention backend. Process isolation tests whether
separating model state resolves the discrepancy.

Studio log SHA-256 for 15378 and 15376 respectively

* `684a69302c9edae8e510d98ee2bbd3596a75426b263772e0964da892bae3d587`
* `9970b372da9e2a29a74fc4741c4746d8d45e7391d8cc21b00e5dd267936cb9d2`

## Conditional co-occurrence on OpenML

15384 (17d710d) discretized numeric features by observed quantiles,
then averaged the class posteriors with each observed predictor as
parent in turn. Back off to class-conditional child frequencies with
16 pseudo-observations. For numeric targets return the posterior
average of training bin means. No observed parents gives the prior.
Checked the four XOR combinations on CPU and a fully missing row.
Use `python -m experiments.imputation.latent_report dependence`.

All 90 masks matched. Mean 2.028 s on H100. Adaptive blending gave
.53175/.63914/.73782 and 65.75/62.95/58.79%. All three numeric
errors were higher than the one-member control. Reject.

Studio log SHA-256
`66798231b024a34e666366d1b2b4077ff110fdd1c71926041de8c14bc8a316ca`.

### Process isolation and projected-group peer

15388 (a2586d7) gave the peer a persistent spawned process on the same
H100. The main process fits both primary contexts in one batch. All
128 records passed, with relative loss drift ≤5.46e-10 on 64 paired
cases. This resolves replay but does not isolate the exact mechanism.
Warm p95 including serialization was .263 vs .0977 s (2.69×,
95% CI 2.68–2.86×). First p95 was 8.36 vs 8.26 s. Main and peer
allocated peaks were 2.13 and 1.86 GB separately. This covers seed zero
of eight datasets. Use
`python -m experiments.imputation.companion_audit --isolated`.

15392 (a17607d) used an extra TabSil model restricted to columns
outside a common missing block, scoring only the affected 22,506 rows.
Measure 45 cases and combine with 147 unchanged half-blend forecasts
from 15353. Run `python -m experiments.imputation.latent_report blockpeer`.
A quarter weight gained 4.293% vs native and .052% over the previous
policy (CI .007–.124%). Equal weighting gained 4.307% vs native and
.065% over the policy (CI −.018 to .188%). Both won 8/8 with 8/192
harms over 1% and none above 5%. Three calls at most. Timing from
15388 does not apply to this extra peer.

Studio log SHA-256 in order

* `20ea843bbed3e68e6e63aa3e31a6b8ea64055f9d8f9b382d6493e693a2ef0da6`
* `17a432933054693d28b3ba0c00dd1312f1f6bc32a4ea19689fda6aae78906d75`

## Numeric repetition and long-table mask matching

15419 (34d4445) exposed log support counts for repeated numeric values
to the primary estimator. Exclude each target before deriving counts
and exclude the current training row from its own support. Duplicating
queries leaves features unchanged. All 90 masks matched. The geometric
pool gave .55245/.64659/.74148 and 65.70/63.36/58.74% with mean
3.080 s. Reject. Run `python -m experiments.imputation.latent_report frequency`.

15422 (6d6c6da) tested two single-member full-context Causilo calls
on the five long tables. Seed 137 alone produced identical losses to
seed 42 in 30/30 cases. The intervention at seed 137 preserved one
third of training rows and added only enough query gaps to the other
two thirds to match per-column rates in that subset. Existing training
gaps remain missing. The trial recorded all three forecasts together.

The equal blend improved on the two-seed control by 1.392% (95% CI
.813–2.150%) but lost .366% against the existing router (−.221 to
.953% loss). At 75% weight, gain vs native reached 1.613% with three
harms above 1%, still .113% behind the router. Matched shifts showed
less than .03% mean improvement each. Keep the router. Maximum first
time 15.64 s, single warm samples .872–2.43 s, peak 8.68 GB. Run
`python -m experiments.imputation.tall_report --match`.

Studio log SHA-256 for 15419 and 15422

* `9f249dbe37bd875280843959b298ed8aa88b7c8d6dc0e684d11b8767dd589ed9`
* `413dbb339c7d209a10407d2f7b17e343f95b7808327b12ff4a24695889c4b122`

## Replicated numerical expressions

15444 and 15445 (21446df) tested sums, differences, products and ratios.
Compare each candidate's explained squared variation against both
individual inputs on two disjoint halves of at most 1,024 training rows.
Keep at most two pairs improving by .025 or more in both halves.
Exclude the target before feature generation. All selection uses
observed training targets. Undefined ratios stay missing. Use
`python -m experiments.imputation.latent_report arithmetic`.

* RQ1 matched all 90 masks. Geometric pooling gave .52895/.63622/.73467
  and 65.64/63.41/59.12%, averaging 3.121 s. Retain the prior method.
* RQ2 changed 23/192 cases (14 with two expressions), reusing the
  prior half blend on 124 and the block route on 45. Gain was 4.211%
  vs native, below 4.247%. Nine harms above 1%, zero above 5%.
  The diagnostic job includes an extra unmodified control fit.

Studio log SHA-256 in order

* `2e9c3772057c7f9074a8ce322e2309f011dbf66048316c19035d3f037b4b47f4`
* `fe5b2d5a7de5b0b69bb0f8e1d494147f575908f6ac769ce85854d62c1416d051`

## Full long-table companion

15454 (a676fdc) paired 30 seed-zero cases with 15267/15272. Give
the peer all training rows and predict in a single call. Together
with native this took two calls, 19.16 s maximum first time and
14.56 GB peak. Query batching and context order also changed.
The equal blend improved 1.015% (.401–1.951%) over the sampled
blend but lost .378% against the prior router. A quarter blend
on the 20 native-route cases gained .323% (.168–.466%) with zero
harms over 1% and 5/5 wins. This is exploratory. Reproduce via
`python -m experiments.imputation.tall_report --full`.

Studio log SHA-256
`91b6f670aeaf3f3246bda2c95e0599deb98d9a4054d9e6c4957330a02925b37b`.

## Long-table extension

15471 (eafc802) froze a .25 blend with native confidence protection
for 8,193–40,000 training rows, up to 20,480 queries, 64 predictors
and ten classes. Require a native decision with missing query values
outside the original control. Keep previous decisions elsewhere.
The 26-task extension returned all 650 keys. Reuse the 20 pilot
scores by exact mask, split and device, 536 prior decisions and 94 new
measurements. All 94 new native controls matched. The new cases
showed .393% mean improvement (.163–.722%) with 9/9 dataset wins,
zero harms above 1%, first time at most 17.72 s and peak 14.56 GB.
These are development data. Run
`python -m experiments.imputation.pooled_report --tall`.

All 816 corrupted cases gave 4.208% improvement over native
(2.547–6.142%), 32/34 dataset wins, 32 harms above 1%, seven above
5%. Increment over the projection policy was .054% (.015–.110%).
The best fixed result on 600 complete cases was native. Gain there
was 4.30%, expanded regret 1.14%. No full fixed comparison.

Studio log SHA-256
`ed0c5c8e26b0dd8903bc18af6ae39b18cb2fe6fe4abfa3345226b7059946bcfa`.

## Observed-cell calibration

15456 (29131d4) fit one auxiliary context per target with a random
quarter of the observed labels withheld. Learn ridge corrections
from held-out probability residuals or conditional location, spread
and skew. Apply to a separate full-context fit. Half adjustment
gave .52955/.63859/.73769 and 65.85/63.10/58.89% on all 90 matched
inputs. All three numeric errors increased, and the mean was
4.203 s. Reject. Run `python -m experiments.imputation.latent_report moments`.

Studio log SHA-256
`266285e736996349fd398613f5377abe863365ce57000c2dc27c142c63d780e6`.

### Timing the long-table extension

15507 (5388d48) timed MCAR30 seed 1 on all nine active long tables.
Use `python -m experiments.imputation.tall_report --timing`. All
18 control and policy measurements matched 15471. Each has 20
warm repeats. Aggregate p95 2.250 vs .778 s, 2.892× (dataset bootstrap
2.454–2.929×). The per-table ratios were 3.19× for HR Analytics and
3.32× for online shoppers, above 3×. The largest first time was
11.93 s for the policy and 12.31 s for native. GPU peak 14.56
and 7.59 GB respectively. This timing does not cover the other
shifts or the whole 34-task panel.

Studio log SHA-256
`42575ecef7cd527c63bf2eda2b2e8f5dd8a15a94718223050eeb61a9726e25d3`.

## Reciprocal evidence in reconstruction

15488 (174e857) computes mutual best matches after removing all
agreement and disagreement contributions from the current column.
Only consider unique pairs above the evidence threshold. Score
reliability using the pairs where both target entries are visible.
Across 90 conditions, verified donors gave .53163/.63503/.73393,
65.73/63.50/59.23%, 2.244 s. Yeast alone lost .0321 NRMSE at
10% missingness. The nominal-only version preserved numeric results.

15515 (40d4ac7) requires at least ten observed pair checks on
three quarters of columns and at least 90% overall agreement. Only
then pool compatible observed donors weighted by their joint evidence.
The donor stage activated on nine masks of one table, wine quality
red. All 90 conditions verified. The mean was 2.274 s. Changes are
exploratory. Run `python -m experiments.imputation.latent_report mutual`
and `python -m experiments.imputation.latent_report corroborated`.

| Variant | NRMSE 10/30/50 | Accuracy in percent |
| --- | --- | --- |
| Three-member primary | .52791/.63559/.73521 | 65.65/63.20/58.88 |
| Direct | .52755/.63386/.73344 | 65.68/63.51/59.28 |
| Blend | .52759/.63398/.73362 | 65.68/63.51/59.37 |

Studio log SHA-256 in order

* `4eea43f202e1a784b082801f0aeb7a921241e8f21791eaf8bb372ef79d9360bf`
* `1c0aaf4a1a92b7d35c860774d5361264dbbb3827f34080e209cbcc9418fa8a88`

### Combining the two reconstruction models with compatible donors

15527 (8cb333a) used the geometric rule from 15200 followed by the
donor stage from 15515. All 90 base scores matched 15200 exactly.
Mean H100 time including initial load was 2.945 s. The slowest first
measurement was 20.46 s. Peak allocated memory was 4.71 GB.
Run `python -m experiments.imputation.latent_report joined`.
The direct rule reduced mean NRMSE by .00146 (95% dataset bootstrap
0–.00439) and raised accuracy by .201 points (0–.604). Only one
dataset changed, so the intervals include zero. Keep the accuracy
targets and both higher-rate NRMSE targets open.

| Variant | NRMSE 10/30/50 | Accuracy in percent |
| --- | --- | --- |
| Geometric | .52754/.63557/.73466 | 65.64/63.41/59.12 |
| Direct | .52717/.63363/.73258 | 65.64/63.62/59.51 |
| Blend | .52720/.63377/.73281 | 65.64/63.62/59.58 |

15532 (ae2a65c) tested partial agreement on single and paired keys.
Require at least 48 corroborated row observations and at least 95%
adjusted agreement. Use 15515 direct as control. All 90 cases paired.
Confidence weighting gave .53203/.63535/.73368 and 65.68/63.51/59.28%,
2.329 s. At 10% the largest increases were concrete (+.0283) and
bank marketing (+.0174). Reject. Run
`python -m experiments.imputation.latent_report dependencies`.

Studio log SHA-256 for 15527 and 15532

* `dc8e1a5360ba07a889f9f3786d84af7b4087ced94b8e8bc0e05d0d386039489a`
* `6d6c7f8cd3863c47a84d2dce79cd9defef985c1564d9b62d583ac3d7e5cfafab`

### Persistent peer process on long tables

15528 (8cb333a) passed all 18 replay checks against 15471. Same H100
timing protocol as 15507, with one persistent peer process per task.
Warm p95 including data transfer was 2.171 vs .786 s or 2.764×
(2.390–2.881×), with a maximum per-table ratio of 2.999657×. The
margin on online shoppers is too small to assume future runs will
pass. First time at most 12.78 s, maximum sum of process allocation
peaks 20.05 GB. Use `python -m experiments.imputation.tall_report --async`.
Only MCAR30 seed 1 on these nine tasks has been timed this way.

Studio log SHA-256
`a0b9cfbfb2d43ab252ab893b142a0c2d44e03cecbb2d2bfae22404b840ffacd8`.

## Posterior reliability and selection sensitivity

15554 (0c4f1f1) shrank predictions toward the observed prior using
the two members' positive covariance as a signal proxy and one fourth
of mean squared disagreement as noise. Correlated errors can invalidate
this approximation. The 90 geometric controls reproduced 15527. Half
shrinkage gave .52734/.63363/.73260 and 65.65/63.60/59.53%, averaging
2.910 s including controls. No consistent gain. Run
`python -m experiments.imputation.latent_report reliability`.

15552 (3ee3011) tests an explicitly transductive assumption of stable
feature marginals. Estimate a shared signed slope of extra dropout
against training midranks using the ranks of observed query values.
Shrink unordered level ratios with 16 observations. Set the slope
to zero below a noise threshold. This is a heuristic because columns
can be correlated. For two thirds of the training rows, match per-column
counts between systematic sampling from estimated propensities and
uniform removal. Preserve existing gaps. No query labels or shift IDs
enter this rule. Covariate shift can mimic value-dependent missingness.

Across 48 measured cases, estimating the slope reduced losses by .495%
(.115–.982%) vs random removal. Reusing the 144 unchanged decisions
gave 4.13% on 192, behind the 4.25% projection rule. The slope fired
on 21/24 original to MNAR30 and 0/24 original to MCAR30. On those
21 cases the gain vs projection was .605% (.035–1.319%). Freeze a
nonzero-slope gate for separate verification. Run
`python -m experiments.imputation.latent_report dropout`.

Studio log SHA-256 for 15554 and 15552

* `75624cb8637442e0dd0d69e579a72e15cc00aca2ebf7b5e74c3851127bccd559`
* `b97d29b9009608672b30a020a82579733f86a4d125c1c3f306ffd15566ca93f0`

15568 failed in Studio asset lease verification after three seconds.
No result files were saved. Retain the failed request separately.

### Batch extension and local-rank recovery

15565 (76e5f9a) evaluated the nonzero-slope rule on the other
26 tasks, measuring 52 changes and preserving 598 cases. Combined
with 15552 it changed 69 original-to-MNAR30 cases and four
original-to-MCAR30 cases. The 73 switched cases improved by .80%
over equal-count random removal (95% CI −.15 to 1.87%). The new
job's maximum first time was 16.72 s and peak 14.56 GB, including
the control. Run `python -m experiments.imputation.pooled_report --dropout`.

Across 816 cases, the batch arm gained 4.247% (2.56–6.22%) vs native
and .058% (−.128 to .285%) over the previous policy. It won 32/34,
with 32 harms above 1% and nine above 5% vs seven previously. Random
removal on the same gated cases gained 4.164% with 36 and eleven
harms. On 600 complete cases, the batch arm gained 4.30% over best
fixed and had 1.09% expanded regret. The mask-only path remains primary.
This experiment cannot distinguish a changed distribution of values
from selection on the values themselves.

15578 (aba9964) recovered all 90 masks from the failed 15568 lease
using the original manifest. For each excluded target, rank numeric
inputs on observed training rows, find 24 close training neighbors,
excluding the row itself, and add rank estimates for missing numeric
inputs alongside the unmodified context. Use 15515 donor checks.
Mean 2.445 s, direct .53262/.64583/.74764 and 65.76/63.11/59.05%.
All three numeric errors increased. Reject. Run
`python -m experiments.imputation.latent_report local`.

Studio log SHA-256 for 15565 and 15578

* `14daf45d15a923bf0912c67144e8d419791e74048ed5e04218d24db5deb2bfb7`
* `1364acbc68075a460dc93da2e3e054b0b3d9897fa70693d6e4d3d9a718d47890`

## Reweighting conditional quantiles

15613 (a5a5c14) used 127 conditional quantiles for continuous
targets. Predict up to five distortion-minimizing intervals with
a separate classifier. Multiply each sample's weight by the ratio
of classifier mass to empirical quantile mass in its interval,
clipped to [.1,10] before raising to a power. Pool grouped class
probabilities similarly for discrete targets. Apply the 15515
donor checks after reconstruction. Run
`python -m experiments.imputation.latent_report reconcile`.

| Exponent | NRMSE at 10/30/50% | Accuracy at 10/30/50% |
| --- | --- | --- |
| 0 | .52880/.63564/.73482 | 65.80/63.31/59.20% |
| .25 | .52770/.63374/.73375 | 65.96/63.28/59.24% |
| .5 | .52749/.63285/.73358 | 65.89/63.27/59.20% |
| 1 | .52971/.63400/.73614 | 65.87/63.35/59.08% |

All 90 cases paired, H100 mean 2.857 s including all variants.
At .5 average NRMSE fell .00178 (paired 95% CI .00074–.00301)
vs exponent zero. The change in accuracy was inconclusive. This
does not beat 15527 across all rates.

Studio log SHA-256
`6946f1fa1f308263d5dd57098252259efb191993b486b77bf5068415269f9646`.

## Projected peer extension

15610 (ad0b7aa) preserved 549 decisions and measured 101 changes
in the remaining 26 tasks. Pair them with the 45 changes in 15392.
For rows missing every column of a shared block, run TabSil on
the reduced training and query inputs. Blend at .25 with the
projected primary, logarithmically for classification. The route
uses masks, training data and schema only. Limit to 40,000 training
rows, 20,480 queries, 64 predictors and ten classes. All 146 replay
controls matched both losses and official metrics. 314,863 affected
rows, up to three calls, maximum first time 18.86 s and peak 13.47 GB.
Run `python -m experiments.imputation.pooled_report --block`.

Across 816 cases the .25 blend improved 4.250% (2.566–6.235%) vs
native, 32/34 wins, 31 harms over 1% and six over 5%. Increment
over 15471 was .043% (.004–.106%). The 26-task extension alone
gained 4.237% vs native on 624 cases. The .5 sensitivity gained
4.235% on 816 with 32 harms above 1%. On 600 complete cases
across 25 tasks the .25 blend gained 4.355% vs best fixed (native)
with 1.114% expanded regret, zero excluded zero-loss cases.
The 216 missing fixed comparisons remain unavailable.

Studio log SHA-256
`9d2e6ab616780db4fac50c78657b9f99e8d46f8fd86ea6f4b6c81a2b4e8fc984`.

## Finer intervals and cross-model transport

15651 (9612877) doubled the maximum interval count to ten. All
90 base NRMSE values matched 15613 exactly. At exponent .5 the
result was .52757/.63337/.73357, 65.89/63.27/59.20%. The paired
NRMSE reduction vs five bins was −.00019 (−.00059 to .00020).
Combining the raw mean and the average of within-bin estimates
weighted by classifier mass, with one empirical mean pseudo-sample
in each bin, gave .52738/.63349/.73381 at equal weights. H100
mean 2.949 s, maximum 15.78 s, two batches, peak 2.73 GB.

15660 (8bef2fe) replaced Causilo regression with the midpoint
distribution from TabSil. One Causilo classifier batch covers both
five-bin numeric targets and discrete targets. Keep the geometric
pool for discrete estimates from 15527. Transport the numerical
distribution using the same ratio adjustment as 15613. Across 90
cases the unadjusted estimate gave .53868/.64001/.73797. Exponent
.5 improved to .53575/.63620/.73472 with 65.64/63.62/59.51%.
H100 mean 3.017 s including startup, maximum 18.06 s, at most 22
calls, peak 3.50 GB. Reject both variants. Reproduce using
`python -m experiments.imputation.latent_report refined` or
`python -m experiments.imputation.latent_report cross`.

Studio log SHA-256 for 15651 and 15660

* `c47eb99c585eeff736198d85a144c58a412b39c6e51c5674a4768866bfdebc76`
* `768e89470b026bb3094facb4bdb1c4588f82c92219c16e1f021629c3991cdfe4`

## Another group of missing predictors

15671 (689a0b0) retained the original projection in 15353. Add
a second group only where the first does not apply and at least
5% of queries still qualify. Batch up to three contexts in the
primary model and use the same full peer for both groups. The 147
new controls matched 15353. Preserve the other 45 decisions used
in 15353, prior to the later block extension. Added coverage was
19,018 rows in 124 cases. Two calls, maximum first time 16.78 s
and peak 3.07 GB. A single warm sample per changed-route seed-zero
case gave .417 s p95, without process overlap or a paired timer.

On 192 cases the .5 blend improved 4.271% over native (2.117–6.686%),
8/8 wins, eight harms over 1%, none over 5%, expanded regret .392%.
Gain over control .0265% (.0097–.0452%). Full projection gave
4.271% with one more harm. The modest gain does not warrant a
full repeat before measuring latency. Run
`python -m experiments.imputation.consensus_report second_down`.

Studio log SHA-256
`c00ad6600269d5e29b6a12d686fee500a2462e193db7ec85f87cce9b3d7ce34d`.

## Concurrent reconstruction and limited reuse

15684 (0272749) ran one TabSil process alongside two Causilo batches
on the same H100. Use 63 quantiles for numerical targets with more
than ten levels. Apply the five-bin correction at exponent .5 to
these estimates before the disagreement discount from 15527.
Keep its geometric pool on discrete targets and the same observed
donor checks. The optional assignment rule detects a near-unique
pair of a repeatedly observed group and a numerical target with
11–64 distinct values. It penalizes occupied sites and iteratively
reduces the mass on sites attracting more than one query. No row
order, column name or table ID enters the rule. This assumption can
fail for genuinely repeated observations. Only nine masks on one
table triggered it. Split averages the constrained and unconstrained
estimates on those cells. Other cells retain the combined estimate.

| Estimate | NRMSE at 10/30/50% |
| --- | --- |
| Fine | .52714/.63361/.73258 |
| Combined | .52636/.63138/.73153 |
| Assigned | .52501/.63139/.73156 |
| Split | .52527/.63131/.73153 |

All variants gave 65.64/63.62/59.51% categorical accuracy. All
90 masks matched 15527. Split reduced NRMSE by .00176 on average
(paired dataset bootstrap .00073–.00286). H100 mean 2.666 s
including initial load, maximum 16.25 s, up to 23 calls. Process
peaks were 2.73 and 2.29 GB, measured separately. The 30% and 50%
error goals and all three accuracy goals remain open. This method
is for the small transductive panel. Keep the bounded wide path.
Run `python -m experiments.imputation.latent_report allocation`.
Studio log SHA-256
`d582cf816afb05511be2f1bb61fcb763b109e3df48bf6a540c04b45c17d0c7be`.

## Projected peer timing

15675 (0aa9b6e) timed both arms on the 13 projected pilot cases,
seed zero, 20 warm observations per arm. Pack full and reduced
queries into a single primary batch and run the reduced peer in
its own process. Projected p95 .21061 vs .09920 s, 2.12×. Reuse
the other 51 pairs from 15388 only for a cross-job sensitivity
analysis. Combined pilot p95 .26291 vs .09771 s, 2.691× (95%
dataset bootstrap 2.670–2.865×). Maximum relative drift from the
stored losses was 1.49e-8. No 34-task timing claim for this variant.
Run `python -m experiments.imputation.companion_audit --blocktime`.
Studio log SHA-256
`c505a46c62ad18615fa2c5f846e08897075c91fb54719a9666421562ea08c333`.

## Compatible training records

15692 (644224b) matched the 15392 plus 15353 pilot. Estimate
reliability on up to 1,024 training records excluding each record's
own vote. Require agreement on every jointly visible input and
inverse-frequency evidence above log(training size) + 5. Compare
label agreement against two independent draws from the training
distribution. The strict rule scales the vote weight from zero at
.8 reliability to .8 at perfect reliability. Each query uses its
own observations to predict. Other queries' values and test labels
cannot affect these votes. Search only through 8,192 rows on each
side and 64 columns, with query chunks of 1,024.

41 active measurements, 151 exact replays, all 192 masks paired.
Strict gained 4.554% vs native (2.274–6.978%), eight harms over
1%, zero above 5%, 8/8 wins, expanded regret .395%. Increment vs
4.293% control was .271% (−.002 to .815%). Wine quality accounted
for 12,035 of 12,241 votes. Only one other dataset changed. Maximum
first time 17.49 s, peak 2.88 GB on active measurements. Inactive
cases pay a lookup cost that replay times do not include. Run
`python -m experiments.imputation.consensus_report matches_down`.
Studio log SHA-256
`b802973a582b165efbe5b014b6f32e02bca60e20b8b2496431cc73913a7c4abd`.

## Sharing interval probabilities between predictors

15717 (e42ad36) reproduced the 15684 split NRMSE on all 90 masks.
Use Causilo coarse probabilities to reweight TabSil bucket midpoints
too. At strengths .25/.5/.75 the NRMSE triples were
.52528/.63132/.73168, .52538/.63142/.73198 and .52566/.63168/.73246.
The respective nominal prior exponents −.075/+.075/+.15 gave
65.61/63.56/59.52%, 65.61/63.65/59.46% and 65.55/63.66/59.40%.
The extra distributions crossing process boundaries brought mean
H100 time to 3.178 s. Reject. Run
`python -m experiments.imputation.latent_report shared`.
Studio log SHA-256
`e1597dd21fa3c22d22165db87a0e525987c1b8a465819755a63db73503200331`.

## Training record extension

15719 (df1dbe4) used the strict 15692 rule for the remaining 26
tasks. The training check exceeded .8 and produced votes on 39
cases. Preserve the other 611 including original controls.
All 39 comparisons matched the prior official and primary losses.
Anneal lost .153% over its 15 changes, splice gained .425% on 24.
Maximum first 16.71 s, peak 4.61 GB, at most three calls. The 624
corrupted cases gained 4.249% vs native. Independent of the score
calculation, the policy examines training labels for vote reliability
and uses each query's own visible values to look up matching records.
There is no cross-query feature-distribution fit.

The combined gain on 816 was **4.321%** (2.621–6.305%) vs native
with 31 harms above 1%, six above 5%, 32/34 wins. Increment over
15610 .073% (−.006 to .214%). On 600 complete cases best fixed was
native, gain 4.452%, expanded regret 1.127% and zero exclusions for
zero best loss. No claim of superiority based on four changed tasks.
Reproduce with `python -m experiments.imputation.pooled_report --matches`.
Studio log SHA-256
`e47b319e343d3f554d2cc3b0512cc47591252648b004ad97bad35ab6b5e09d3c`.

## Record matching timing and dispatch

15738 (004c849) reran all 64 seed-zero pilot cases and native,
including reliability checks even when no match passed. Every
case had 20 warm samples per arm. All losses matched the archived
scores (maximum relative drift 1.49e-8). Pooled H100 p95 .28631
vs .10091 s, 2.837× (dataset bootstrap 2.557–3.243×). Wine quality
was the only pilot table above 3×, at 3.377×. The 5.08% gain on this
seed does not establish 5% on all three seeds or on 34 datasets.
Run `python -m experiments.imputation.companion_audit --matchtime`.
Studio log SHA-256
`ba3bf47a16fd15fbe102a8f3b742a4abd6a2b590a72508675f6cfbbaee480d1e`.

The combined experimental entry point in `record_match.policy`
uses the timed small-table route, a full-context long-table peer,
a reduced block peer, or the reference. Rebuilding every split
and mask from the source inputs using
`python -m experiments.imputation.record_match` matched the recorded
branch for all 816 cases. Counts were 408 small, 114 long, 48 larger
block and 246 reference. This checks the dispatch separately from
the per-branch GPU measurements. The 15471 timings cover the
earlier policy only.

## Shrinkage from observed counts or variance

15740 (fe9f617) evaluated the 15684 split predictor with an offset
toward the observed marginal. Use the squared deficit of visible
features relative to training rows, a clipped estimate of excess
total variance, or the larger offset. All 90 pairs matched the same
masks and the mean was 2.978 s. The visible-count rule increased
NRMSE to .52615/.63397/.73513 despite accuracy of 65.73/63.66/59.45%.
The variance rule gave .52867/.63502/.73304, and the joint rule
.52948/.63762/.73660. Reject all three. Run
`python -m experiments.imputation.latent_report weak`.
Studio log SHA-256
`3e348da73715f41e5a18020badfb2c15e29b1e6f1139a9814cec4ae25d38a6ef`.

## Rare numerical and excluded categorical values

15752 (a004ed5) added percentile partitions to at most four targets
whose outer 5% accounted for at least 40% of observed variance.
193 columns across 77 masks qualified. All 90 masks ran in 2.891 s
on average, maximum 16.05 s. Tilting gave .525645/.631411/.731446,
restoring empty bins .525617/.631524/.731590 and averaging them
.525595/.631429/.731479. The tilt gain over 15684 was −.000134
(95% paired dataset CI −.000555 to +.000142). Reject.
Replay with `python -m experiments.imputation.latent_report rare`.
Studio log SHA-256
`15bb911043f1e6aa57cb12fbbe44d324edeb7d5f15921c456204843e167826b0`.

15769 and 15770 (1488609) penalized classes absent in groups of
at least 16 observations defined by one to three of eight predictors.
Unexpected absence under the marginal class frequency increased the
penalty. Conflicts eliminating all classes received no adjustment.
Run `python -m experiments.imputation.latent_report exclude`.

| Exponent | OpenML accuracy at 10/30/50% | Pilot gain | Harms >1% | Harms >5% |
| --- | --- | ---: | ---: | ---: |
| 0 | .656449/.636241/.595051 | 4.554% | 8 | 0 |
| .3 | .656739/.636279/.595028 | 4.587% | 8 | 0 |
| .7 | .657115/.636447/.595028 | 4.574% | 9 | 0 |
| 1.5 | .656639/.636594/.595109 | 4.402% | 13 | 1 |

OpenML ran 90 masks at 3.012 s mean with unchanged numeric scores.
The downstream pilot measured 96 classification cases (13,769 rows
affected) and joined 96 unchanged regressions. Maximum 17.39 s and
3.07 GB. The .3 variant won 8/8 with .381% regret. Its gain over
record matching was .039% (CI −.003 to +.099%). No extension.
Log SHA-256 for downstream and reconstruction respectively
`f55a21ebaadce0f1cd2871dd3e552e2e5f6371b8eb00434581790ba65d3a8793`
and `9433a0dc1f78df55d728a7d7ac8cdb5aba5239e60a5e4d15dcaf60e103db46b9`.

## Conditional spreads

15775 (8cf02a0) used positions 15 and 47 of the 63 Causilo quantiles
and the peer's quartiles in the precision rule from 15231. Keep the
15684 discrete predictions and half allocation correction. Precise
NRMSE .524857/.630867/.731228 improved over .525268/.631306/.731525
by .000382 on average (paired dataset CI .000052 to .000887).
Interpolating halfway gave .525031/.631046/.731344. Replacing the
continuous ensemble term with the primary gave .526261/.632375/.732979.
Accuracy stayed at .656449/.636241/.595051. The four outputs cost
3.024 s mean, 17.40 s maximum for 90 H100 cases, at most 23 calls,
2.73 and 2.29 GB process peaks. Replay with
`python -m experiments.imputation.latent_report widths`.
Log SHA-256
`b3dfb620862beccda50562d7f42e6e3418074968cc977b844508090730cc98e4`.

Retrospective bounds via `python -m experiments.imputation.headroom --through-widths`
use 171 outputs, including duplicates. Selecting after scoring is
unavailable at inference. Even case selection missed all three
accuracy goals on the 63 applicable cases.

| Selection after scoring | NRMSE (90) | Accuracy (63) |
| --- | --- | --- |
| Per rate | .524857/.630867/.731228 | .660358/.636600/.595786 |
| Per dataset and rate | .523074/.629851/.730041 | .663822/.639308/.597296 |
| Per mask | .519171/.628716/.729330 | .669719/.643056/.599508 |

15824 (bdfa390) collected both peer quartiles together and returned
only the precision-weighted result. The 90 paired masks reproduced
15775 within floating-point precision. Mean 3.00852 s, maximum 16.00 s,
same peak allocations and calls. This still misses 3 s.
Run `python -m experiments.imputation.latent_report compact_iqr`.
Log SHA-256
`9d67e46307e7433b21edb1dccdc217cc7dbfde74052aa3dc1f789b26a98c31b6`.

## Binary rechecks

15827 (3cc6edb) repeated up to four frequent near-ties per case in
one binary classifier batch. A pair needed at least 48 examples per
class, ten queries with combined mass ≥.55 and gap ≤.20. Remove the
target from predictors and use only observed examples of those two
classes. There were 212 contexts for 23,391 cells on 63 masks.
All 90 matched the 15775 control. Mean 3.227 s, maximum 15.62 s,
at most 24 calls. Accuracy at weights .25, .5 and 1 respectively
was .658368/.636364/.593955, .657068/.637035/.593777 and
.658036/.635311/.590261. Even the light correction lost at 50%
missingness, with mean gain .032 percentage points (CI −.032 to
+.095). Reject. Run `python -m experiments.imputation.latent_report duel`.
Log SHA-256
`5374981f34efe21993d4f741fe992029b382fafbf5e84cb774aa347c3c2f2b68`.

## Disjoint context corruption

15839 (358e9c6) altered a separate third of training rows for Causilo
on diffuse excess gaps. The peer retained its existing third and
the projected subgroup remained fixed. Preserve existing gaps and
use the same rank tilt. Replay via
`python -m experiments.imputation.latent_report complement`.
48 measurements covering 39,468 queries matched the original scores,
with 144 exact replays. Maximum time 16.61 s and peak 3.07 GB.

| Eight-task pilot | Gain vs native | Harms >1% | Regret |
| --- | ---: | ---: | ---: |
| Original | 4.554% | 8 | .395% |
| Disjoint, 75% peer | 4.562% | 9 | .404% |
| Disjoint, equal weights | 4.604% | 9 | .389% |
| Average original and 75% | 4.575% | 9 | .394% |

All four won on eight datasets with no harms above 5%. Equal weights
improved on the prior policy by .069% (dataset CI −.012 to +.169%).
No expansion given the small effect, additional harm and remaining
gap. Log SHA-256
`ad58977274fb7440cb11514ce551f1bf363bfb4092763a2bf07320930b6f5b5a`.

## Ordinal numerical targets

15851 (ed18438) added a binary exceedance classifier per boundary
of discrete numeric columns with 3–10 levels, at least eight examples
at each extreme and at most 12 extra heads per table. Integrate the
tail on the observed grid. Measured 22 masks, exactly joined the other
68 from 15824. The measured subset averaged 3.58 s, maximum 18.97 s.
NRMSE at weights .25, .5 and 1 was .524811/.630893/.731222,
.524793/.630957/.731237 and .524841/.631200/.731331. The .25 weight
changed NRMSE by −.000009 (CI −.000056 to +.000043), with accuracy
unchanged. Reject. Run `python -m experiments.imputation.latent_report ordinal`
for the full panel. Raw report scores cover the 22 changed cases.
Log SHA-256
`be0d92c1b1691a323300cfbe6ec1b10c9b8fbfd14fdb2db3deee13f1c43967c3`.

## Single-threaded workers

15858 (4420e3e) limited each process to one OpenMP and BLAS thread
and started computing compatible-record evidence before waiting for
the peer. The full 90 H100 masks reproduced the 15775 precise scores
to floating-point precision. Mean 2.71446 s including first model load
and scoring, maximum 16.98 s. At most 23 calls, process peaks 2.73 and
2.29 GB. These times come from separate jobs, so differences include
machine variation. Use `lean_open.yaml` for the current small-table
candidate and `python -m experiments.imputation.latent_report lean`
for verification. Keep the separate bounded route for wide tables.
Log SHA-256
`5454ee613e400853f7a460deaeb3cde00a9d257f9d9b27ff5463f41c0c127358`.

## Held-out rule checks

15882 (d51caf5) used three training folds to grow depth-six trees
on two folds and check each leaf on the other. Abstain unless every
split is observed, at least 12 check rows reach the leaf, agreement
is ≥98% and the class prior predicts at least four mistakes. Unseen
categorical values cannot support a rule. No labels from query rows
enter the checks. Replay via `python -m experiments.imputation.latent_report leaf`.

80 measured classification cases, 112 replays, 4,724 affected rows.
Maximum 17.06 s and peak 3.07 GB. At weights .2, .5 and .8, gain was
4.549%, 4.533% and 4.503% vs 4.554% unmodified. Harms over 1% were
8, 10 and 10 of 192, none over 5%. All won on 8/8. Reject all three.
The seed-zero OpenML applicability check found eligible rows in only
2/7 categorical datasets at 50% missingness. No OpenML score claimed.
Log SHA-256
`1a42d9ceecfd481cbdcae8adbf9e13934de057280ef6fbec1d5ea2c1f4987c37`.

## Masked kernel peer

15902 and 15903 (fd7683a) used centered indicators for categories
and a nine-point piecewise linear basis for numerical ranks. Missing
and unseen entries map to zero. Fit a cubic kernel ridge model on
up to 2,048 training rows and 64 predictors. The feature map stays
fixed while computing leave-one-out residuals by the inverse diagonal
identity. Select one of three penalties on training responses only.
Scale the blend by the square root of explained variance, clipped to
[0,1]. Each reconstruction drops its own target before encoding.
Run `python -m experiments.imputation.latent_report kernel`.

| Weight cap | OpenML NRMSE | Accuracy | Pilot gain | Harms >1% |
| --- | --- | --- | ---: | ---: |
| 0 | .524857/.630867/.731228 | .656449/.636241/.595051 | 4.554% | 8 |
| .08 | .525902/.631498/.731529 | .656841/.635745/.595191 | 4.289% | 15 |
| .25 | .532017/.635693/.733875 | .656394/.636572/.594937 | 3.075% | 35 |
| .50 | .547931/.648070/.741284 | .654819/.636330/.595289 | .165% | 71 |

The 90 OpenML pairs averaged 3.252 s, maximum 17.62 s and process
peaks 2.80 and 2.29 GB. Even .08 raised NRMSE by .000659 (CI
.000251–.001114). The downstream pilot measured all 192 cases,
maximum 16.96 s and peak 3.07 GB. At .08, incremental gain was
−.315% (CI −.662 to −.048%). Reject for both tracks.
Studio log SHA-256 in order
`7d3ba211264d1a5ca0d56a30274f486be2afc1631c39fe049fb5b5cb14339c51`
and `12018162c1172ef072d6e1770bdcaed5a95273657340c6d88f4ee80aa3daf558`.

## Calendar-aware prediction

Six of the 816 record-matching cases lost more than 5% against
native. All six belonged to Marketing_Campaign, which had a training
date column stored as 609 categories. This motivated an exploratory
schema correction. The affected task had already been inspected.

15915 (87f1379) screened the 648 classification cases after masking.
For small-table classification only, require at least 64 observed
training strings, 16 distinct dates and complete conformity to valid
YYYY-MM-DD. Convert these fields to days since 1970. Invalid new dates
become missing. Selection uses neither field names nor query values.
The evaluator also scored native on the same transformed inputs.
Run `python -m experiments.imputation.calendar_report`.

There were 24 changed cases on one task, 624 exact classification
replays and 168 unchanged regressions. Raw policy and native losses
on those 24 cases reproduced their controls. Maximum 15.30 s for
the four predictions combined, peaks 1.74 and 1.61 GB. Converted
native vs converted policy on that task averaged .26644 vs .25601
log loss and .09635 vs .09166 official 1−AUC.

| Comparator | Gain on 816 (95% dataset CI) | Worse by >1% / >5% | Wins | Best fixed gain / expanded regret on 600 |
| --- | --- | --- | --- | --- |
| Original native | 4.506% (2.831–6.462%) | 20 / 0 | 33/34 | 4.703% / .975% |
| Native with same date encoding | 4.472% (2.811–6.422%) | 20 / 0 | 33/34 | 4.656% / .978% |

Best fixed remains native on the 25 complete tasks. The second
comparison replaces only the native arm in the fixed set. No
zero-denominator exclusions. The 216 missing expensive comparator
scores remain unavailable. Increment over 15719 was .174% (CI
0–.521%). This gain depends on one task and misses the 5% target.
Studio log SHA-256
`255cdc22a3ecdf5576b29cd9d3aaac29d1a97d6f49c0cd68f1bc9c27a61a8038`.

15944 (066e89b) repeated the changed task only, seed 0. Each of eight
shifts had 20 warm measurements per method with rotating first arm.
All 24 loss checks matched 15915. Pooled p95 was .24436 s for the
policy, .08789 s for native and .09187 s for native with date conversion.
Ratios were 2.780× and 2.660×. Policy first-call maximum 10.94 s and
at most two calls. This timing does not cover the other 33 tasks.
Replay via `python -m experiments.imputation.calendar_report --warm`.
Log SHA-256
`b18c2a389ad3fe3c5a036e2264803a3702e018f059a644c47ee5f89f42ea88ac`.

Run `python -m experiments.imputation.headroom --calendar` to compare
12 complete loss series. These include native and calendar native,
the earlier adaptive and router paths, 4.04% and 4.32% policies,
the calendar policy and five substitutions of projection weights
on eligible cases outside the changed date task. After seeing the
true losses, the best per dataset, per dataset and shift, or per
mask gave 4.565%, 4.661% and 4.729%. These are retrospective limits
for this specific set. None is deployable. The largest room over
the calendar policy was .576 percentage points on MAR to block.

## Expected root loss

15932 (5f231de) computes a single reweighting step on each conditional
distribution. For a candidate value, substitute its squared deviation
from the observed mean in the scale estimate and its squared residual
from the baseline prediction in the root loss. Hold all other missing
cells at their posterior expectations. Regularize with one observed
variance and compute the change in conditional mean. Continuous
outcomes use the primary quantiles clipped to observed bounds and
discrete numeric outcomes use the pooled class probabilities.
No held-out values enter the calculation. Categorical scores remain
.656449/.636241/.595051. All 90 H100 cases completed at 2.879 s
mean, maximum 15.72 s, 23 calls at most and peaks 2.73 and 2.29 GB.

| Correction | NRMSE 10/30/50 |
| --- | --- |
| Control | .524857/.630867/.731228 |
| Scale alone | .524913/.630869/.731218 |
| Root alone | .524499/.630699/.731121 |
| Both | .524569/.630706/.731131 |
| Twice joint displacement | .524490/.630585/.731116 |

The doubled shift improved the mean by .000254 (dataset CI
.000049–.000510). It misses two numeric targets. Replay with
`python -m experiments.imputation.latent_report normalized`.
Log SHA-256
`24711c7e2a7abdbb7203ab05da482b88a53ef78fb0d5af0ccc03a1c9336b7abc`.

## Effective residual count

15961 (f22ad2d) repeated root-only weighting on 90 masks. Correlation
between hidden errors may reduce the effective number of independent
terms. Scale the expected residual contribution of other cells by
min(1, cap / number of other cells), retaining the candidate's own
squared error. The root-only control reproduced 15932. H100 average
3.077 s for six outputs, maximum 18.58 s.

| Variant | NRMSE 10/30/50 |
| --- | --- |
| Twice root displacement | .524326/.630559/.731076 |
| Cap 16 | .524209/.630590/.731573 |
| Cap 64 | .524317/.630431/.731130 |
| Cap 128 | .524440/.630503/.731069 |

15984 (5c0f115) ran only cap 64. All 90 scores reproduced the sweep.
Mean 2.871 s, maximum 17.05 s, 23 calls at most and peaks 2.73 and
2.29 GB. NRMSE improved .000358 vs 15858 (CI .000057–.000688).
Relative to 15932 strong, the average reduction was .000104
(CI −.000006 to +.000227), with a .000014 increase at 50%. Select
on mean NRMSE for exploration. Accuracy unchanged.
Run `python -m experiments.imputation.latent_report risk_cap` and
`python -m experiments.imputation.latent_report cap64`.
Log SHA-256 for 15961 and 15984 respectively
`217c8e47b100bef52554d61355cbce4cacc21abcf29f8d8a553c30001c90ae24`
and `3b265bff0c60ea2635ed4f4cbd47b80362b6dacafdbfba804b687792249cb4db`.

## Continuous scores for nominal responses

15966 and 15968 (d4f738b) allocated normal-score intervals according
to observed class counts, ordered by the leading direction of class
centroids. Rank training rows within a class by a ridge projection
of observed predictors. Decode 127 conditional quantiles by counting
their class intervals. The reconstruction omits the response column
from all predictors and revisits up to four uncertain columns.
Run `python -m experiments.imputation.latent_report probit` and
`python -m experiments.imputation.consensus_report probit_down`.

15966 measured 63 masks with 180 extra contexts and joined 27
numeric-only replays. Mean 3.517 s on the measured subset,
maximum 18.17 s. 10% auxiliary weight gave accuracy
.658810/.636867/.594212, up .072 percentage points overall (CI
.021–.121) despite a decline at 50% missingness. 25% and 50%
weights gave .657886/.636048/.592414 and .657061/.633221/.590492.
15968 measured 96 classifications with 96 regression replays.
Maximum 20.46 s, peak 4.28 GB. Pilot gains of 4.355%, 3.906% and
2.783% fell below 4.554%, with 10, 15 and 49 harms over 1%. Reject.
Log SHA-256 respectively
`be0cea9cb2af7bccbfbeb5eb1e61dc140e8622d19034461b87d900be067828a3`
and `f57db24eba4e8167b57b8dcc381d28b789117145370c552eccdced1586ea495d`.

## Focused categorical predictions

16021 (17bebfb) shared the 63-quantile regression batch with up
to two nominal responses per table. Each needed at least eight
queries with 75% of other fields visible, representing a quarter of
its missing rows. Choose high impurity times coverage, ignoring
ties at the cutoff. Use 10% auxiliary weight on eligible rows only.
The 72 added contexts across 42 masks covered 13,798 queries.
All 90 H100 cases reproduced cap 64 numerical scores.
Accuracy .657702/.636297/.595051 improved by .044 percentage
points (CI −.008 to .120). Mean 3.028 s, maximum 16.16 s, up to
23 calls. Retain 15984. Run `python -m experiments.imputation.latent_report focused`.
Log SHA-256
`7ead01a64db40f56d1ec5adba74600da43c2a09ad13474f8d3faa21b1f47535a`.

## Concentrated familiar gaps

16028 (18fb291) ran the calendar policy on the two previously exposed
external panels, using the same OpenML manifests and seeds 20–24.
Of 210 cases, 165 needed new forecasts and 45 followed unchanged
reference paths from the earlier companion. All replay keys matched.
Maximum 14.79 s. Parent and worker peaks 4.30 and 7.86 GB.

Natural gaps on the first ten datasets exposed a severe failure.
Against native, the unguarded policy lost 15.91% on average (CI
−48.42 to +.98% gain). There were 21/50 harms over 1%, ten over
5% and only 4/10 dataset wins. On OpenML 24, native mean loss was
.00000502 and mean relative deterioration 161%. Keep this task
and all five seeds. Run `python -m experiments.imputation.calendar_report --external`.

[Guarded policy](support_guard.py) limits risk on eligible small
classification tasks. Require mean positive excess missingness below
.05 and either the existing sparse test or effective support below
75% of columns. Effective support is squared mean divided by mean
square of column-wise maximum train/query missing rates. On those
cases use the 15328 probability floor with exponent 1.009. Otherwise
keep the calendar policy. Only observable masks, training labels
and the schema inform this dispatch. The rule was selected after
inspection and is exploratory.

Rebuilding all 648 TabArena classification cases reproduced split
and mask digests with zero changes. All 168 regressions bypass this
guard. In the external replay 55 natural cases switched to the
previously measured protected forecast. Neither dropout panel changed.
Regret uses the lowest loss among the five fixed controls and policy,
also including QDMAC-style Causilo where available. No zero best
losses were excluded.

| Exposed evaluation | Gain vs native (95% CI) | Harms >1% | Wins | Regret |
| --- | --- | ---: | ---: | ---: |
| Original natural gaps | .064% (.014–.112%) | 0/50 | 8/10 | 3.69% |
| Original CC18 panel dropout | 12.19% (6.87–19.03%) | 2/75 | 15/15 | .99% |
| Additional natural gaps | .023% (.012–.035%) | 0/10 | 2/2 | 2.90% |
| Additional CC18 panel dropout | 18.69% (11.89–26.55%) | 1/75 | 15/15 | .037% |

All four have zero harms over 5%. The first dropout panel gain vs
QDMAC-style alignment was 2.74% (CI 1.22–4.05%). Indicator was best
fixed on the additional two natural tasks, ahead by 1.95%. Elsewhere
native was best fixed. Rebuild with the experiment dependencies,
verified data and `python -m experiments.imputation.support_guard`.
16028 log SHA-256
`1aa168fac0ef392d7c0b875846f9cc1b02499a38db75aa76a7c06654e9574ecb`.

## Early exit on familiar masks

16054 (dde2829) ran both predictors on 12 natural-gap datasets,
seed 20, with 20 warm repeats. The integrated guard reproduced
all 12 protected losses exactly against the earlier replays.
The matched native branch normalizes probabilities in float64.
Two of 12 historical raw native losses differed beyond relative
tolerance 1e-5 and absolute tolerance 1e-10. Maximum difference
9.46e-8 absolute, .114% relative. This changes wins near zero.
Against normalized native the original ten tasks gained .06333%
with eight wins and the additional two gained .01739% with one tie.

The ten-task warm p95 was .650 vs .157 s (4.15×), missing the 3×
goal. The additional two gave .148 vs .082 s (1.81×). Maximum first
times were 16.59 vs 1.41 s and peak allocations 9.07 vs 3.65 GB,
two calls vs one. Run `python -m experiments.imputation.support_guard --warm`.
16054 log SHA-256
`23315f755fe2ba86c463704992ac5ec1cfbd9f667c67cdff17af3c8b837ee40e`.

5bd4618 skips the second prediction when the familiar-gap guard
applies and training exceeds 4096 rows. This threshold follows a
timing inspection. CPU replay changed five seeds on one natural
task, no cases on either injected panel, and none of 648 TabArena
classifications. The 168 regression cases bypass this guard.
Using existing normalized native predictions for the bypass,
gain is .06291% (95% dataset CI .01275–.11086%), seven wins
out of ten. With historical native the gain is .06394%, eight wins,
zero harms over 1% in 50 and regret 3.691%. The other two tasks are
unchanged. This is exploratory and misses the gain and regret goals.

16070 (5bd4618) remeasured both arms on the changed task with 20
warm predictions each and retained the other 11 pairs from 16054.
All 24 normalized losses equal the expected values exactly. Combined
seed-20 warm p95 on ten tasks is .2745 vs .1586 s (1.73×), passing
the latency gate. On two additional tasks the ratio remains 1.81×.
Maximum first times were 16.59 vs 11.88 s and peak allocations 3.28
vs 2.99 GB. First times depend on which model ran first in each job.
This timing combines two H100 jobs. It does not measure the cost
of the guard on TabArena or on either dropout panel.
Run `python -m experiments.imputation.support_guard --early --warm`.
16070 log SHA-256
`e60d528343e5169d7e8bacfc86643f0b8c21ae508675c0c7e9d3cd1df9b3d6ce`.

## Matching stable subsets of a design

16074 (824aecc) screened pairs with at least two shared values
and combined log rarity above log(row count) + 2. Remove the
current output's contribution before checking stable columns.
For numerical targets require 97% agreement on observed pairs,
small squared error relative to variance, diverse support and
unanimous votes. This small-table experiment reuses quadratic
matching statistics and never runs on wide inputs.

All 90 H100 controls reproduced 15984. The rule proposed 4169
values across 18 cases on three tables. Mean sweep time 3.271 s,
maximum 17.37 s. Full replacement gave .52636/.63056/.73127.
Half weight gave .52515/.63038/.73118. On concrete at 10%,
half weight increased mean error by .00834. The mean NRMSE
increase across datasets was .000279 (CI −.000001 to .000823).
No categorical predictions changed. Reject both variants.
Run `python -m experiments.imputation.latent_report modules`.
16074 log SHA-256
`ef89ec63c1a6386fc89cdcb89b060ca6d5c58c30b7d748e1be5b049c29939fca`.

## Inverting conditional quantiles

16079 (1530663) omitted the companion runtime for a new command.
All 96 regression cases failed before scoring. There were 96
classification replay markers. 16087 (90ec86a) fixed the launch
path and added a routing test. The recovered 96 regression cases
match all failed split, seed, shift and mask keys. Classification
uses the original record-match control without new predictions.

Each additional context uses seed 137 and 127 central quantiles
on one of three response scales. Estimate the conditional mean by
inverting each quantile before averaging. The arcsinh transform
uses training median and absolute deviation. The normal-score
transform uses average training ranks and linear interpolation
on training support. All three respect the training range. Reuse
the mask-dependent projection or thinning for every scale.
Run `python -m experiments.imputation.latent_report scale`.

| 192 pilot cases | Gain vs native | Harms >1% | Expanded regret |
| --- | ---: | ---: | ---: |
| Original | 4.554% | 8 | .395% |
| Raw, 20% blend | 4.565% | 8 | .352% |
| Arcsinh, 20% | 4.567% | 8 | .355% |
| Normal scores, 20% | 4.568% | 8 | .351% |

All four won on eight datasets and had no harms above 5%.
The normal-score gain vs raw at equal cost on four regression
tasks was .00750% (dataset CI −.00027 to .02064%). All half
blends fell below 4.48%. Maximum first time 20.25 s, peak 4.09 GB.
No extension. This comparison uses the exposed eight-task pilot.

Studio log SHA-256 in order

* `dab9bd1aadd9f5c82d452bf5a3485cc7816f8fec980d083e737948e5e8fe785d`
* `f5874d2929d6f58757e8ba999d207b3be09e148c4a3153c976ff74727e4ec90c`

## Integrating missing predictors on a fitted tree

16097 and 16098 (a33a922) fit a maximum-weight tree on training
predictors. Each edge uses co-observed discretized mutual information
with a leading independence bias correction. Fit class-conditional
transition tables with smoothing toward pooled transitions and
class marginals. Sum over missing or unknown inputs before mixing
probabilities. Only observed responses enter the fit. The numerical
binning and support come from the same context. Class lists beyond
32 retain the primary predictions. Run
`python -m experiments.imputation.latent_report marginal` and
`python -m experiments.imputation.consensus_report marginal_down`.

| Tree weight | OpenML accuracy in percent | Pilot gain | Harms >1% / >5% | Wins |
| --- | --- | ---: | ---: | ---: |
| 0 | 65.64 / 63.62 / 59.51 | 4.554% | 8 / 0 | 8 |
| .08 | 65.78 / 63.48 / 59.42 | 4.212% | 15 / 1 | 8 |
| .25 | 65.79 / 63.32 / 59.13 | 3.072% | 28 / 12 | 7 |
| .50 | 64.88 / 62.09 / 58.56 | .564% | 56 / 22 | 5 |

OpenML reproduced the 15984 control on 90/90 and all numeric
scores were unchanged. Mean time was 3.194 s including the sweep.
At .08 the mean accuracy change on seven tables was −.031 points
(CI −.158 to +.105). The downstream screen measured 96 classification
cases and retained 96 regression controls. Maximum first measurement
18.96 s, peak 3.07 GB. At .08 the relative change in gain vs the
pilot control was −.382% (CI −1.065 to −.004%). Reject both routes.

Studio log SHA-256 in order

* `cee13397216c01a114fc4188f6ba1279c50744b7314bb22d7e9a082caa1ef141`
* `791a64a79ffe918c9b399890adfae23e584dba859388fed0528fe50368c05c9a`

## Numerical support envelopes

16099 (2517f51) failed during Studio controller setup with a
timeout. Zero scored cases and no downloadable files.

16105 (0baf386) used the same committed manifest on a replacement
request. On numeric pairs with at least 128 joint observations and
absolute correlation of at least .45, determine support bounds along
24 slopes. Expand each face by the gap to the second extreme. Skip
extrapolation, highly concentrated targets and empty intersections.
Limit adjustments to .1 observed standard deviations. Compare
projection of the point estimate to the mean shift from projecting
conditional quantiles, including a quarter-step arm. CPU screening
on seed zero showed rare large violations, so these are empirical
bounds and the result is exploratory.

| Prediction | NRMSE at 10 / 30 / 50% |
| --- | --- |
| 15984 control | .524317 / .630431 / .731130 |
| Point estimate | .524366 / .630458 / .731144 |
| Conditional quantiles | .524400 / .630467 / .731130 |
| Quarter step | .524358 / .630441 / .731126 |

All 90 controls matched. Mean 2.926 s including the sweep, maximum
16.85 s. Accuracy unchanged. The smallest mean increase in NRMSE
was .0000155 (CI .00000048 to .0000320). Reject all three.
Run `python -m experiments.imputation.latent_report envelope`.
16105 log SHA-256
`abd5388fbdedbbe1961a8c485e45f71f9b6a9cc120119d25a8093829fe5f5abe`.

## Development gain by prediction path

Run `python -m experiments.imputation.calendar_report --routes`
with the archived inputs and verified ledgers. This rechecks all
816 masks and splits. Group the original native comparison by the
actual prediction path before adding the natural-gap safeguard.
The safeguard did not change these 816 predictions.

| Path | Cases | Mean relative gain | Harms above 1% |
| --- | ---: | ---: | ---: |
| Small | 408 | 5.130% | 9 |
| Long | 114 | .384% | 0 |
| Larger block | 48 | 7.803% | 0 |
| Reference | 246 | 4.738% | 11 |

These are case means. Different paths apply to different tasks and
shifts. The gaps between rows do not estimate causal effects of
switching paths. The reference makes no change to native on matched
shifts or MCAR10 to MCAR50. This motivates testing a compressed
second context on wide inputs for those four shifts.

## Wide classification with replicated feature selection

16110 (7579371) estimates class associations separately in two
training halves drawn from at most 12,288 rows. Bin continuous
predictors by training ranks and treat missingness as its own level.
Rank by the inner product of smoothed standardized deviations from
independence. Fit a second Causilo classifier on 48 selected columns
with seed 137. Retain the full-context base if its peak probability
exceeds .999. This uses no query values to select features.
Run `python -m experiments.imputation.screen_wide --compare`.

All eight H100 native scores matched 15256. MCAR10, MCAR30,
MAR30 and MCAR10 to MCAR50 used seed zero. At 25% peer weight,
HIVA lost 2.315/.555/1.188/11.900% and KDD gained
.471/.214/.252/.161%. Reject for sparse binary tables. Maximum
first measurements including native, peer and scoring were 18.94
and 18.35 s. One warm MCAR10 observation per table gave 4.70 and
7.53 s. Peak allocation 53.58 GB. No repeated p95 claim.

16110 log SHA-256
`399b98ec8506455c4c8b9e7405553d6856d1a9bd77a41e0bb51e672388a75c81`.

16139 (2d3fb74) retained 25% for mixed, wide classification only.
Limit the method to 65–4096 columns with at least eight having
over two observed levels, 2–10 response classes, at most 40,000
training and 20,480 query rows, and the native mask route. Require
at least 3% gaps in 90% of columns in both batches and under five
points mean positive reduction in gaps. These development choices
follow the HIVA result and mask inspection. They use no test labels,
dataset names or shift IDs at prediction. Rebuilding all nine mask
pairs on each seed for the three mixed tables selected four per seed.
Two other wide tables were binary. The wrapper is experimental.

All 32 additional H100 cases matched the earlier native losses.
This includes two more KDD seeds and all three seeds of MIC and
coil2000. Mean relative improvement averaged by table on new cases
was .215% (CI −.0034 to .4874%). Maximum first measurement 18.52 s
including the baseline and scoring, maximum secondary stage 4.76 s,
peak 53.58 GB. The gate runs before the timer. With the four KDD
cases from 16110 the 36-case gain was .227%, zero harms over 1%.
KDD gained .275/.277/.043% by seed. MIC gained .487% overall and
coil2000 lost .0034%. Run
`python -m experiments.imputation.screen_extension --compare`.

Replaying these 36 branches against 780 unchanged calendar outcomes
gives 4.5160% gain (CI 2.838–6.475%), 33/34 wins, 20/816 harms above
1%, none above 5%. Native with matched date conversion gives 4.482%.
Best fixed gain 4.713% and expanded regret .973% on 600 only.
The incremental gain vs calendar is .0100% (CI −.00010 to .02732%).
This is too small and uncertain to promote. Neither a fresh panel
nor end-to-end timing of the combined wrapper is available.
Run `python -m experiments.imputation.calendar_report --screen`.
16139 log SHA-256
`bc57204c7f98990fd3d4b220446a8fc0b9906d79765eeed005d6d37f932bcde1`.

## Calibrating frozen row representations

16175 and 16177 (0007a29) reserved a random third of the observed
labels, up to 768, retaining every class in the fit context.
A one-member TabSil classifier predicted the held rows and queries.
Read their query representations at the middle, fourth-last and
last attention layers, center on held rows and combine linear and
squared cosine similarities. Fit a regularized correction to held
class probability residuals, divide by bounded class curvature and
limit each logit step to 1.5. The auxiliary predictor sees no test
labels. Reconstruction removes the target input and restricts the
extra fit to two uncertain targets per table with 2–10 levels.

The split control mixes 25% auxiliary probabilities into the prior
prediction. Calibrated applies half a logit step before this mix.
Light and strong instead adjust the prior logits by .15 and .5 steps.
Run `python -m experiments.imputation.latent_report readout` and
`python -m experiments.imputation.consensus_report readout_down`.

| Variant | OpenML accuracy in percent | Pilot gain | Harms >1% / >5% | Wins |
| --- | --- | ---: | ---: | ---: |
| Prior | 65.64 / 63.62 / 59.51 | 4.554% | 8 / 0 | 8 |
| Split | 65.69 / 63.55 / 59.52 | 4.516% | 10 / 0 | 8 |
| Calibrated | 65.46 / 63.48 / 59.28 | 4.449% | 10 / 0 | 8 |
| Light | 65.50 / 63.62 / 59.06 | 4.335% | 12 / 0 | 8 |
| Strong | 65.24 / 62.99 / 58.26 | 2.026% | 60 / 29 | 6 |

All 90 OpenML controls reproduced 15984. The calibration cost
.177 accuracy points vs the split control (dataset CI .070–.307).
No numeric scores changed. Mean sweep time 3.409 s, maximum 18.49 s.
The downstream pilot measured 96 classifications and paired 96
unchanged regressions. Maximum 19.01 s, peak 3.07 GB. Reject both.

Studio log SHA-256 in order

* `92400150d4ff96845d28e1ff7cc6313211fbef8589a242a8b2c4e019714f028c`
* `273596281e912a652b2df4532e17d66bbec81c721dfab8f11a53619d96af9983`

## Differences between related numeric predictors

On the three classification tasks with over 40,000 training rows,
a CPU development check used only the training partition, masking
30% MCAR with seed 0 and reserving 8192 random rows for validation.
Use XGBoost CPU 3.4.1 and `python -m experiments.imputation.large_boost`.
Estimate rank correlation on at most 8192 fit rows. Among continuous
predictors with at least 64 values, append up to twelve differences
when rank correlation exceeds .60, with at least 256 paired values
and positive interquartile ranges within a factor of four.

| Training validation | Added | Raw log loss | With differences |
| --- | ---: | ---: | ---: |
| Customer satisfaction | 1 | .206323 | .206357 |
| Diabetes | 0 | .300102 | .300102 |
| SDSS17 | 8 | .229820 | .201106 |

Given this result the Causilo screen requires at least three
differences. This rule was developed on exposed data. The Causilo
comparison uses a fixed seed and member count in both branches.
For reconstruction, remove the target and construct the differences
on each observed context separately. Leave the TabSil branch intact.

On OpenML (16202), nine Abalone masks and six California Housing masks
changed. The 50% California masks had insufficient pairs. Checking every
mask and the training-side decision on CPU confirmed 15 measured cases
and 75 unchanged cases from 15984. Across 90 cases NRMSE was
.524490/.630618/.731173, up .000134 (paired dataset CI 0 to .000335).
Accuracy was .656042/.635992/.594571, down .038 points (CI −.114 to 0).
Changed cases averaged 4.132 s including initialization, maximum 20.87 s,
excluding preliminary screening. Reject for reconstruction.

For RQ2 (16203), eight of 12 seed-zero cases retained native predictions.
On four SDSS17 masks, native replicated within 1e−5 relative plus 1e−7
absolute tolerance. A quarter, half and full weight on the second
prediction gave .955%, 1.358% and .616% mean gain over native on this
task. Half weight gave 1.499/1.329/.944/1.660% on matched MCAR10,
MCAR30, MAR30 and MCAR10 to 50 respectively. Max cold 15.83 s, peak
16.13 GB. One warm observation of 3.285 s cannot establish p95.
Freeze half weight for two more seeds with a second native seed control.

Log SHA-256 in job order

- 16202 `3232fa667d409b897267300e3e1ad43b62316fe575f8257f4ff4651b2e19e18e`
- 16203 `f9eae4f4a142bc12a440b0dbdbf07c809d51c0a6bdfb50b67adaeee88e67021b`

A CPU check on 72 large classification cases matched original split
and mask digests. The 12 eligible cases are all on SDSS17. The two
additional seeds use a matched two-member native average with seeds
42 and 137. Request 16228 failed device isolation on node-04 in 17 s,
before any predictions. Studio confirmed no saved files. Retain its
receipt and run the unchanged command once under a new request.

## Incomplete measurement intervals

16233 (c0655ae) uses the existing near-unique grid detector. Within
each group, model the sampled levels as a contiguous interval with
unknown endpoints. Exclude groups with visible repetitions or more
rows than possible levels. Estimate a shared distribution over the
intervals in 16 expectation-maximization iterations, allowing missing
group identifiers under independent masking. Balance the conditional
probabilities against these expected level counts. This is a small
table experiment with no additional Causilo calls.

Run `python -m experiments.imputation.latent_report bands`. A CPU check
of all 90 inputs found nine applicable masks on Airfoil. The nine
measured H100 controls matched 15984 and the other 81 cases replayed
by mask and table hash. Mean 3.004 s on the measured subset, max
16.26 s including initialization. Half weight gave OpenML NRMSE
.524941/.630454/.731444, full weight .527261/.631338/.732267. Mean
increases .000320 (dataset CI 0–.000960) and .001663 (0–.004988).
No categorical changes. Reject both. The inferred marginal constraints
lose information about which values are likely for a particular row.
Log SHA-256
`e9657edc88d45978538b6d246afc0bf9c36b2e3ee61ac1229cafeff23ba67518`.

## Large classification extension

16242 (8ed4de0) recovered all eight missing predictions from the failed
16228 request. Reproduce with
`python -m experiments.imputation.calendar_report --differences`.
On observed train and query masks with broad missingness, the new
[differences.predict](differences.py) branch checks the native route,
40,001–100,000 training rows, at most 50,000 queries and 64 inputs,
then looks for three or more correlated pairs. Use a half blend when
eligible. Otherwise delegate to [screen_extension](screen_extension.py).

On SDSS17, gains by seed were 1.358%, 1.231% and 1.130%. The last
eight comparisons improved 1.180% over native and 1.180% over the
same-call native ensemble. Changing the native seed barely changed
the loss (gain .0000015%). This control matches call count but
contributes little diversity. Peak allocation 17.33 GB, maximum
19.03 s including the control and scoring, excluding initial screening.

The exploratory combined panel improves 4.5343% (dataset bootstrap
CI 2.855–6.487%) over native, 4.4998% after matching date conversion.
33/34 wins, 20/816 harms above 1%, none above 5%. The extension adds
.0182 points (CI 0–.0547) on one exposed task. On the 600 cases
with all controls, gain over best fixed is 4.713% with .973% expanded
regret. SDSS17 is outside this subset. Integrated p95 and fresh
validation are outstanding. Focus next on tasks with more than
8192 rows where a separate context can exploit additional examples
instead of changing the seed.
Log SHA-256
`802cd05960f2131819587948ce7e6e7f39abde8f461f8fdd6abf67aa02fce646`.

## Conditioning on a replicated split

[Training split experiment](partition_peer.py). Select one numeric
median or frequency-balanced category split whose response differences
have a positive inner product across two random training halves.
Require a normalized score above .01, at least 24 rows and 8% support
per side per half. Use only rows with an observed splitting variable.
If its value is missing or a context would omit a class, retain the
original prediction. Test quarter and half weights.

* 16251 (cc1255b). Run
  `python -m experiments.imputation.partition_peer --compare`
  with the experiment dependencies. Five exposed long tables, four
  seed-zero masks each. Measured 16 and preserved four with no split.
  Native replicated on all measured cases. Random contexts with the
  same counts and query coverage at half weight lost .260% vs native.
  Conditional contexts at half weight lost .028% (one harm above 1%).
  Quarter weight gained .055% (dataset CI .021–.090%, zero harms),
  yet lost .040–.393% against the existing long-table policy on each
  of the four changed tables. Maximum 15.88 s with controls, peak
  7.47 GB. No expansion.
* 16255 (20f172a). Run
  `python -m experiments.imputation.latent_report partition`.
  Choose up to two categorical targets by total posterior uncertainty,
  exclude the target before splitting, then add at most four calls.
  63 H100 controls matched 15984 and 27 numerical-only cases retained
  their original predictions. NRMSE unchanged. Quarter weight gave
  accuracy .657517/.636642/.594105, mean change +.017 points (dataset
  CI −.010 to +.047). Half weight gave .657881/.635790/.593440.
  The 63 measured cases averaged 5.415 s, max 21.02 s. Even ignoring
  all other cases the sweep exceeds the 270 s total budget. Reject.

Next test a single shared representation of feature interactions
without refitting on smaller contexts. Keep missing values distinct
from observed zeros. Evaluate gains against the incumbent directly.

Log SHA-256

- 16251 `04a0ad10eb09a394f1d0c5e83c3dd961c368228340017d86c8b6fcfa31ed7d76`
- 16255 `736347173737a863b9e5b601b115a708c66e1c875ae0ad8ff9ff864ec96ecdba`

## Joint frequency features

8129bf0 selects up to four pairs on at most 2,048 observed training
rows by empirical mutual information with an independence correction.
Use at most eight rank bins for continuous features and 16 levels for
categories. Add the logarithm of the observed count divided by the
independent expected count, adding four to both counts. A missing or
unseen operand gives a missing score. Drop the reconstruction target
before fitting the map and keep the TabSil input unchanged.

* 16267. Run `python -m experiments.imputation.partition_peer --lift --compare`.
  Measured 16/20 long cases and preserved four without supported
  pairs. On five tasks the direct replacement lost .091% vs native,
  with two harms above 1%. Quarter and half blends gained .038% and
  .035% vs native, neither with harms above 1%. These blends require
  two calls. Compared with the existing policy on the four affected
  tasks, quarter weight lost .238% (CI .082–.394%), half weight lost
  .242%, direct lost .400%. Peak 8.97 GB and max 14.46 s including
  both calls. Reject.
* 16270. Run `python -m experiments.imputation.latent_report lift`.
  All 90 H100 comparisons matched. Mean 2.869 s and maximum 16.02 s,
  NRMSE .526035/.632168/.731931 and accuracy .655143/.635482/.594764.
  NRMSE increased .001419 (dataset CI .000707–.002201), accuracy
  changed −.078 points (−.181 to +.002). Reject.

Log SHA-256

- 16267 `3e0e7101083964ace103e6dfcc6925c0fedb8fa041524051615705644a8145eb`
- 16270 `0328420005e916dade499dcc49c9e92186b3ef1f17ad4731a428628abb8b14a4`

## Conditional selection adjustment on observed batches

[selection_bias.predict](selection_bias.py) is transductive. Assume
stable feature marginals and use the existing numeric rank shift
and categorical frequency estimates from [dropout](dropout.py).
A distribution change can mimic selective dropout. No scenario name,
hidden feature, or query outcome enters prediction. Only consider
diffuse extra missingness with at most 8192 rows per side, 64 inputs,
10 classes and 2048 unique query masks for conditional adjustment.

Estimate the covariance of training responses with the relative
increase in missingness probability. For each query mask remove the
component explained by the visible propensity scores using a regularized
linear projection. Bound the resulting correction to .4 response
standard deviations or .75 in log probability before normalization.
Zero slope retains the existing predictions. This adds no TFM calls.

16274 (9b21dfb) measured 48 and retained 144 pilot comparisons. The
record-matching control gave 4.554% vs native, marginal adjustment
4.497%, conditional 4.695%, and half conditional 4.747%. Half improved
.201% over control (dataset CI .062–.398%), 8/192 harms above 1%,
none above 5%. Slope activated for 21/24 original to MNAR30 cases
and no MCAR30 cases. Maximum 17.25 s, peak 3.07 GB.
Run `python -m experiments.imputation.latent_report selection`.

16280 (34af9e8) fixed half weight. On 26 previously exposed tasks
the rule activated on 27 cases, with 597 unchanged. Incremental
gain .0082% (CI −.0055 to .0269%). Max 14.79 s including prediction
and scoring, excluding the preliminary slope check. Peak 2.64 GB
main and 4.03 GB worker. No repeated timing claim.

Run `python -m experiments.imputation.calendar_report --selection`.
Verify original losses for 75 measured cases and retain the existing
predictions outside the gate. The 48 active cases include 45 MNAR and
three MCAR cases. Across 816, gain vs native 4.5861% (CI 2.905–6.544%),
4.5517% after matching date conversion. 33/34 wins, 20 harms above
1%, none above 5%. On 600 with complete fixed comparisons, 4.7836%
gain and .9628% expanded regret. No independent confirmation. Keep
the 4.5343% mask-only policy as the primary result.

Even reverting every harmful mask-only prediction to native after
scoring would add only .0869 points on 816. The remaining gap needs
better predictions. The research loop closed with the current candidates.

Log SHA-256

- 16274 `ce78ecbf4c4e232418be5399cee365b8b683414a7aff5ab44ca7e7ef81362533`
- 16280 `8b752cf5f80da22486b2985e196a9c1b3d84d625c3b254256b3bc00bc331aca9`

## Closeout

16294 was cancelled while pending at closeout. Slurm recorded zero
elapsed time. The request remains in the ledger with no scores and
no retry. The proposed 16-case branch timing was never run. The
earlier 1.294× pooled timing applies only to the previous policy.
