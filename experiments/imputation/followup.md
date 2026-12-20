# Low-cost follow-up on exposed masks

The two exploratory jobs used H100. Logs were matched on device,
dataset, shift, seed, mask hash and table or split hash. Use
`python -m experiments.imputation.familiar_report familiar` after
fetching the new scores and the earlier hybrid and router logs.
The original controls and other four shifts retain the decisions
from 14722. Never substitute the router for a failed candidate.

Job 14773 (bd04f89) completed 288/288 evaluations across 96 pilot
conditions. Each trial got one warm replay. The p95 across those
96 samples per method is a screening statistic. Formal per-case
p95 validation needs the full warm protocol. We ranked the top
three predictors with a 16-tree ensemble fit on up to 4096 training
rows, then projected out the highest-ranked predictor missing on at
least 8% of query rows for just those rows. A second single-member
Causilo prediction was averaged equally with native. Query masks
govern eligibility. The predictor ranking uses only training data.

| 192 corrupted pilot conditions | Gain | 95% dataset CI | >1% harm | Wins | Warm sample p95 on 96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Router | 3.16% | 1.37–5.09% | 10 | 7/8 | 0.101 s native |
| Seed pair | 3.16% | 1.37–5.09% | 10 | 7/8 | 0.197 s |
| Projection | 3.32% | 1.50–5.29% | 11 | 7/8 | 0.215 s |

No harm exceeded 5%. The two seeds yielded indistinguishable loss.
Projection gained 0.38%, 0.12%, 0.25% and 0.54% on the three matched
shifts and MCAR10 to MCAR50. This accounts for just 0.16 percentage
points over all eight shifts. SHA-256
`f2b523a0523f1e0128caf9cc35a6ad19035c95804a8ac414b4b9b07d35a67124`.

Job 14777 (1e97c80) tested observed-target feature ranking for
OpenML-10. It split queries based on availability of an important
predictor. A separate context excluded that predictor for the
missing group. This uses two Causilo members per context. All 90
conditions matched 14505. Numeric NRMSE .52722/.63542/.73588 improved
less than .001 at every rate. Categorical accuracy on the seven
mixed tables fell to 65.70/63.23/58.89%. Ranking and extra contexts
brought mean time to 5.57 s. Reject the change. SHA-256
`fec178d67a382499144fb0ced869368ac40cd892738ba31c67119f0dd52088c8`.

Job 14794 (9589b4b) measured all 288 additional scores. The four-member
native control, reversed-order blend and projected reverse blend yielded
3.33%, 3.33% and 3.43% overall, with 14, 11 and 13 harms among 192.
One-replay pooled p95 was .376/.462/.486 s versus .101 s for one
member on 14773. Reject all three on cost. SHA-256
`32281003fa10b994932eab1a7babe6d8441b979576b3e17bde82d372f5fa1216`.

Freeze the two single-member projection from 14773 before evaluating
the other 26 datasets. Apply only when the previous router chooses
native, training missingness reaches 5% and the query has gaps.
Use only masks for this trigger. Include all eight shifts and original
controls. Replay unchanged decisions including shifted masks. Run
one warm repeat on seed zero only. Cap the process at 290 seconds
per dataset and 2400 seconds overall. These tasks have been exposed
to earlier policies. They are held out for this revision only.

## Frozen projection on the remaining 26 tasks

Studio 14805 at 3978126 measured 323 cases, preserved 320 and stopped
before seven KDD seed-two evaluations at the dataset deadline.
The initial extractor skipped untimed replay markers. Re-extracting
the verified log with replay support accounted for all 650 decisions.
Job 14852 at f5e684e ran the seven skipped predictions. The additional
unchanged block marker was ignored. The recovery join requires exact
equality of all seven task, shift, seed, mask, split and method keys.
Hashes for 14805 and 14852 were
`400a370a455f9e9169dc8cac3ec9c13a232b36e9992386ecad151295dc9a9639`
and `9ac6f9382e20a093d58e5a33e896024524437b5bd284dfbf3ee7fec27f511c54`.

Across 624 corrupted conditions the projected policy gained 3.7453%
over native (dataset bootstrap 95% CI 2.02–5.79%). The 26 original
controls are excluded. It won 25/26 dataset means. Seventeen cases
lost over 1% and two lost over 5%. The previous policy gained
3.6995% on these same tasks. The paired increment in native units
was 0.0457 percentage points (CI 0.0189–0.0807). Even the largest
shift increment, MCAR10 to MCAR50, was only 0.219 points. The
5% gate failed. Fixed-method regret is incomplete on these tasks.

The longest measured call including scoring took 25.15 s. Maximum
CUDA allocation was 53.58 GB. Across 113 matched seed-zero cases,
first warm sample p95 was 9.68 versus 4.86 s on the original native
runs (1.99×). This is a cross-job screen. Full repeated latency and
routing overhead on replayed cases remain unmeasured. The additional
native routes on some block and natural masks prevent pooling the
four-shift pilot screening result with this validation as a single
frozen 34-task estimate.

## Why the specialist sometimes selected no rows

In 14805 and 14852 eight classification datasets had zero specialized
rows across all measured cases. On 14854 (be347f4), each of those
eight had a single class among the first 4096 training labels. This
made training-prefix feature importances all zero. The full training
sets had two or three classes. Uniform sampling without replacement
from training rows with RNG seed 42 activated projection in 111/111
new predictions. The job recorded 89 unchanged decisions. It consumed
no query labels during selection. Log SHA-256
`4095a180b240179f2d64b8ddee17c513cc98445c26fe9a1354320d92f8d89625`.

The exploratory splice over 26 tasks yielded 3.7891% (2.04–5.86%),
18/624 harms above 1%, two above 5%, and 25/26 dataset wins. The
increment over 14722 on those tasks was 0.0896 percentage points
(0.0335–0.1686). MCAR10 to MCAR50 improved most at 0.383 points.
Fixing the ranking failure explains only a small part of the gap.
The splice uses the original scores outside the eight affected
datasets. It does not evaluate a uniform sampler on every dataset.
There are no warm repetitions in this ablation. Keep the original
26-task result separate. The pilot and the remaining tasks both
fall short of 5%, even after development reuse.

For audit, run `python -m experiments.imputation.familiar_report`
with one of `reorder`, `frozen_group`, `recovered` or `sampled`.
The latter two use exact replacement joins on the failed and
exploratory subsets respectively. The estimated ceiling printed for
the three choices uses test labels for retrospective analysis only.

For the recovered panel, choosing the smallest loss from native,
router and projected predictions separately in each test condition
would gain 3.8671%. Relative regret against that restricted set
was 0.122%, with zero exclusions. On the exploratory splice the
corresponding oracle and regret were 3.9161% and 0.127%. Neither
point estimate reaches 5% even with hindsight. This rules out
closing the gap on these cases by switching among the three existing
predictions. It says nothing about new prediction models, mixtures
or the full five-method regret criterion.

## Query distribution and block weighting pilot

Run `python -m experiments.imputation.context_report`. H100 job 14869,
commit aeb3895, SHA-256
`eca4a9e3225d2e09e2f25d54411cd11392b20a75daa41bd09e001b38dfe7bc44`.
The eight development tasks produced 200/200 decisions, with 104
unchanged router records, 48 block evaluations and two arms for
48 diffuse conditions. No errors. Original controls are excluded
from the 192 corrupted cases. All keys match the earlier router
and native runs. Each dataset ran in a process capped at 290 s.

### Observed-value batch adaptation

This transductive candidate uses observed query values as well as
masks. It assumes stable latent feature distributions and stable
baseline observation probabilities across splits before additional
dropout. Covariate shift can produce the same observed frequency
change. These observations alone cannot identify the mechanism.

For diffuse gaps, train missingness below 5% and query missingness
at least 15% trigger two matched arms. Random replication appends
one copy of training rows with thinned query masks. The second arm
redistributes the same number of newly hidden observations per
column. Both preserve existing gaps and average native predictions
with predictions from the doubled context, using two calls. No
scenario names or hidden values enter prediction. Train-defined
octiles or categories estimate additional dropout in each bin as

```
clip(1 - (query_observed_bin / query_rows) / (train_observed_bin / train_rows), 0, 1)
```

A count-based screen rejects weak signals. Shrink each estimate
toward the column rate with weight expected/(expected + 20) on
the estimate. Select a fixed number of cells by noisy log odds.
Use the prior router when no column passes. Raw paired predictions
are retained even for a failed signal screen.

Among 24 original to MNAR30 cases, all 24 triggered. Relative loss
fell 1.137% vs random (paired dataset bootstrap 95% CI 0.060–2.351%).
For original to MCAR30, 5/24 triggered. The raw difference was
0.019% (−0.001 to 0.058%). Across 48 paired cases the reduction
was 0.578% (0.049–1.179%). This is an exploratory batch result.
It cannot count toward the mask-only objective.

### Mask-only block weight

An exact mask covering 20–80% of columns on at least 25% of query
rows triggers the block arm. Reserve 20% of training rows, stratifying
classification. Cap the training and validation samples at 1024
and 512. Hide the repeated block in validation, retaining existing
gaps. Choose a projected expert weight in {0, .25, .5, .75, 1}
by validation loss alone. Refit on all training rows. Apply the
blend only on rows missing the block. Weight one won 26/48 times
and zero won four. Validation can retain additional MAR gaps
absent from the query. The new arm lost about 0.46 percentage
points in native units on each of the two block shifts.

| Pilot decision, other cases replayed | Gain vs native | >1% harms | Dataset wins |
| --- | ---: | ---: | ---: |
| Prior router | 3.155% | 10/192 | 7/8 |
| Random duplication | 3.132% | 11/192 | 7/8 |
| Raw transductive | 3.269% | 10/192 | 7/8 |
| Transductive with fallback | 3.288% | 9/192 | 7/8 |
| Mask-only validation blend | 3.041% | 9/192 | 7/8 |

No loss increase exceeded 5%. Across 16 seed-zero first warm samples
per arm, random and weighted p95 were .233 and .238 s vs .096 s
native (2.43× and 2.49×). Block p95 was .321 vs .097 s (3.31×).
This cross-job screen excludes the harness mask check and cannot
certify full warm latency. The mask-only hindsight oracle over
native, router, random and block achieved 3.373%. Adding observed
values raised it to 3.518%. Even this test-informed selection fell
short of 5% on the pilot. Do not expand this revision to 26 tasks.
