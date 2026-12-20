# Binary projection follow-up

Studio 14764 (`b1fcc1a`) reused the three HIVA block masks from
14739 after inspecting their scores. This exploratory ablation is
excluded from the frozen results and the 408-condition summary.
On the same H100 model, verified split and mask hashes matched by
seed. Excluding the 809 jointly missing input columns from both
training and inference retained all observed responses and all
visible query cells. No fallback or TFM calls were needed. Peak
CUDA allocation remained 378,920,448 bytes. Maximum process time
was 33.86 s with one arm. Compare scored times across arms below.

| Seed | Frozen F1 | Projected F1 | Frozen s | Projected s |
| --- | ---: | ---: | ---: | ---: |
| 0 | .73444 | .93579 | 12.76 | 13.31 |
| 1 | .71768 | .93211 | 12.85 | 13.06 |
| 2 | .70938 | .93961 | 12.71 | 12.78 |
| Mean | .72050 | .93583 | 12.77 | 13.05 |

Accuracy rose from .96098 to .98517. Only one dataset was tested.
These three seeds cannot establish cross-dataset reliability or
resolve the MCAR10 gap. Studio log SHA-256
`214b260b570aec52971a81b4fa9f99f00878122ef65c2b8e4f3fe9346f226180`.

# Frozen wide-table results

Use [bounded.reconstruct](bounded.py) from commit 35d4459. The
[24-condition audit table](bounded_results.csv) contains paired
results and masks as hashes only. Regenerate with
`python -m experiments.imputation.bounded_export` after collection.
Use `python -m experiments.imputation.coverage` for the combined
comparison. Jobs 14739 and 14743 verified respectively against
Studio log SHA-256
`e061c5027ff1ff4b47d8c17e6cd083d406b047e6d1c3beb54171e6fffb306bed`
and `3c69dd55865eecc6b7ea4d079e098654ec87b43d6f67fb1be4dca39edc385426`.

All 24 H100 runs passed the observed-cell check, scored below 60 s,
and ran within the 55 s soft model budget. Each launched a fresh
process. The 290 s hard cap includes startup, data loading, masking,
both methods and scoring. Warm repetitions were excluded. The mixed
path made four Causilo regression batches per condition. Two masks
yielded 127 of the possible 128 targets. All other cells retain the
base estimates. No TFM was used for binary reconstruction.

| Dataset | Mean model s | Mean including scoring s | Max including scoring s | Max end-to-end s | Peak CUDA GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| HIVA | 9.19 | 13.86 | 14.62 | 42.9 | 0.38 |
| KDD | 39.23 | 40.16 | 50.88 | 80.6 | 1.88 |

Three-seed means below include the two MCAR10 seed-zero development
cases. The 22 additional masks alone had macro-F1 .69390 vs .31434
for mode. KDD alone had NRMSE .82306 vs 1.20480 for median. These are
new mask draws on two previously seen datasets. Block dropout remains
a weakness, as does the variation of KDD NRMSE across seeds.

| Mask | HIVA F1 | KDD F1 | KDD NRMSE |
| --- | ---: | ---: | ---: |
| MCAR10 | .9620 | .6208 | .4961 |
| MCAR30 | .9272 | .5450 | .7582 |
| MAR30 | .9178 | .5458 | 1.0945 |
| Block30 | .7205 | .3778 | .8435 |

On the only matching slow comparison, MCAR10 seed zero, HIVA took
14.08 s vs 4,258.02 s observed and 8,280.91 s chained. F1 .96094
fell short of .98103 observed and .97765 chained. KDD took 50.88 s
vs 13,286.00 s observed, with .52321 vs .50269 NRMSE (+4.08%)
and .62398 vs .66574 F1. The +2% and −1 point quality limits remain
unmet. KDD chained did not finish.

## Combined coverage

All 408 matched conditions across 34 tasks have median/mode controls.
The first 32 use row-local projection, the other two use the frozen
bounded method. No single method or latency claim spans all 34.
Average dataset NRMSE on 347 scorable pairs in 29 tasks was .65250
vs 1.05873 (difference −.40623, paired dataset 95% CI −.47910 to
−.33303). Macro-F1 on 401 scorable pairs in 34 tasks was .54070 vs
.25132 (+28.94 points [22.68, 35.85]). The original PR12 comparison
remains limited to 32 complete tasks. Unscorable metric cells have
no hidden eligible columns of the required type or no usable scale.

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

## Conditional means and class calibration

Studio H100 job 14514 at 4986ac5 completed 90/90, matching the CPU
table and mask hashes. The verified log SHA-256 was
`2da4e90b4dc95f65f359181234d06ec1bee6846701e3a23dbac5ff7d1a37226d`.
The four variants shared inference and together averaged 2.495 s per
table. Each cell below gives NRMSE and categorical accuracy.

| Adjustment | 10% | 30% | 50% |
| --- | --- | --- | --- |
| Discrete | 0.52788 / 65.87% | 0.63536 / 63.33% | 0.73539 / 58.94% |
| Marginal | 0.53052 / 65.91% | 0.63596 / 63.30% | 0.73578 / 58.88% |
| Shrink | 0.53213 / 65.98% | 0.63911 / 63.19% | 0.73868 / 58.83% |
| Expand | 0.52801 / 65.54% | 0.63616 / 63.22% | 0.73600 / 58.82% |

The discrete variant met the 10% NRMSE gate. All variants missed
the 30% and 50% NRMSE gates and all categorical accuracy gates.

## Query masks in three-fold development selection

Jobs 14509 and 14512 paired on all 128 conditions including splits and
masks. Seven complete queries fell back to native in each run. The 121
remaining choices had no candidate failures. Selection-only p95 across
conditions was 18.60 s for raw resampling and 18.11 s after thinning.
The two-arm raw selector chose PR12 in six original-to-block conditions.
Thinning kept all six choices and also chose PR12 on Airfoil MCAR10
seeds 0 and 2. The measured mean validation gaps after thinning were
31.29% for matched MCAR30 and 50.80% for MCAR10 to MCAR50. Query
rates were 30.12% and 50.86%. These are selections, with downstream
loss and end-to-end warm speed evaluated separately.

| Job | Verified Studio log SHA-256 |
| --- | --- |
| 14509 | e4badc6bae938a14d74a0a03c0a3c3229176bc5d98636ab640dfda0c9f89f2b5 |
| 14512 | a892d37ff62fe39227ff532aa8fa5979c4e0b8ddf0f8d006ea67562520863527 |

Job 14508 evaluated 80 distinct training inputs across eight datasets.
The SHA-256 of the verified Studio log was
`24cfc27f1cb735a91ad6b9bc032b2faeea30cfa1f144fe9c790f6cdd108cb55b`.
All five candidates completed three validation folds for each input.
The strict selector chose native 78 times and PR12 twice, on Airfoil
MCAR10 seeds 0 and 2. Selection alone took 52.47 s at p95 over these
inputs. This includes validation and excludes final fitting and prediction.

## Inductive pilot

Studio H100 job 14516 (59a25fe) completed all 288 method evaluations
in 14 min 9 s. SHA-256 of the Studio log was
`180ed563ac65198667ac406df7a1003d332734d658f2c2c3cbfbaf7a3335174b`.
Scores average over conditions within each dataset first. A condition
without an evaluable hidden cell of the given type contributes no score
for that type. The 95% intervals resample whole datasets.

| Metric | Conditions | Datasets | Median | PR12 | Observed | Observed minus PR12 (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| NRMSE | 84 | 7 | 1.04029 | 0.76232 | 0.73146 | −0.03086 [−0.05628, −0.00988] |
| Macro-F1 | 91 | 8 | 0.23900 | 0.49380 | 0.51681 | +0.02301 [+0.00553, +0.04353] |
| Accuracy | 91 | 8 | 0.53322 | 0.66490 | 0.68451 | +0.01961 [+0.00812, +0.03525] |

Observed-only reduced NRMSE by 4.05%, below the 5% target. It exceeded
the pilot's stronger fixed baseline by 2.30 points in macro-F1. Check
this again on the full roster. Mean elapsed time was 1.974 s observed
and 5.162 s chained. The pilot used 0.236 GPU hours, or 0.77 GPU hours
for 26 more datasets at the same rate. Larger tables require separate
cost measurement, particularly the 1,617-column and 212-column tasks.

## Full numeric comparison

Studio job 14513 at 2083b92 took 29 min 57 s. Its log SHA-256 was
`55763c20def3a8727a04217cce7d892d8b806635a0280ea411c50c21cb708b7c`.
All 2,310 condition records matched the independently generated CPU
table and mask hashes. Optimized chained NRMSE was 1.40295, batch1
1.51257, batch8 1.46280 and MatrixFormer+ 1.47260 across 462/462 each.
TabImpute scored 0/462 because all checkpoint loads required missing
TabPFN encoders. Keep these failures in the original ledger. Replay only
TabImpute in the isolated environment. Batch8 exceeded the chained
mean by 4.27%, already beyond the 2% margin.

## Matched OpenML baselines

H100 job 14496 (b59ca44) took 1 h 30 min 28 s. The verified log SHA-256
was `9286928ddf0f7373d699d81d04c2d432b9dc587012b5f5e50f03390445ad80cb`.
Six arms completed 90 conditions each and all 540 table and mask pairs
matched the CPU baseline. Eight additional MissBench setup failures for
missing XGBoost were recovered in job 14504. Each cell gives NRMSE and
categorical accuracy.

| Method | MCAR10 | MCAR30 | MCAR50 |
| --- | --- | --- | --- |
| Median | 1.00994 / 49.61% | 1.02898 / 48.68% | 1.02769 / 48.95% |
| MICE | 0.67037 / 61.69% | 0.80701 / 58.94% | 0.96060 / 55.23% |
| MissForest | 0.61826 / 63.60% | 0.74383 / 60.59% | 0.86263 / 55.48% |
| TabSil | 0.54061 / 65.52% | 0.64023 / 63.39% | 0.74421 / 58.99% |
| PR12 | 0.54105 / 65.50% | 0.65688 / 61.41% | 0.77456 / 56.47% |
| Observed | 0.53018 / 65.80% | 0.63817 / 63.04% | 0.73704 / 58.84% |

## Repeated numeric latency

Studio job 14518 at 05dc06c took 22 min 28 s. Log SHA-256
`4a2606d3a1f2eff90719dab5dad44a314df4b37f4d3ef5fc81c334484a64c880`.
Across 32 paired conditions and 20 warm trials per condition, pooled p95
was 1.04786 s for optimized chained, 1.00911 s for batch1 and 1.07505 s
for batch8. The best reduction was 3.70%, short of 30%. This motivates
selecting columns for expensive model fits based on observed correlations.

## Conditional draws and augmentation

Job 14517 at 66ff96b completed 256/256 evaluations in 15 min 51 s.
Verified SHA-256
`90f620d9412188a51773b360d738979d9f552c20a1eb1ff35e1c056159ee65de`.
All masks and splits paired with 14509, and all training input hashes
paired with 14508. Conditional draws averaged 5.702 s and augmented
contexts averaged 0.366 s with estimator reuse. Compare loss against
native only after joining the corresponding pilot predictions.

## Context and refinement ablations

H100 14520 (a3f3146) matched 90/90 masks and tables. Log SHA-256
`9e59af6261cee05b926ab4204fcb3912701d3a4ade8d0288b55e355e06609a0c`.
Each cell gives NRMSE and accuracy. The 7.450 s mean covered the whole
set of ablations. Individual variant timing remains unmeasured.

| Method | MCAR10 | MCAR30 | MCAR50 |
| --- | --- | --- | --- |
| Four members | 0.52875 / 65.87% | 0.63603 / 63.33% | 0.73603 / 58.94% |
| Context cap | 0.54172 / 64.90% | 0.63765 / 63.22% | 0.73605 / 58.94% |
| Cap and refinement | 0.54139 / 65.03% | 0.63758 / 63.09% | 0.73603 / 58.91% |
| Validated matching | 0.52854 / 65.87% | 0.63519 / 63.52% | 0.73535 / 59.11% |
| Cap, refinement and matching | 0.53893 / 65.68% | 0.63648 / 63.37% | 0.73534 / 59.09% |

Retain full contexts. The cap degraded quality at MCAR10. Validated
matching helped at MCAR30 and MCAR50 but still missed both quality
targets at those rates.

## Numeric recovery

TabImpute-only job 14529 (90828d9) completed in 8 min 47 s. The log
SHA-256 was `3f6ccd3cf1bb668c694c83f01f324e481905593ffde0f1905b261c45249a5bb3`.
All 462 matched conditions scored, mean NRMSE 1.48442. This recovery
changes no other method. Job 14513 retains the failed loads.

Downstream jobs 14531 and 14532 failed on Studio node-04 before
experiment execution, during asset verification and local selection
respectively. Each had zero saved files. Keep the failed request IDs
and use separate recovery receipts for the two uncovered shards.

## Observed-signal budget

The 14530 process (23d1f6d) failed after emitting all 462 scores, when
cleanup invoked an external comparator provenance method on ColumnBatch.
The fix limits this call to external comparators. There was no Studio
hash manifest. Two separate fetches of the 264,416-byte log gave SHA-256
`9c47501cae3eca41921fb3d9bb82384b1fd321e5123813a831dac79677278c8e`.
All table and mask hashes paired to 14513. All 462 scores were finite
and scorable, with no omitted conditions. Retain the failed job status.

Mean NRMSE was 1.34423 vs 1.40295 chained (4.19% lower). The paired
difference was −0.05872, dataset bootstrap 95% interval [−0.16909,
0.02625]. The budget method won 217/462 cells. The mean is sensitive
to large errors. For example, on metafeatures the pol_mnar and block_mnar
scores moved from 42.47474 and 11.66251 in batch8 to 3.32389 and
0.93090. The rule receives only masked features. On the same 32 timing
conditions, separate H100 jobs gave pooled p95 0.60369 vs 1.04786 s,
a 42.39% reduction. The confirm manifest alternates execution order
by pattern on a single device for a paired check of the 30% target.

## Frequency gate

Job 14533 (f16b48f) completed native and adaptive evaluation on all 128
conditions. Studio log SHA-256
`bef1f6c011042a479ec50692ca23a0b2ade585d263921bb0fbbadeef63ce15ea`.
Both arms ran 20 warm trials per condition. Pooled warm p95 was 0.09762 s
native vs 0.12685 s adaptive (1.30×). Among 120 corrupted conditions the
adaptive gain was 1.27% with paired dataset 95% CI [−0.31%, +2.93%].
Five of eight datasets improved. Loss rose over 1% on 16/120 cells and
over 5% on 5/120. This clears the latency target but misses the gain,
win and harm targets. The gate selected augmentation on 48 cells. Gain
on original-to-block averaged 8.19%, compared with −1.86% on MCAR10
to MCAR50. Joining 14517 to these masks gave mean relative gains of
1.07% for always augmenting and −4.36% for conditional draws. Full
candidate oracle and best fixed comparisons require the 14494 ledger.

## Downstream pilot extension

Recovery 14538 at f7624f9 completed all 504 method evaluations. SHA-256
`957312514e5863f59f764aa18b7db042a5c2aa29a4b2cf67990eed4daca43d7f`.
The 84 conditions include 72 additional shifts plus 12 corrected
original-to-block cells for odd widths. On the 84-cell subset, per-dataset
relative gains for the five-arm oracle and augmented contexts were 2.60%
and 4.14%. These estimates describe the extension only. After replacing
the old 12 cells and joining the 108 remaining corrupted conditions from
14533 and 14517, augmented contexts gained 1.88% over native across all
192 corrupted conditions (95% CI −0.84% to +4.42%). Harm exceeded 1%
on 58/192 and 5% on 18/192. The best shifts were original-to-block
(+8.4%) and original-to-MCAR30 (+7.0%). This motivates conditioning on
the availability of complete training examples.

## All MissBench pairs

Job 14519 (05dc06c) completed 1,290/1,290 evaluations in 77 min 15 s.
Log SHA-256 `213a382e0208ff27c40d02f68876b59391bd40c7c6285d9868b1d099fff7d56e`.
The combined numeric report pairs 462/462 cells per method, with identical
table and mask hashes across ten arms. Keep the original 462 failed
TabImpute loads in the source ledger and use only their recovery for quality.

| Fixed method | Mean NRMSE |
| --- | ---: |
| Chained with reuse | 1.40295 |
| MatrixFormer+ | 1.47260 |
| TabImpute | 1.48442 |
| Median (CPU) | 1.62279 |
| TabSil | 1.74001 |
| MissForest | 1.84962 |
| MICE | 1.95665 |

The budget arm scored 1.34423, a relative difference of −4.19% from
the best fixed method. The paired 95% bootstrap interval for the ratio
of means minus one is [−11.19%, +1.97%], keeping the fixed reference
unchanged across resamples. It won on 26/42 dataset means. This clears
the +2% development point target. The upper bound is close to the
margin, and the interval includes zero. These same development tables
informed the fallback, so independent superiority remains unproven.

## Paired warm confirmation

Job 14540 at e5532b2 completed in 12 min 50 s on a single H100.
SHA-256 `25206e59e01108ab78bd4d7f7de9a280ca012d77c7fbbfbe54082a034aaa52b7`.
Both methods matched all 32 NRMSE values exactly against the full runs.
After alternating order by pattern and excluding first fits, pooled p95
across 640 repetitions per method was 1.06989 s for optimized chained
and 0.59159 s for the budget arm. This clears the pilot's 30% target
with a 44.71% reduction. The remaining timing manifest omits these 32
cells and measures the other 430 pairs. At the pilot cost this projects
to 2.87 GPU hours before accounting for wider tables.

## Recurring query patterns

H100 14541 (5fad0e1) matched all 128 pilot masks with 14533.
The Studio log SHA-256 was
`14979fdae38b3f3090d124d40a4a1f2eae664775287eaa2972149d6227cc4d6d`.
On the 120 corrupted conditions, the single-member specialist improved
relative loss by 2.20% (95% CI +0.98% to +3.75%). Each of the eight
dataset means improved and no cell worsened by more than 1%. Only
original-to-block triggered feature removal, averaging 10.98% gain.
With four members the specialist gained 2.49% over single-member native
and 1.92% over four-member native. The 5% overall goal remains unmet.
Compare timing and outcomes on the corrected, expanded pilot separately.

## Inductive reconstruction on 25 of 34 tasks

Job 14524 produced all 612 evaluations. Studio log SHA-256
`aa50b78c8ccb1b2f5ed5dad155aaf47307479d168eb37c3c2d55b90c67f6fd00`.
Across the pilot and regular shard, take paired conditions with scorable
columns, then average within each dataset before averaging datasets.
NRMSE on 263 conditions in 22 datasets fell from 0.73230 to 0.68996
(−5.78%, paired absolute difference 95% CI −0.05916 to −0.02267).
Macro-F1 on 295 conditions in 25 datasets rose from 0.53330 to 0.55776
(+2.45 points, 95% CI +1.40 to +3.62 points). Median/mode achieved
1.07089 and 0.27845. Both point targets hold on this subset only.
The seven large and two wide tasks remain outside these estimates.

## Corrected development pilot

Job 14544 (5a5e752), log SHA-256
`267c77c17ea61786ebbdec88bff1e4a1bcbfe68682f432fcbc05d223c5eb4bb3`.
All 200 native and 200 adaptive runs succeeded. Among 192 corrupted
conditions, mean gain was 3.04% (paired dataset 95% CI 1.33% to 4.98%).
Seven of eight dataset means improved, 9/192 worsened over 1% and none
over 5%. Across all conditions, 20 alternating-order warm repeats per arm
gave pooled p95 0.22227 vs 0.09731 seconds, 2.28×. Harm, dataset wins
and speed pass on this pilot. The gain misses 5%. The fixed-method
comparison requires complete matched baseline results.

## Input representation ablation

Studio 14546 completed all 90 cases in 12 min 21 s. Log SHA-256
`2d10d2c4a93f5cca833992e3f4a405ed77453a71b662f04bd06b33088465b803`.
Each table and mask matched the independent CPU reference. Each entry
gives NRMSE and accuracy. The 7.44 s mean covers all variants together.

| Four members | MCAR10 | MCAR30 | MCAR50 |
| --- | --- | --- | --- |
| String categories | .52882 / 65.90% | .63618 / 63.37% | .73623 / 58.92% |
| Ranks | .53012 / 65.98% | .63816 / 63.30% | .73845 / 58.71% |
| Median/IQR arcsinh | .52850 / 65.68% | .63683 / 63.52% | .73659 / 58.76% |
| Log ratios | .52921 / 65.46% | .63676 / 63.38% | .73628 / 58.89% |
| Consensus | .52846 / 65.88% | .63603 / 63.35% | .73605 / 58.85% |
| Consensus with matching | .52822 / 65.94% | .63515 / 63.59% | .73535 / 59.06% |

All variants missed both higher-rate numeric targets and all three
categorical targets. Further matching experiments estimate reliability
on observed cells by removing the target from each pairwise comparison.

## Independent audit and Boolean classes

The original 14548 log SHA-256 is
`b9c58350a35e78fd9e94660700e2777e10c302347a50deb1315f28f0b08c80c8`.
There were 575 records including the overlapping splice cases. On
1049, 1050, 1067 and 1068 a boolean list selected only the positive
probability column. Broadcasting into two columns then normalizing produced
uniform probabilities for 20 adaptive and 20 specialist predictions.
The raw −31.22% gain is invalid. Single-column binary log loss on the
other paths supports the positive probability directly. Check native
equivalence on all 20 panel cases before joining the correction. Preserve
all original records. The correction uses explicit label alignment and
validates probability sums without modifying any policy threshold.
Run `python -m experiments.imputation.paired external_primary` to apply
the verified replacement. The natural arm selected native in all 50
conditions, giving zero improvement.

## Withheld-cell reliability

Job 14553 (0e8f9b8) verified 90/90 table and mask pairs, log SHA-256
`134f39ea62444e0f249718157f8b8a078bdb4783227c4e18ebe2ebe74e60746a`.
The 2.478 s mean includes all three variants. Even the soft weighting
gave NRMSE 0.53246/0.63592/0.73599 and accuracy 65.82/63.49/59.03%.
Unanimous exact matching and one-conflict matching also missed every
quality threshold. The largest mean soft-weighting NRMSE increase was on yeast.

Job 14555 (8069b65), corrected log SHA-256
`318cbe2496e9efb8c9b5277a664621a1e323ab010e1218762e1c14105704c8b8`.
All 20 native controls matched within atol 1e-6, rtol 1e-5. The 40
invalid uniform predictions were replaced. All splits, masks and device
names matched. The repair followed inspection of the independent run.
Treat these results as a corrected replication with that qualification.

| Independent sample | Relative gain vs native | Dataset bootstrap 95% CI | Dataset wins | >1% harms | >5% harms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Panel | 9.08% | 4.28 to 15.06% | 11/14 | 5/70 | 0/70 |
| Natural | 0% | 0 to 0% | 0/10 | 0/50 | 0/50 |
| Combined | 5.67% | 2.00 to 10.33% | 11/20 | 5/120 | 0/120 |

The combined figure weights unique datasets equally. Four datasets have
both shifts and contribute once each. The panel gate comparator gained
10.05% with 14/70 harms above 1%. QDMAC-style context alignment gained
9.59% with 13/70 such harms. Only the latter comparator receives injected
signatures. Pooled adaptive warm p95 was 0.50529 vs 0.17170 seconds for
native (2.94×, 20 warm repeats each). Gain, harm and latency meet their
point targets. Dataset wins miss 65%. Fixed-method and oracle comparisons
require the remaining baseline ledgers. No natural sample changed routes.

## Capacity controls

Job 14556, log SHA-256
`b203940f97286167f5988ef3df4ab09c464f5a0d3249ce317a523caa0fad203f`.
All 800 evaluations succeeded. The 192 corrupted conditions gave
2.57% gain (95% CI 1.23 to 4.00%) using four members and 2.49%
(1.16 to 3.89%) using eight, each over its own native control. Against
the original single-member native arm, gains were 3.48% and 3.60%.
Each improved seven of eight dataset means. Neither reached 5%.
These are quality runs with no warm repeats.

## Replacing training inputs without augmentation

Job 14558, log SHA-256
`631fce269b165bb372fadb2f6ab251b8366cf09c5de65b6e722ee2cf23495d1e`.
Run `python -m experiments.imputation.paired replace`. Match the 200
conditions by mask, split and device to 14556. Reuse the four-member
hybrid on the 128 unchanged conditions. For the 72 affected conditions,
mask the existing training rows to match the query rates, preserving
their existing gaps. Weight the resulting prediction at 25%, 50% or
100% and fill the remaining weight with native. Over all 192 corrupted
conditions, gains over four-member native were 2.06%, 2.39% and 1.97%.
Harm above 1% occurred in 4, 12 and 31 cases. The two blends improved
each of eight dataset means. The original hybrid remains primary.

## Pilot selection headroom

Job 14494 produced 640/640 scores, SHA-256
`2271338421bb9099149a18c309a3488cd5cf54b05b378da596a5ea1ea1d2b905`.
The seeded ensemble is retained in this original file. Use conditional
draws from 14517 for the paired report. Three-fold selection matches
the training hash and official split for every pilot condition.

| Sample | Five-arm oracle gain vs native | Strict OOF gain | Strict regret | Raw batch gain | Thinned batch gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 120 corrupted | 1.21% | −0.25% | 1.84% | 0.94% | 0.80% |
| Corrected 192 corrupted | 1.42% | −0.16% | 1.90% | 0.65% | 0.54% |

Native was the best fixed method on both panels. On the corrected
pilot median, indicator, PR12 and conditional draws increased relative
loss by 11.10%, 9.36%, 6.52% and 4.56%. The post-hoc five-arm oracle
gain CI was 0.47 to 2.61%. On these observations even perfect routing
among those five arms cannot reach 5%. Adding augmentation and adaptive
predictions gives a seven-arm oracle gain of 3.88% (2.01 to 5.90%).
Adaptive gained 3.04% against the best fixed arm, with −1.62% signed
regret versus the five-arm oracle because it lies outside that set.
Its regret relative to the expanded oracle was 0.96% (0.62 to 1.30%).
The oracle uses test outcomes only for retrospective comparison.

## Near-linear dependency recovery

Job 14562, log SHA-256
`c0c3e6e250646180268c6434aa8a485df08195bb074fe9cd0a5783a3608ab71c`.
Run `python -m experiments.imputation.paired affine`. Require 100 jointly
observed training rows, 20 distinct predictor values, absolute correlation
at least 0.99999 and maximum residual at most 0.01 training standard
deviations. Fill only within observed predictor bounds. Only 24 of 200
conditions changed, all on one task. Reuse matched predictions otherwise.
Mean gain on the 192 corrupted cases was 3.57% over native, 2.65% over
four-member native and 0.09% over the unmodified four-member hybrid.
This does not demonstrate a broad benefit.

The additional OOF mask replay 14560 produced 168/168 choices,
log SHA-256 `aeee26092de16bf4c8818c1ce70bb5521c894c4e8d3d9fa0cfe9a0e9a61367eb`.
Use `python -m experiments.imputation.paired complete` to join the two
samplers on all 200 corrected conditions.

The external fixed job 14549 had 40 failures in 500 records. Log SHA-256
`a924c9d2453bcb30c7c8d5cc47f2c59a40e58b9b5ed4f9f20ebb65054f6d2e3a`.
OpenML 38 had one wholly missing training column. Job 14563 removed
it for imputation after generating masks and recovered exactly the 40
failed keys. Log SHA-256
`328546e7c71fc39fe15b2a390dd2a5e4b733e9454665271bef29f8245d055380`.
Failed rows lack a device field. Check the successful rows of that job
for a unique device type matching the recovery. Native was best fixed.
Five-arm oracle gain was 2.14%. Adaptive signed regret was −3.40%
against those five arms and 1.87% (0.77 to 3.37%) after including
adaptive. Natural-only expanded regret was 3.72%.

## Development calibration

Job 14565, SHA-256
`af8cb3a1db1c0466483fab7d4029a6164fd79c2cca0f412f6051d089a8c77cc6`.
All 400 scores succeeded. Use three training-only folds and thinned
query-mask resampling. Select temperature or shrinkage toward class
priors for classification, or shrink toward the training mean for
regression. Scale by the row's missing fraction. Require 0.2% validation
gain to change the prediction. Against native, calibrated native gained
0.41% and calibrated adaptive gained 3.06%. With the same calibration
on both sides the gain was 2.70% (1.12 to 4.48%), 9/192 harms above 1%
and none above 5%. Against adaptive alone, calibration added just 0.02%
(−0.02 to 0.07%). Mean cost including selection was 0.645 s and 5.515
calls for adaptive vs 0.415 s and four calls for native. No warm claim.

## Wide-table timing probe

Job 14564, SHA-256
`b3722a1278dfae71846c3f7931c56e4589601d8fa72172e36b40bf55a372be4a`.
All three methods matched exactly for the first eight target columns
of a 1,617-feature slice. Reference vs optimized elapsed seconds were
33.75 vs 13.56 for observed, 48.38 vs 22.67 for chained, and 47.71
vs 22.48 for one posterior draw. This includes setup on one device,
reference first. The remaining jobs share completions on aligned tasks.

## Full MissBench timing confirmation

Job 14542 (1881ce9) covered the 430 conditions outside 14540. Log SHA-256
`d4a7da5982d81a3dee285315f39106c4cba101919c5f53b856c093fc16d8e667`.
Run `python -m experiments.imputation.paired confirm_all`. All 924 NRMSEs
reproduced exactly on the same table and mask hashes. With 20 warm
measurements per method and condition, pooled H100 p95 fell from
2.19678 s to 1.22697 s (44.15% reduction, paired dataset bootstrap 95%
CI 43.00 to 60.26%, 10,000 resamples). The 30% target passes on the
full panel. The first measured pass averaged 1.26324 vs 0.61588 s,
including 1.25936 vs 0.02397 s reported fit time. The mean number of
backend constructions was 11.61 vs 1.00. A batched construction handles
many targets. Peak allocated device memory reached 2,551,444,992 bytes
for each method. These are in-process times and exclude job startup.

## Independent OOF options

Job 14550 completed 375/375, log SHA-256
`cc92905add4b1faf17d43b513285bb66b84779a93fe7844a2f34048223409c67`.
The 120 independent cases had 0.53% gain with strict OOF, 0.23%
with raw mask sampling and 0.31% with thinning. On OpenML 38 the
three selectors each had 10 cases with failed imputation candidates
due to the empty column. All produced native predictions. The strict
selector chose native for all 70 panel conditions and used imputation
for 11 of 50 natural conditions. A subsequent two-stage policy on
these same cases is exploratory. Use the mask rule first and allow
strict OOF when it chooses native and training has gaps. Drop wholly
missing training columns for OOF and imputation. Include selection
in first-call cost and cache only the choice for warm repeats.

## Exploratory staged fallback

Job 14568 (585bfc0), log SHA-256
`333333ffd07d3c08c63ef90ba2e4c7acf90789e61b355eda8548fad9ce3eac5e`.
All 250 rows were recorded. Excluding splice, the 120 cases had gain
4.50% (CI −1.38 to 10.01%), wins on 14/20 datasets, and 13/120 harms
above 1% including 6/120 above 5%. Warm p95 rose from 0.17528 to
3.44610 seconds (19.66×), despite cached OOF decisions. First-call p95
including selection was 59.77 s. OpenML 38's usable imputation candidates
after empty-column correction worsened both panel and natural cases.
This follow-up does not replace the frozen independent result.

## Low-cost fallback exploration

Job 14571 (96f13fd) replaced the expensive fallback candidates with
median/mode and indicators. SHA-256
`8c9be3ff6e058e788f4a9aecf144bd254cdb455d6707ebdda8d16e626343a729`.
Use `python -m experiments.imputation.paired cheap`. The exploratory
gain was 5.78% (CI 2.13 to 10.44%), 13/20 dataset wins, 8/120 harms
above 1%, 2/120 above 5% and expanded regret 1.73%. Warm p95 was
0.53357 vs 0.17358 s or 3.07×. The latency criterion failed.
Panel gain was 9.00% and natural gain 0.35% (CI −0.17 to 1.02%).

## Half-budget exploration and second freeze

Job 14572 (47bb5b8) completed all 250 evaluations. Log SHA-256
`5243cb5cce809da4e230046b1f7efab4026ac8aeb1f9b47e1fd736a3866ce79c`.
On the reused 120 cases the gain over native and best fixed was 5.63%
(CI 2.19 to 9.97%). Dataset wins were 13/20, harms 6/120 above 1% and
2/120 above 5%. Expanded regret was 1.68% (0.75 to 2.82%).
Warm p95 was 0.48217 versus 0.17306 s (2.79×). Panel gain was 8.79%
and natural gain 0.35%. All pooled point targets pass in exploration.
Independent testing of this frozen revision uses 14573 and 14574.

Job 14539 completed 2,550/2,550 evaluations on the regular 17 tasks.
Log SHA-256
`0764e329224089f4ab83f62dba868fcae288bdd0283acc433d185b3742116095`.
Of 425 conditions, 408 had artificial gaps. Native was best fixed.
The five-arm oracle gained 1.47%, always augmenting gained 1.20%.
Augmenting helped original-to-block by 8.99% and hurt MCAR10-to-50
by 4.83%. No overlap with pilot task keys.

## GPU time and unfinished coverage

At 2026-12-20 01:28 UTC, summing Studio Slurm ElapsedRaw over the
one-GPU jobs in receipts.tsv gave 66.26 GPUh, including active jobs.
The 19.5–57 GPUh planning range underestimated high-dimensional work.
All times below are projections unless marked measured. Queue time,
new methods and retries are excluded.

* Reconstruction has 300/408 conditions in validated final ledgers.
  The other 108 comprise 84 large and 24 wide. The 25-task downstream
  fixed panel covers 625/850 conditions including controls. The remaining
  225 comprise 175 large and 50 wide. The full adaptive confirmation
  separately covers 650 nonpilot conditions. Avoid summing overlapping
  reconstruction and downstream wall times.
* Each wide dataset has 28 shared chained passes and 11 additional
  observed passes in the combined runner, plus 25 × 3 conditional draws.
  Four of the six draw shards await the seed-zero resource check.
  HIVA MCAR10 seed zero measured 4,258 s observed and 8,281 s chained
  in 14528. The optimized downstream chain in 14566 took 3,991 s
  including prediction. The eight-column draw probe took 22.48 s,
  projecting to 1.26 GPUh per 1,617-column pass. At those rates the
  HIVA combined scope is roughly 28 × 1.11 + 11 × 0.76 + 75 × 1.26
  = 134 GPUh before credit for training reuse and sparse masks.
* The first KDD combined chain was still running after two hours.
  At 2–5 GPUh per chain or draw and half that per observed pass,
  its corresponding sensitivity range is 217–543 GPUh. These assumed
  rates are not measured completion times or hard bounds. Allowing
  30–80 GPUh for other unfinished work, adding time already spent
  and deducting roughly eight active combined-shard hours gives a
  provisional total of about 440–815 GPUh. Recalculate after the
  first complete KDD chain and both seed-zero draws. Do not extrapolate
  pilot seconds per table to the wide panel.

## Second frozen validation and parallel network ablation

At b1625ee, Studio H100 job 14573 scored all 85 matched native and
staged pairs with 20 warm repetitions each. The verified log SHA-256
was `dd3daf6bb7d8ccdb87520cfbfa7da99da375f0c55fbafc72d1575af195ed35d3`.
After averaging within each of 15 datasets the relative gain was 15.49%
(10,000 paired dataset resamples, 95% CI 10.68–20.98%). Fourteen won,
one tied, no case lost more than 1% or 5%. The 75 simulated panel cases
gained 17.13%. Only two datasets also had natural gaps (ten cases,
0.75% improvement). These are CC18 classification tasks. Pooling all
warm measurements gave 0.744 s native and 1.779 s staged (2.39×).
The first-evaluation p95 values were 1.130 s and 1.796 s. Check fixed
comparisons separately against 14574.

On OpenML-10, 14576 emitted 90/90 failures from a categorical mixing
operation mistakenly applied in the continuous branch, despite Slurm
completion (log SHA-256
`926ed2fe52c446135cd66d1081b83b9bd7b769cedc2a4a82de6f256afbc13b52`).
A mixed-target CPU check and regression test preceded 14583 at d83a221.
Its verified log SHA-256 was
`90194cd783e31ad77f47d50336c0f929c11366dee4ebd0028b8f0af0279428ad`.
All 90 table and mask hashes matched. The joint sweep averaged 2.54 s.
An ensemble of six two-hidden-layer networks per target learned only
from its observed rows. Each head excluded its own feature and mask.
Mixing 20% network predictions into four-member discrete Causilo
gave .53677/.64217/.74018 and 65.63/63.24/58.41%. Equal weights
gave .56694/.66911/.76129 and 65.10/62.42/57.20%. The network alone
gave .64284/.74463/.82613 and 62.48/59.80/55.35%. Reject this change.

Job 14574 finished 340/340 fixed scores (log SHA-256
`bf7c6777845f572aca0394798eb611f039e6ea771293c98d8420cd69cde85024`).
Run `python -m experiments.imputation.paired freshpaired` after fetching
both logs. All six methods matched on split and mask for 85/85 cases.
Native won among the fixed methods. The five-method oracle gained
0.44% over native. The new candidate's signed relative regret was
−15.05% against that oracle and +0.19% [0.00%, 0.51%] including itself.
No zero-best exclusions. Cell win rate 72/85, dataset win rate 14/15.
All aggregate gates passed here. For natural gaps alone, the indicator
baseline won and the candidate lost 1.18% against it. This subgroup
missed both gain targets and the win target (1/2).
Means over the initial calls on the 85 conditions follow. Peak refers
to CUDA allocated bytes, averaged per case with retained weights.

| Method | Time (s) | Fit (s) | Backend calls | Peak (GB) |
| --- | ---: | ---: | ---: | ---: |
| Native | 0.416 | 0.034 | 1.00 | 2.33 |
| Staged | 0.602 | 0.034 | 3.41 | 2.75 |
| Median | 0.450 | 0.042 | 1.00 | 9.30 |
| Indicator | 0.221 | 0.017 | 1.00 | 9.36 |
| PR12 | 5.774 | 0.874 | 46.02 | 9.33 |
| Multiple | 14.958 | 2.353 | 138.07 | 9.39 |

## Strict OOF stability

Job 14554 recorded 170/170 decisions across 17 additional TabArena
tasks (log SHA-256
`c1611efce6b069aebc3901f483b91884af01e47681f165db32e18e666afba301`).
Replay against 14539 using `python -m experiments.imputation.stability`.
All 425 conditions matched split and training hashes, including 17
original controls. In the 408 corrupted cases native was best fixed.
The original strict selector chose native in 156 of 170 training
contexts. The worst loss ratio was 3.37 after a candidate won only
one validation fold. Requiring improvement on all three folds in
addition to the original threshold removed six switches before
joining test outcomes. This is exploratory reuse on the same tasks.

| Decision | Relative gain (95% CI) | Harm >1% / >5% | Dataset wins | Five-arm regret |
| --- | --- | --- | --- | --- |
| Strict | −1.215% [−3.532%, 0.013%] | 14 / 11 | 2/17 | 2.985% |
| All folds | −0.009% [−0.067%, 0.046%] | 3 / 2 | 2/17 | 1.779% |

The veto reduced harm but did not improve on native. No zero-best
or missing decisions. Both won 6/408 individual cases. The expanded
oracle including augmentation gave regrets of 9.45% and 8.24%.

## Complete 34-task native comparison

Job 14547 (verified SHA-256
`3da3d92e60b533c52b0ef9a9a007a352945fe017cd83e5ac06adf30cd35da347`)
covered all 650 additional conditions per method. Combine with 14544
using `python -m experiments.imputation.paired generalize_all`. All 850
pairs were present. The 34 original controls tied. For 816 corrupted
pairs, adaptive gained 3.47% [2.08%, 5.07%] with 30/34 dataset wins,
31 harms over 1%, two over 5%. H100 pooled warm p95 across all
conditions was 3.916 s native vs 5.081 s adaptive (1.30×).
The 5% gain target remains unmet. The 26 nonpilot datasets alone
gained 3.60% [1.89%, 5.62%]. On the 17 regular tasks with all fixed
comparators, adaptive gained 3.53% against native (best fixed) with
expanded regret 2.13% (`paired regular_policy`).

Each shift had 102 pairs. Original to block, MCAR and MNAR gained
12.7%, 7.5% and 6.5% respectively. MAR to block gained 1.1%.
MCAR10 to MCAR50 and all three matched shifts always selected native.
The exploratory blend pilot adds a shallow histogram gradient booster
to adaptive predictions. Fit the weight on three internal folds,
using only the observed training set, training labels and thinned
query masks. Select among weights 0, .1, .25, .4, .5 with a minimum
0.2% OOF gain. Record the tree and unchanged adaptive controls.

## Large reconstruction and tree mixture

Job 14526 finished 252/252 method runs for 84 conditions. Log SHA-256
`8b7fa120c19edf5efa47bb2ae98bb126479d2096f9c75aa64741617dbed28cc7`.
Across 32 completed tasks, observed-only NRMSE was 0.70292 vs PR12
0.70832 on 335 pairs in 28 datasets (0.76% improvement). Absolute
difference CI [−0.05032, 0.06416]. Macro-F1 was 0.52521 vs 0.50199
on 377 pairs in 32 datasets (+2.32 points [1.41, 3.31]).
The worst observed-only block result reached 4.55 NRMSE vs 0.90.
Keep this failure in the primary comparison.

The row-local projection follow-up uses each target's observed
training rows to identify other features that are always present.
When a query row is missing at least two of these and at least 15%
of the table width, omit them for that prediction if any input remains.
Group identical projections for inference. Only the row's own gaps
affect feature selection. Reuse an original result when no cell
changes. Run `python -m experiments.imputation.projection_report 32`
after 14667 and 14670. The original and projected metrics are printed
separately. No standalone timing claim follows from this replay.

Job 14633 (log SHA-256
`e8b210aa30fca5fd67208570bb1b4c7579e6188317df5994915a3385760382cb`)
scored 200/200 conditions, matching job 14544 by official split, mask,
dataset, seed, shift and GPU type. The original adaptive loss was
reproduced to 5.4e−8 absolute error. Of 200 choices including controls,
160 placed zero weight on the tree. Across 192 corrupted cases the
tree alone lost 22.11% vs native. Mixing won 2.99% [1.24%, 4.90%]
vs 3.04% without the tree. Nine cases lost over 1%, one over 5%.
Reject the change.

Job 14667, SHA-256
`62ae5b87e708aeffaa5e0512b97a26fc9533f1422db348c5769330734466d327`,
checked 300/300 conditions with 79 changed and 221 reused. On these
25 tasks the new reconstruction gained 8.80% NRMSE over PR12 on 22
numeric tasks and +2.87 macro-F1 points on 25. The corresponding
unmodified improvements were 5.78% and +2.45 points. Freeze row-local
projection for wide validation before seeing the large sweep.

Job 14670 completed 84/84 routing checks with 21 changes. Log SHA-256
`b3c5662a47b59c30c4dd3d7c46492c13482f31a8c773656c7ebcdf88b9429241`.
Over 384 conditions, 100 changed and 284 retained their original
observed-only predictions. Paired NRMSE (335 pairs, 28 datasets)
fell from PR12 0.70832 to 0.64730 (−8.62%, absolute difference CI
[−0.07830, −0.04445]). The prior 4.55 block outlier scored 0.96.
Macro-F1 on 377 pairs in 32 datasets increased from 0.50199 to
0.53061 (+2.86 points [1.78, 4.04]). Both point estimates meet
the thresholds on the 32 development tasks. Wait for the two wide
tasks before reporting the complete gate.

### Cost revision, Dec 20 07:13 UTC

Slurm elapsed time totaled 127.58 GPUh. HIVA's first three-draw MAR
case took 3.06 GPUh and a second query with the same training state
took 0.90 GPUh. KDD observed MCAR10 took 3.69 GPUh. The corresponding
chain had yet to emit a score in the last available log after over
seven hours. The earlier 2–5 GPUh assumption was too low. The KDD
runner has 75 chains or draws with artificially masked training inputs
(18 × 4 plus 3 reconstruction-only), 40 with original training inputs
and 11 observed passes. Using 8–12 GPUh, 2–6 GPUh and 3.69 GPUh,
respectively, gives 721–1181 GPUh for these two combined KDD workloads
including already active portions. With 85 remaining HIVA GPUh,
40–100 other GPUh, 128 spent and a deduction of 15 for active KDD
portions, the provisional total is about 960–1480 GPUh. This is a
sensitivity calculation. The first masked chain and three-draw timing
will replace these assumptions. The estimate excludes new methods.

## Discontinued grid and bounded two-task development

The previous 960–1480 GPUh projection no longer describes planned work.
The ten unfinished jobs 14528, 14551, 14552, 14566, 14567, 14569,
14570, 14609, 14610 and 14675 were cancelled. Their logs have no
completion manifest. The 14528 partial snapshot has 697,573 bytes
and SHA-256
`75cbb1604b30fe128115e6611b9f63175c6fceda9d376cd027c582d6f0b55994`.
It contains five complete scores and no KDD chained result. Exclude
unscored rows from quality comparisons and keep cancellation explicit.
The old combined runner reused training states for draws only. Chained
fits could repeat across shifts. The new methods avoid those passes.

Run `python -m experiments.imputation.bounded_report joint` and repeat
with `conditional`. The comparisons require the same dataset, official
split, MCAR10 mask, seed zero and H100 model. All observed values
were retained. Times include scoring after loading. Peak is allocated
CUDA memory, excluding host RAM. Standalone model time excludes scoring.
The shared ridge and neural sweep scored both variants in the same
timing. The new methods use no Causilo calls. The initial sweep did
not instrument separate training time. Zero in the common fit counter
does not mean fitting was free.

| Job, method | Data | NRMSE | Accuracy | Macro-F1 | Seconds | Peak GB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 14528 observed | HIVA | — | .9962 | .9810 | 4258.02 | 36.73 |
| 14528 chained | HIVA | — | .9958 | .9776 | 8280.91 | 38.93 |
| 14528 observed | KDD | .50269 | .8518 | .6657 | 13286.00 | 43.20 |
| 14708 joint | HIVA | — | .9897 | .9490 | 18.18 | .91 |
| 14708 joint | KDD | .96144 | .6831 | .4266 | 7.42 | .69 |
| 14709 conditional | HIVA | — | .9888 | .9388 | 16.07 | 1.15 |
| 14709 conditional | KDD | .71958 | .8210 | .5696 | 2.44 | 0 |

14708 SHA-256
`4a36229b8d656d4693ea690903ff9a91ee75e245b3323886cb8bd55430ea0cb9`.
14709 SHA-256
`ec498c95fbea41d81fc8f34985e0e5ca1f322c7b22269ee165b95a9d3f4baec5`.
Joint model time was 9.34 s and 6.41 s respectively. Conditional
used parallel binary heads on HIVA and full training-vocabulary
category mappings plus observed-pair regression on KDD. Model times
were 11.72 s and 1.90 s. Neither met the quality screens. All subsequent
changes tested against the same masks are exploratory.

All ten post-cancellation snapshots match the separately preserved
records exactly. In the order listed above their row counts were
5, 324, 114, 41, 7, 3, 0, 2, 2 and 10, totaling 508. No score was
available from 14570. The collector stores partial ledgers separately.

14712 SHA-256
`984f63e322876ee17c43dfaabb04ace6d8858d56cbfebae365788cac37efa10f`.
HIVA Jaccard voting achieved .80928 macro-F1. Two neural blends
achieved .93755 and .94346. Shared scoring took 25.40 s, 1.15 GB.
KDD limited trees and categorical mappings took 12.82 s on the CPU
of the same Studio GPU job. NRMSE .70568, accuracy .82845, F1 .62398.
No TFM calls. This replay did not justify a larger grid.

14714 SHA-256
`300f5e35abfa97a849024109c8c41d98c823dc39836eae75e46967a039e3602e`.
Small per-column forests reached .94955 F1 on HIVA in 40.40 s,
including scoring. KDD used 12.20 s for the base and 43.77 s for
the entire model (44.80 s including scoring). Two Causilo batched
regression calls covered 64 sparse targets, 49,152 predictions and
1.76 GB CUDA peak. NRMSE fell from .70568 to .62394 (+24.12% vs
observed-only). F1 remained .62398 (−4.18 points). Native PR12
KDD reconstruction is still unavailable. Each call uses ≤32
targets, ≤1,024 context rows, ≤48 predictors and ≤768 query rows
per target. Training support determines the order and co-availability
determines which rows receive the correction. This allocation uses
the batch mask. It does not inspect the original unmasked values.

14718 SHA-256
`226fd6029f32f629e848870683c3a925109087cdf2f4118b9f27745609ddb271`.
A single denoising network across all HIVA features trained on randomly
hidden observed entries only. Three initializations, 3,600 total steps,
six checkpoints, 16.16 s, F1 .89387. Reject. KDD used four regression
batches with 128 targets, 768 training rows, 24 features and 320 queries
per target. NRMSE .54554, F1 .62398, 47.73 s, 1.46 GB. The starting
trees reproduced 14712. Reruns of the two tables are development only.

14719 SHA-256
`b2fa958c2725be04ae79db38581fe22ba293597da8885dcad3d0f23490a4430a`.
Eight seed-zero downstream checks (HIVA and KDD, four shifts) matched
the official split, mask and device of 14547. No reconstruction calls.
One or two downstream predictions per case. Initial seconds including
scoring ranged from 4.90 to 15.38. Mean gain 0.12% over native, 1/8
worse by more than 1%, none worse by 5%. Shared missing-column
projection improved KDD original to block by 2.34%. Half augmentation
lost 1.40% on HIVA original to MCAR30. This prompted the 14722
exploratory gate, retaining native on diffuse shifts with a median
of at least 256 observed predictors per query. Replay identical
native and adaptive decisions by exact split, mask and device.

## Bounded policy replay and support sensitivity

Job 14722 (SHA-256
`c34d57148cef2ef8e1c4f2ea6237c36d4700bb2c235725328b819fb9169e0c34`)
finished 850/850 checks. Run `python -m experiments.imputation.router_report`.
There were 468 exact native and 324 exact adaptive replays and 58 new
projected predictions with two backend calls each. New calls took
5.37 s on average, 16.29 s maximum. No early exits. On 816 corrupted
conditions the policy gained 3.57% [2.19%, 5.18%] vs native, won
32/34 datasets, harmed 26/816 by more than 1% and 2/816 by more
than 5%. This misses 5%. A replay cannot establish fresh warm p95.

Job 14723 (SHA-256
`ef0f0a03bde6a97e69d897a17e7f80b33a0b7cdf3210f69ab8ee2e0dcf6cd780`)
pooled binary conditional probabilities across four disjoint training
folds, F1 .94466 in 13.71 s. KDD used 128 sparse targets with up to
1,024 rows, 32 predictors and 448 queries each. NRMSE .52864,
F1 .62398, 53.10 s, 1.65 GB CUDA peak.

Job 14724 (SHA-256
`2de904d6835569e0e30c9a81b8ce6b10a64f39bc83473eeaef0e4ed4ce2dad72`)
corrected simultaneous sparse logistic regression on 191 uncertain
binary columns in four batches, F1 .94810 → .95151, 40.60 s.
KDD used 96 targets before the time check, NRMSE .56632 vs .91201
before correction. F1 .62233, 52.19 s.

Job 14725 (SHA-256
`73fe621efca2fddccd56af97482caad90e37e83b0206460271aa2298e1965353`)
screened three simultaneous zero-diagonal proximal logistic models
on HIVA. Weak regularization led at .95788 F1, .99208 accuracy,
5.15 s model time, 18.43 s including all three scores, .19 GB.
KDD retained regression weights across batches and added one
classification batch. NRMSE .52321, F1 .62398 → .62701, .83546
accuracy, 61.78 s and 4.71 GB. This exceeds the 60 s target.

14732 SHA-256
`2fd92f11d7e3bbb543fcc71736ee0a4afc1ee25df24e1451f620b6388691663f`.
The diagonal-free interaction gave HIVA F1 .96049 using threshold .5
and .96094 at .4. A conservative blend gave .95990. The total for
all three was 22.79 s, 9.53 s model time, .38 GB GPU. KDD rebalancing
reduced F1 to .60193, NRMSE .52331 in 58.64 s. Keep the .4 binary
path and drop that categorical correction. Freeze the mixed regression
path from 14725 with a 45 s admission cutoff on the final batches.
The prior development comparisons do not verify the quality thresholds
on other masks.
