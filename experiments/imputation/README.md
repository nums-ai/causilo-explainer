# Imputation experiments

## Final experimental results

**RQ1 · Reconstruct missing cells.** Use the [bounded wide-table path](bounded.py)
for HIVA and KDD. All 24 masks preserved observed values. Maximum computation
including scoring was 16.32 s and 52.02 s respectively. The longest process
took 80.26 s including startup and comparison. For OpenML-10 use
[cap64](cap64_open.yaml). It averaged 2.87 s over 90 cases. NRMSE at
10%, 30% and 50% missingness was .52432, .63043 and .73113. Only the first
cleared its error target. Accuracy was 65.64%, 63.62% and 59.51%, below
all three targets.

**RQ2 · Predict with missing inputs.** Use [differences.predict](differences.py)
for the primary comparison. It selects contexts from training data and
query masks. Loss fell 4.534% vs native across 816 cases (95% dataset
interval 2.855–6.487%). It won on 33/34 datasets and missed the 5% target.
Loss increased more than 1% on 20 cases and more than 5% on none.
Matching date conversion reduced the gain to 4.500%. The batch adjustment
also uses other queries’ observed values and remains exploratory at 4.586%.

These are development results on reused tasks. The final policy has no
full-panel timing measurement. Only 600 cases have all fixed comparators.
The experiments leave the public API unchanged.

## Review and reproduction

| Track | Entry point | Verified scope |
| --- | --- | --- |
| RQ1 wide tables | [bounded.reconstruct](bounded.py) with the switches below | [24 HIVA and KDD cases](guarded_results.csv), including process wall time and fallback |
| RQ1 OpenML | [allocation.combine](allocation.py) via [cap64_open.yaml](cap64_open.yaml), cap64 | [90 masks](prediction.md#effective-residual-count), mean H100 time 2.87 s. Accuracy and two NRMSE goals remain open. |
| RQ2 primary | [differences.predict](differences.py) wraps the mixed wide trial | [4.534% on 816](prediction.md#large-classification-extension). New predictions for 12 SDSS17 cases. No integrated timing. |
| RQ2 transductive sensitivity | [selection_bias.predict](selection_bias.py) assumes stable feature distributions | [4.586% on 816](prediction.md#conditional-selection-adjustment-on-observed-batches), incremental CI on the other 26 tasks includes zero. |
| RQ2 mixed wide trial | [screen_extension.predict](screen_extension.py) with the same executor | [4.516% on 816](prediction.md#wide-classification-with-replicated-feature-selection), 36 replacements. Increment CI crosses zero. No full timing. |
| RQ2 | [support_guard.predict](support_guard.py) wraps [calendar_peer.predict](calendar_peer.py) with a persistent one-worker process pool | [TabArena](prediction.md#calendar-aware-prediction) +4.51% vs native, +4.47% with identical date conversion. [Natural gaps](prediction.md#early-exit-on-familiar-masks) require a separate safeguard. Both analyses reuse exposed panels. |

<details>
<summary>Earlier RQ2 policies and timing coverage</summary>

| Track | Entry point | Verified scope |
| --- | --- | --- |
| RQ2 calendar-aware | [calendar_peer.predict](calendar_peer.py) with a persistent single-worker process pool | [4.51% vs native, 4.47% with matched date conversion](prediction.md#calendar-aware-prediction), 20 harms over 1% on 816. Exploratory change on one task, p95 2.78× on that task. |
| RQ2 record matching | [record_match.policy](record_match.py) with a persistent single-worker process pool | [4.32% gain](prediction.md#training-record-extension), 31 harms over 1% on 816. Four tasks changed. Pilot p95 2.84× (15738). |
| RQ2 new validation | [transfer.forecast](transfer.py), [probability floor](risk.py) | Ten new natural-gap tasks +.66%, zero harms above 1% in 50 cases. Added dropout +11.78% on six tasks. |
| RQ2 projected peer | [specialist_pool.block_peer](specialist_pool.py) with `expanded=True`, light blend for eligible block projections, otherwise extended policy below | [4.25% gain](prediction.md#projected-peer-extension) on 816 cases, 31 harms over 1%. Best fixed +4.36% and regret 1.11% on 600. |
| RQ2 extended policy | [frozen_peer.long_route](frozen_peer.py) with the light blend in [tall_peer.forecast](tall_peer.py) using `TALL_FULL=1`, otherwise targeted projection below | [4.21% gain](prediction.md#long-table-extension) on 816 conditions, 32/34 wins. [Seed-zero warm p95 1.29×](panel_timing.md) across 34 tasks. Best fixed +4.30% and regret 1.14% on 600 only. |
| RQ2 mask-only decisions | [frozen_peer.eligible](frozen_peer.py), [companion.dual](companion.py) with `thin=True` and `asymmetric`, otherwise [reference](latent_down.py) | 4.04% gain on 816 conditions. The 2.05× warm p95 applies to the eight-task pilot. |
| RQ2 targeted projection | [specialist_pool.estimate](specialist_pool.py), half blend on eligible masks | 4.15% gain on 816 cases, 32/34 wins. See [timing and replay limits](prediction.md#projected-mixture-extension). |
| RQ2 exploration | [consensus.forecast](consensus.py) on eligible classification cases only | 4.12% gain with logarithmic pooling, 4.18% with transductive calibration. Neither meets 5%. |

</details>

From the repository root with verified [Studio outputs](receipts.tsv)
under `experiments/runs`, replay the analyses without launching training.
The first command regenerates the tracked wide-table CSV. For rejected
approaches see [predictor trials](prediction.md) and [retired jobs](verified.md).

```bash
python -m experiments.imputation.updated --guard
python -m experiments.imputation.latent_report cap64
python -m experiments.imputation.calendar_report
python -m experiments.imputation.calendar_report --screen
python -m experiments.imputation.calendar_report --differences
python -m experiments.imputation.calendar_report --selection
python -m experiments.imputation.calendar_report --warm
python -m experiments.imputation.calendar_report --external
python -m experiments.imputation.support_guard --early --warm
```

With the experiment dependencies and original inputs, also run
`python -m experiments.imputation.support_guard --early` to rebuild
the mask decisions and both versions of the natural-gap comparison.

<details>
<summary>Earlier analysis commands</summary>

```bash
python -m experiments.imputation.latent_report normalized
python -m experiments.imputation.latent_report lean
python -m experiments.imputation.latent_report guard
python -m experiments.imputation.latent_report corroborated
python -m experiments.imputation.latent_report joined
python -m experiments.imputation.latent_report allocation
python -m experiments.imputation.companion_audit --blocktime
python -m experiments.imputation.consensus_report matches_down
python -m experiments.imputation.companion_audit --matchtime
python -m experiments.imputation.frozen_peer_report
python -m experiments.imputation.companion_audit
python -m experiments.imputation.pooled_report
python -m experiments.imputation.pooled_report --special
python -m experiments.imputation.pooled_report --tall
python -m experiments.imputation.pooled_report --block
python -m experiments.imputation.pooled_report --matches
python -m experiments.imputation.latent_report reconcile
python -m experiments.imputation.tall_report --timing
python -m experiments.imputation.tall_report --async
python -m experiments.imputation.companion_audit --isolated
python -m experiments.imputation.transfer_report
```

</details>

To check the dispatch independently of model inference, run
`python -m experiments.imputation.record_match` with the archived
ledgers and original TabArena inputs available. It verifies splits,
masks and branches on the 816 corrupted cases. The policy accepts
the observed train and query frames, training labels, metric, a
measurement object and an executor as in [overlap.py](overlap.py).
Queries receive no test labels or scenario identifiers.

See [predictor trials](prediction.md) for rejected variants and
batch-only sensitivity analyses. [Earlier measurements](verified.md)
cover retired jobs, partial controls and the original protocol.

## Wide-table example

Use the experimental wide-table entry point at `5be9333`.
It accepts a masked training frame and query frame with the same
columns. Supply only predictors. Use floating point for numeric
features and object columns for nominal features. It returns a copy
of the completed query and per-table diagnostics. It does not change
the public toolkit API. See [measurements](verified.md) and the
[Studio request ledger](receipts.tsv).

```python
from experiments.imputation.bounded import reconstruct

filled, diagnostics = reconstruct(
    train_features, query_features, seconds=55, reverse=True, boost=True, guard=True
)
```

This selects the likelihood correction for binary tables, the projected
model for repeated binary gaps and boosted dense corrections for mixed
tables. Install `xgboost-cpu==3.4.1` for the mixed correction. See
[predictor experiments](prediction.md). The binary and mixed switches apply to
disjoint inputs. The guard skips dense regression when at least three
partially observed training columns share identical gaps. See the
[24 matched results](guarded_results.csv). To reproduce the first 24 results at `35d4459`,
omit all switches. Budgets below 55 seconds skip boosting.

For an exploratory binary variant pass `project=True` (commit
`b1fcc1a`, Studio manifest `projectbinary.yaml`). When at least two
rows and at least 10% of queries share one nonempty missingness pattern
and all other rows are complete, exclude the jointly absent columns
from the model inputs. Require at least two absent columns and one
visible column. Keep training responses and all observed query values.
The default remains the frozen method for all 24 primary comparisons.

Use the Studio runtime and checkpoint environment from `run.sh`.
The budget is a soft limit between stages. A running batch can exceed
it. Each `bounded_eval` child also has a hard 290 s timeout from
process launch through loading, reconstruction, and scoring both arms.
Each two-arm sweep has a 1,500 s deadline per dataset. Count a timeout
as missing coverage. Do not substitute a previous result for a timeout.

* A complete query passes through unchanged. A budget below five
  seconds or a single feature selects training median or mode.
* All-binary nominal inputs use simultaneous sparse logistic prediction
  and a nonlinear interaction on the retained off-diagonal weights.
  Class 1 denotes the less frequent training level and uses threshold
  .4. Without a complete interaction checkpoint use median or mode.
* Mixed inputs use observed-pair estimates, full training-vocabulary
  associations, and small trees. Very sparse numeric features start
  at their training median. Up to four official Causilo regression
  batches refine up to 128 numeric targets with at most 48 other
  predictors, 1,024 observed training labels and 512 queries each.
  Extra cells keep their base values. Query masks govern allocation.
  The count of available targets can also be below the cap.
* Check column and row identity, completion and exact preservation
  of observations. A wholly missing training column is an error.
  Report the chosen path, fallback, tree count, TFM targets, queries,
  calls, elapsed model seconds and budget overrun. The runner also
  measures CUDA allocations, fit counter and scoring time. The fit
  counter covers Causilo preparation only. CPU RAM is not measured.

Use `boundedbinary.yaml` (HIVA, 14739) and `boundedmixed.yaml` (KDD,
14743) for the two frozen Studio runs. MCAR10 seed zero is the
development mask. The other 22 conditions cover independent mask
draws on these same datasets, including MCAR30, MAR30 and block30.
They measure stability within each dataset. After fetching
and checking the listed logs, run from the repository root.

```bash
python -m experiments.imputation.coverage
python -m experiments.imputation.projection_report 32
python -m experiments.imputation.router_report
```

The first report compares the combined 34-task results to their shared
median/mode baseline. The existing 32 tasks use the row-local projection
evaluation with verified reuse of unchanged predictions. The two wide
tasks use the bounded runner. The second report retains the original
PR12 gate on its measured 32 tasks. Do not claim the PR12 gate across
all 34. Historical slow controls for the wide pair are incomplete.
The third report joins mask-only downstream decisions to verified
native or adaptive measurements. Its replay timing excludes the
old predictions and cannot estimate warm p95.

## Bounded downstream evaluation

Start with [router.choose](router.py) for the 34-task reference and
[frozen_group.eligible](frozen_group.py) for the projected variant.
The latter takes only feature tables. The downstream predictor ranks
features using training labels. Query labels enter only the scorer.
See [pilot and validation details](followup.md). After fetching
the verified logs, compare each run with the prior reference.

```bash
python -m experiments.imputation.familiar_report familiar
python -m experiments.imputation.familiar_report reorder
python -m experiments.imputation.familiar_report frozen_group
python -m experiments.imputation.familiar_report recovered
python -m experiments.imputation.familiar_report sampled
```

For the separate 8-task [distribution and block pilot](followup.md#query-distribution-and-block-weighting-pilot)
use `context_shift.yaml` and `python -m experiments.imputation.context_report`.
The observed-value arm is transductive. Keep it separate from the
mask-only benchmark.

## New prediction methods

See [posterior, residual and reverse likelihood experiments](prediction.md).
For the updated binary method call `reconstruct(train_features,
query_features, reverse=True)`. Repeat the nine non-block runs with
`reversebinary.yaml` and join the unchanged 14764 block results
with `python -m experiments.imputation.reverse_report`. The default
retains the original benchmark. No downstream labels enter reconstruction.

## Historical development log

The following sections document controls and exploratory jobs. The
old wide chains, multiple draws and full OOF schedules were retired.
The new entry point and manifests above supersede their execution plan.

Development experiments for roadmap 05. Only predictor columns enter completion.
All listed scores are measured on CPU unless a device is explicitly named.

## Studio pilot ledger

| Track | Studio job | Request ID | Git revision | Manifest |
| --- | --- | --- | --- | --- |
| RQ1 | 14496 | dbe516c9594945cf8e8a78af1813afad | b59ca44 | rq1.yaml |
| RQ2 | 14494 | 3aa9cc6c47eb402f9bef16755121a132 | 0964fa8 | rq2.yaml |

Both requests use one Studio GPU, tabular-eval-runtime:v1 and
causilo-1-5-checkpoints:v1. RQ2 also mounts tabarena-inputs:v1. The loader
checks for named ARFF files, then falls back to official OpenML URLs, checking
the frozen data MD5, nonoverlapping complete split and logging the split hash.
Each request persists scores.jsonl under RESULT_DIR. From the worktree root,
`bash experiments/imputation/collect.sh rq1` and its rq2 counterpart poll
existing requests, retain logs and fetch into ignored experiments/runs folders.
The collectors take an exclusive lock per request and cannot submit jobs.

The PR12 references at 55cdc3dd are the imputer, AuditMasker, numeric metric,
numeric comparator and two manifests. The pilots use the current main adapter
with Causilo 1.5.1, one estimator, seed 42. PR12 here means the chained
algorithm. Optimized model reuse is a separate development variant.

## CPU checks and initial measurements

The cache revision was 4ca2275bae85014a19422e8c18fcf8f24c5c14e1. Both model
hashes matched the PR12 checks. OpenML-10 uses the pinned
[TabSil evaluation](https://github.com/aiden-jeon/tabsil/blob/0e9c3f2/training/src/tabsil_train/benchmarks/unsupervised/impute.py)
for file verification, complete rows, subsampling, masks and scoring. All
columns of those transductive tables participate. There is no downstream label.
For inductive prediction the task target is removed before masking.

| OpenML MCAR | Median/mode NRMSE | 95% dataset bootstrap | Categorical accuracy |
| --- | ---: | ---: | ---: |
| 10% | 1.00994 | 0.97956–1.03913 | 0.49610 |
| 30% | 1.02898 | 1.01250–1.04569 | 0.48681 |
| 50% | 1.02769 | 1.00642–1.04720 | 0.48949 |

Coverage was 90/90, with 10 numeric and seven categorical tables per seed.
The pinned MissBench generator produced 462/462 scorable conditions at p=0.4,
seed 0, repeat 0. Mean median-imputation NRMSE was 1.62279. Its denominator
is the standard deviation of hidden values per column. OpenML-10 uses the
whole column. Report each suite separately.

| MissBench pattern | Median NRMSE |
| --- | ---: |
| mcar | 1.06198 |
| col_mar | 1.19125 |
| self_mnar | 1.61765 |
| nn_mnar | 1.05940 |
| block_mnar | 1.08083 |
| pol_mnar | 1.63470 |
| soft_pol_mnar | 2.02763 |
| latent_mnar | 1.06211 |
| clust_mnar | 1.06908 |
| phase_mnar | 1.25820 |
| censor_mnar | 4.78788 |

On EgyptianSkulls MCAR, 304 artificially hidden cells, median scored 1.01170,
PR12 0.96947 and observed-only 0.96540. Sequential reuse gave 0.96947 in
5.01 s versus 8.51 s for PR12 in separate CPU checks. The context cap of
1,024 did not bind. Cross-seed refinement doubled the number of column fits
to 10 without improving the observed-only score. Check seed diversity before
scaling this variant. A single stochastic draw scored 1.19093.

| TabArena r0/f0 MCAR10 seed 0 | Native | Median/mode | With indicators |
| --- | ---: | ---: | ---: |
| Airfoil RMSE | 2.36787 | 2.76459 | 2.51747 |
| Fitness Club log loss | 0.47930 | 0.47975 | 0.47810 |
| Fitness Club 1 − AUROC | 0.19514 | 0.19767 | 0.19629 |

These checks establish execution and metric direction. They cannot support
GPU speed claims, an oracle estimate, or a choice of policy. All 34 TabArena
splits loaded after preserving ARFF STRING fields on six tasks. Pilot choices
are listed in rq2.py. The 8 × 16 conditions include one original control and
five shifts with three seeds. The pilot block mask selects floor(d/2) columns
and about 60% of rows. Odd widths therefore undershoot 30%. The revised
variant adjusts row probability. The pilot multiple arm averages downstream
predictions from three seeded chained fits. The later draw arm explicitly
samples conditional probabilities or one of 19 regression quantiles.

## Reproduction and follow-up

Use separate empty RESULT_DIR folders and local scratch for input caches.
Use the external checkout paths and hashes in run.sh, with the project root
and src on PYTHONPATH. Local checks used Python 3.12, pandas 2.3.3, torch
2.16.0, OpenML 0.15.1 and Causilo 1.5.1. Install matplotlib, xgboost, einops,
liac-arff and scikit-learn for benchmark imports. Set WEIGHTS to the directory
containing classifier and regressor folders. Keep original and MatrixFormer+
source revisions in different processes.

```sh
uv run --locked --with scikit-learn --with liac-arff python -m pytest -q tests experiments/imputation/test_protocol.py
python -m experiments.imputation.numeric generate "$scratch" --full
python -m experiments.imputation.baseline "$scratch"
python -m experiments.imputation.report "$RESULT_DIR/scores.jsonl" full_baseline
python -m experiments.imputation.smoke
```

The numeric replay modes causilo, tabimpute and matrixformer_plus read the same
scratch matrices. Supply --source for external comparators. Checkpoint and
source hashes are verified. Keep upstream source and raw data outside Git.
The inductive module uses training standard deviations. The rq2 --extended
mode evaluates 34 tasks and includes three extra shifts. Selection compares
three training-only folds and requires a 2% validation improvement to leave
native. Test oracle and post-hoc best fixed estimates are descriptive. Bootstrap
draws resample datasets after averaging within dataset. Count errors against
expected coverage. Pilot elapsed times include setup and scoring. Compute
warm p95 separately after warmup. Calls count adapter preparations.

Freeze the selector before running holdout.py. The [QDMAC replication
roster](https://arxiv.org/abs/2612.00821) uses seeds 20–24 and 75/25 splits.
The panel implementation uses a local deterministic singleton repair rule.
It tests Causilo on the roster and does not reproduce TabPFN. Keep splice
in the ledger and exclude it from independent aggregates because it overlaps
TabArena. Four datasets also receive a natural-missingness control.

GPU targets remain hypotheses. Recalculate GPU hours with actual wall time
and coverage before expansion. The preliminary pilot estimate is 1.5–5 GPUh
combined and the full estimate is 19.5–57 GPUh. Pool requires separate approval.

For the numeric development replay, use the causilo mode with --ablate for
PR12, observed-only, context cap, disagreement refinement and estimator reuse.
Set IMPUTE_WARM_REPEATS=20 for an instrumented subset. The first measurement
is a fresh Run in the current process. Warm repetitions rerun completion and
scoring and retain the estimator cache for reuse variants. Count process
startup separately. Enabling this on every cell multiplies the workload by 21.

A separate mixed-type smoke check used the first 128 complete cmc rows at
MCAR30 seed 0. Factorizing classification targets in first-seen order changed
the chained result. Passing the original labels to the reusable estimator
restored agreement with PR12 on both aggregate scores (NRMSE 0.880397,
accuracy 0.681486). This reduced table is excluded from the OpenML-10 totals.

## Selection protocol revision

The deployment arm takes only the observed training features, task labels and
metric. It uses seed 42 and never regenerates the missing cells. The separate
known_shift diagnostic has access to pre-corruption training data and the
synthetic mechanism. Neither selector sees test losses. Report mean relative
gains, win rate, loss increases over 1% and 5%, and regret divided by native
loss on paired successes. Give the number paired for each method and keep
missing and failed policy records in the coverage denominator.

The four QDMAC natural controls are supplemented by six OpenML v1 datasets
with verified missing predictors and complete labels (colic 25, hepatitis 55,
breast-cancer 13, vote 56, breast-w 15 and mushroom 24). This produces ten
natural datasets and 15 panel datasets, each with five splits. Excluding
splice leaves 120 independent evaluation conditions. No holdout prediction
was used for development. Inductive reconstruction includes macro-F1 per
categorical column on artificially hidden test cells.

## Studio recovery and batched follow-up

Both pilots started on H100. The original RQ1 runtime lacked xgboost, which
the upstream generator imports even for MCAR. The separate numeric pilot
14504 (f01790543dae430f82cf4bebfc2ecc40, ca3d41a) installs xgboost-cpu and
matplotlib and excludes all OpenML-10 cells. On Airfoil, mean NRMSE across
three seeds at MCAR10 was 0.29692 chained and 0.27326 observed-only. At
MCAR30 it was 0.51668 and 0.48281. Observed-only took 10.7 s per cell,
well above the 3 s target. The batched follow-up groups independent column
contexts by task and reuses the official estimator across tables. It compares
one and eight ensemble members on identical masks. The one-member CPU mixed
smoke matched observed-only NRMSE and accuracy (0.84264, 0.70095).

For downstream deployment, dataset wins require the within-dataset mean
relative loss to be below one. Relative regret uses the best candidate loss
as denominator. Zero best losses are counted and excluded from that metric.
The cell-level win rate and native-normalized regret remain secondary.

## Training-only OOF run

The oof entry point deduplicates the 80 distinct training inputs across
eight tasks, three synthetic train masks, three seeds and an unmodified
training control per task. Only observed training predictors and labels
enter the inner three folds. The test fold is never scored by this job.
Every refit replaces the fitted context while retaining compatible model
weights. The pilot prediction ensemble and the revised conditional-draw
ensemble must be analyzed separately. The training-only synthetic smoke
completed all five candidates in all three folds, 93 estimator preparations.

The first 24 downstream records gave a median of roughly 1.84 seconds per
estimator preparation including inference. At 9,248 estimated preparations
(assuming no native missing cells and no constant labels), the initial
eight-task RQ2 pilot alone projects to 4.7 GPUh. This estimate omits queue,
startup, larger-table effects and failures. Recalibrate using terminal
runtime before extrapolating to the larger suite.

The training-only selector job is 14508 (a55a37548ef34e8a90ae93004f7cfc87,
49ee645). A separate batch policy receives a boolean query missingness
matrix. It resamples entire mask rows onto validation features inside each
training fold, preserving existing gaps. It compares native and chained PR12
only, defaults to native for complete queries, and sees neither query values,
labels nor a mechanism name. The pilot replay preserves the block mask from
0964fa8. Match scores by dataset, seed, shift, split and mask hashes before
using any saved losses. Keep these results separate from training-only
selection and the QDMAC panel evaluation.

Batch job 14509 (0dcf79c495624994b8f239e966f73180, 4b4c54c) uses the
uncorrected mask union. On Airfoil original to block seed 0, the mask hash
matched pilot 14494. CPU native fold RMSE was 1.990, 1.776 and 1.785 versus
1.547, 1.546 and 1.410 for PR12. The batch choice was PR12. The corresponding
H100 pilot test losses were 1.42581 and 1.05059. This is one post-hoc example.

### Mask calibration

The mask audit replays the 128 pilot conditions twice without fitting models.
For each column, thin sampled missing cells with probability of retention
max(0, query rate − observed training gap rate) divided by
((1 − observed training gap rate) × query rate). Set retention to zero for
a zero denominator. Existing gaps remain. For complete training columns the
original mask is retained. The union and corrected fractions below are means
of per-condition validation rates, using all three folds.

| Shift | Query | Union | Thinned |
| --- | ---: | ---: | ---: |
| MCAR10 to MCAR10 | .0990 | .1902 | .1073 |
| MCAR30 to MCAR30 | .3012 | .5107 | .3129 |
| MAR30 to MAR30 | .3028 | .4979 | .3127 |
| MCAR10 to MCAR50 | .5086 | .5579 | .5080 |
| Original to block | .2872 | .2867 | .2865 |

Sampling variation and columns with more missing training values than query
values explain residual gaps. Report both versions. A more closely matched
rate alone establishes no loss improvement.

Calibrated batch job 14512 (139523fedf624a95b2dbc310e828d4e4, 1e1f696)
keeps candidate models fixed and changes mask sampling only. Batched
OpenML job 14505 uses ecc5034e3b5343bea0b0011391f90dae at 0873c77.
Use replay.py to join either batch-policy ledger with pilot 14494, checking
split and mask hashes. Its sum of selection and candidate times is a cost
estimate from two executions. A warm end-to-end timing run is still required.

The independent panel comparison includes a Causilo adaptation of QDMAC
Algorithm 1. It assigns injected panel signatures by largest remainder within
each class and unions the result with natural gaps. The two mask-only selectors
observe the entire query missingness matrix and never see injection labels.
Report this distinction alongside their separate results. The original five
methods define the pilot oracle. QDMAC is evaluated only on panel dropout.

Numeric job 14513 (054853879fb347e787b708bb0b58556a, 2083b92) covers
all 462 pairs with persistent chained estimators, batch1, batch8, TabImpute
and MatrixFormer+. The submitted version relies on the environment for
the legacy encoder module. A later isolated CPU probe on EgyptianSkulls
MCAR loaded TabImpute with TabPFN 6.0.0, sklearn 1.7.2 and huggingface-hub
1.33.0 and scored 0.96997. MatrixFormer+ in a separate process scored
0.97898. Both revalidated the pinned files. Check all per-method records
before using the TabImpute-only recovery manifest. This CPU evidence does
not certify the submitted GPU runtime.

OpenML calibration 14514 (71f4336e075b48a68d8549f5cd312ea6, 4986ac5)
scores discrete conditional means and three marginal adjustments. Each
table shares one inference pass across the four exploratory outputs.

The inductive pilot covers the same eight development datasets, each with
four masks and three seeds. Run inductive.py with --pilot for those 96
conditions. Without the flag it processes the remaining 26 datasets only.
The observed method learns once from the nonmissing training labels of each
column and queries missing test rows with their other features unchanged.
Numeric scaling uses the observed training standard deviation. Accuracy
and macro-F1 average over categorical columns with evaluable test gaps.
The protocol checks nonmissing query values before scoring. PR12 retains
estimator construction across sequential fits within a condition.

Inductive Studio 14516 (f01e7a6574924bd193b62f033d1bd714, 59a25fe)
runs the eight-dataset pilot. The CPU check on Fitness Club MCAR30 seed
0 scored 0.74720 NRMSE and 0.53849 macro-F1 for observed vs 0.76594
and 0.53929 for chained.

The downstream supplement keeps the original pilot masks. It evaluates
three conditional draws and a separate context augmentation that appends
each changed training row once, with an additional thinned query pattern.
The latter uses no query values to construct its context and is reported
outside the five-arm oracle. To score the strict training-only policy,
run replay.py OOF.jsonl PILOT.jsonl OUTPUT.jsonl SUPPLEMENT.jsonl and
report.py OUTPUT.jsonl rq2. This replaces the seeded ensemble only in
the new analysis. It checks training hashes and reuses the original
training choice across query masks and seeds with identical inputs.

Supplement 14517 (acddc4f133ad4ca1b938055f3437694e, 66ff96b) uses
the same 128 pilot conditions. The remaining.yaml job runs the 430
non-pilot numeric conditions for TabSil, MICE and MissForest. warm.yaml
measures the optimized chained baseline against both batch sizes on
the 32 pilot conditions with 20 repeats, pooling equal counts per
condition for p95 and separately reporting the mean condition p95.
Studio job 14518 (d8232d08258d4d369f53060782e2be33, 05dc06c) runs warm.yaml.
Studio job 14519 (97305db35e6c41058e06c35ad361dd32, 05dc06c) runs remaining.yaml.

The OpenML ablation shares four-member fits to compare full context,
a 1,024-row context favoring more complete records (plus class support),
and disagreement refinement across seeds 42–44. Matching is an additional
postprocessing variant. It requires exact agreement on at least three
shared observed features, total negative log empirical frequency at least
log(100 × row count), and unanimous donors. Each column requires eight
or more leave-one-cell-out matches and ≥90% exact hits on observed values.
Hidden values are used solely for scoring. The development CPU audit
retained 9,367 of 503,856 masked cells, with 9,218 exact matches across
numeric and categorical columns combined. This selective accuracy cannot
be compared with the seven-table categorical accuracy target. Each
ablation timing covers the whole group and does not qualify a single
method for the speed gate.
Studio job 14520 (ef04f6487c924201a94cbda5da7dbc0a, a3f3146) runs ablation.yaml.

Run `bash experiments/imputation/supervise.sh` on linked node-05 to
monitor the submitted jobs in receipts.tsv. It takes an exclusive lock,
checks one outstanding request at a time, prioritizes newly terminal jobs
and rotates by oldest attempted lookup even when NUMS throttles calls.
The ledger supplies job and request IDs independently of cached status
files. Fetch and verify the full Studio log before analysis because live
logs are truncated. Raw result directories remain outside Git.

The 26 remaining inductive datasets partition into 17 regular, seven
large and two wide. The wide manifest first measures MCAR10 seed 0 on
both tasks. The other phase skips those two conditions. Limit the number
of simultaneously resident column contexts according to table size,
retaining all training and test rows. The expanded runs reuse estimator
construction across tables for both methods, so timing differs from the
pilot. Report quality on matched masks and compare timings separately.

Budget mode ranks columns by maximum absolute pairwise Spearman correlation
on observed values. It sends at most ceil(55% of incomplete columns) to
Causilo. Targets with observed range above 12 IQRs use their median. Other
unselected columns use ridge estimates. Test all 462 conditions, repeating
the pilot subset 20 times for warm cost. The CPU EgyptianSkulls MCAR smoke
measured 0.96330 NRMSE from three model targets and two ridge targets.

The downstream expand manifests reuse pilot cells with unchanged masks.
For an odd feature count the original-to-block arm requires the corrected
block width, so the pilot extension covers 72 new shift cells plus 12
replacement cells. Preserve the old block results separately. The other
three shards cover 425, 175 and 50 cells respectively. Across all
datasets, keep one original control per dataset and 24 corrupted cells.
The augmented arm remains separate from the five fixed candidate methods.

For the separate batch gate, average the positive columnwise gap between
query and training missing fractions. At 0.15 or higher, augment the
training context using thinned masks. Otherwise keep native. This
development rule is motivated by the block-shift pilot and has access
to masks only. It excludes feature values, labels and scenario IDs
from routing. The gate manifest measures both the native and adaptive
paths with 20 warm repetitions per condition, including routing,
context preparation, fitting, prediction and scoring. Reuse only
estimator construction. Keep this rule separate from OOF choices.

After collection, run `python -m experiments.imputation.paired numeric`
or `python -m experiments.imputation.paired downstream` at the checkout
root. The numeric join expects the CPU baseline.py ledger at
experiments/runs/local/full/scores.jsonl and compares quality only for
that arm. It verifies the 462 failed comparator keys before replacement,
keeps the original failure count and ranks fixed baselines globally.
The budget-to-chained warm ratio compares separate H100 requests.
The downstream join retains conditional draws, strict choices, both
mask-based choices and the gate. The gate job measures end-to-end
speed against a matched native run independently of pilot replay.

The specialist ablation tests a repeated pattern on at least 15% of the
query rows and at least ten percentage points more common than in training.
Only masks enter this decision. Fit on the remaining columns for affected
rows, retaining a native model for the rest. Compare one member on the
same masks as the gate and include four-member native and specialist
controls to separate model capacity from feature selection. The selector
is exploratory on the eight development datasets.

Hybrid development rule on 200 corrected pilot conditions, including
eight original controls. Route using only training and query masks.
Use native below the positive gap threshold 0.15. Above it, favor
the specialist for a repeated signature. Otherwise average native
and augmented predictions only when training gaps are under 5%.
The other cases retain native. Compare all warm timings on one device.
The rule was developed on pilot results, so keep independent data sealed
until its configuration is fixed.

The features manifest keeps all available context rows. It compares
string categories with numeric codes in the earlier four-member run.
Both use categorical dtype. After removing each target column, fit
empirical ranks, median/IQR arcsinh scales or positive feature log
ratios using observed training inputs. Only pairs with Spearman
correlation above 0.5 and 25 observations enter the ratio shortlist.
No row indices or table identities enter these transforms. A strict
majority updates categorical predictions. If the numeric variants
span more than 0.1 observed standard deviations, use their median.
Report variants separately from the optional matching step.

## Independent validation freeze

Freeze the primary selector at 4f98a34, hybrid.decision and hybrid.adaptive.
Use the same rule for the 26 remaining development tasks and the independent
roster. Keep training-only OOF, raw and thinned batch OOF, frequency gate,
specialist and QDMAC-style Causilo as separate comparisons. No score from
these external datasets informed this decision. Subsequent changes are
exploratory on this holdout. External primary measures 20 warm repeats
for native and adaptive. External fixed covers the four imputation methods.
External OOF covers three selectors. Each shard retains all 125 conditions.
Join by dataset, shift, seed and check split and mask. Exclude the five
splice cases before computing independent summaries. QDMAC alignment uses
injected signatures in the panel arm only (70 independent cases).
Natural missingness covers 10 datasets × 5 seeds. Also report the two
arms separately. The parquet URLs, versions, target exclusions, categorical
columns and SHA-256 digests are pinned in holdout_manifest.json. Local
input equality was checked against openml 0.15.1 for all 21 datasets.

Large downstream baseline jobs divide the seven tasks by runtime.
The access manifest handles task 363613 alone and scaled handles the
other six. Reuse the matched native arm of generalize. For each fixed
training mask and draw seed, cache the fitted chain, its completed
training table and the RNG state immediately after training. Reset the RNG
for every query. Validate the entire training frame before reusing state.
The training_hits field distinguishes reuse from the first fit. Exclude
these amortized timings from standalone latency claims. Local CPU Causilo
1.5.1 checks on a mixed synthetic table reproduced both fitted and query
outputs exactly for the chained and posterior draw versions.

## Wide tasks and calibration

Use binarywide and mixedwide to share completed frames across the two
questions. The first MCAR10 reconstruction belongs to 14528. For the
other conditions the recon flag marks reconstruction and the down flag
marks downstream evaluation. Both can be true. Keep original masks and
score downstream on the same completed frames. In the binary path,
validate string levels, ordinal-encode separately inside each fit and
map unseen categories to missing. Query values never enter fitted
contexts. Preserve the original draw stream by advancing a separate
query generator past one draw per missing nonconstant training label.
Observed-only predictions always read the original query.

The confidence pilot uses observed training rows split into three folds,
with the thinned sampler on validation rows. No original missing cells
are recovered for calibration. Apply the same OOF grid to native and
adaptive. This experiment and all changes after the independent freeze
are exploratory. Reproduce the primary and fixed joins with
`python -m experiments.imputation.paired holdout` once OOF is complete.

## Second freeze for a fresh replication

The half-budget policy from 47bb5b8 is fixed before scoring any of the
15 additional datasets. Keep the prior results separate. The sampler
keeps all original observations and randomly retains half the additional
masked views, rounding up. Use native, median and indicator in the
training-only fallback. Reuse the same OOF threshold, signature and
gap rules. Measure selection on the first call and cache the decision
for 20 warm repeats. No changes to the original targets.

Use the public OpenML-CC18 suite 99 roster with 500–6,500 rows and
11–101 reported attributes. Exclude prior panels, natural controls,
TabArena and OpenML development datasets and the related Wisconsin
breast-cancer dataset. Keep the first mfeat representation by numeric
ID to avoid counting shared examples three times. Pin the remaining
15 distinct datasets in fresh_manifest.json. All parquet loads matched
the OpenML Python client locally before scoring. Repeat the same five
seeds and panel protocol. Add natural controls for the two datasets
with missing entries, 23381 and 40966. Score 85 conditions. Treat
natural coverage here as a small subset. This replication cannot
replace the original natural ten or the 34 development tasks. Run
`python -m experiments.imputation.paired freshpaired` to combine the
two ledgers after verifying their Studio manifests.

## Bounded redesign

The expensive remaining column loops were discontinued. The earlier
full-grid plan and projections describe the previous design. Keep
cancelled snapshots in partial.jsonl with a local SHA-256 and listed
size. They lack a completion manifest. Never use them to assert full
coverage, retry them or silently estimate a missing baseline.

Start with joint.yaml on the official HIVA and KDD repeat 0, fold 0
MCAR10 seed 0 split. Stop each subprocess after 290 seconds including
loading. Train only on the predictors. For every encoded target, exclude
all features owned by that column, including its missing flag. Select up
to 48 correlated inputs from a shared cross-product, solve small ridge
systems in parallel and compare batched nonlinear heads. Stop refinement
at a time check every ten steps with a 40-second model budget. Retain
ridge when there is no checkpoint. Both reconstructions share encoding
and timing. Categorical outputs use at most the 16 most frequent training
levels, so inspect high-cardinality results separately. Unseen query
levels remain unchanged wherever observed. No foundation model is needed
for this first screen. Only consider a bounded number of targeted calls
after measuring quality and runtime. Screen for 60 seconds per table,
five minutes maximum, NRMSE within +2% and macro-F1 within −1 point of
available baselines. Keep original research gates separate.
