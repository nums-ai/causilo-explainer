# Causal direction feasibility study

Exploratory companion to roadmap 08. The two frozen synthetic grids test
[residual independence](track_a.md) and [context replacement](track_b.md).
The pairwise endpoints do not measure graph recovery. Both use a frozen
Causilo 1.5 regressor, one ensemble member and RNG seed 42. Neither requires
TabKit.

## Studio execution

Use the repository manifest with a command override. Preview each stage
against the committed revision before seeking approval.

```sh
nums submit --manifest nums.cpu.yaml --target studio --gpus 0 --name cd-J0 --dry-run -- bash benchmarks/causal/studio.sh J0
nums submit --target studio --gpus 1 --name cd-J1 --dry-run -- bash benchmarks/causal/studio.sh J1
nums submit --target studio --gpus 1 --name cd-A --dry-run -- bash benchmarks/causal/studio.sh A
nums submit --target studio --gpus 1 --name cd-B --dry-run -- bash benchmarks/causal/studio.sh B
```

J0 checks pytest and 220 A and 770 B cells, including the extra pilot seed
on the full grid. J1 measures four independent tables per iteration. Each
combination of n, output mode and execution strategy has one initial pass
and five warm passes. Only the first pass of the process includes cold model
loading. CUDA events include stream idle time between fit and prediction.
Peak allocated bytes are cumulative high-water marks within each job.
Use the scheduler record to measure allocated GPU time.

Use the request receipt to join the commit to archive results when the
runner revision is null. Keep raw results under evaluations/runs/. After
fetching, pass a complete J1, A or B record (plus its matching MSS record for full B) to
`uv run --locked python benchmarks/causal/report.py PATH`.
The score summary gives exact ties half credit and averages confidence ties
before evaluating each retained prefix. Selective risk is conditional on a
decision. Report coverage alongside errors, including on negative controls.
Failures are counted separately. Pair full-coverage scores within case,
average differences over shifts within each SCM and bootstrap SCMs within
each n with 5,000 replicates. No intervals for fewer than ten units.
Pilot seed 100 is excluded from confirmatory estimates.

## External comparison

[Appendix B](https://arxiv.org/pdf/2610.29530) and the
[reference implementation](https://github.com/causality-lab/loscar/tree/ff8d00dcd24eb8ac4829c377893e11232f6d691d)
define the comparison. The external loader downloads pinned
[skewd](https://github.com/causality-lab/skewd/tree/312632b848a22a1eca22320204b0657154bcbb2c) data into scratch and verifies Git blob IDs. Verify data revisions,
access terms and applicable TabPFN weight rights before benchmarking. No
third-party pairs or model outputs are bundled.

Use 99 eligible Tuebingen pairs with floating-point weights. Keep the 5
AN/LS/MNU, 4 SIM, 3 Dataverse and 6 skew groups separate. Merge the two
noise families within each medium and strong skew group. This yields 19
equally weighted groups and 2,899 pairs. Score standardized in-sample
residuals, matching the reference bandwidth on the first 100 rows. Time
both implementations with synchronized device, matched pair order, setup
and ensemble settings disclosed. Keep failures visible. Do not infer a
speed ratio from paper accuracy or from independent-query synthetic runs.

For the full synthetic grid use `A full` or `B full` on GPU. Run the
matching CPU `MSS full` separately to avoid holding a GPU during kernel
tests. Set `--budget 128` or `--budget 512` for each stage. Use batch size
one by default. Set `--batch-size 2` for A or `--batch-size 4` for B only
after checking numerical agreement and speed on J1. A batches the two
directions, B batches successive points on a single replacement curve.
MSS uses four single-threaded worker processes. Match all cases by budget,
mechanism, shift and seed. Require a complete join before analysis.

### Reference timing

The optional MATCH stage is for internal non-commercial research under
[Prior Labs' TabPFN-3 license](https://huggingface.co/Prior-Labs/tabpfn_3).
Check applicability before running. It downloads the pinned public
TabPFN-3 default regression checkpoint into scratch, checks the SHA-256
digest and disables telemetry. No weights or per-pair outputs are bundled.
The shared v1 tabular checkpoint pack inspected in Studio 14501 contained
3.5 and 3.5 Fast rather than the required v3 checkpoint.

Use the same pairs, device, order, blocked HSIC and preprocessing for both
providers. Alternate which provider runs first. Time both directions,
including fit, inference, synchronization and HSIC. Exclude data and weight
downloads from both. Report the aggregate wall time ratio and the distribution
of paired times. The reference uses the default eight estimators. Causilo
uses one. The comparison measures these deployed configurations.

For Tuebingen pair 27 the first 100 values of a coordinate are constant.
Use up to 1,024 evenly spaced values only when the median bandwidth is
undefined and record every fallback. Use the same rule for both backends.
The comparison differs from a literal execution of the upstream helper
in this case. The external pair audit checks the exact synthetic pair IDs,
floating-point weights and weighted decision curve independently.

The separate SINGLE control selects the ten smallest SHA-256 digests of
`cd-1v1-v1/{group}/{pair_id}` in each group, independent of outcomes.
Run 190 pairs on one GPU with one member per provider. Verify fitted counts
after each fit from the Causilo ensemble plan and TabPFN ensemble configs.
Do not extrapolate this control's accuracy or timing to the 2,899-pair run.


## Reproduce the measured runs

See the [measurements and revision ledger](../../evaluations/causal/measurements.md).
For an exact replay use the recorded commit and the same manifest and command
override as the pilots. Use the CPU manifest for J0 and MSS. For the other
stages use the root manifest with one GPU. Keep each attempt separate.

| Workload | Arguments following studio.sh |
|---|---|
| Synthetic grids | A full, B full, MSS full, each with --budget 128 or --budget 512 |
| External evaluation | EXT full |
| First holdout | CONF |
| Larger replication | CONF full |
| Cross-fitted hybrid | HYBRID full |
| Full paired timing | MATCH full |
| Stratified control | SINGLE full |

For each task in the ledger fetch results into ROOT/TASK. Save the NUMS
preview and submission receipts as ROOT/TASK.preview and ROOT/TASK.submit.
Run `uv run --locked python benchmarks/causal/export.py ROOT` to generate
the measurements. The audit helper accepts the fetched EXT directory and
the pinned Tuebingen pairmeta.txt file. All named paths are local. Keep
source tables, raw outputs and runtime credentials out of version control.
