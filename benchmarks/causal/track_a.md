# Track A — bivariate direction under location-scale noise

Roadmap 08 exploratory benchmark. This measures pair orientation and selective
risk. It cannot establish the graph-level targets or validate the conditional
independence test in 07.

## Frozen synthetic protocol

Each SCM supplies n context rows plus n independent queries. Standardize both
using context statistics. Pilot on seed 100 at n = 128 for linear Gaussian,
quadratic and heteroscedastic mechanisms. Full grid uses all ten mechanisms,
seeds 0–9 and n in {128, 512}. Separate the linear Gaussian negative control.
The answer key is read only when packaging records.

* M0 subtracts the predicted conditional mean.
* M1 subtracts the predicted median and divides by the conditional 95th
  minus 5th percentile range expressed in Gaussian standard deviation units
  (minimum scale 1e-8). Crossed or nonfinite predictions fail the case.
* M0 and M1 compare reverse minus forward n × biased HSIC with Gaussian
  kernels using median positive squared distance in each exponent denominator.
  A positive score selects the first column as cause. For selective decisions
  require rejection only in the opposite direction at 5% with 99 paired
  permutations and a plus-one correction. These are diagnostic p-values
  conditional on the fitted predictor, with regression error still present.
* M2 takes the median M1 score across five paired bootstrap contexts with a
  fixed query set. Require at least four signs matching the nonzero median.
  Resamples measure sensitivity and do not count as independent SCMs.
* Refit each method after swapping columns. Rank forced predictions by
  absolute score. Report abstention separately from fixed coverage metrics.
  Per case M0 and M1 each take four prediction calls, M2 takes twenty.
  Include permutation and swap overhead separately for any speed comparison.

## Sources & license

Independent implementation informed by [Klippert et al. §§2–3, 5 and
Appendix B](https://arxiv.org/pdf/2610.29530) and the public
[bivariate implementation](https://github.com/causality-lab/loscar/blob/ff8d00dcd24eb8ac4829c377893e11232f6d691d/src/loscar/loscar_bivariate.py)
([MIT](https://github.com/causality-lab/loscar/blob/ff8d00dcd24eb8ac4829c377893e11232f6d691d/LICENSE.txt)).
No upstream material bundled. Use the repository's pinned Causilo 1.5
runtime and original synthetic pairs. Keep raw results internal.

Table 1 reports 90.04% accuracy and 94.55% AUDRC averaged across 19
benchmarks. The paper uses TabPFN-3, and its companion benchmark scores
in-sample residuals. For a direct comparison, verify data and baseline weight
terms separately, reproduce in-sample evaluation with identical pair filtering,
Tübingen weights, per-benchmark metrics and macro averaging, and time both
backends under identical conditions. Assess the one percentage point accuracy
margin and threefold speed target only there.

## Pilot-driven ablation

On seed 100 the linear Gaussian negative control passed the M2 stability
threshold while M1 abstained. Before main-grid evaluation, add M2-gated as
a secondary selective policy. Issue the M2 decision only if M1 also decides
and agrees in sign. Keep the M2 ranking and report changes in selective
risk, coverage and control decision rate. No extra model calls.
