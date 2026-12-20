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
