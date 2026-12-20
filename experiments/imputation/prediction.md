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
