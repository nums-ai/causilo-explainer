# Causal direction study

## Findings

* **Residual independence.** At the 19-group point estimates, Causilo met the one-point accuracy margin and threefold speed target against the matched TabPFN-3 run. The paired accuracy interval includes zero. This supports the speed finding without establishing higher accuracy. On synthetic data, the n=512 M1 gain over M0 comes entirely from ten heteroscedastic cases. Stable bootstrap votes can still issue directions on a linear Gaussian control.
* **Adaptation.** M4 missed the +3 point target at both budgets. M3 on common support did not reproduce the initial gain on the larger replication. Halving the samples also failed. The subsequent frozen M3-G8 hybrid exceeded the accuracy threshold on new isolated cause shifts. It failed when the function changed, with 2 correct decisions out of 100 and zero abstentions. Do not infer a direction without independent reason to believe only the cause distribution changed.
* [Reproduction guide](../../benchmarks/causal/README.md) · [A protocol](../../benchmarks/causal/track_a.md) · [B protocol](../../benchmarks/causal/track_b.md)

[Full measurements and Studio receipts](measurements.md)
