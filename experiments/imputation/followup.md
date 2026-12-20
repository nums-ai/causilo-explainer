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
