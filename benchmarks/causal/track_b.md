# Context adaptation and direction (roadmap 08)

The primary hypothesis is that a frozen conditional mean needs less adaptation
in the causal direction under isolated cause shifts. Compare M4 against
MSS-KCI-soft and M3 on mean, variance and distribution shifts at each budget.
Target at least 3 percentage points over MSS-KCI-soft at matched coverage.
Report ties, coverage and errors separately. A recovery count alone cannot
establish a 50% reduction in data required for comparable accuracy.

Each of 5 mechanisms and 10 seeds produces two environments with n context
and n independent test rows each, for n in {128,512}. Hold the mechanism and
seed together across shifts and budgets for paired uncertainty. The pilot
uses seed 100, sine and heteroscedastic mechanisms, n=128, and no shift,
mean shift and function shift. It tests execution only.

For each target environment, both regressions predict the same target test
rows from a nested mixture of the first k target context rows and the last
n-k source rows. Use k in {0,4,8,16,32,64,128,256,512} through n. Divide MSE
by pooled context output variance. M3 uses loss at zero minus loss at n.
M4 integrates signed excess over loss at n by trapezoids on k/n. Recovery
is the first grid point after which excess remains at or below 10% of the
positive part of initial excess, including that point. Keep the full curve.
Negative transfer benefits can give negative excess. Summarize each statistic
by reverse minus forward, averaged over both target environments. Positive
scores favor column zero causing column one. Abstain within 0.01 of zero for
M3 and M4. Ground truth is attached only after scoring.

Primary scores use all rows. Secondary summaries restrict each regression
to test inputs in the intersection of the two context input ranges or its
complement. These empirical proxies may miss interior holes and compare
different rows across directions. Empty strata give null. No shift is a
negative control. Noise and function changes violate conditional invariance
but may still satisfy sparsity. Joint changes also violate sparsity.
Conditional means may miss noise changes.

## Sources & license

Independent bivariate implementation of
[Sparse Mechanism Shift](https://arxiv.org/pdf/2206.02013), section 5 and
appendix C. For each ordering test environment independence of the parent
and conditional independence of the child given the parent. Pool context
and test observations from both domains to match total information. Minimize
the sum of rejection indicators at 0.025 or the sum of 1 minus p-values.
Abstain on numeric ties. Record p-values in forward and reverse order.
Fisher Z uses NumPy. KCI uses the external
[causal-learn 0.1.4.3](https://pypi.org/project/causal-learn/0.1.4.3/)
runtime (MIT per PyPI) with default Gaussian kernels and approximate null.
An error field marks unavailable baselines and excludes them from comparisons.
No upstream source or fixtures are included. Causilo code and weights use the
[shared registry](../../docs/licensing.md). Keep synthetic raw runs internal.

## Independent support check

The exploratory n=128 M3 directional support score exceeded MSS-KCI-soft
by 3.33 points across the three cause shifts. Freeze this specific contrast
at full coverage for seeds 10–29. Each of 100 new SCMs contributes all
three shifts to the paired bootstrap. The target is a 3 point gain. Keep
the no-shift and function-shift diagnostics separate. Report M3 without
filtering and a secondary shared mask that retains exactly the same rows
in both directions. The shared mask uses both observed coordinates for
scoring only. It can select on the response. Report empty masks as ties.
M3 uses the two endpoints only. This confirmation does not select between
shifts, thresholds or directions based on the answer key.

## Fixed replication

The initial holdout has a wide interval. Use exactly seeds 200–299 on all
five mechanisms and three isolated cause shifts for a second independent
replication (500 SCMs, 1,500 cases). Freeze directional M3 vs MSS-KCI-soft
at n=128 and 100% coverage. Use the original +3 point threshold and paired
SCM intervals. Separately compare nested M3 n=64 to the same n=128 reference
with exactly half as many context and test observations in each environment.
Require at least the reference accuracy to claim a sample saving. Measure
both contrasts once on this grid and report both regardless of outcome.

## Environment information after the replication miss

Studio 14510 yielded a +0.27 point difference and a −7.40 point half-sample
difference. Distribution shift was particularly weak. Exploratory rescoring
of 14510 gave 85.4% for G8, 88.2% for M3-G8 and 83.07% for a four-bin
combination. The eight-bin combination also scored 88.67% on 14499.
These scores motivated the candidate and cannot validate it.

Under E → X → Y, data processing gives I(E;X) ≥ I(E;Y). Estimate the log
score gain over the balanced environment prior separately per column.
Alternate context and test as the two folds. Compute pooled training octiles,
assign bins with left search and add one to every environment-bin count.
Average held-out log gains with equal weight for both environments and folds.
Freeze M3-G8 as directional M3 plus G(first) minus G(second). No shift labels
or truth enter the rule. Compare against G8 alone, directional M3 and both
MSS families on seeds 300–399, five mechanisms, three isolated cause shifts,
n=128. Evaluate the same full-coverage +3 point target vs MSS-KCI-soft with
paired SCM intervals. Inspect abstentions at the original 0.01 threshold.
Run no-shift and function diagnostics separately on seeds 300–319.
