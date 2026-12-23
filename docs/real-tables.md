# Real datasets

Pick the table closest to yours. Pick a follow-up question in the playground to reveal a precomputed answer and its Python code. You can change the displayed settings without downloading a dataset or running a model.

| Table | Rows × features | Question |
| --- | ---: | --- |
| [Small · Auto MPG](small.html) | 398 × 7 | Does one training car move the prediction? |
| [Standard · Telecom](index.html) | 3,150 × 13 | How does the churn score change under another plan? |
| [Tall · Credit](tall.html) | 30,000 × 23 | Do the same features matter across groups? |
| [Wide · Gasoline](wide.html) | 60 × 401 | Which wavelengths contributed most to this estimate? |

## Small

[Open Auto MPG](small.html) and select a training row under **Context sensitivity**. The first test car has a predicted fuel economy of **15.30 MPG**. Removing one car at a time gave a range of **15.22–15.31 MPG**. We checked 12 randomly selected cars out of 318. Other removals could have a larger effect.

The weight curve changes pounds while holding the rest of the car fixed. The fit uses all seven numeric inputs, including missing horsepower values, and omits car names.

Source — R. Quinlan (1993), [Auto MPG](https://doi.org/10.24432/C5859H), UCI.

## Standard

[Open Telecom churn](index.html) and compare prepaid and contract scores for the test customer closest to a 50% churn score. The score moves from **50.41%** on prepaid to **57.59%** on contract with all other inputs fixed. We deliberately selected an uncertain prediction. Switching the plan in the model cannot estimate the effect of offering a contract.

The data aggregates nine months of activity and records churn at month twelve. The unusually high ROC AUC is from one random split. Check the availability of status and derived customer value at prediction time before applying this setup elsewhere. There is no out-of-time validation here.

Source — [Iranian Churn](https://doi.org/10.24432/C5JW3Z) (2020), UCI.

## Tall

[Open Credit default](tall.html) and switch between the **12** accounts with no reported September delay and the **4** with a delay. August payment amount (`PAY_AMT2`) leads in the first group. September repayment status (`PAY_0`) leads in the second. We used that same status to define the groups, so interpret the contrast with care.

The fit excludes account IDs. The test metric covers all 6,000 held-out accounts. Group summaries cover a uniform sample of 16 with eight permutation orders per account. Treat these as exploratory model diagnostics. They cannot support lending decisions or population-level conclusions.

Source — I. Yeh (2009), [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H), UCI.

To reproduce the Credit setup, install the [Excel reader](#run-the-examples) first.

```python
from causilo import CausiloClassifier
from causilo_explainer import Explainer
from examples.real_tables import load_case, sampling

X, y, accounts = load_case("tall")
model = CausiloClassifier(mode="light").fit(X, y)
analysis = Explainer(model, context=(X, y)).analyze(
    accounts, class_label="default", shapley=sampling(X, "tall")
)
groups = accounts.PAY_0.gt(0).map({True: "September delay", False: "No reported delay"})
```

## Wide

[Open Gasoline spectra](wide.html) to explore the first test sample. Its predicted octane number is **88.08**. All 401 readings enter the model. The largest estimated contribution, at **1450 nm**, adds about **0.13** to the baseline. The three largest absolute contributions have response curves at five training quantiles each.

Adjacent wavelengths are correlated. Editing a single reading may produce an unrealistic spectrum. The ranking can change with the reference samples or permutation seed, particularly with only two donors.

Source — J. H. Kalivas (1997), [gasoline near-infrared spectra](https://search.r-project.org/CRAN/refmans/refund/html/gasoline.html), retrieved from the [pls package](https://github.com/cran/pls/tree/3b7a1cbfcf07a114676a7da9692f1f70606efb44/data).

To reproduce the spectrum setup, install the [R data reader](#run-the-examples) first.

```python
from causilo import CausiloRegressor
from causilo_explainer import Explainer
from examples.real_tables import load_case, sampling

X, y, spectrum = load_case("wide")
model = CausiloRegressor(mode="light").fit(X, y)
analysis = Explainer(model, context=(X, y)).analyze(
    spectrum, shapley=sampling(X, "wide")
)
```

## Performance and cost

| Table | Train / test | Test score | Explanation | Calls | Rows scored |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 318 / 80 | MAE 1.468 MPG | 25.278 s | 21 | 291 |
| Standard | 2,530 / 620 | ROC AUC 0.99876 | 100.598 s | 7 | 702 |
| Tall | 24,000 / 6,000 | ROC AUC 0.79417 | 14.152 s | 40 | 11,344 |
| Wide | 48 / 12 | MAE 0.247 octane | 3.150 s | 41 | 12,816 |

We held out 20% of distinct input groups with seed 42. Identical input rows stay together, so the test share can differ slightly from 20%. MAE measures absolute error in the target units. ROC AUC measures how well the score ranks positives above negatives. Neither measures explanation quality.

We used Causilo 1.5.1 Light on a four-thread Intel Xeon Sapphire Rapids CPU for Small and Standard and one NVIDIA H100 80 GB for Tall and Wide. The CPU runs passed the original-score check that failed on GPU for the two smaller examples. Timings are single observations on different devices and workloads.

Time and [usage](reference/usage.md) count explanation work after the initial query, excluding fit, test scoring and rendering. Small also required one verification fit and 12 subset fits. Shapley uses four training donors and 16 random orders unless noted above. Small samples and limited permutation budgets keep these walkthroughs practical.

## Run the examples

From a checkout of [Causilo Explainer](https://github.com/nums-ai/causilo-explainer), install the package and the readers for the Excel and R sources. Choose one command or run all four.

```sh
python -m pip install . python-calamine rdata
python examples/real_tables.py small
python examples/real_tables.py standard
python examples/real_tables.py tall
python examples/real_tables.py wide
```

The [script](https://github.com/nums-ai/causilo-explainer/blob/main/examples/real_tables.py) checks each download against a SHA-256 digest and caches it in `~/.cache/causilo-examples`. The first fit also downloads a model checkpoint. Small and Standard default to CPU. Tall and Wide use automatic device selection. Override with `--device cpu` if needed. Device and library versions can change scores and timing.

Open `build/real/small.html` or the corresponding file for your table. Local HTML includes original displayed values. The companion JSON powers the docs and withholds unrelated customer and spectrum values. Review any export before sharing it.

The three UCI sources use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The examples normalize column names, omit identifiers, relabel classes and display derived model results. Source data and checkpoint terms remain separate from the package license.
