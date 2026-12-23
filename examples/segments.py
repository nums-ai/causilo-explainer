"""Compare groups, then inspect one prediction with bounded additional work."""

import pandas as pd
from classification import fitted_churn

from causilo_explainer import Explainer


def segment_example():
    model, X, y = fitted_churn()
    customers = pd.DataFrame(
        {
            "visits": [3, 7, 9, 13, 20, 5],
            "tickets": [4, 2, 1, 1, 0, 2],
        }
    )
    segments = customers.visits.gt(7).map({True: "Frequent visitors", False: "New visitors"})
    explainer = Explainer(model, context=(X, y), reference=X, reference_name="Training customers")
    batch = explainer.analyze(customers, class_label="churn")
    pairs = [("visits", "tickets")]
    print(batch.estimate_cost("global_effects", quality="balanced", interactions=pairs))
    result = batch.global_effects(
        groupby=segments,
        quality="balanced",
        interactions=pairs,
        max_scored_rows=500,
    )
    print(result.summary)
    print(result.by_group)
    print(result.distribution("tickets"))
    print(result.interactions)
    batch.what_if({"Extra visits": {"visits": 9}, "Fewer tickets": {"tickets": 1}})
    return batch


def main():
    batch = segment_example()
    print(batch.dashboard().save_html("segments.html"))

    # Reuse the first customer's contribution from the global report.
    one = batch.row(0)
    print(one.feature_effects(quality="balanced", max_scored_rows=0).contributions)
    one.feature_response("tickets", [0, 1, 2, 3, 4, 5])
    ranked = one.context_sensitivity(top_k=5, max_evaluations=8, threshold=0.5)
    print(ranked.prediction_range, ranked.threshold_crossings)
    print(ranked.n_rows_checked, ranked.n_context_rows, ranked.search_complete)
    matches = one.counterfactuals(
        target=0.4,
        constraints={
            "tickets": {"min": 1, "max": 4, "step": 1, "cost": 3},
            "visits": {"min": 3, "max": 11, "step": 2},
        },
        validate_edit=lambda rows: rows.visits.add(rows.tickets).le(12),
        diverse=True,
    )
    print(matches.to_dataframe())
    print(one.dashboard().save_html("customer.html"))
    print(batch.usage())


if __name__ == "__main__":
    main()
