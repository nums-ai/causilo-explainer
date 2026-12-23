"""Optional static figure for the classification example. Requires Matplotlib."""

import matplotlib.pyplot as plt
import pandas as pd
from classification import churn_example
from matplotlib.ticker import PercentFormatter

if __name__ == "__main__":
    analysis = churn_example()
    effects = analysis.feature_effects().result
    curve = analysis.feature_response("visits", range(1, 15)).result
    assert isinstance(curve, pd.DataFrame)
    rows = analysis.context_effects().result.removals.dropna(subset=["change"])

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    fig.suptitle(f"Causilo · predicted churn {analysis.prediction:.1%}", fontsize=17)
    for axis in axes:
        axis.spines[["right", "top"]].set_visible(False)

    for axis, values, title in [
        (axes[0], effects.contributions, "Feature contributions"),
        (axes[2], rows.set_index("context_position").change, "Removing one training row"),
    ]:
        points = values.sort_values() * 100
        colors = ["#276478" if value >= 0 else "#b45e29" for value in points]
        axis.barh(points.index.astype(str), points, color=colors)
        axis.axvline(0, color="#52626c", linewidth=0.8)
        axis.set(title=title, xlabel="Percentage points")

    axes[1].plot(curve.value, curve.prediction, marker="o", color="#276478")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set(title="Churn probability", xlabel="Visits", ylim=(0, 1))
    fig.savefig("churn.png", dpi=150)
