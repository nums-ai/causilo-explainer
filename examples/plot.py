"""Plot an Auto MPG explanation with Matplotlib, using the playground fit."""

import matplotlib.pyplot as plt
from causilo import CausiloRegressor
from real_tables import load_case, sampling

from causilo_explainer import Explainer


def main():
    X, y, car = load_case("small")
    model = CausiloRegressor(mode="light", device="cpu").fit(X, y)
    analysis = Explainer(model, context=(X, y)).analyze(car, shapley=sampling(X, "small"))
    effects = analysis.feature_effects()
    curve = analysis.feature_response("Weight", [2000, 2500, 3000, 3500, 4000]).to_dataframe()
    rows = analysis.context_sensitivity(max_evaluations=12, random_state=42).removals
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    fig.suptitle(f"Auto MPG · predicted fuel economy {analysis.prediction:.2f} MPG")
    for axis, values, title in [
        (axes[0], effects.contributions, "Feature contributions"),
        (axes[2], rows.set_index("context_position").change, "Removing one training car"),
    ]:
        points = values.dropna().sort_values()
        colors = ["#276478" if value >= 0 else "#b45e29" for value in points]
        axis.barh(points.index.astype(str), points, color=colors)
        axis.axvline(0, color="#52626c", linewidth=0.8)
        axis.set(title=title, xlabel="Change in MPG")
    axes[1].plot(curve.value, curve.prediction, marker="o", color="#276478")
    axes[1].set(title="Predicted MPG", xlabel="Weight (lb)")
    fig.savefig("auto-mpg.png", dpi=150)


if __name__ == "__main__":
    main()
