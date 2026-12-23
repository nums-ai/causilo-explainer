"""Run one real table from a checkout, e.g. python examples/real_tables.py small."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from causilo_explainer import Explainer, FeatureShapley

UCI = "https://archive.ics.uci.edu/static/public/"
SOURCES = {
    "small": (
        UCI + "9/auto+mpg.zip",
        "5fc1507522b73b8050d3aa45df51eefe1b666ae5f428a5f1347b6483339f1003",
    ),
    "standard": (
        UCI + "563/iranian+churn+dataset.zip",
        "696c3a1812267980751f30d19193a1b430ac4ad76172bb089e664c96813ead66",
    ),
    "tall": (
        UCI + "350/default+of+credit+card+clients.zip",
        "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602",
    ),
    "wide": (
        "https://raw.githubusercontent.com/cran/pls/3b7a1cbfcf07a114676a7da9692f1f70606efb44/data/gasoline.RData",
        "fdfd17ff9a407d9ee04d0c966aab3e4f2e0390c39724cab99334c74b842acbdd",
    ),
}


DEFAULT_CACHE = Path.home() / ".cache" / "causilo-examples"


def download(shape, cache):
    url, digest = SOURCES[shape]
    path = cache / shape
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected checksum for {shape}. Check {path} and {url}.")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def load_table(shape, cache):
    path = download(shape, cache)
    if shape == "small":
        with ZipFile(path).open("auto-mpg.data") as stream:
            table = pd.read_csv(stream, sep=r"\s+", header=None, usecols=range(8), na_values="?")
        table.columns = [
            "MPG",
            "Cylinders",
            "Displacement",
            "Horsepower",
            "Weight",
            "Acceleration",
            "Year",
            "Origin",
        ]
        target = table.pop("MPG")
    elif shape == "standard":
        table = pd.read_csv(path, compression="zip")
        table.columns = table.columns.str.replace(r"\s+", " ", regex=True)
        target = table.pop("Churn").map({0: "stay", 1: "churn"})
    elif shape == "tall":
        with ZipFile(path).open("default of credit card clients.xls") as stream:
            table = pd.read_excel(stream, engine="calamine", header=1).drop(columns="ID")
        target = table.pop("default payment next month").map({0: "paid", 1: "default"})
    else:
        import rdata

        # Preserve the matrix-valued NIR column instead of coercing it to a Series.
        raw = rdata.read_rda(
            path,
            default_encoding="ascii",
            constructor_dict={
                "AsIs": lambda x, attrs: x,
                "data.frame": lambda x, attrs: x,
            },
        )["gasoline"]
        table = raw["NIR"].to_pandas().reset_index(drop=True)
        target = pd.Series(raw["octane"])
    return table, target


def split(X):
    # Keep identical inputs together, especially repeated telecom records.
    groups = pd.util.hash_pandas_object(X, index=False)
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    return next(split.split(X, groups=groups))


def select_queries(shape, test):
    if shape == "tall":
        return test.sample(n=16, random_state=42)
    # Pin the customer closest to 50% in the recorded CPU run. Avoid rescoring
    # the entire holdout on every quickstart or changing cases across devices.
    return test.iloc[[119]] if shape == "standard" else test.iloc[:1]


def load_case(shape="standard", cache=DEFAULT_CACHE):
    """Load the training inputs, targets and held-out queries used in the guide."""
    X, y = load_table(shape, cache)
    train, test = split(X)
    return X.iloc[train], y.iloc[train], select_queries(shape, X.iloc[test])


def sampling(X, shape):
    """Reproduce the playground's training donors and permutation budget."""
    return FeatureShapley(
        masker="background",
        background=X.sample(n=2 if shape == "wide" else 4, random_state=42),
        n_permutations=8 if shape == "tall" else 16,
        random_state=42,
        batch_size=512,
    )


def group_answer(name, table):
    return {
        "name": name,
        "count": int(table.n.iat[0]),
        "features": [
            {"name": r.feature, "magnitude": float(r.mean_abs_contribution)}
            for r in table.head(5).itertuples(index=False)
        ],
    }


def answers_for(shape, analysis, X, query):
    """Collect just the values shown in the guided conversation."""
    if shape == "tall":
        groups = query.PAY_0.gt(0).map({True: "September delay", False: "No reported delay"})
        report = analysis.global_effects(groupby=groups)
        return {
            "prediction": float(analysis.scores.mean()),
            "groups": [
                group_answer("All sampled rows", report.summary),
                *(
                    group_answer(name, table)
                    for name, table in report.by_group.groupby("group", sort=False)
                ),
            ],
        }

    effects = analysis.feature_effects()
    values = effects.contributions
    top = values.abs().nlargest(5).index
    answers = {
        "prediction": float(analysis.prediction),
        "baseline": float(effects.baseline),
        "donors": effects.reference.size,
        "ranked": [{"label": k, "contribution": float(values[k])} for k in top],
    }

    def sweep(name, grid):
        result = analysis.feature_response(name, grid)
        points = result.to_dataframe()[["value", "prediction"]].to_dict("records")
        return {"label": name, "curve": points}

    if shape == "small":
        check = analysis.context_sensitivity(max_evaluations=12, random_state=42)
        answers["largest_change"] = check.max_abs_change
        answers["removals"] = [
            {"row": int(r.context_position), "prediction": r.prediction, "change": r.change}
            for r in check.removals.itertuples(index=False)
            if r.error is None
        ]
        weights = [2000, 2500, 3000, 3500, 4000]
        answers["curves"] = [sweep("Weight", weights)]
        matches = analysis.counterfactuals(
            target=16, direction="at_least", allowed_values={"Weight": weights}
        )
        answers["matches"] = [
            {"weight": c.changes.get("Weight", float(query.Weight.iat[0])), "prediction": c.prediction}
            for c in matches.candidates
        ]
    elif shape == "standard":
        answers["curves"] = [sweep("Call Failure", [0, 2, 5, 10, 15])]
        plans = analysis.what_if({"Prepaid": {"Tariff Plan": 1}, "Contract": {"Tariff Plan": 2}})
        answers["scenarios"] = [
            {"name": name, "prediction": float(score)}
            for name, score in plans.predictions.iloc[0].items()
        ]
    else:
        answers["curves"] = [
            sweep(name, X[name].quantile([0.1, 0.3, 0.5, 0.7, 0.9]).unique().tolist())
            for name in top[:3]
        ]
    return answers


def explain(shape, model, X, y, test, label):
    query = select_queries(shape, test)
    explainer = Explainer(model, context=(X, y))
    analysis = explainer.analyze(query, class_label=label, shapley=sampling(X, shape))
    before = analysis.usage()
    start = perf_counter()
    answers = answers_for(shape, analysis, X, query)
    elapsed = perf_counter() - start
    after = analysis.usage()
    work = {
        k: after[k] - before[k]
        for k in ("prediction_calls", "rows_scored", "subset_fits", "verification_fits")
    }
    return answers, {"explained": len(query), "seconds": round(elapsed, 3), **work}


def run(shape, cache, output, device):
    from causilo import CausiloClassifier, CausiloRegressor

    X, y = load_table(shape, cache)
    train, test = split(X)
    label = {"standard": "churn", "tall": "default"}.get(shape)
    estimator = CausiloClassifier if label else CausiloRegressor
    print(shape, X.shape, len(train), len(test), flush=True)
    model = estimator(mode="light", device=device, random_state=42).fit(X.iloc[train], y.iloc[train])
    if label:
        scores = model.predict_proba(X.iloc[test])[:, list(model.classes_).index(label)]
        metric, value = "ROC AUC", roc_auc_score(y.iloc[test] == label, scores)
    else:
        scores = model.predict(X.iloc[test])
        metric, value = "MAE", mean_absolute_error(y.iloc[test], scores)
    print(metric, value, flush=True)
    answers, work = explain(shape, model, X.iloc[train], y.iloc[train], X.iloc[test], label)
    stats = {
        "shape": list(X.shape),
        "train": len(train),
        "test": len(test),
        metric: round(float(value), 5),
        **work,
    }
    print(stats, flush=True)
    output.mkdir(parents=True, exist_ok=True)
    snapshot = {"metrics": stats, "answers": answers}
    (output / f"{shape}.json").write_text(
        json.dumps(snapshot, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape", choices=SOURCES)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=Path("build/real"))
    parser.add_argument("--device", help="Override CPU for small/standard or auto for tall/wide")
    args = parser.parse_args()
    device = args.device or ("cpu" if args.shape in {"small", "standard"} else "auto")
    run(args.shape, args.cache, args.output, device)
