import hashlib
import json
import time
import traceback

import arff
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from .adapter import Downstream
from .common import ROOT, fetch, measure, record
from .masking import AuditMasker
from .policy import select

PILOT = [
    "airfoil_self_noise",
    "Fitness_Club",
    "wine_quality",
    "churn",
    "healthcare_insurance_expenses",
    "credit-g",
    "Another-Dataset-on-used-Fiat-500",
    "website_phishing",
]
SHIFTS = [
    ("original", "original"),
    ("mcar10", "mcar10"),
    ("mcar30", "mcar30"),
    ("mar30", "mar30"),
    ("mcar10", "mcar50"),
    ("original", "block30"),
]


EXTRA = [("original", "mcar30"), ("original", "mnar30"), ("mar30", "block30")]


def load(t):
    data = arff.loads(fetch(t["data_url"], t["data_md5"]).decode())
    frame = pd.DataFrame(data["data"], columns=[k for k, _ in data["attributes"]])
    y = frame[t["target_features"][0]]
    x = frame.drop(columns=t["excluded_features"], errors="ignore")
    assert y.name not in x and y.notna().all()
    types = dict(data["attributes"])
    for c in x:
        x[c] = x[c].astype(object if c in t["categorical_predictors"] or types[c] == "STRING" else float)
    blob = fetch(t["split_url"])
    split = pd.DataFrame(arff.loads(blob.decode())["data"], columns=["type", "row", "repeat", "fold"])
    s = split[(split.repeat == 0) & (split.fold == 0)]
    assert sorted(s.row) == list(range(len(x)))
    a, b = [s[s.type == k].row.astype(int) for k in ("TRAIN", "TEST")]
    assert len(a) and len(b)
    return x.iloc[a], x.iloc[b], y.iloc[a], y.iloc[b], hashlib.sha256(blob).hexdigest()


def mask(train, z, pattern, seed):
    rng = np.random.default_rng(seed)
    if pattern == "original":
        return z.copy()
    if pattern == "block30":
        width = (z.shape[1] + 1) // 2
        m = np.outer(rng.random(len(z)) < 0.30 * z.shape[1] / width, rng.permutation(z.shape[1]) < width)
    elif pattern == "mnar30":
        # Self masking by train-fitted empirical rank. Unseen levels use the midpoint.
        probs = []
        for c in train:
            ref = train[c].dropna()
            if pd.api.types.is_numeric_dtype(ref):
                values = np.sort(ref.to_numpy())
                rank = (
                    np.searchsorted(values, z[c], side="left")
                    + np.searchsorted(values, z[c], side="right")
                ) / (2 * max(1, len(values)))
            else:
                freq = ref.value_counts(normalize=True, sort=False)
                rank = z[c].map(freq.cumsum() - 0.5 * freq).fillna(0.5).to_numpy()
            probs.append(0.6 * rank)
        m = (rng.random(z.shape) < np.column_stack(probs)) & z.notna().to_numpy()
    elif pattern == "mcar50":
        m = rng.random(z.shape) < 0.5
    else:
        m = AuditMasker(pattern).fit(train).mask(z, seed=seed)
    return z.mask(m)


def aligned_probabilities(frame, y):
    # A boolean list passed to .loc would silently select a subset of columns.
    labels = sorted(y.unique())
    values = frame.reindex(columns=labels).to_numpy()
    if (
        frame.shape[1] != len(labels)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or not np.allclose(values.sum(axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid class probabilities")
    return values


def evaluate(run, x, q, y, v, metric, method, seed):
    reg = metric == "rmse"
    if method == "pr12":
        method = "reuse"
    preds = []
    for i in range(3 if method == "multiple" else 1):
        a, b = run.complete(x, q, "draw" if method == "multiple" else method, 42 + i)
        start = time.perf_counter()
        model = Downstream(run.backend("regression" if reg else "classification"), run.cache).fit(a, y)
        run.fit += time.perf_counter() - start
        if reg:
            preds.append(model(b).to_numpy())
        else:
            preds.append(aligned_probabilities(model.predict_proba(b), y))
    return loss_metrics(np.mean(preds, axis=0), v, y, metric)


def loss_metrics(p, v, y, metric):
    reg = metric == "rmse"
    loss = (
        float(np.mean((v.to_numpy() - p) ** 2) ** 0.5)
        if reg
        else log_loss(v, p, labels=sorted(y.unique()))
    )
    official = 1 - roc_auc_score(v, p[:, 1]) if metric == "roc_auc" else loss
    return dict(loss=loss, official=official, metric=metric)


def deployment_choice(run, x, y, metric):
    return select(
        run,
        x,
        y,
        metric,
        None,
        42,
        ("native", "median", "indicator", "pr12", "multiple"),
        evaluate,
        None,
    )


def policy_score(run, x, q, y, v, metric):
    best, details = deployment_choice(run, x, y, metric)
    return {**details, **evaluate(run, x, q, y, v, metric, best, 42)}


def known_shift_score(run, train, x, q, y, v, metric, shift, seed):
    best, details = select(
        run,
        train,
        y,
        metric,
        shift,
        seed,
        ("native", "median", "indicator", "pr12", "multiple"),
        evaluate,
        mask,
    )
    return {**details, **evaluate(run, x, q, y, v, metric, best, seed)}


def main(
    names=PILOT,
    shifts=SHIFTS,
    seeds=range(3),
    methods=("native", "median", "indicator", "pr12", "multiple"),
):
    tasks = {
        t["dataset_name"]: t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["eligible"]
    }
    for name in names:
        t = tasks[name]
        try:
            a, b, y, v, sha = load(t)
            for seed in seeds:
                for left, right in shifts:
                    if seed and left == right == "original":
                        continue
                    x = mask(a, a, left, seed)
                    q = mask(a, b, right, seed + 1000)
                    for method in methods:
                        meta = dict(
                            dataset=name,
                            shift=left + "-" + right,
                            seed=seed,
                            method=method,
                            split=sha,
                            mask=hashlib.sha256(
                                x.isna().values.tobytes() + q.isna().values.tobytes()
                            ).hexdigest(),
                        )
                        if method == "policy":
                            measure(meta, lambda r: policy_score(r, x, q, y, v, t["official_metric"]))
                            continue
                        if method == "known_shift":
                            measure(
                                meta,
                                lambda r: known_shift_score(
                                    r, a, x, q, y, v, t["official_metric"], (left, right), seed
                                ),
                            )
                            continue
                        measure(
                            meta, lambda r: evaluate(r, x, q, y, v, t["official_metric"], method, seed)
                        )
        except Exception as e:
            traceback.print_exc()
            record(dataset=name, error=str(e)[:200])


if __name__ == "__main__":
    import sys

    if "--extended" in sys.argv:
        names = [
            t["dataset_name"]
            for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
            if t["eligible"]
        ]
        main(
            names,
            SHIFTS + EXTRA,
            methods=("native", "median", "indicator", "pr12", "multiple", "policy", "known_shift"),
        )
    else:
        main()
