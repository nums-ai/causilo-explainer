import hashlib
import json
import time
import traceback

import arff
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from .common import ROOT, fetch, measure, record
from .masking import AuditMasker

PILOT = [
    "airfoil_self_noise",
    "Fitness_Club",
    "Food_Delivery_Time",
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


def load(t):
    data = arff.loads(fetch(t["data_url"], t["data_md5"]).decode())
    frame = pd.DataFrame(data["data"], columns=[k for k, _ in data["attributes"]])
    y = frame[t["target_features"][0]]
    x = frame.drop(columns=t["excluded_features"], errors="ignore")
    assert y.name not in x and y.notna().all()
    for c in x:
        x[c] = x[c].astype(object if c in t["categorical_predictors"] else float)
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
        m = np.outer(rng.random(len(z)) < 0.6, rng.permutation(z.shape[1]) < z.shape[1] // 2)
    elif pattern == "mcar50":
        m = rng.random(z.shape) < 0.5
    else:
        m = AuditMasker(pattern).fit(train).mask(z, seed=seed)
    return z.mask(m)


def evaluate(run, x, q, y, v, metric, method, seed):
    reg = metric == "rmse"
    preds = []
    for i in range(3 if method == "multiple" else 1):
        a, b = run.complete(x, q, method, 42 + i)
        start = time.perf_counter()
        model = run.backend("regression" if reg else "classification").prepare(a, y)
        run.fit += time.perf_counter() - start
        if reg:
            preds.append(model(b).to_numpy())
        else:
            preds.append(model.predict_proba(b).loc[:, sorted(y.unique())].to_numpy())
    p = np.mean(preds, axis=0)
    loss = (
        float(np.mean((v.to_numpy() - p) ** 2) ** 0.5)
        if reg
        else log_loss(v, p, labels=sorted(y.unique()))
    )
    official = 1 - roc_auc_score(v, p[:, 1]) if metric == "roc_auc" else loss
    return dict(loss=loss, official=official, metric=metric)


def main():
    tasks = {
        t["dataset_name"]: t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["eligible"]
    }
    for name in PILOT:
        t = tasks[name]
        try:
            a, b, y, v, sha = load(t)
            for seed in range(3):
                for left, right in SHIFTS:
                    if seed and left == right == "original":
                        continue
                    x = mask(a, a, left, seed)
                    q = mask(a, b, right, seed + 1000)
                    for method in ("native", "median", "indicator", "pr12", "multiple"):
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
                        measure(
                            meta, lambda r: evaluate(r, x, q, y, v, t["official_metric"], method, seed)
                        )
        except Exception as e:
            traceback.print_exc()
            record(dataset=name, error=str(e)[:200])


if __name__ == "__main__":
    main()
