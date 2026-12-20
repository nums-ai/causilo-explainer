"""Prospective validation of the familiar-mask policy on ten unused OpenML tasks."""

import hashlib
import json
import signal
import time

import numpy as np
from sklearn.model_selection import train_test_split

from .common import ROOT, measure, record
from .companion import dual
from .consensus import combine
from .frozen_peer import eligible
from .holdout import align_context, injected_mask, load
from .latent_down import reference
from .risk import protect
from .rq2 import evaluate, loss_metrics


def forecast(run, x, q, y):
    if not eligible(x, q, y, "log_loss"):
        return reference(run, x, q, y, "log_loss"), dict(active=False)
    preds, info = dual(run, x, q, y, "log_loss", thin=True)
    p = combine(
        preds["base"],
        preds["peer"],
        np.unique(y, return_counts=True)[1],
        0.75 if info["action"] == "half" else 0.5,
    )["logpool"]
    stable = np.maximum(q.isna().mean().to_numpy() - x.isna().mean().to_numpy(), 0).mean() < 0.05
    return (protect(preds["base"], p) if stable else p), dict(**info, stable=bool(stable))


def roster():
    manifest = json.loads((ROOT / "transfer_manifest.json").read_text())
    prior = set()
    for label in ("holdout", "fresh"):
        prior.update(json.loads((ROOT / (label + "_manifest.json")).read_text()))
    prior.update(
        str(d["dataset_id"]) for d in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
    )
    prior.update(
        str(d["openml_id"])
        for d in json.loads((ROOT / "missbench_manifest.json").read_text())["datasets"]
    )
    if prior.intersection(manifest) or len(manifest) != 10:
        raise ValueError("Panel overlap or missing datasets")
    return manifest


class ConditionTimeout(BaseException):
    """Escape the per-arm exception catcher on a case deadline."""


def timeout(*args):
    raise ConditionTimeout("Condition budget")


def main():
    signal.signal(signal.SIGALRM, timeout)
    cache = {}
    end = time.monotonic() + 1800
    for identifier in roster():
        try:
            x, y, license_name = load(identifier, "transfer_manifest.json")
            for seed in range(20, 25):
                a, b, u, v = train_test_split(x, y, test_size=0.25, stratify=y, random_state=seed)
                for shift in ["natural", "panel"] if a.shape[1] >= 10 else ["natural"]:
                    if time.monotonic() >= end:
                        raise TimeoutError("Job budget")
                    signal.alarm(min(290, max(1, int(end - time.monotonic()))))
                    hidden = injected_mask(a, b, seed) if shift == "panel" else None
                    q = b.mask(hidden) if hidden is not None else b
                    meta = dict(
                        dataset=identifier,
                        seed=seed,
                        shift=shift,
                        license=license_name,
                        mask=hashlib.sha256(
                            a.isna().values.tobytes() + q.isna().values.tobytes()
                        ).hexdigest(),
                        split=hashlib.sha256(
                            a.index.to_numpy().tobytes() + b.index.to_numpy().tobytes()
                        ).hexdigest(),
                    )
                    methods = ["native", "protected"]
                    if seed % 2:
                        methods.reverse()
                    methods += ["median", "indicator"]
                    if hidden is not None:
                        methods.append("qdmac_causilo")
                    for method in methods:

                        def score(run):
                            run.cache = cache
                            if method == "protected":
                                p, info = forecast(run, a, q, u)
                                return dict(**info, **loss_metrics(p, v, u, "log_loss"))
                            if method == "qdmac_causilo":
                                return evaluate(
                                    run,
                                    align_context(a, u, hidden, seed),
                                    q,
                                    u,
                                    v,
                                    "log_loss",
                                    "native",
                                    seed,
                                )
                            return evaluate(run, a, q, u, v, "log_loss", method, seed)

                        measure(
                            dict(**meta, method=method),
                            score,
                            repeats=20 if seed == 20 and method in ("native", "protected") else 0,
                        )
                    signal.alarm(0)
        except (Exception, ConditionTimeout) as exc:
            record(dataset=identifier, error=str(exc)[:190])
        finally:
            signal.alarm(0)
