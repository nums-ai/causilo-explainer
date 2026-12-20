"""Evaluate a predeclared mask-only decision on the corrected development panel."""

import argparse
import hashlib
import json

from .common import ROOT, measure, record
from .gate import route
from .rq2 import EXTRA, PILOT, SHIFTS, evaluate, load, loss_metrics, mask
from .specialist import predict, signature
from .supplement import augment


def decision(train_mask, query_mask):
    if route(train_mask, query_mask) == "native":
        return "native"
    if signature(train_mask, query_mask) is not None:
        return "specialist"
    if train_mask.to_numpy().mean() < 0.05:
        return "blend"
    return "native"


def adaptive(run, x, q, y, v, metric, *, half=False):
    choice = decision(x.isna(), q.isna())
    if choice == "native":
        return dict(selected=choice, **evaluate(run, x, q, y, v, metric, "native", 42))
    if choice == "specialist":
        p, _ = predict(run, x, q, y, metric)
    else:
        z, u = augment(x, y, q.isna(), half=half)
        p, _ = predict(run, x, q, y, metric, adapt=False)
        p2, _ = predict(run, z, q, u, metric, adapt=False)
        p = (p + p2) / 2
    return dict(selected=choice, **loss_metrics(p, v, y, metric))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rest", action="store_true")
    parser.add_argument("--capacity", action="store_true")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--affine", action="store_true")
    parser.add_argument("--confidence", action="store_true")
    parser.add_argument("--blend", action="store_true")
    args = parser.parse_args()
    cache = {}
    for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]:
        name = t["dataset_name"]
        if not t["eligible"] or (name in PILOT) == args.rest:
            continue
        try:
            a, b, y, v, sha = load(t)
            for seed in range(3):
                for left, right in SHIFTS + EXTRA:
                    if seed and left == right == "original":
                        continue
                    x = mask(a, a, left, seed)
                    q = mask(a, b, right, seed + 1000)
                    methods = ["native", "adaptive"]
                    if args.capacity:
                        methods = ["native4", "hybrid4", "native8", "hybrid8"]
                    if args.replace:
                        methods = ["replace"]
                    if args.affine:
                        methods = ["affine"]
                    if args.confidence:
                        methods = ["cal_native", "cal_adaptive"]
                    if args.blend:
                        methods = ["blend"]
                    if seed == 1:
                        methods.reverse()
                    for method in methods:

                        def score(run):
                            run.cache = cache
                            if args.blend:
                                from .blend import score as tree_score

                                return tree_score(run, x, q, y, v, t["official_metric"])
                            if args.confidence:
                                from .confidence import score as confidence_score

                                return confidence_score(
                                    run, x, q, y, v, t["official_metric"], method == "cal_adaptive"
                                )
                            if args.affine:
                                from .affine import score as affine_score

                                return affine_score(run, x, q, y, v, t["official_metric"])
                            if args.replace:
                                from .replacement import compare

                                return compare(run, x, q, y, v, t["official_metric"])
                            if args.capacity:
                                from .capacity import score as capacity_score

                                return capacity_score(run, x, q, y, v, t["official_metric"], method)
                            if method == "native":
                                return evaluate(run, x, q, y, v, t["official_metric"], method, seed)
                            return adaptive(run, x, q, y, v, t["official_metric"])

                        measure(
                            dict(
                                dataset=name,
                                shift=left + "-" + right,
                                seed=seed,
                                method=method,
                                split=sha,
                                mask=hashlib.sha256(
                                    x.isna().values.tobytes() + q.isna().values.tobytes()
                                ).hexdigest(),
                            ),
                            score,
                            repeats=0
                            if args.capacity
                            or args.replace
                            or args.affine
                            or args.confidence
                            or args.blend
                            else 20,
                        )
        except Exception as e:
            record(dataset=name, error=str(e)[:240])


if __name__ == "__main__":
    main()
