"""Direct masked prediction by latent classes and the existing mask-only predictor."""

import hashlib
import json
import subprocess
import sys
import time

import numpy as np

from .common import ROOT, measure, record
from .hybrid import decision
from .latent import supervised
from .router import choose
from .rq2 import EXTRA, PILOT, SHIFTS, load, loss_metrics, mask
from .shortcut import route
from .specialist import predict
from .supplement import augment


def reference(run, x, q, y, metric):
    choice = choose(x.isna(), q.isna())

    def base(a, b, u):
        return predict(run, a, b, u, metric, adapt=False)[0]

    if choice == "adaptive" and decision(x.isna(), q.isna()) == "specialist":
        return predict(run, x, q, y, metric)[0]
    if choice == "project":
        _, cols = route(x.isna(), q.isna())
        rows = q.iloc[:, cols].isna().all(axis=1).to_numpy()
        p = None
        for use in (False, True):
            idx = rows == use
            if not idx.any():
                continue
            features = x.columns[~cols] if use else x.columns
            block = base(x[features], q.loc[idx, features], y)
            if p is None:
                p = np.empty((len(q), *block.shape[1:]))
            p[idx] = block
        return p
    p = base(x, q, y)
    if choice == "native":
        return p
    a, u = augment(x, y, q.isna(), half=choice == "half")
    return (p + base(a, q, u)) / 2


def case(
    t,
    residual=False,
    bag=False,
    subgroup=False,
    contrasts=False,
    evidence=False,
    disjoint=False,
    companion=False,
):
    a, b, y, v, sha = load(t)
    cache = {}
    start = time.monotonic()
    for seed in range(3):
        for left, right in SHIFTS + EXTRA:
            if left == right == "original":
                continue
            x = mask(a, a, left, seed)
            q = mask(a, b, right, seed + 1000)
            meta = dict(
                dataset=t["dataset_name"],
                shift=left + "-" + right,
                seed=seed,
                split=sha,
                method="kernel_down"
                if companion == "--kernel"
                else "leaf_down"
                if companion == "--leaf"
                else "complement_down"
                if companion == "--complement"
                else "exclude_down"
                if companion == "--exclude"
                else "matches_down"
                if companion == "--matches"
                else "second_down"
                if companion == "--second"
                else "dropout_down"
                if companion == "--dropout"
                else "arithmetic_down"
                if companion == "--arithmetic"
                else "blockpeer_down"
                if companion == "--blockpeer"
                else "specialized_down"
                if companion == "--specialized"
                else "em_down"
                if companion == "--em"
                else "consensus_down"
                if companion == "--consensus"
                else "prior_down"
                if companion == "--prior"
                else "basis_down"
                if companion == "--basis"
                else "sparse_down"
                if companion == "--sparse"
                else "dual_down"
                if companion == "--dual"
                else "companion_down"
                if companion
                else "disjoint_down"
                if disjoint
                else "evidence_down"
                if evidence
                else "contrast_down"
                if contrasts
                else "subgroup_down"
                if subgroup
                else "bag_down"
                if bag
                else "residual_down"
                if residual
                else "latent_down",
                mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
            )
            if companion == "--leaf":
                from .leaf import honest

                if t["official_metric"] == "rmse" or not honest(x, q, y).any():
                    record(**meta, replay="record_match")
                    continue
            if companion == "--complement" and route(x.isna(), q.isna())[0] != "half":
                record(**meta, replay="record_match")
                continue
            if companion == "--exclude":
                from .exclusion import evidence as exclusions

                if t["official_metric"] == "rmse" or not exclusions(x, q, y).any():
                    record(**meta, replay="record_match")
                    continue
            if companion == "--matches":
                from .record_match import lookup

                _, confidence, count = lookup(x, q, y, t["official_metric"])
                if not count:
                    record(**meta, replay="projected_peer", confidence=confidence)
                    continue
            if companion == "--dropout" and route(x.isna(), q.isna())[0] != "half":
                record(**meta, replay="prior_down")
                continue
            if companion == "--blockpeer" and route(x.isna(), q.isna())[0] != "project":
                record(**meta, replay="prior_down")
                continue
            if (
                companion in ("--specialized", "--arithmetic", "--second")
                and route(x.isna(), q.isna())[0] == "project"
            ):
                record(**meta, replay="prior_down")
                continue
            if companion == "--arithmetic":
                from .arithmetic import transform

                if transform(x, q, y, t["official_metric"] != "rmse")[0].shape == x.shape:
                    record(**meta, replay="prior_down", unchanged_special=True)
                    continue
            if companion == "--em":
                from .conditional_em import unchanged

                if unchanged(x, q):
                    record(**meta, replay="prior_down")
                    continue
            if companion == "--consensus" and (
                t["official_metric"] == "rmse" or route(x.isna(), q.isna())[0] == "project"
            ):
                record(**meta, replay="prior_down")
                continue
            if companion == "--sparse" and route(x.isna(), q.isna())[0] != "half":
                record(**meta, replay="companion_equal")
                continue
            if time.monotonic() - start > 250:
                record(**meta, error="budget")
                continue

            def score(run):
                run.cache = cache
                metric = t["official_metric"]
                now = time.monotonic()
                if companion:
                    from .companion import dual, evaluate

                    if companion == "--kernel":
                        from .masked_kernel import downstream as kernel

                        outputs, info = kernel(run, x, q, y, metric)
                    elif companion == "--leaf":
                        from .leaf import downstream as leaves

                        outputs, info = leaves(run, x, q, y, metric)
                    elif companion == "--complement":
                        from .complement import forecast as paired

                        outputs, info = paired(run, x, q, y, metric)
                    elif companion == "--exclude":
                        from .exclusion import downstream as exclusions

                        outputs, info = exclusions(run, x, q, y, metric)
                    elif companion == "--matches":
                        from .record_match import forecast as matches

                        outputs, info = matches(run, x, q, y, metric)
                    elif companion == "--second":
                        from .specialist_pool import second

                        outputs, info = second(run, x, q, y, metric)
                    elif companion == "--dropout":
                        from .dropout import forecast as dropout

                        outputs, info = dropout(run, x, q, y, metric)
                    elif companion == "--blockpeer":
                        from .specialist_pool import block_peer

                        outputs, info = block_peer(run, x, q, y, metric)
                    elif companion in ("--specialized", "--arithmetic", "--second"):
                        from .specialist_pool import estimate as specialized

                        outputs, info = specialized(
                            run, x, q, y, metric, arithmetic=companion == "--arithmetic"
                        )
                    elif companion == "--em":
                        from .conditional_em import predict as em_predict

                        outputs, info = em_predict(run, x, q, y, metric)
                    elif companion == "--consensus":
                        from .consensus import forecast

                        outputs, info = forecast(run, x, q, y, metric)
                    elif companion == "--prior":
                        from .prior_batch import forecast

                        outputs, info = forecast(run, x, q, y, metric)
                    elif companion == "--basis":
                        from .basis import forecast

                        outputs, info = forecast(run, x, q, y, metric)
                    elif companion == "--sparse":
                        outputs, info = dual(run, x, q, y, metric, thin=True)
                    else:
                        outputs, info = (dual if companion == "--dual" else evaluate)(
                            run, x, q, y, metric
                        )
                    return dict(
                        variants={k: loss_metrics(p, v, y, metric) for k, p in outputs.items()}, **info
                    )
                if evidence or disjoint:
                    from .encoding import downstream as encoded

                    return encoded(run, x, q, y, metric, v, disjoint=disjoint)
                if residual:
                    from .residual import adjust, corrected

                    ref = reference(run, x, q, y, metric)
                    now = time.monotonic()
                    delta = adjust(run, x, q, y, metric, ref)
                    elapsed = time.monotonic() - now
                    candidates = {
                        k: loss_metrics(corrected(ref, delta, w), v, y, metric)
                        for k, w in [("router", 0), ("negative", -0.25), ("small", 0.25), ("full", 1)]
                    }
                    return dict(variants=candidates, latent_seconds=elapsed)
                if contrasts:
                    from .contrasts import audit, downstream

                    p = downstream(run, x, q, y, metric)
                    elapsed = time.monotonic() - now
                    ref = reference(run, x, q, y, metric)
                    candidates = {
                        k: loss_metrics((1 - w) * ref + w * p, v, y, metric)
                        for k, w in [("router", 0), ("light", 0.2), ("half", 0.5), ("contrast", 1)]
                    }
                    return dict(
                        variants=candidates,
                        contrast_seconds=elapsed,
                        buckets=audit(ref, p, y, v, q, metric),
                    )
                if subgroup:
                    from .subgroups import predict as grouped

                    p = grouped(run, x, q, y, metric)
                elif bag:
                    from .bag_down import predict as boosted

                    p = boosted(x, q, y, metric)
                else:
                    p = supervised(x, q, y, metric == "rmse")
                latent_seconds = time.monotonic() - now
                ref = reference(run, x, q, y, metric)
                candidates = {
                    k: loss_metrics((1 - w) * ref + w * p, v, y, metric)
                    for k, w in (
                        [("router", 0), ("light", 0.15), ("half", 0.5), ("group", 1)]
                        if subgroup
                        else [("router", 0), ("light", 0.15), ("third", 1 / 3), ("boost", 1)]
                        if bag
                        else [("router", 0), ("small", 0.05), ("light", 0.2), ("latent", 1)]
                    )
                }
                return dict(variants=candidates, latent_seconds=latent_seconds)

            measure(meta, score, repeats=int(seed == 0))


if __name__ == "__main__":
    tasks = [
        t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["eligible"] and t["dataset_name"] in PILOT
    ]
    companion = next(
        (
            k
            for k in (
                "--companion",
                "--dual",
                "--sparse",
                "--basis",
                "--prior",
                "--consensus",
                "--em",
                "--specialized",
                "--blockpeer",
                "--second",
                "--matches",
                "--exclude",
                "--complement",
                "--leaf",
                "--kernel",
                "--dropout",
                "--arithmetic",
            )
            if k in sys.argv
        ),
        None,
    )
    if companion:
        sys.argv.remove(companion)
    evidence = "--evidence" in sys.argv
    if evidence:
        sys.argv.remove("--evidence")
    disjoint = "--disjoint" in sys.argv
    if disjoint:
        sys.argv.remove("--disjoint")
    contrasts = "--contrast" in sys.argv
    if contrasts:
        sys.argv.remove("--contrast")
    subgroup = "--subgroup" in sys.argv
    if subgroup:
        sys.argv.remove("--subgroup")
    bag = "--bag" in sys.argv
    if bag:
        sys.argv.remove("--bag")
    residual = "--residual" in sys.argv
    if residual:
        sys.argv.remove("--residual")
    if len(sys.argv) > 1:
        case(tasks[int(sys.argv[1])], residual, bag, subgroup, contrasts, evidence, disjoint, companion)
    else:
        for i, t in enumerate(tasks):
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.imputation.latent_down",
                        str(i),
                        *(["--residual"] if residual else []),
                        *([companion] if companion else []),
                        *(["--disjoint"] if disjoint else []),
                        *(["--evidence"] if evidence else []),
                        *(["--contrast"] if contrasts else []),
                        *(["--subgroup"] if subgroup else []),
                        *(["--bag"] if bag else []),
                    ],
                    check=True,
                    timeout=290,
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                record(
                    dataset=t["dataset_name"],
                    method="kernel_down"
                    if companion == "--kernel"
                    else "leaf_down"
                    if companion == "--leaf"
                    else "complement_down"
                    if companion == "--complement"
                    else "exclude_down"
                    if companion == "--exclude"
                    else "matches_down"
                    if companion == "--matches"
                    else "second_down"
                    if companion == "--second"
                    else "dropout_down"
                    if companion == "--dropout"
                    else "arithmetic_down"
                    if companion == "--arithmetic"
                    else "blockpeer_down"
                    if companion == "--blockpeer"
                    else "specialized_down"
                    if companion == "--specialized"
                    else "em_down"
                    if companion == "--em"
                    else "consensus_down"
                    if companion == "--consensus"
                    else "prior_down"
                    if companion == "--prior"
                    else "basis_down"
                    if companion == "--basis"
                    else "sparse_down"
                    if companion == "--sparse"
                    else "dual_down"
                    if companion == "--dual"
                    else "companion_down"
                    if companion
                    else "disjoint_down"
                    if disjoint
                    else "evidence_down"
                    if evidence
                    else "contrast_down"
                    if contrasts
                    else "subgroup_down"
                    if subgroup
                    else "bag_down"
                    if bag
                    else "residual_down"
                    if residual
                    else "latent_down",
                    error=type(exc).__name__,
                )
