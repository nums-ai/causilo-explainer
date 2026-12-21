"""Evaluate joint posterior predictions alone and as a Causilo peer."""

import hashlib
import json
import signal
import time

import numpy as np
import pandas as pd

from .adapter import CalibratedBatch, ColumnBatch
from .common import measure, record
from .latent import fit

OPTIONS = {
    "allocation": None,
    "shared": "transport",
    "weak": "weak",
    "rare": "rare",
    "exclude": "exclude",
    "widths": "widths",
    "compact_iqr": "compact",
    "lean": "lean",
    "kernel": "kernel",
    "probit": "probit",
    "normalized": "normalized",
    "risk_cap": "risk_cap",
    "cap64": "cap64",
    "modules": "modules",
    "envelope": "envelope",
    "marginal": "marginal",
    "readout": "readout",
    "differences": "differences",
    "bands": "bands",
    "lift": "lift",
    "partition": "partition",
    "focused": "focused",
    "duel": "duel",
    "ordinal": "ordinal",
}


def selected(args):
    keys = [k for k in OPTIONS if "--" + k.replace("_", "-") in args]
    if len(keys) > 1:
        raise ValueError("Select one concurrent experiment")
    return keys[0] if keys else None


def main(
    residual=False,
    repeated=False,
    subgroup=False,
    contrasts=False,
    repetition=False,
    support=False,
    hierarchy=False,
    tails=False,
    evidence=False,
    disjoint=False,
    geometry=False,
    companion=False,
    guarded=False,
    precision=False,
    transport=False,
    basis=False,
    mixed=False,
    codes=False,
    single=False,
    em=False,
    gaussian=False,
    dependence=False,
    frequency=False,
    arithmetic=False,
    moments=False,
    mutual=False,
    corroborated=False,
    joined=False,
    dependencies=False,
    reliability=False,
    local=False,
    reconcile=False,
    refined=False,
    cross=False,
    variant=None,
):
    from tabsil_train.benchmarks.unsupervised import impute as api

    if variant:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        executor = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
    model = ColumnBatch() if repeated or contrasts or repetition else CalibratedBatch()
    cache = {}
    for name in api.TABLES:
        try:
            data, cats, _ = api.load(name)
            for seed in range(3):
                for rate in [10, 30, 50]:
                    signal.alarm(290)
                    truth, mask = api.make_split(name, data, rate / 100, seed)
                    x = pd.DataFrame(
                        np.where(mask, np.nan, truth), columns=[f"x{i}" for i in range(truth.shape[1])]
                    )
                    for j in cats:
                        x[f"x{j}"] = x[f"x{j}"].astype("category")

                    if variant in ("bands", "differences", "partition"):
                        from .allocation import sites
                        from .large_boost import applicable

                        if not (
                            len(cats)
                            if variant == "partition"
                            else sites(x, cats)
                            if variant == "bands"
                            else applicable(x)
                        ):
                            record(
                                dataset=name,
                                shift=f"openml{rate}",
                                seed=seed,
                                method=variant + "_open",
                                mask=hashlib.sha256(mask.tobytes()).hexdigest(),
                                table=hashlib.sha256(truth.tobytes()).hexdigest(),
                                replay="cap64_open",
                            )
                            signal.alarm(0)
                            continue
                    if variant in ("ordinal", "probit"):
                        from .reconcile import thresholds

                        if (variant == "ordinal" and not thresholds(x, cats)) or (
                            variant == "probit" and not len(cats)
                        ):
                            record(
                                dataset=name,
                                shift=f"openml{rate}",
                                seed=seed,
                                method=variant + "_open",
                                mask=hashlib.sha256(mask.tobytes()).hexdigest(),
                                table=hashlib.sha256(truth.tobytes()).hexdigest(),
                                replay="compact_iqr_open",
                            )
                            signal.alarm(0)
                            continue

                    def score(run):
                        if variant:
                            from .allocation import combine as allocate

                            outputs, info = allocate(
                                run,
                                x,
                                cats,
                                cache,
                                executor,
                                **({} if variant == "allocation" else {OPTIONS[variant]: True}),
                            )
                        elif reconcile or refined or cross:
                            from .mutual import guarded as corroborate
                            from .reconcile import cross as combine
                            from .reconcile import estimate

                            forecasts = (
                                combine(run, x, cats, cache)
                                if cross
                                else estimate(run, x, cats, cache, refined=refined)
                            )
                            outputs, info = corroborate(
                                x, cats, forecasts["base"], alternatives=forecasts
                            )
                        elif local:
                            from .mutual import guarded as corroborate

                            base = model.predict(run, x, cats, 3, local=True)["discrete"]
                            outputs, info = corroborate(x, cats, base)
                            outputs["base"] = base
                        elif reliability:
                            from .companion import impute
                            from .mutual import guarded as corroborate

                            peer = impute(run, x, cats)
                            forecasts = model.predict(
                                run, x, cats, 1, peer=peer, guarded=True, reliability_pool=True
                            )
                            outputs, info = corroborate(
                                x, cats, forecasts["geometric"], alternatives=forecasts
                            )
                        elif dependencies:
                            from .dependencies import predict as infer_keys
                            from .mutual import guarded as corroborate

                            base = model.predict(run, x, cats, 3)["discrete"]
                            direct = corroborate(x, cats, base)[0]["direct"]
                            outputs, info = infer_keys(x, cats, direct)
                        elif corroborated or joined:
                            from .mutual import guarded as corroborate

                            if joined:
                                from .companion import impute

                                peer = impute(run, x, cats)
                                base = model.predict(run, x, cats, 1, peer=peer, guarded=True)[
                                    "geometric"
                                ]
                            else:
                                base = model.predict(run, x, cats, 3)["discrete"]
                            outputs, info = corroborate(x, cats, base)
                            outputs["base"] = base
                        elif mutual:
                            from .mutual import predict

                            base = model.predict(run, x, cats, 3)["discrete"]
                            outputs = predict(x, cats, base)
                            outputs["base"] = base
                            per_column = {}
                        elif moments:
                            from .moments import estimate

                            outputs = estimate(run, x, cats, cache)
                            per_column = {}
                        elif precision or transport:
                            from .precision import estimate

                            outputs = estimate(run, x, cats, cache, transport=transport)
                            per_column = {}
                        elif companion or guarded:
                            from .companion import impute

                            now = time.perf_counter()
                            peer = impute(run, x, cats)
                            info = dict(extra_seconds=time.perf_counter() - now)
                            outputs = model.predict(
                                run, x, cats, 1 if guarded else 2, peer=peer, guarded=guarded
                            )
                            if not guarded:
                                outputs["peer"] = outputs.pop("network")
                        elif codes or single:
                            from .codebook import estimate

                            peer = estimate(run, x, cats, cache, compact=single)
                            outputs = model.predict(run, x, cats, 1, peer=peer, guarded=True)
                        elif frequency or arithmetic:
                            from .companion import impute

                            peer = impute(run, x, cats)
                            outputs = model.predict(
                                run,
                                x,
                                cats,
                                1,
                                peer=peer,
                                guarded=True,
                                frequency=frequency,
                                arithmetic=arithmetic,
                            )
                        elif dependence:
                            from .dependence import estimate

                            peer = estimate(run, x, cats)
                            outputs = model.predict(run, x, cats, 1, peer=peer, guarded=True)
                        elif gaussian:
                            from .gaussian_peer import estimate

                            peer = estimate(run, x, cats)
                            outputs = model.predict(run, x, cats, 2, peer=peer, guarded=True)
                        elif mixed:
                            from .mixed_denoise import estimate

                            peer = estimate(run, x, cats)
                            outputs = model.predict(run, x, cats, 2, peer=peer, guarded=True)
                        elif em:
                            outputs = model.predict(run, x, cats, 2, em=True)
                        elif basis:
                            outputs = model.predict(run, x, cats, 3, basis=True)
                        elif geometry:
                            outputs = model.predict(run, x, cats, 4, geometry=True)
                        elif evidence or disjoint:
                            outputs = {}
                            times = {}
                            for arm in ["control", "evidence"]:
                                now = time.perf_counter()
                                outputs[arm] = model.predict(
                                    run, x, cats, 2, evidence=arm == "evidence", disjoint=disjoint
                                )["discrete"]
                                times[arm] = time.perf_counter() - now
                            info = dict(arm_seconds=times)
                        elif hierarchy or tails:
                            from .hierarchy import reconstruct

                            outputs, info = reconstruct(run, x, cats, cache, tails=tails)
                        elif support:
                            from .support import impute

                            peer = impute(run, x, cats, cache)
                            outputs = model.predict(run, x, cats, members=2, peer=peer)
                            outputs["support"] = outputs.pop("network")
                        elif repetition:
                            from .repetition import correction

                            base = model.predict(run, x, cats, 4).to_numpy(float)
                            outputs = correction(x.to_numpy(float), cats, base)
                            outputs["base"] = base
                        elif contrasts:
                            started = time.perf_counter()
                            pred = model.predict(run, x, cats, 4, representation="contrasts")
                            elapsed = time.perf_counter() - started
                            base = model.predict(run, x, cats, 4).to_numpy(float)
                            outputs = {"contrast": pred.to_numpy(float), "base": base}
                            per_column = {}
                        elif subgroup:
                            from .subgroups import impute

                            peer = impute(run, x, cats, cache)
                            outputs = model.predict(run, x, cats, members=1, peer=peer)
                            outputs["group"] = outputs.pop("network")
                        elif repeated:
                            from .repeated import apply

                            base = model.predict(run, x, cats, 4).to_numpy(float)
                            outputs = apply(x, cats, base)
                            outputs["base"] = base
                        elif residual:
                            from .residual import innovations

                            outputs = {"innovation": innovations(run, x, cats, cache)}
                        else:
                            latent = fit(x, x, cats, range(x.shape[1]))
                            outputs = model.predict(run, x, cats, members=2, peer=latent)
                        scores = {}
                        for k, p in outputs.items():
                            np.testing.assert_array_equal(p[~mask], truth[~mask])
                            if not np.isfinite(p).all():
                                raise ValueError("Incomplete")
                            values = api.score(truth, p, mask, cats)
                            if contrasts or precision or transport or moments or mutual:
                                per_column[k] = json.loads(values["columns"])
                            scores["latent" if k == "network" else k] = {
                                j: v if np.isfinite(v) else None
                                for j, v in values.items()
                                if j != "columns"
                            }
                        if precision or transport or moments or mutual:
                            return dict(variants=scores, per_column=per_column, nominal=list(cats))
                        if contrasts:
                            return dict(
                                variants=scores,
                                per_column=per_column,
                                contrast_seconds=elapsed,
                                nominal=list(cats),
                            )
                        return dict(
                            variants=scores,
                            **(
                                info
                                if hierarchy
                                or tails
                                or evidence
                                or disjoint
                                or companion
                                or guarded
                                or corroborated
                                or dependencies
                                or reliability
                                or local
                                or reconcile
                                or refined
                                or variant
                                or cross
                                or joined
                                else {}
                            ),
                        )

                    measure(
                        dict(
                            dataset=name,
                            shift=f"openml{rate}",
                            seed=seed,
                            method=variant + "_open"
                            if variant
                            else "cross_open"
                            if cross
                            else "refined_open"
                            if refined
                            else "reconcile_open"
                            if reconcile
                            else "local_open"
                            if local
                            else "reliability_open"
                            if reliability
                            else "dependencies_open"
                            if dependencies
                            else "joined_open"
                            if joined
                            else "corroborated_open"
                            if corroborated
                            else "mutual_open"
                            if mutual
                            else "moments_open"
                            if moments
                            else "arithmetic_open"
                            if arithmetic
                            else "frequency_open"
                            if frequency
                            else "dependence_open"
                            if dependence
                            else "gaussian_open"
                            if gaussian
                            else "em_open"
                            if em
                            else "single_open"
                            if single
                            else "codes_open"
                            if codes
                            else "mixed_open"
                            if mixed
                            else "basis_open"
                            if basis
                            else "transport_open"
                            if transport
                            else "precision_open"
                            if precision
                            else "guard_open"
                            if guarded
                            else "companion_open"
                            if companion
                            else "geometry_open"
                            if geometry
                            else "disjoint_open"
                            if disjoint
                            else "evidence"
                            if evidence
                            else "tails"
                            if tails
                            else "hierarchy"
                            if hierarchy
                            else "support"
                            if support
                            else "repetition"
                            if repetition
                            else "contrast"
                            if contrasts
                            else "subgroup"
                            if subgroup
                            else "repeated"
                            if repeated
                            else "innovation"
                            if residual
                            else "latent",
                            mask=hashlib.sha256(mask.tobytes()).hexdigest(),
                            table=hashlib.sha256(truth.tobytes()).hexdigest(),
                        ),
                        score,
                    )
                    signal.alarm(0)
        except Exception as exc:
            record(dataset=name, error=str(exc)[:200])

    if variant:
        executor.shutdown()


if __name__ == "__main__":
    import sys

    main(
        "--residual" in sys.argv,
        "--repeated" in sys.argv,
        "--subgroup" in sys.argv,
        "--contrast" in sys.argv,
        "--repetition" in sys.argv,
        "--support" in sys.argv,
        "--hierarchy" in sys.argv,
        "--tails" in sys.argv,
        "--evidence" in sys.argv,
        "--disjoint" in sys.argv,
        "--geometry" in sys.argv,
        "--companion" in sys.argv,
        "--guard" in sys.argv,
        "--precision" in sys.argv,
        "--transport" in sys.argv,
        "--basis" in sys.argv,
        "--mixed" in sys.argv,
        "--codes" in sys.argv,
        "--single" in sys.argv,
        "--em" in sys.argv,
        "--gaussian" in sys.argv,
        "--dependence" in sys.argv,
        "--frequency" in sys.argv,
        "--arithmetic" in sys.argv,
        "--moments" in sys.argv,
        "--mutual" in sys.argv,
        "--corroborated" in sys.argv,
        "--joined" in sys.argv,
        "--dependencies" in sys.argv,
        "--reliability" in sys.argv,
        "--local" in sys.argv,
        "--reconcile" in sys.argv,
        "--refined" in sys.argv,
        "--cross" in sys.argv,
        selected(sys.argv),
    )
