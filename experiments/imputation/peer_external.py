"""Frozen companion on original controls and previously exposed external panels."""

import hashlib
import json
import signal
import time

from sklearn.model_selection import train_test_split

from .common import ROOT, measure, record
from .companion import dual
from .frozen_peer import eligible
from .holdout import IDS, NATURAL, dropout, load
from .latent_down import reference
from .rq2 import PILOT, loss_metrics
from .rq2 import load as arena


def natural(panel, identifier):
    if panel == "fresh":
        return identifier in (23381, 40966)
    return identifier in NATURAL or identifier not in IDS


def timeout(*args):
    raise TimeoutError("time budget")


def main(guard=False, risk=False, calendar_pool=None, timing=False, early=False):
    signal.signal(signal.SIGALRM, timeout)
    cache = {}
    end = time.monotonic() + 1800

    def evaluate(meta, x, q, y, v, metric):
        if time.monotonic() >= end:
            record(**meta, method="peer", error="budget")
            return
        if timing:
            from .specialist import predict as single
            from .support_guard import predict as protected
            from .support_guard import use_floor

            if early and (len(x) <= 4096 or not use_floor(x, q, y, metric)):
                record(**meta, method="preserve", replay="guardtime")
                return

            signal.alarm(290)
            try:
                for arm in ("guarded", "native") if int(meta["dataset"]) % 2 else ("native", "guarded"):

                    def timed(run):
                        run.cache = cache
                        if arm == "guarded":
                            out, info = protected(run, x, q, y, metric, calendar_pool)
                        else:
                            out, info = single(run, x, q, y, metric, adapt=False)[0], {}
                        return dict(**loss_metrics(out, v, y, metric), **info, training_rows=len(x))

                    measure(dict(**meta, method=arm), timed, repeats=20)
            finally:
                signal.alarm(0)
            return
        active = eligible(x, q, y, metric)
        if calendar_pool is not None:
            from .record_match import path

            if path(x.isna(), q.isna(), y.nunique()) == "reference":
                if active:
                    raise ValueError("Unverified external fallback")
                record(**meta, method="preserve", replay="peer_external")
                return
        if risk and not active:
            record(**meta, method="preserve", replay="peer_external")
            return
        if meta["shift"] == "original-original" and not active:
            record(**meta, method="preserve", replay="router")
            return

        def score(run):
            run.cache = cache
            if calendar_pool is not None:
                from .calendar_peer import predict as calendar

                p, info = calendar(run, x, q, y, metric, calendar_pool)
                return dict(**info, **loss_metrics(p, v, y, metric))
            if risk:
                from .risk import evaluate as predict

                outputs, info = predict(run, x, q, y, metric)
                return dict(
                    **info, variants={k: loss_metrics(p, v, y, metric) for k, p in outputs.items()}
                )
            if guard:
                from .wide_peer import fuse

                if active:
                    pred, details = dual(run, x, q, y, metric, thin=True)
                    base = pred["base"]
                    peer = pred["peer"]
                else:
                    base = peer = reference(run, x, q, y, metric)
                    details = dict(active=False)
                confident = base.max(1) > 0.999
                partial = q.isna().any(axis=1).to_numpy()
                safe = fuse(base, peer, 0.5)
                strict = safe.copy()
                strict[~partial] = base[~partial]
                estimates = {
                    "base": base,
                    "original": (base + peer) / 2,
                    "safe": safe,
                    "missing": strict,
                }
                return dict(
                    **details,
                    protected=int(confident.sum()),
                    rows=len(q),
                    gaps=int(partial.sum()),
                    variants={k: loss_metrics(p, v, y, metric) for k, p in estimates.items()},
                )
            if active:
                pred, details = dual(run, x, q, y, metric, thin=True)
                p = pred["asymmetric"]
            else:
                details = dict(active=False)
                p = reference(run, x, q, y, metric)
            return dict(**details, **loss_metrics(p, v, y, metric))

        signal.alarm(max(1, min(290, int(end - time.monotonic()))))
        try:
            measure(
                dict(**meta, method="calendar" if calendar_pool is not None else "peer"),
                score,
                repeats=0 if calendar_pool is not None else 1,
            )
        finally:
            signal.alarm(0)

    for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]:
        name = t["dataset_name"]
        if guard or risk or calendar_pool is not None or name not in PILOT:
            continue
        try:
            x, q, y, v, sha = arena(t)
            meta = dict(
                dataset=name,
                shift="original-original",
                seed=0,
                split=sha,
                mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
                panel="arena",
            )
            evaluate(meta, x, q, y, v, t["official_metric"])
        except Exception as exc:
            record(dataset=name, error=str(exc)[:200])
    for panel in ["holdout", "fresh"]:
        manifest = panel + "_manifest.json"
        for i in json.loads((ROOT / manifest).read_text()):
            identifier = int(i)
            if timing and not natural(panel, identifier):
                continue
            try:
                x, y, license_name = load(identifier, manifest)
                for seed in range(20, 21 if timing else 25):
                    a, b, u, v = train_test_split(x, y, test_size=0.25, stratify=y, random_state=seed)
                    shifts = ["panel"] if panel == "fresh" or identifier in IDS else []
                    if natural(panel, identifier):
                        shifts.append("natural")
                    if timing:
                        shifts = ["natural"]
                    for shift in shifts:
                        if guard and shift != "natural":
                            continue
                        q = dropout(a, b, seed) if shift == "panel" else b
                        meta = dict(
                            dataset=i,
                            seed=seed,
                            shift=shift,
                            panel=panel,
                            license=license_name,
                            mask=hashlib.sha256(q.isna().values.tobytes()).hexdigest(),
                            split=hashlib.sha256(a.index.to_numpy().tobytes()).hexdigest(),
                        )
                        evaluate(meta, a, q, u, v, "log_loss")
            except Exception as exc:
                record(dataset=i, error=str(exc)[:200])


if __name__ == "__main__":
    import sys

    if any(k in sys.argv for k in ("--calendar", "--guardtime", "--early")):
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
            main(calendar_pool=pool, timing="--calendar" not in sys.argv, early="--early" in sys.argv)
    elif "--transfer" in sys.argv:
        from .transfer import main as transfer

        transfer()
    else:
        main("--guard" in sys.argv, "--risk" in sys.argv)
