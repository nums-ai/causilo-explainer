import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo

from . import MissingValueImputer
from .adapter import Sequential

ROOT = Path(__file__).parent
OUT = Path(os.environ.get("RESULT_DIR", "."))


def fetch(url, checksum=None):
    key = url.split("/")[-1]
    for path in list(Path("/inputs/arena").rglob(key)) + [
        url,
        url.replace("https://openml.org", "https://api.openml.org"),
    ]:
        try:
            data = (
                path.read_bytes()
                if isinstance(path, Path)
                else urllib.request.urlopen(path, timeout=45).read()
            )
            if checksum and hashlib.md5(data).hexdigest() != checksum:
                raise ValueError(key)
            return data
        except Exception as e:
            error = e
    raise error


def record(**row):
    line = json.dumps(row, allow_nan=False, default=str)
    print(line, flush=True)
    with (OUT / "scores.jsonl").open("a") as f:
        print(line, file=f)


class Run:
    def __init__(self):
        self.cache = {}
        self.training_states = None
        self.training_hits = 0
        self.calls = 0
        self.fit = 0

    def backend(self, task, seed=42):
        self.calls += 1
        kind = "classifier" if task == "classification" else "regressor"
        return Causilo(
            task,
            device=os.environ.get("IMPUTE_DEVICE", "cuda"),
            model_version="1.5",
            n_estimators=1,
            random_state=seed,
            checkpoint_path=f"{os.environ['WEIGHTS']}/{kind}/model.safetensors",
        )

    def complete(self, x, q, method, seed=42):
        start = time.perf_counter()
        if method == "native":
            return x, q
        if method in ("median", "indicator"):
            defaults = {
                c: (x[c].median() if pd.api.types.is_numeric_dtype(x[c]) else x[c].mode().iloc[0])
                for c in x
            }

            def fill(z):
                a = z.fillna(defaults)
                if method == "indicator":
                    a = pd.concat([a, z.isna().astype(float).add_prefix("missing_")], axis=1)
                return a

            a = fill(x)
            self.fit += time.perf_counter() - start
            b = None if q is None else fill(q)
        else:
            rng = np.random.default_rng(seed) if method == "draw" else None

            def factory(task):
                backend = self.backend(task, seed)
                if method in ("draw", "reuse"):
                    backend = Sequential(backend, self.cache, rng)
                return Predictor(backend=backend)

            key = method, seed
            states = self.training_states
            if states is not None and key in states:
                model, state = states[key]
                if not model._state[5].equals(x):
                    raise ValueError("Training state mismatch")
                if rng is not None:
                    rng.bit_generator.state = state
                # Rebind the factory so query work is counted on this run.
                model.predictor_factory = factory
                a = model._state[6].copy()
                self.training_hits += 1
            else:
                model = MissingValueImputer(factory)
                a = model.fit_transform(x)
                if states is not None:
                    states[key] = model, rng.bit_generator.state if rng is not None else None
            self.fit += time.perf_counter() - start
            b = None if q is None else model.transform(q)
        for z, out in [(x, a), (q, b)]:
            if z is None:
                continue
            if out.isna().any().any():
                raise ValueError("incomplete")
            for c in z:
                ix = z[c].notna()
                np.testing.assert_array_equal(z.loc[ix, c].to_numpy(), out.loc[ix, c].to_numpy())
        return a, b


def measure(meta, fn, *, repeats=None):
    import traceback

    import torch

    run = Run()
    gpu = os.environ.get("IMPUTE_DEVICE", "cuda") == "cuda"
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        result = fn(run)
        if gpu:
            torch.cuda.synchronize()
        first = time.perf_counter() - start
        if repeats is None:
            repeats = int(os.environ.get("IMPUTE_WARM_REPEATS", "0"))
        warm = []
        for _ in range(repeats):
            repeat = Run()
            repeat.cache = run.cache
            t = time.perf_counter()
            fn(repeat)
            if gpu:
                torch.cuda.synchronize()
            warm.append(time.perf_counter() - t)
        record(
            warm_seconds=warm,
            warm_p95=float(np.quantile(warm, 0.95)) if len(warm) >= 20 else None,
            device=torch.cuda.get_device_name() if gpu else "cpu",
            **meta,
            **result,
            seconds=first,
            fit=run.fit,
            calls=run.calls,
            training_hits=run.training_hits,
            peak=torch.cuda.max_memory_allocated() if gpu else None,
        )
    except Exception as e:
        traceback.print_exc()
        record(**meta, error=str(e)[:250], seconds=time.perf_counter() - start)
