"""Paper-aligned evaluation on a separately provisioned skewd data directory."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

Pair = tuple[str, str, np.ndarray, int, float]


def mooij(path: Path, name: str) -> Iterator[Pair]:
    """Read original column order, preserving fractional Tuebingen weights."""
    count = 0
    for pid, a, b, c, d, w in np.loadtxt(path / "pairmeta.txt", ndmin=2):
        if a != b or c != d:
            continue
        data = np.loadtxt(path / f"pair{int(pid):04d}.txt", ndmin=2)[:, sorted([int(a) - 1, int(c) - 1])]
        if name == "Tuebingen" and min(len(np.unique(x)) for x in data.T) <= 2:
            continue
        count += 1
        yield name, str(int(pid)), data, 1 if a < c else -1, float(w) if name == "Tuebingen" else 1.0
    expected = 99 if name == "Tuebingen" else 100
    if name == "Tuebingen" and count != expected:
        import sys

        print(f"Tuebingen count mismatch: {count}", file=sys.stderr)
    elif count != expected:
        raise ValueError(f"{name} has {count} eligible pairs, expected {expected}")


def simulated(path: Path, name: str) -> Iterator[Pair]:
    labels = np.loadtxt(path / "pairs_gt.txt")
    if labels.shape != (100,) or not np.isin(labels, [0, 1]).all():
        raise ValueError(path)
    for i, label in enumerate(labels, 1):
        data = pd.read_csv(path / f"pair_{i}.txt").iloc[:, 1:3].to_numpy(float)
        yield name, f"{path.name}/{i}", data, int(2 * label - 1), 1.0


def pairs(root: Path, only_tuebingen: bool = False) -> Iterator[Pair]:
    yield from mooij(root / "Tuebingen", "Tuebingen")
    if only_tuebingen:
        return
    for name in ("SIM", "SIM-c", "SIM-ln", "SIM-G"):
        yield from mooij(root / "Benchmark_simulated" / name, name.replace("-", ""))
    for name in ("AN", "AN-s", "LS", "LS-s", "MN-U"):
        yield from simulated(root / "ANLSMN_pairs" / name, name.replace("-", ""))
    for name in ("ANs", "LSs"):
        for level in ("med", "strong", "extreme"):
            for dist in ("AGN",) if level == "extreme" else ("AGN", "SN"):
                yield from simulated(
                    root / "skew" / f"pure_{name}_{dist}_{level}", f"{name}-{level[:3]}"
                )
    for name in ("Cha", "Multi", "Net"):
        prefix = root / "Dataverse_pairs" / f"CE-{name}"
        df = pd.read_csv(f"{prefix}_pairs.csv")
        labels = pd.read_csv(f"{prefix}_targets.csv")["Target"]
        if len(df) != 300 or len(labels) != 300 or not labels.isin([-1, 1]).all():
            raise ValueError(name)
        for i, row in df.iterrows():
            data = np.column_stack([np.fromstring(row[k], sep=" ") for k in ("A", "B")])
            yield name, str(i + 1), data, int(labels[i]), 1.0


def dependence(x: np.ndarray, z: np.ndarray, fallback: list | None = None) -> float:
    """Compute n times biased HSIC in row blocks for large observational pairs."""
    n = len(x)
    widths = []
    for v in (x, z):
        d = np.square(np.subtract.outer(v[:100], v[:100]))
        if not (d > 0).any():
            if fallback is not None:
                fallback.append(len(widths))
            sample = v[np.linspace(0, n - 1, min(n, 1024), dtype=int)]
            d = np.square(np.subtract.outer(sample, sample))
            if not (d > 0).any():
                if np.ptp(v) == 0:
                    return 0.0
                d = np.array([np.ptp(v) ** 2])
        widths.append(np.median(d[d > 0]))
    product = 0.0
    sx = sz = cross = 0.0
    for offset in range(0, n, 256):
        k, gram = [
            np.exp(-np.square(np.subtract.outer(v[offset : offset + 256], v)) / bw)
            for v, bw in zip((x, z), widths, strict=True)
        ]
        a, b = k.sum(1), gram.sum(1)
        sx += a.sum()
        sz += b.sum()
        cross += a @ b
        product += np.sum(k * gram)
    return float((product - 2 * cross / n + sx * sz / n**2) / n)


def score(data: np.ndarray, predict, fallback: list | None = None) -> float:
    """Fit and evaluate both directions in sample without exposing the answer key."""
    if data.ndim != 2 or data.shape[1] != 2 or not np.isfinite(data).all() or (data.std(0) == 0).any():
        raise ValueError("Invalid pair")
    pair = (data - data.mean(0)) / data.std(0)
    stats = []
    for x, y in (pair.T, pair.T[::-1]):
        q = np.asarray(predict(x, y, x, quantiles=True))
        if q.shape != (len(x), 3) or not np.isfinite(q).all() or (np.diff(q, axis=1) < 0).any():
            raise ValueError("Invalid quantiles")
        lo, med, hi = q.T
        stats.append(
            dependence(x, (y - med) / np.maximum((hi - lo) / 3.2897072539029444, 1e-8), fallback)
        )
    return stats[1] - stats[0]


def weighted(rows: list[dict]) -> dict:
    """Weighted decision accuracy at each retained prefix within one benchmark."""
    ordered = sorted(rows, key=lambda r: -abs(r["score"]))
    w = np.array([r["weight"] for r in ordered])
    if not len(w) or (w <= 0).any():
        raise ValueError("Missing or invalid pair weights")
    correct = np.array([0.5 + 0.5 * np.sign(r["score"]) * r["truth"] for r in ordered])
    curve = (w * correct).cumsum() / w.cumsum()
    return dict(accuracy=curve[-1], audrc=curve.mean(), pairs=len(w))


def provision(root: Path, only_tuebingen: bool) -> str:
    """Fetch public pair files into scratch and check them against pinned Git blob IDs."""
    import hashlib
    import json
    import time
    from concurrent.futures import ThreadPoolExecutor
    from urllib.request import urlopen

    revision = "312632b848a22a1eca22320204b0657154bcbb2c"
    folders = (
        ("Tuebingen",)
        if only_tuebingen
        else ("Tuebingen", "ANLSMN_pairs", "Benchmark_simulated", "Dataverse_pairs", "skew")
    )
    url = f"https://api.github.com/repos/causality-lab/skewd/git/trees/{revision}?recursive=1"
    with urlopen(url, timeout=60) as response:
        tree = json.load(response)
    if tree["truncated"] or tree["sha"] != revision:
        raise ValueError("Unexpected upstream listing")

    def fetch(item):
        path = item["path"]
        dest = (root / path[5:]).resolve()
        if root.resolve() not in dest.parents or item["size"] > 20_000_000:
            raise ValueError(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                with urlopen(
                    f"https://raw.githubusercontent.com/causality-lab/skewd/{revision}/{path}",
                    timeout=60,
                ) as response:
                    body = response.read(item["size"] + 1)
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(3**attempt)
        if hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest() != item["sha"]:
            raise ValueError(f"Invalid Git blob {path}")
        dest.write_bytes(body)

    files = [
        r
        for r in tree["tree"]
        if r["type"] == "blob"
        and r["path"].startswith(tuple(f"data/{f}/" for f in folders))
        and r["path"].endswith((".csv", ".txt"))
        and "_des." not in r["path"]
        and " " not in r["path"]
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, files))
    return revision


def evaluate(model, output: Path, only_tuebingen: bool) -> dict:
    """Run in-sample Causilo substitution without redistributing benchmark data."""
    import json
    import sys
    from collections import defaultdict
    from tempfile import TemporaryDirectory
    from time import perf_counter

    groups = defaultdict(list)
    with TemporaryDirectory() as scratch, output.open("x") as stream:
        root = Path(scratch)
        revision = provision(root, only_tuebingen)
        for name, pid, table, truth, w in pairs(root, only_tuebingen):
            t = perf_counter()
            fallback = []
            direction = score(table, model, fallback)
            row = dict(
                group=name,
                bandwidth_fallback=fallback,
                pid=pid,
                truth=truth,
                weight=w,
                score=direction,
                n=len(table),
                seconds=perf_counter() - t,
            )
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            groups[name].append(row)
            if len(groups[name]) == 1:
                print(name, file=sys.stderr, flush=True)
    if len(groups) != (1 if only_tuebingen else 19):
        raise ValueError("Incomplete benchmark")
    summaries = {k: weighted(v) for k, v in groups.items()}
    return dict(
        source=revision,
        matched_count=len(groups["Tuebingen"]) == 99,
        groups=summaries,
        macro={
            key: float(np.mean([g[key] for g in summaries.values()])) for key in ("accuracy", "audrc")
        },
    )


def subset(items):
    """Take ten IDs per group by precommitted hash, without consulting outcomes."""
    import hashlib
    from itertools import groupby

    for _, group in groupby(items, key=lambda r: r[0]):

        def priority(item):
            return hashlib.sha256(f"cd-1v1-v1/{item[0]}/{item[1]}".encode()).digest()

        yield from sorted(group, key=priority)[:10]


def compare(model, output: Path, single: bool = False) -> dict:
    """Interleave full pair timings under common preprocessing and HSIC."""
    import json
    import sys
    from importlib.metadata import version
    from tempfile import TemporaryDirectory
    from time import perf_counter

    from adapter import Reference

    times = {"causilo": [], "reference": []}
    with TemporaryDirectory() as scratch, output.open("x") as stream:
        ref = Reference(scratch, 1 if single else 8)
        models = {"causilo": model, "reference": ref}
        revision = provision(Path(scratch), False)
        items = pairs(Path(scratch))
        for index, (group, pid, data, label, w) in enumerate(subset(items) if single else items):
            row = dict(group=group, pid=pid, truth=label, weight=w, n=len(data))
            for key in list(models) if index % 2 == 0 else list(reversed(models)):
                model.cuda.synchronize()
                t = perf_counter()
                value = score(data, models[key])
                model.cuda.synchronize()
                seconds = perf_counter() - t
                times[key].append(seconds)
                row[key] = dict(seconds=seconds, score=value, members=models[key].actual_members)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            if index % 100 == 0:
                print(
                    index,
                    group,
                    pid,
                    times["causilo"][-1],
                    times["reference"][-1],
                    file=sys.stderr,
                    flush=True,
                )
    if len(times["causilo"]) != (190 if single else 2899):
        raise ValueError("Incomplete matched set")
    return dict(
        revision=revision,
        tabpfn=version("tabpfn"),
        reference_members=ref.actual_members,
        causilo_members=model.actual_members,
        speedup=sum(times["reference"]) / sum(times["causilo"]),
        timings={
            k: dict(total=sum(v), cold=v[0], warm=np.percentile(v[1:], [50, 95]).tolist())
            for k, v in times.items()
        },
    )
