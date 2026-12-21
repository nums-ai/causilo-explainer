"""Recover evidence from compatible labelled records when training pairs agree."""

import numpy as np
import pandas as pd


def reliability(target, ids, weights, regression):
    """Score leave-one-out agreement relative to two independent training draws."""
    counts = weights.sum(axis=1)
    use = counts > 0
    if use.sum() < 16:
        return 0.0
    y = target[ids[use]]
    p = weights[use] @ target / counts[use, None]
    scale = np.var(target, axis=0).sum()
    if scale < 1e-10:
        return 0.0
    diff = ((p - y) ** 2).sum(axis=1) if regression else 2 * (1 - (p * y).sum(axis=1))
    return float(np.clip(1 - (diff.sum() / (2 * scale) + 2) / (len(diff) + 2), 0, 1))


def lookup(x, q, y, metric, device="cuda"):
    import torch

    if not x.columns.equals(q.columns) or not x.index.equals(y.index):
        raise ValueError("Misaligned input")
    if max(len(x), len(q)) > 8192 or x.shape[1] > 64:
        return None, 0.0, 0
    reg = metric == "rmse"
    target = (
        y.to_numpy(float)[:, None] if reg else np.eye(y.nunique())[np.unique(y, return_inverse=True)[1]]
    )
    codes = []
    strength = []
    for col in x:
        index = pd.Index(x[col].dropna().unique())
        a = index.get_indexer(x[col])
        b = index.get_indexer(q[col])
        n = np.bincount(a[a >= 0], minlength=len(index))
        info = np.minimum(5.0, np.log((n.sum() + 1) / (n + 1)))
        strength.append(np.r_[info, 0.0][a])
        codes.append(np.r_[a, np.where((b < 0) & q[col].notna().to_numpy(), -2, b)])
    z = torch.as_tensor(np.array(codes), device=device, dtype=torch.int32)
    weight = torch.as_tensor(np.array(strength), device=device, dtype=torch.float32)
    size = len(x)

    def match(ids, self_match):
        score = torch.zeros((len(ids), size), device=device)
        for v, w in zip(z, weight):
            a = v[:size]
            b = v[ids, None]
            seen = (a >= 0) & (b != -1)
            score.add_((a == b) * w)
            score.masked_fill_(seen & (a != b), -torch.inf)
        if self_match:
            score[torch.arange(len(ids), device=device), ids] = -torch.inf
        return (score >= np.log(size) + 5).float()

    ids = np.random.default_rng(42).permutation(size)[:1024]
    check = match(torch.as_tensor(ids, device=device), True).cpu().numpy()
    confidence = reliability(target, ids, check, reg)
    if confidence < 0.55:
        return None, confidence, 0
    response = torch.as_tensor(target, device=device, dtype=torch.float32)
    out = []
    for start in range(0, len(q), 1024):
        idx = torch.arange(size + start, size + min(start + 1024, len(q)), device=device)
        donor = match(idx, False)
        out.append(((donor @ response) / donor.sum(1, keepdim=True)).cpu().numpy())
    p = np.concatenate(out).astype(float)
    if not reg:
        p /= p.sum(1, keepdims=True)
    return p[:, 0] if reg else p, confidence, int(np.isfinite(p[:, 0]).sum())


def forecast(run, x, q, y, metric, *, extension=False):
    from .shortcut import route
    from .specialist_pool import block_peer, estimate

    if route(x.isna(), q.isna())[0] == "project":
        base = block_peer(run, x, q, y, metric)[0]["light"]
    elif extension and metric == "rmse":
        from .companion import dual

        base = dual(run, x, q, y, metric, thin=True)[0]["asymmetric"]
    else:
        base = estimate(run, x, q, y, metric)[0]["half"]
    donor, confidence, count = lookup(x, q, y, metric)
    if not count:
        raise ValueError("Expected active links")
    delta = np.nan_to_num(donor - base)
    return dict(
        original=base,
        light=base + 0.25 * confidence * delta,
        half=base + 0.5 * confidence * delta,
        strict=base + np.clip((confidence - 0.8) * 4, 0, 0.8) * delta,
    ), dict(confidence=confidence, affected=count)


def baseline(run, x, q, y, metric):
    """Sequential record-matching control on the eight development tasks."""
    from .shortcut import route
    from .specialist_pool import block_peer, estimate

    if route(x.isna(), q.isna())[0] == "project":
        p = block_peer(run, x, q, y, metric)[0]["light"]
    else:
        p = estimate(run, x, q, y, metric)[0]["half"]
    donor, conf, count = lookup(x, q, y, metric)
    if count and conf > 0.8:
        p += np.clip((conf - 0.8) * 4, 0, 0.8) * np.nan_to_num(donor - p)
    return p


def timed(run, x, q, y, metric, pool):
    """Recompute the gate even if no record matches, including all lookup costs."""
    from .shortcut import route
    from .specialist_pool import packed, projected

    if route(x.isna(), q.isna())[0] == "project":
        p, stats = projected(run, x, q, y, metric, pool)
    else:
        p, stats = packed(run, x, q, y, metric, pool, isolated=True)
    donor, confidence, count = lookup(x, q, y, metric)
    if count and confidence > 0.8:
        p += np.clip((confidence - 0.8) * 4, 0, 0.8) * np.nan_to_num(donor - p)
    return p, dict(**stats, votes=count, confidence=confidence)


def path(train_missing, query_missing, classes):
    """Dispatch by observable masks, schema and training label cardinality only."""
    from .shortcut import route

    if not train_missing.columns.equals(query_missing.columns):
        raise ValueError("Incompatible masks")
    if (
        len(train_missing) > 40000
        or len(query_missing) > 20480
        or train_missing.shape[1] > 64
        or classes > 10
        or not query_missing.to_numpy().any()
    ):
        return "reference"
    if max(len(train_missing), len(query_missing)) <= 8192:
        return "small"
    action = route(train_missing, query_missing)[0]
    if action == "project":
        return "block"
    if action == "native" and len(train_missing) > 8192:
        return "long"
    return "reference"


def policy(run, x, q, y, metric, pool):
    """Combined experimental prediction for corrupted batches. No imputation labels."""
    from .latent_down import reference
    from .specialist_pool import block_peer
    from .tall_peer import forecast as tall

    selected = path(x.isna(), q.isna(), 0 if metric == "rmse" else y.nunique())
    if selected == "small":
        p, stats = timed(run, x, q, y, metric, pool)
    elif selected == "block":
        values, stats = block_peer(run, x, q, y, metric, expanded=True)
        p = values["light"]
    elif selected == "long":
        values, stats = tall(run, x, q, y, metric, full=True)
        p = values["light"]
    else:
        p, stats = reference(run, x, q, y, metric), {}
    return p, dict(path=selected, **stats)


def audit_routes():
    """Rebuild every development mask and verify the combined entry point."""
    import hashlib
    import json
    from collections import Counter
    from pathlib import Path

    from .paired import KEY, read
    from .rq2 import EXTRA, ROOT, SHIFTS, load, mask

    root = Path("experiments/runs")
    pilot = read(root, "matches_down")
    ext = read(root, "frozen_matches")
    all_cases = pd.concat([pilot, ext]).set_index(KEY)
    tall = read(root, "frozen_tall").set_index(KEY)
    block = read(root, "frozen_block").set_index(KEY)
    small = read(root, "frozen_special").set_index(KEY)
    totals = Counter()
    routes = {}
    for task in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]:
        if not task["eligible"]:
            continue
        a, b, y, _, split = load(task)
        name = task["dataset_name"]
        classes = 0 if task["official_metric"] == "rmse" else y.nunique()
        for seed in range(3):
            for left, right in SHIFTS + EXTRA:
                if left == right == "original":
                    continue
                train = mask(a, a, left, seed).isna()
                query = mask(a, b, right, seed + 1000).isna()
                key = (name, left + "-" + right, seed)
                digest = hashlib.sha256(train.values.tobytes() + query.values.tobytes()).hexdigest()
                row = all_cases.loc[key]
                if digest != row["mask"] or split != row["split"]:
                    raise ValueError(f"Changed mask or split {key}")
                selected = path(train, query, classes)
                expected = "small"
                if key in tall.index:
                    expected = "reference"
                    if tall.loc[key, "method"] == "long" or tall.loc[key, "replay"] == "tall_full":
                        expected = "long"
                    if block.loc[key, "method"] == "block":
                        expected = "small" if max(len(a), len(b)) <= 8192 else "block"
                    if small.loc[key, "method"] == "special":
                        expected = "small"
                if selected != expected:
                    raise ValueError(f"Route mismatch {key}: {selected} vs {expected}")
                totals[selected] += 1
                routes[key] = selected
        print(name, totals)
    if sum(totals.values()) != 816:
        raise ValueError("Incomplete replay")
    return routes


if __name__ == "__main__":
    audit_routes()
