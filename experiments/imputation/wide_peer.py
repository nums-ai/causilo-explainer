"""Two-call classification on wide tables with supervised local evidence."""

import hashlib
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from .common import ROOT, measure, record
from .rq2 import load, loss_metrics, mask
from .specialist import predict


def sparse_kernel(x, q, y, device="cuda"):
    import torch
    from sklearn.linear_model import LogisticRegression

    n = len(x)
    if n > 8192 or len(q) > 8192 or x.shape[1] > 4096:
        raise ValueError("Kernel budget")
    # Minority bits from observed training entries only. Unseen values stay missing.
    bits = []
    for c in x:
        levels = x[c].value_counts().index
        if len(levels) > 2:
            raise ValueError("Non-binary input")
        v = levels.get_indexer(pd.concat([x[c], q[c]], ignore_index=True))
        bits.append(np.where(v < 0, np.nan, v))
    data = torch.as_tensor(np.column_stack(bits), device=device, dtype=torch.float32)
    valid = data.isfinite().float()
    active = data.nan_to_num()
    rows = active[:n]
    inter = active @ rows.T
    union = valid @ rows.T + active @ valid[:n].T - inter
    sim = inter / union.clamp_min(1)
    overlap = valid @ valid[:n].T
    sim *= overlap / (overlap + 32)
    # Use leave-one-out neighbors for the logistic calibration fit.
    sim[:n].fill_diagonal_(-1)
    scores, idx = sim.topk(min(n - 1, 64), dim=1)
    levels, labels = np.unique(y, return_inverse=True)
    encoded = torch.as_tensor(np.eye(len(levels))[labels], device=device, dtype=torch.float32)
    votes = encoded[idx]
    features = [active.sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)]
    for count in (1, 4, 16, 64):
        s = scores[:, :count]
        z = votes[:, :count]
        features.extend([s.mean(1, keepdim=True), z.mean(1), (s[:, :, None] * z).mean(1)])
    z = torch.cat(features, dim=1).cpu().numpy()
    model = LogisticRegression(C=4.0, max_iter=300).fit(z[:n], labels)
    p = model.predict_proba(z[n:]).astype(float)
    return p / p.sum(1, keepdims=True)


def mixed(x, q, y):
    from xgboost import XGBClassifier

    if x.shape[1] > 512 or len(x) > 50000:
        raise ValueError("Tree budget")
    features = []
    for c in x:
        s = pd.concat([x[c], q[c]], ignore_index=True)
        if pd.api.types.is_numeric_dtype(x[c]):
            features.append(s.to_numpy(float))
        else:
            counts = x[c].value_counts()
            codes = counts.index.get_indexer(s)
            features.append(np.where(codes >= 0, codes, np.nan))
            if len(counts) > 10:
                features.append(np.log1p(s.map(counts).to_numpy(float)))
    data = np.column_stack(features).astype(np.float32)
    _, labels = np.unique(y, return_inverse=True)
    model = XGBClassifier(
        n_estimators=128,
        max_depth=5,
        learning_rate=0.075,
        min_child_weight=4,
        subsample=0.9,
        colsample_bytree=0.7,
        reg_lambda=4,
        max_bin=128,
        tree_method="hist",
        random_state=42,
        n_jobs=4,
    )
    model.fit(data[: len(x)], labels)
    p = model.predict_proba(data[len(x) :]).astype(float)
    return p / p.sum(1, keepdims=True)


def fuse(base, peer, w):
    if base.shape != peer.shape or not np.isfinite(peer).all() or (peer < 0).any():
        raise ValueError("Invalid peer")
    # Preserve very confident predictions. Report unconstrained arms separately.
    return np.where(base.max(1, keepdims=True) > 0.999, base, base + w * (peer - base))


def case(t, screen=False, *, seed=0, extend=False):
    a, b, y, v, sha = load(t)
    metric = t["official_metric"]
    cache = {}
    start = time.monotonic()
    for left, right in [
        ("mcar10", "mcar10"),
        ("mcar30", "mcar30"),
        ("mar30", "mar30"),
        ("mcar10", "mcar50"),
    ]:
        x = mask(a, a, left, seed)
        q = mask(a, b, right, 1000 + seed)
        meta = dict(
            dataset=t["dataset_name"],
            shift=left + "-" + right,
            seed=seed,
            method="screen_extension" if extend else "screen_wide" if screen else "wide_peer",
            split=sha,
            mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
        )
        if extend:
            from .screen_extension import eligible

            if not eligible(x, q, y, metric):
                record(**meta, error="ineligible")
                continue
        if time.monotonic() - start > 220:
            record(**meta, error="budget")
            continue

        def evaluate(run):
            run.cache = cache
            base = predict(run, x, q, y, metric, adapt=False)[0]
            t0 = time.perf_counter()
            kernel = False
            if screen:
                from .screen_wide import peer as reduced

                peer = reduced(run, x, q, y, metric)
            else:
                kernel = x.nunique().max() <= 2
                peer = (sparse_kernel if kernel else mixed)(x, q, y)
            elapsed = time.perf_counter() - t0
            preds = {
                "native": base,
                "peer": peer,
                "light": fuse(base, peer, 0.25),
                "equal": fuse(base, peer, 0.5),
                "full": fuse(base, peer, 1.0),
            }
            return dict(
                kernel=bool(kernel),
                extra_seconds=elapsed,
                protected=int((base.max(1) > 0.999).sum()),
                peer_calls=1,
                variants={k: loss_metrics(p, v, y, metric) for k, p in preds.items()},
            )

        measure(meta, evaluate, repeats=int(not extend and left == right == "mcar10"))


def main(screen=False):
    tasks = [
        t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["task_id"] in (363677, 363683)
    ]
    if len(sys.argv) > 1:
        case(tasks[int(sys.argv[1])], screen)
    else:
        for i, t in enumerate(tasks):
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.imputation.screen_wide"
                        if screen
                        else "experiments.imputation.wide_peer",
                        str(i),
                    ],
                    timeout=290,
                    check=True,
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
                record(dataset=t["dataset_name"], error=type(e).__name__)


if __name__ == "__main__":
    main()
