"""Budgeted simultaneous column reconstruction using only observed training features."""

import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from .common import ROOT, measure, record
from .inductive import reconstruction
from .rq2 import load, mask


def encode(x, q, cap=16):
    if not x.columns.equals(q.columns):
        raise ValueError("Schema mismatch")
    inputs = []
    targets = []
    owners = []
    specification = []
    n = len(x)
    for j, c in enumerate(x):
        a = x[c]
        b = q[c]
        observed = a.notna().to_numpy()
        if not observed.any():
            raise ValueError("No training observations")
        if pd.api.types.is_numeric_dtype(a):
            mean = a.mean()
            std = a.std(ddof=0) or 1.0
            v = np.concatenate([a.to_numpy(float), b.to_numpy(float)])
            z = (v - mean) / std
            target = z[:n, None]
            block = np.column_stack([np.clip(z, -6, 6), np.arcsinh(z)])
            info = (mean, std, a.min(), a.max())
        else:
            levels = a.value_counts().iloc[:cap].index
            codes = levels.get_indexer(pd.concat([a, b], ignore_index=True))
            block = (codes[:, None] == np.arange(len(levels))).astype(np.float32)
            if len(levels) == 2:
                block = block[:, 1:]
            block[codes < 0] = np.nan
            target = block[:n]
            info = levels.to_numpy()
        specification.append((info, target.shape[1]))
        targets.append(target.astype(np.float32))
        features = np.column_stack([block, np.concatenate([a.isna(), b.isna()])]).astype(np.float32)
        inputs.append(features)
        owners.extend([j] * features.shape[1])
    return (
        np.concatenate(inputs, axis=1),
        np.concatenate(targets, axis=1),
        np.asarray(owners),
        specification,
    )


def solve(x, q, device, deadline, steps=180):
    import torch
    from torch.nn import functional as F

    start = time.perf_counter()
    raw, truth, owners, spec = encode(x, q)

    def put(a):
        return torch.as_tensor(a, device=device)

    n = len(x)
    z = put(raw)
    center = z[:n].nanmean(0)
    z = (z - center).nan_to_num()
    z = z / z[:n].square().mean(0).sqrt().clamp_min(1e-5)
    y = put(truth)
    valid = y.isfinite()
    mu = y.nanmean(0)
    y = (y - mu).nan_to_num()
    scale = (y.square().sum(0) / valid.sum(0)).sqrt().clamp_min(1e-5)
    y = y / scale
    owner = put(np.repeat(np.arange(len(spec)), [k for _, k in spec]))
    # Each output drops all values, transformations and flags of its target.
    cross = (y.T @ z[:n]) / n
    allowed = owner[:, None] != put(owners)[None, :]
    k = min(48, int(allowed.sum(1).min()))
    if not k:
        raise ValueError("No predictors")
    cols = cross.abs().masked_fill(~allowed, -torch.inf).topk(k, dim=1).indices
    gram = (z[:n].T @ z[:n]) / n
    system = gram[cols[:, :, None], cols[:, None, :]] + 0.05 * torch.eye(k, device=device)
    coef = torch.linalg.solve(system, cross.gather(1, cols).unsqueeze(-1))
    coef = coef * (n / valid.sum(0).clamp_min(0.2 * n))[:, None, None]

    def ridge_predict():
        out = []
        for batch in z[n:].split(1024):
            out.append((batch[:, cols].transpose(0, 1) @ coef).squeeze(-1))
        return torch.cat(out, 1).T

    ridge = ridge_predict()
    stop = start + deadline
    count = 0
    preds = []
    torch.manual_seed(42)
    if steps and time.perf_counter() < stop:
        d = y.shape[1]

        def layer(a, b):
            w = torch.randn(d, a, b, device=device) * (2 / a) ** 0.5
            bias = torch.zeros(d, 1, b, device=device)
            return w.requires_grad_(), bias.requires_grad_()

        layers = [layer(k, 64), layer(64, 32), layer(32, 1)]
        opt = torch.optim.AdamW([v for pair in layers for v in pair], lr=0.008)

        def network(batch):
            h = batch[:, cols].transpose(0, 1).contiguous()
            for w, b in layers[:-1]:
                h = F.relu(torch.baddbmm(b, h, w))
            w, b = layers[-1]
            return torch.baddbmm(b, h, w).squeeze(-1).T

        for i in range(steps):
            if i % 10 == 0:
                if device == "cuda":
                    torch.cuda.synchronize()
                if time.perf_counter() >= stop:
                    break
            idx = torch.randint(n, (min(n, 384),), device=device)
            prediction = network(z[idx])
            loss = ((prediction - y[idx]).square() * valid[idx]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            count = i + 1
            if count in {60, 120, steps}:
                with torch.no_grad():
                    preds.append(torch.cat([network(a) for a in z[n:].split(512)]))
    estimates = {"ridge": ridge}
    if preds:
        estimates["joint"] = torch.stack(preds).mean(0)
    frames = {}
    for name, scores in estimates.items():
        result = (scores * scale + mu).cpu().numpy()
        out = q.copy()
        offset = 0
        for c, (info, width) in zip(x, spec, strict=True):
            rows = q[c].isna().to_numpy()
            p = result[rows, offset : offset + width]
            offset += width
            if isinstance(info, tuple):
                mean, std, lo, hi = info
                values = np.clip(p[:, 0] * std + mean, lo, hi)
            else:
                values = info[(p[:, 0] > 0.5).astype(int) if len(info) == 2 else p.argmax(1)]
            out.loc[rows, c] = values
        if out.isna().any().any():
            raise ValueError("Incomplete reconstruction")
        for c in q:
            ok = q[c].notna()
            np.testing.assert_array_equal(q.loc[ok, c].to_numpy(), out.loc[ok, c].to_numpy())
        frames[name] = out
    return frames, count


def case(task):
    method = os.getenv("IMPUTE_JOINT", "joint")
    if method == "neighborhood":
        from .neighborhood import solve as reconstruct
    elif method == "conditional":
        from .conditional import solve as reconstruct
    else:
        reconstruct = solve
    t = next(
        t
        for t in json.loads((ROOT / "tabarena_manifest.json").read_text())["tasks"]
        if t["task_id"] == task
    )
    a, b, _, _, sha = load(t)
    x = mask(a, a, "mcar10", 0)
    q = mask(a, b, "mcar10", 1000)

    def evaluate(run):
        import torch

        start = time.perf_counter()
        if method == "mixed_dense":
            from .mixed_dense import solve as dense

            frames, info = dense(run, x, q, os.getenv("IMPUTE_DEVICE", "cuda"), start)
        elif method == "mixed_boost":
            from .mixed_boost import solve as boosted

            frames, info = boosted(run, x, q, os.getenv("IMPUTE_DEVICE", "cuda"), start)
        elif method == "reciprocal":
            from .reciprocal import solve as reciprocal

            frames, info = reciprocal(run, x, q, os.getenv("IMPUTE_DEVICE", "cuda"), start)
        elif method == "propagate":
            from .propagate import solve as propagate

            frames, info = propagate(run, x, q, os.getenv("IMPUTE_DEVICE", "cuda"), start)
        elif method == "interaction":
            from .interaction import solve as interact

            frames, info = interact(run, x, q, os.getenv("IMPUTE_DEVICE", "cuda"), start)
        elif method == "tuned":
            from .tuned import solve as tune

            frames, info = tune(run, x, q, os.getenv("IMPUTE_DEVICE", "cuda"), start)
        elif method == "selective":
            from .selective import solve as selective

            frames, info = selective(run, x, q, os.getenv("IMPUTE_DEVICE", "cuda"), start)
        elif method in ("denoise", "association"):
            from .compact import refine
            from .denoise import binary

            if method == "association":
                from .association import binary
            from .neighborhood import small_trees

            if all(x[c].nunique() == 2 for c in x):
                frames, info = binary(x, q, os.getenv("IMPUTE_DEVICE", "cuda"))
            else:
                output, trees = small_trees(x, q, start + 20)
                elapsed = time.perf_counter() - start
                pred, n, cells = refine(
                    run,
                    x,
                    q,
                    output["trees"],
                    start + 47,
                    max_targets=128,
                    max_features=32 if method == "association" else 24,
                    max_queries=448 if method == "association" else 320,
                    max_rows=1024 if method == "association" else 768,
                )
                if pred.isna().any().any():
                    raise ValueError("Incomplete reconstruction")
                observed = q.notna().to_numpy()
                np.testing.assert_array_equal(pred.to_numpy()[observed], q.to_numpy()[observed])
                frames = {**output, "focused": pred}
                info = dict(base_seconds=elapsed, trees=trees, tfm_targets=n, tfm_queries=cells)
        elif method == "compact":
            from .compact import run_case

            frames, info = run_case(run, x, q)
        else:
            frames, count = reconstruct(x, q, os.getenv("IMPUTE_DEVICE", "cuda"), 40.0)
            info = {"steps": count}
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        return dict(
            **info,
            model_seconds=elapsed,
            variants={k: reconstruction(x, q, b, p) for k, p in frames.items()},
        )

    measure(
        dict(
            dataset=t["dataset_name"],
            shift="mcar10",
            seed=0,
            method=method,
            split=sha,
            mask=hashlib.sha256(x.isna().values.tobytes() + q.isna().values.tobytes()).hexdigest(),
        ),
        evaluate,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        case(int(sys.argv[1]))
    else:
        for task in (
            (363683,)
            if os.getenv("IMPUTE_JOINT") in ("mixed_boost", "mixed_dense")
            else (363677, 363683)
        ):
            try:
                subprocess.run(
                    [sys.executable, "-u", "-m", "experiments.imputation.joint", str(task)],
                    timeout=290,
                    check=True,
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
                record(dataset=str(task), method="joint", error=type(e).__name__)
