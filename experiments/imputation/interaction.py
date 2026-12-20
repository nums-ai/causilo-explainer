"""Check a diagonal-free interaction term on top of simultaneous logistic fits."""

import time

import numpy as np
import pandas as pd

from .compact import refine
from .neighborhood import small_trees
from .tuned import categories, sparse


def binary(x, q, device, stop, *, exclude=None):
    import torch

    z, w, bias, valid, y, levels = sparse(
        x, q, device, stop, exclude=exclude, grid=[("weak", 0.00025, 0.35)]
    )
    n = len(x)
    initial = z @ w + bias

    def decode(p):
        scores = p.cpu().numpy()
        result = q.to_numpy(copy=True)
        for j, lev in enumerate(levels):
            use = q.iloc[:, j].isna().to_numpy()
            result[use, j] = lev.to_numpy()[(scores[use, j] > 0.5).astype(int)]
        return pd.DataFrame(result, index=q.index, columns=q.columns)

    # Only train features retained by a column's sparse first stage.
    eligible = w.ne(0).float()
    torch.manual_seed(42)
    h1 = (0.01 * torch.randn_like(w) * eligible).requires_grad_()
    h2 = (0.01 * torch.randn_like(w) * eligible).requires_grad_()
    adjust = torch.zeros_like(w, requires_grad=True)
    shift = torch.zeros_like(bias, requires_grad=True)
    opt = torch.optim.AdamW([h1, h2, adjust, shift], lr=0.006)
    parts = []
    for i in range(800):
        if i % 50 == 0:
            if device == "cuda":
                torch.cuda.synchronize()
            if time.perf_counter() >= stop:
                break
        u = z[:n]
        logits = initial[:n] + shift + u @ adjust + 3 * (u @ h1).tanh() * (u @ h2).tanh()
        ce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
        cost = (ce * valid).sum() / n + 0.001 * (h1.square() + h2.square() + adjust.square()).sum()
        opt.zero_grad(set_to_none=True)
        cost.backward()
        opt.step()
        with torch.no_grad():
            for head in (h1, h2, adjust):
                head.mul_(eligible)
            if i in (199, 399, 799):
                t = z[n:]
                parts.append(
                    (initial[n:] + shift + t @ adjust + 3 * (t @ h1).tanh() * (t @ h2).tanh()).sigmoid()
                )
    if not parts:
        raise TimeoutError("No interaction fit")
    p = torch.stack(parts).mean(0)
    return {
        "interaction": decode(p),
        "conservative": decode((p + initial[n:].sigmoid()) * 0.5),
        "rare": decode(p + 0.10),
    }, dict(tfm_targets=0, checkpoints=len(parts))


def solve(run, x, q, device, start):
    if all(x[c].nunique() == 2 for c in x):
        frames, info = binary(x, q, device, start + 36)
    else:
        initial, count = small_trees(x, q, start + 14, sparse_fallback="median")
        base = initial["trees"]
        elapsed = time.perf_counter() - start
        out, n, cells = refine(
            run, x, q, base, start + 45, share=True, max_targets=128, max_features=44, max_queries=416
        )
        category, ncat = categories(run, x, q, out, start + 50, adjust=True)
        frames = {"rebalanced": category}
        info = dict(
            trees=count, tfm_targets=n, class_targets=ncat, tfm_queries=cells, base_seconds=elapsed
        )
    for frame in frames.values():
        if frame.isna().any().any():
            raise ValueError("Incomplete reconstruction")
        keep = q.notna().to_numpy()
        np.testing.assert_array_equal(frame.to_numpy()[keep], q.to_numpy()[keep])
    return frames, info
