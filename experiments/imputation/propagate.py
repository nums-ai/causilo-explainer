"""Refine uncertain binary coordinates and amortize mixed-table target batches."""

import time

import numpy as np
import pandas as pd

from .compact import refine
from .neighborhood import small_trees
from .tuned import sparse


def binary(x, q, device, stop, *, reverse=False):
    import torch

    z, w, bias, valid, y, levels = sparse(x, q, device, stop, grid=[("weak", 0.00025, 0.35)])
    n = len(x)
    edges = w.ne(0).float()
    prior = y.sum(0) / valid.sum(0)
    scale = (prior * (1 - prior)).clamp_min(0.001) ** 0.35
    torch.manual_seed(42)
    shape = (*w.shape,)
    hidden = [(0.01 * torch.randn(shape, device=device) * edges).requires_grad_() for _ in range(4)]
    value = torch.zeros_like(w, requires_grad=True)
    absent = torch.zeros_like(w, requires_grad=True)
    shift = torch.zeros_like(bias, requires_grad=True)
    opt = torch.optim.AdamW([*hidden, value, absent, shift], lr=0.006)

    def logits(v, m):
        out = v @ (w + value) + bias + shift + m @ absent
        for a, b in zip(hidden[::2], hidden[1::2], strict=True):
            out = out + 2 * (v @ a).tanh() * (v @ b).tanh()
        return out

    checkpoints = []
    missing = torch.as_tensor(q.isna().to_numpy(), device=device)
    flags = (~valid).float()
    for i in range(700):
        if i % 25 == 0:
            if device == "cuda":
                torch.cuda.synchronize()
            if time.perf_counter() >= stop:
                break
        score = logits(z[:n], flags)
        ce = torch.nn.functional.binary_cross_entropy_with_logits(score, y, reduction="none")
        loss = (ce * valid).sum() / n + 0.001 * sum(h.square().sum() for h in [*hidden, value, absent])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for param in [*hidden, value, absent]:
                param.mul_(edges)
            if i in (149, 349, 699):
                t = z[n:]
                p = logits(t, missing.float()).sigmoid()
                estimates = [p]
                for _ in range(3):
                    confidence = (2 * p - 1).abs() * missing
                    evidence = t + confidence * (p - prior) / scale
                    p = 0.4 * p + 0.6 * logits(evidence, missing.float() - confidence).sigmoid()
                if reverse:
                    # A missing bit must also help predict the row's visible bits.
                    target = (t * scale + prior).round().clamp(0, 1)
                    evidence = t + missing * (p - prior) / scale
                    with torch.enable_grad():
                        evidence = evidence.detach().requires_grad_()
                        likelihood = -torch.nn.functional.binary_cross_entropy_with_logits(
                            logits(evidence, torch.zeros_like(t)), target, reduction="none"
                        )
                        gradient = (
                            torch.autograd.grad((likelihood * (~missing)).sum(), evidence)[0] / scale
                        )
                    marginal = p.logit(eps=1e-6)
                    checkpoints.append(
                        torch.stack(
                            [
                                p,
                                (marginal + 0.25 * gradient.clamp(-8, 8)).sigmoid(),
                                (marginal + gradient.clamp(-8, 8)).sigmoid(),
                            ]
                        )
                    )
                else:
                    checkpoints.append(torch.stack([*estimates, p]))
    if not checkpoints:
        raise TimeoutError("no checkpoint")
    scores = torch.stack(checkpoints).mean(0).cpu().numpy()

    def decode(p):
        a = q.to_numpy(copy=True)
        for j, lev in enumerate(levels):
            rows = q.iloc[:, j].isna().to_numpy()
            a[rows, j] = lev.to_numpy()[(p[rows, j] > 0.4).astype(int)]
        return pd.DataFrame(a, index=q.index, columns=q.columns)

    if reverse:
        return {k: decode(v) for k, v in zip(("base", "quarter", "reverse"), scores, strict=True)}, dict(
            checkpoints=len(checkpoints), tfm_targets=0
        )
    return {"missing_flags": decode(scores[0]), "propagate": decode(scores[1])}, dict(
        checkpoints=len(checkpoints), tfm_targets=0
    )


def solve(run, x, q, device, start):
    if all(x[c].nunique() == 2 for c in x):
        frames, info = binary(x, q, device, start + 40)
    else:
        initial, trees = small_trees(x, q, start + 16, sparse_fallback="extended")
        elapsed = time.perf_counter() - start
        out, n, cells = refine(
            run,
            x,
            q,
            initial["trees"],
            start + 44,
            share=True,
            max_rows=768,
            max_targets=128,
            max_features=48,
            max_queries=800,
        )
        frames = {"extended": out}
        info = dict(trees=trees, base_seconds=elapsed, tfm_targets=n, tfm_queries=cells)
    for frame in frames.values():
        if frame.isna().to_numpy().any():
            raise ValueError("Incomplete")
        ok = q.notna().to_numpy()
        np.testing.assert_array_equal(q.to_numpy()[ok], frame.to_numpy()[ok])
    return frames, info
