"""Parallel column networks on observed cell targets, mixed with Causilo."""

import numpy as np


def encode(table, cats):
    blocks, outputs = [], []
    for j, col in enumerate(table.T):
        ok = np.isfinite(col)
        y = col[ok]
        levels, codes = np.unique(y, return_inverse=True)
        discrete = j in cats or len(levels) <= 10
        if discrete:
            block = np.zeros((len(col), len(levels)))
            block[ok] = np.eye(len(levels))[codes]
            target = block.copy()
            params = levels
        else:
            mean, scale = y.mean(), y.std()
            z = (y - mean) / scale
            block = np.zeros((len(col), 6))
            block[ok, 0] = z.clip(-4, 4)
            knots = np.quantile(y, np.linspace(0, 1, 6))
            block[ok, 1:] = np.clip((y[:, None] - knots[:-1]) / np.maximum(np.diff(knots), 1e-10), 0, 1)
            target = np.zeros((len(col), 1))
            target[ok, 0] = z
            params = (mean, scale)
        block = np.column_stack([block, ok])
        blocks.append(block - block.mean(0))
        outputs.append((discrete, params, target))
    # Independent heads have disjoint parameters. Never expose the target
    # or its missingness indicator in the inputs of its own head.
    owner = np.repeat(np.arange(len(blocks)), [b.shape[1] for b in blocks])
    features = np.concatenate(blocks, axis=1)
    return features[None, :, :] * (owner[None, :] != np.arange(len(blocks))[:, None])[
        :, None, :
    ], outputs


def train(table, cats, device, steps=100, members=6):
    import torch
    from torch.nn import functional as F

    x, specs = encode(table, cats)
    d, n, width = x.shape
    k = max(s[2].shape[1] for s in specs)
    target = np.zeros((d, n, k))
    available = np.zeros((d, 1, k), dtype=bool)
    for j, (_, _, labels) in enumerate(specs):
        target[j, :, : labels.shape[1]] = labels
        available[j, :, : labels.shape[1]] = True

    def tensor(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32).repeat(members, 1, 1)

    inputs = tensor(x)
    valid = tensor(np.isfinite(table.T)[:, :, None])
    continuous = tensor(np.array([not s[0] for s in specs])[:, None, None])
    targets = tensor(target)
    invalid = tensor(~available) * -1e6
    torch.manual_seed(917)

    def layer(a, b):
        w = torch.randn(members * d, a, b, device=device) * (2 / a) ** 0.5
        bias = torch.zeros(members * d, 1, b, device=device)
        return w.requires_grad_(), bias.requires_grad_()

    layers = [layer(width, 64), layer(64, 64), layer(64, k)]
    opt = torch.optim.AdamW([p for pair in layers for p in pair], lr=0.008)

    def forward(training):
        z = inputs
        for w, b in layers[:-1]:
            z = F.dropout(F.relu(torch.baddbmm(b, z, w)), 0.25, training)
        w, b = layers[-1]
        return torch.baddbmm(b, z, w)

    predictions = []
    for step in range(steps):
        logits = forward(True)
        ce = -(targets * (logits + invalid).log_softmax(-1)).sum(-1, keepdim=True)
        mse = (logits[:, :, :1] - targets[:, :, :1]).square()
        loss = (valid * (ce + continuous * mse)).sum() / n
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step + 1 in (30, 60, steps):
            with torch.no_grad():
                logits = forward(False)
                p = torch.where(continuous.bool(), logits, (logits + invalid).softmax(-1))
                predictions.append(p.view(members, d, n, k).mean(0))
    avg = torch.stack(predictions).mean(0).cpu().numpy()
    out = {}
    for j, (disc, params, y) in enumerate(specs):
        p = avg[j, ~np.isfinite(table[:, j]), : y.shape[1]]
        if disc:
            out[j] = p
        else:
            out[j] = p[:, 0] * params[1] + params[0]
    return out
