"""A single masked network over continuous and categorical conditional means."""

import time

import numpy as np


def design(x, cats):
    table = x.to_numpy(float)
    if len(table) > 8192 or table.shape[1] > 64:
        raise ValueError("Denoising budget")
    blocks = []
    layout = []
    for j, col in enumerate(table.T):
        observed = np.isfinite(col)
        ref = col[observed]
        levels = np.unique(ref)
        if len(levels) == 0:
            raise ValueError("Unobserved column")
        if j in cats or len(levels) <= 10:
            if len(levels) > 64:
                raise ValueError("Vocabulary budget")
            z = (col[:, None] == levels).astype(float)
            mean = z[observed].mean(0)
            scale = np.full(len(mean), max(0.25, np.sqrt(1 - (mean**2).sum())))
        else:
            z = col[:, None]
            mean = np.array([ref.mean()])
            scale = np.array([max(ref.std(), 1e-10)])
        blocks.append(np.where(observed[:, None], (z - mean) / scale, 0))
        layout.append((levels, mean, scale))
    return np.column_stack(blocks), np.isfinite(table), layout


def estimate(run, x, cats, *, device="cuda", steps=360):
    import torch
    from torch import nn

    start = time.perf_counter()
    features, mask, layout = design(x, cats)
    n, d = features.shape
    columns = np.repeat(np.arange(len(layout)), [len(mean) for _, mean, _ in layout])
    idx = torch.as_tensor(columns, device=device)
    z = torch.as_tensor(features, dtype=torch.float32, device=device)
    visible = torch.as_tensor(mask, device=device)
    torch.manual_seed(42)
    net = nn.Sequential(
        nn.Linear(d + len(layout), 192),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(192, 192),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(192, d),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.03, fused=device == "cuda")

    def forward(values, keep):
        source = values.clamp(-4, 4) * keep[:, idx]
        return net(torch.cat((source, keep.float()), 1))

    outputs = []
    for i in range(steps):
        rows = torch.randint(n, (min(n, 384),), device=device)
        available = visible[rows]
        extra = available & (torch.rand(available.shape, device=device) < 0.20)
        target = z[rows]
        residual = forward(target, available & ~extra) - target
        loss = (residual.square() * extra[:, idx]).sum() / extra.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if i + 1 in (steps // 3, 2 * steps // 3, steps):
            with torch.no_grad():
                net.eval()
                outputs.append(forward(z, visible).cpu().numpy())
                net.train()
            if time.perf_counter() - start > 3:
                break
    run.fit += time.perf_counter() - start
    run.calls += len(outputs)
    pred = np.mean(outputs, axis=0)
    if not np.isfinite(pred).all():
        raise ValueError("Diverged denoiser")
    result = {}
    for j, (levels, mean, scale) in enumerate(layout):
        v = pred[~mask[:, j]][:, columns == j] * scale + mean
        if j in cats or len(levels) <= 10:
            p = np.maximum(v, 1e-6)
            result[j] = p / p.sum(1, keepdims=True)
        else:
            result[j] = v[:, 0].clip(levels.min(), levels.max())
    return result
