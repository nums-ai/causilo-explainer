"""Learn to pool observed-pair evidence across sparse binary columns."""

import time

import numpy as np
import pandas as pd


def binary(x, q, device, seconds=36, steps=2400):
    import torch
    from torch import nn
    from torch.nn import functional as F

    start = time.perf_counter()
    torch.manual_seed(42)
    vocab = [x[c].value_counts().index for c in x]
    v = np.stack(
        [
            lev.get_indexer(pd.concat([x[c], q[c]], ignore_index=True))
            for lev, c in zip(vocab, x, strict=True)
        ],
        axis=1,
    )
    values = torch.as_tensor(v, dtype=torch.float32, device=device)
    train = values[: len(x)]
    test = values[len(x) :]
    n, d = train.shape
    k = min(48, d - 1)

    def statistics(t):
        m = (t >= 0).float()
        a = t.clamp_min(0)
        n11 = a.T @ a
        n1 = a.T @ m
        total = m.T @ m
        n0 = total - n1
        corr = (n11 * total - n1 * n1.T) / ((n1 * n0) * (n1 * n0).T).clamp_min(1.0).sqrt()
        corr.fill_diagonal_(0.0)
        prior = (a.sum(0) + 0.5) / (m.sum(0) + 1.0)

        def describe(count, yes, hit):
            p = (hit + 0.1) / (count + 0.2)
            return torch.stack(
                [
                    p,
                    1 - p,
                    (p - prior[:, None]),
                    p.logit().clamp(-12, 12) / 5,
                    (hit + 0.1) / (yes + 0.2),
                    (count - hit + 0.1) / (total - yes + 0.2),
                    count.log1p() / 8,
                    yes.log1p() / 8,
                    hit.log1p() / 8,
                    corr,
                    prior[:, None].expand_as(p),
                ],
                dim=2,
            )

        # Indices target, feature, feature value. Observed query values
        # address these statistics but cannot alter them.
        table = torch.stack([describe(n0.T, n1, n1 - n11), describe(n1.T, n1, n11)], dim=2)
        best = corr.abs().fill_diagonal_(-torch.inf).topk(k).indices
        return table[torch.arange(d, device=device)[:, None], best], best, prior

    order = torch.randperm(n, device=device)
    folds = []
    for rows in order.chunk(4):
        keep = torch.ones(n, device=device, dtype=torch.bool)
        keep[rows] = False
        folds.append((train[rows], statistics(train[keep])))
    full = statistics(train)

    def inputs(rows, targets, stats):
        table, best, prior = stats
        batch = torch.arange(len(rows), device=device)[:, None]
        predictors = best[targets]
        vals = rows[batch, predictors].long()
        z = table[targets[:, None], torch.arange(k, device=device), vals.clamp_min(0)]
        return z * (vals >= 0).unsqueeze(-1), prior[targets].logit()

    class Pool(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(11, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU())
            self.read = nn.Sequential(nn.Linear(97, 64), nn.GELU(), nn.Linear(64, 1))

        def forward(self, z, bias):
            h = self.net(z)
            features = torch.cat([h.amax(1), h.mean(1), h[:, 0], bias[:, None]], 1)
            return self.read(features).ravel() + bias

    net = Pool().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    probs = []
    missing = torch.as_tensor(q.isna().to_numpy(), device=device)
    r, j = missing.nonzero(as_tuple=True)
    for i in range(steps):
        if i % 100 == 0:
            if device == "cuda":
                torch.cuda.synchronize()
            if time.perf_counter() - start >= seconds:
                break
        part, stats = folds[i % 4]
        batch = part[torch.randint(len(part), (2048,), device=device)]
        targets = torch.randint(d, (len(batch),), device=device)
        truth = batch[torch.arange(len(batch), device=device), targets]
        logits = net(*inputs(batch, targets, stats))
        loss = F.binary_cross_entropy_with_logits(
            logits, truth.clamp_min(0), weight=(truth >= 0).float()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (i + 1) % 400 == 0 or i + 1 == steps:
            with torch.no_grad():
                probs.append(
                    torch.cat(
                        [
                            net(*inputs(test[u], v, full)).sigmoid()
                            for u, v in zip(r.split(4096), j.split(4096), strict=True)
                        ]
                    )
                )
    if not probs:
        raise TimeoutError("No trained pooling checkpoint")
    p = torch.zeros_like(test)
    p[r, j] = torch.stack(probs[-3:]).mean(0)
    result = q.to_numpy(copy=True)
    guess = p.cpu().numpy()
    for j, lev in enumerate(vocab):
        use = q.iloc[:, j].isna().to_numpy()
        result[use, j] = lev.to_numpy()[(guess[use, j] > 0.5).astype(int)]
    keep = q.notna().to_numpy()
    np.testing.assert_array_equal(result[keep], q.to_numpy()[keep])
    return {"pool": pd.DataFrame(result, index=q.index, columns=q.columns)}, dict(
        checkpoints=len(probs), tfm_targets=0
    )
