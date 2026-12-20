"""Train one shared binary denoiser using only additional hidden observations."""

import time

import numpy as np
import pandas as pd


def hide(values, selected):
    valid = values.isfinite()
    hidden = valid & selected
    keep = valid & ~hidden
    return values.nan_to_num() * keep, keep, hidden


def binary(x, q, device, seconds=38, steps=1200):
    import torch
    from torch import nn
    from torch.nn import functional as F

    start = time.perf_counter()
    if not x.columns.equals(q.columns):
        raise ValueError("Schema mismatch")
    levels = [x[c].value_counts().index for c in x]
    if any(len(lev) != 2 for lev in levels):
        raise ValueError("Expected binary training levels")
    v = np.stack(
        [
            lev.get_indexer(pd.concat([x[c], q[c]], ignore_index=True))
            for c, lev in zip(x, levels, strict=True)
        ],
        axis=1,
    ).astype(np.float32)
    v[v < 0] = np.nan
    z = torch.as_tensor(v, device=device)
    train = z[: len(x)]
    test = z[len(x) :]
    n, d = train.shape
    torch.manual_seed(42)
    predictions = []
    total = 0
    # Fixed normalization learned on the original observed training entries.
    mean = train.nanmean(0)
    scale = (mean * (1 - mean)).sqrt().clamp_min(0.1)

    def features(vals, flags):
        return torch.cat([(vals - mean * flags) / scale, flags.float() - 0.8], dim=-1)

    inputs = features(test.nan_to_num(), test.isfinite())
    for repeat in range(3):
        if time.perf_counter() - start >= seconds:
            break
        net = nn.Sequential(
            nn.Linear(2 * d, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Linear(1024, d),
        ).to(device)
        net[-1].bias.data.copy_(mean.logit())
        opt = torch.optim.AdamW(net.parameters(), lr=0.002)
        lr = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=0.003, steps_per_epoch=steps, epochs=1, pct_start=0.08
        )
        for i in range(steps):
            if i % 25 == 0:
                if device == "cuda":
                    torch.cuda.synchronize()
                if time.perf_counter() - start >= seconds:
                    break
            rows = train[torch.randint(n, (256,), device=device)]
            vals, flags, hid = hide(
                rows, torch.rand_like(rows) < (0.08 + 0.24 * torch.rand((len(rows), 1), device=device))
            )
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = net(features(vals, flags))
            loss = F.binary_cross_entropy_with_logits(
                logits.float(), rows.nan_to_num(), reduction="none"
            )
            loss = (loss * hid / scale).sum() / hid.sum().clamp_min(1)
            loss.backward()
            opt.step()
            lr.step()
            total += 1
            if i + 1 in (steps // 2, steps):
                net.eval()
                with torch.no_grad():
                    predictions.append(net(inputs).sigmoid())
                net.train()
    if not predictions:
        raise TimeoutError("No complete checkpoint")
    p = torch.stack(predictions).mean(0).cpu().numpy()
    result = q.to_numpy(copy=True)
    for j, lev in enumerate(levels):
        missing = q.iloc[:, j].isna().to_numpy()
        result[missing, j] = lev.to_numpy()[(p[missing, j] >= 0.5).astype(int)]
    keep = q.notna().to_numpy()
    np.testing.assert_array_equal(result[keep], q.to_numpy()[keep])
    frame = pd.DataFrame(result, index=q.index, columns=q.columns)
    if frame.isna().any().any():
        raise ValueError("Incomplete reconstruction")
    return {"denoise": frame}, dict(steps=total, checkpoints=len(predictions), tfm_targets=0)
