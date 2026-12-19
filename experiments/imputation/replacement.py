"""Pilot-only context ablation. Pass only missingness to the sampler."""

from .batch_policy import resample
from .gate import route
from .rq2 import loss_metrics
from .specialist import predict, signature


def compare(run, x, q, y, v, metric):
    missing = q.isna()
    repeated = signature(x.isna(), missing) is not None
    if repeated or route(x.isna(), missing) == "native":
        # Reuse matched capacity scores instead of rerunning identical arms.
        return dict(selected="reuse", variants={})
    rng_mask = missing.to_numpy(copy=True)
    z = resample(x, rng_mask, 42, True)
    native, _ = predict(run, x, q, y, metric, members=4, adapt=False)
    masked, _ = predict(run, z, q, y, metric, members=4, adapt=False)
    return dict(
        selected="replace",
        train_rate=x.isna().to_numpy().mean(),
        context_rate=z.isna().to_numpy().mean(),
        variants={
            k: loss_metrics(native * (1 - w) + masked * w, v, y, metric)
            for k, w in [("replace", 1.0), ("half", 0.5), ("light", 0.25)]
        },
    )
