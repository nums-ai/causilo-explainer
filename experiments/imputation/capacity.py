"""Development-only capacity controls for the corrected pilot."""

from .hybrid import decision
from .rq2 import loss_metrics
from .specialist import predict
from .supplement import augment


def score(run, x, q, y, v, metric, method):
    choice = "native" if method.startswith("native") else decision(x.isna(), q.isna())
    members = 4 if method.endswith("4") else 8
    p, _ = predict(run, x, q, y, metric, members=members, adapt=choice == "specialist")
    if choice == "blend":
        z, u = augment(x, y, q.isna())
        second, _ = predict(run, z, q, u, metric, members=members, adapt=False)
        p = (p + second) / 2
    return dict(selected=choice, **loss_metrics(p, v, y, metric))
