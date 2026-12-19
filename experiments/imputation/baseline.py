"""Replay the median/mode baseline without reserving an accelerator."""

import sys
from pathlib import Path

import numpy as np
from tabsil_train.benchmarks.unsupervised import impute

from . import rq1
from .common import Run, record


def cpu(meta, fn):
    record(**meta, device="cpu", **fn(Run()))


def main(root):
    rq1.api = impute
    rq1.measure = cpu
    for name in impute.TABLES:
        data, cats, _ = impute.load(name)
        for seed in range(3):
            for rate in [10, 30, 50]:
                truth, mask = impute.make_split(name, data, rate / 100, seed)
                rq1.bench(name, truth, mask, cats, "openml" + str(rate), seed, ["median"])
    for path in sorted(root.glob("*.npz")):
        name, key = path.stem.rsplit("-", 1)
        with np.load(path) as data:
            rq1.bench(name, data["truth"], data["mask"], [], key, 0, ["median"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
