"""Small CPU cross-check using pinned external packages and local read-only weights."""

import os

import numpy as np
from missbench.datasets import OPENML_DATASETS, fetch_openml_dataset
from missbench.patterns import PATTERNS, induce_missingness, pattern_seed

from . import rq1, rq2

if __name__ == "__main__":
    os.environ["IMPUTE_DEVICE"] = "cpu"
    name = "EgyptianSkulls"
    data = fetch_openml_dataset(name, OPENML_DATASETS[name]).to_numpy()
    p = PATTERNS["mcar"]
    missing, truth = induce_missingness(data, p, 0.4, pattern_seed(name, p, 0.4, 0))
    rq1.bench(name, truth, np.isnan(missing), [], "mcar", 0, ["median", "pr12", "observed"])
    rq2.main(
        ["airfoil_self_noise", "Fitness_Club"],
        [("mcar10", "mcar10")],
        [0],
        ["native", "median", "indicator"],
    )
