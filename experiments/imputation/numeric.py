"""Generate or replay numeric conditions in isolated comparator processes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .adapter import ColumnBatch
from .budget import complete
from .common import ROOT, measure, record
from .metrics import columnwise_nrmse
from .numeric_comparators import NumericComparator
from .rq1 import bench


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode", choices=["budget", "generate", "optimized", "causilo", "tabimpute", "matrixformer_plus"]
    )
    p.add_argument("scratch", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--ablate", action="store_true")
    p.add_argument("--paired", action="store_true")
    p.add_argument("--skip-pilot", action="store_true")
    args = p.parse_args()
    manifest = json.loads((ROOT / "missbench_manifest.json").read_text())
    names = manifest["datasets"][: 42 if args.full else 8]
    keys = [
        p["key"]
        for p in manifest["patterns"]
        if args.full or p["key"] in ("mcar", "col_mar", "self_mnar", "block_mnar")
    ]
    if args.mode == "generate":
        from missbench.datasets import OPENML_DATASETS, fetch_openml_dataset
        from missbench.patterns import PATTERNS, induce_missingness, pattern_seed

        args.scratch.mkdir(exist_ok=True, parents=True)
    elif args.mode in ("optimized", "budget"):
        model = ColumnBatch()
        weights = {}
    elif args.mode != "causilo":
        from huggingface_hub import snapshot_download

        root = Path(
            snapshot_download(
                "Tabimpute/TabImpute",
                revision="53c062ee6f9376bf8f346fb3cf0d2231392f8872",
                allow_patterns=[
                    "tabimpute_001.ckpt",
                    "matrixformer/*/config.json",
                    "matrixformer/*/best_validation_checkpoint.pth",
                ],
            )
        )
        model = NumericComparator(
            args.mode,
            source=args.source,
            checkpoint=root / "tabimpute_001.ckpt" if args.mode == "tabimpute" else root,
            device="cuda",
        )
    for entry in names:
        name = entry["name"]
        if args.mode == "generate":
            try:
                info = OPENML_DATASETS[name]
                assert info.did == entry["openml_id"]
                data = fetch_openml_dataset(name, info).to_numpy()
            except Exception as e:
                record(dataset=name, error=str(e)[:200])
                continue
        for key in keys:
            path = args.scratch / f"{name}-{key}.npz"
            try:
                if args.mode == "generate":
                    pattern = PATTERNS[key]
                    missing, truth = induce_missingness(
                        data, pattern, 0.4, pattern_seed(name, pattern, 0.4, 0)
                    )
                    np.savez(path, truth=truth, mask=np.isnan(missing))
                    continue
                with np.load(path) as pair:
                    truth, mask = pair["truth"], pair["mask"]
                if args.mode in ("optimized", "budget"):
                    frame = pd.DataFrame(
                        np.where(mask, np.nan, truth).astype(float),
                        columns=[f"x{i}" for i in range(truth.shape[1])],
                    )
                    pilot = entry in manifest["datasets"][:8] and key in (
                        "mcar",
                        "col_mar",
                        "self_mnar",
                        "block_mnar",
                    )
                    if args.skip_pilot and pilot:
                        continue
                    budget = args.mode == "budget"
                    methods = ("budget",) if budget else ("chained_cached", "batch1", "batch8")
                    if args.paired:
                        methods = ("chained_cached", "budget")
                        if keys.index(key) % 2:
                            methods = methods[::-1]
                    for method in methods:

                        def predict(run):
                            run.cache = weights
                            if method == "budget":
                                pred, targets, robust = complete(run, model, frame)
                                np.testing.assert_array_equal(pred[~mask], truth[~mask])
                                return dict(
                                    targets=targets, robust=robust, **columnwise_nrmse(truth, pred, mask)
                                )
                            if method == "chained_cached":
                                pred = run.complete(frame, None, "reuse")[0]
                            else:
                                pred = model.predict(run, frame, [], int(method[-1]))
                            pred = pred.to_numpy(float)
                            np.testing.assert_array_equal(pred[~mask], truth[~mask])
                            return columnwise_nrmse(truth, pred, mask)

                        measure(
                            dict(
                                dataset=name,
                                shift=key,
                                method=method,
                                seed=0,
                                mask=hashlib.sha256(mask.tobytes()).hexdigest(),
                                table=hashlib.sha256(truth.tobytes()).hexdigest(),
                            ),
                            predict,
                            repeats=(20 if pilot else 0) if budget else None,
                        )
                    continue
                if args.mode == "causilo":
                    bench(
                        name,
                        truth,
                        mask,
                        [],
                        key,
                        0,
                        ["pr12", "observed", "context", "refine", "reuse"]
                        if args.ablate
                        else ["median", "pr12", "observed"],
                    )
                    continue

                def score(run):
                    frame = pd.DataFrame(np.where(mask, np.nan, truth))
                    pred = model.fit_transform(frame).to_numpy()
                    np.testing.assert_array_equal(pred[~mask], truth[~mask])
                    return columnwise_nrmse(truth, pred, mask)

                measure(
                    dict(
                        dataset=name,
                        shift=key,
                        method=args.mode,
                        seed=0,
                        mask=hashlib.sha256(mask.tobytes()).hexdigest(),
                        table=hashlib.sha256(truth.tobytes()).hexdigest(),
                    ),
                    score,
                )
            except Exception as e:
                record(dataset=name, shift=key, error=str(e)[:200])
    if args.mode in ("tabimpute", "matrixformer_plus"):
        print(model.validate_provenance())


if __name__ == "__main__":
    main()
