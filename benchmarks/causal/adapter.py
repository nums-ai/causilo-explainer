"""Causilo 1.5 pilot adapter. Each timed unit includes fitting a new context."""

from time import perf_counter

import numpy as np


class Regression:
    def __init__(self) -> None:
        import torch
        from causilo import CausiloRegressor

        self.cuda = torch.cuda
        self.cuda.reset_peak_memory_stats()
        self.model = CausiloRegressor(
            device="cuda", n_estimators=1, random_state=42, model_version="1.5"
        )
        self.calls = []

    def infer(self, tables: list, quantiles: bool, batch: bool) -> list:
        options = dict(output_type="quantiles", quantiles=[0.05, 0.5, 0.95]) if quantiles else {}
        start, end = (self.cuda.Event(enable_timing=True) for _ in range(2))
        self.cuda.synchronize()
        t = perf_counter()
        start.record()
        record = dict(
            n=len(tables[0][0]), tables=len(tables), quantiles=quantiles, batch=batch, failed=True
        )
        try:
            if batch:
                self.model.fit_batched({str(i): (x[:, None], y) for i, (x, y, _) in enumerate(tables)})
                values = self.model.predict_batched(
                    {str(i): dict(X=q[:, None], **options) for i, (_, _, q) in enumerate(tables)}
                )
                results = [values[str(i)] for i in range(len(tables))]
            else:
                results = [
                    self.model.fit(x[:, None], y).predict(q[:, None], **options) for x, y, q in tables
                ]
            if not all(np.isfinite(v).all() for v in results):
                raise ValueError("Nonfinite predictions")
            record["failed"] = False
            return results
        finally:
            end.record()
            self.cuda.synchronize()
            record.update(
                seconds=perf_counter() - t,
                cuda_elapsed_ms=start.elapsed_time(end),
                predict_calls=1 if batch else len(tables),
                peak_bytes=self.cuda.max_memory_allocated(),
            )
            self.calls.append(record)

    def __call__(
        self, x: np.ndarray, y: np.ndarray, q: np.ndarray, quantiles: bool = False
    ) -> np.ndarray:
        result = self.infer([(x, y, q)], quantiles, False)[0]
        state = self.model._engine.require_state()
        self.actual_members = len(state.dataset.ensemble.feature_signs)
        if self.actual_members != 1:
            raise RuntimeError("Unexpected Causilo ensemble")
        return result


class Reference:
    """Loscar's TabPFN-3 default regressor for internal non-commercial research."""

    def __init__(self, scratch: str, members: int = 8) -> None:
        import hashlib
        import shutil
        from pathlib import Path
        from urllib.request import urlopen

        from tabpfn import TabPFNRegressor

        name = "tabpfn-v3-regressor-v3_default.ckpt"
        revision = "24a16a89d245878b846555110985634aa2e656d7"
        path = Path(scratch) / name
        with (
            urlopen(
                f"https://huggingface.co/Prior-Labs/tabpfn_3/resolve/{revision}/{name}", timeout=180
            ) as response,
            path.open("xb") as stream,
        ):
            shutil.copyfileobj(response, stream)
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != "311ce18d97e9533d8585eaadafe040fbdd8070533209ed8696641dadc97a7301"
        ):
            raise ValueError("Unexpected upstream checkpoint")
        self.model = TabPFNRegressor(
            model_path=path, random_state=42, device="cuda", n_estimators=members
        )

    def __call__(
        self, x: np.ndarray, y: np.ndarray, q: np.ndarray, quantiles: bool = True
    ) -> np.ndarray:
        self.model.fit(x[:, None], y)
        self.actual_members = len(self.model.ensemble_configs_)
        if (
            self.model.n_estimators_ != self.actual_members
            or self.actual_members != self.model.n_estimators
        ):
            raise RuntimeError("Unexpected reference ensemble")
        return np.column_stack(
            self.model.predict(q[:, None], output_type="quantiles", quantiles=[0.05, 0.5, 0.95])
        )
