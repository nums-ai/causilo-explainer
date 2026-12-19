"""Sequential experimental adapter. Each fit invalidates the previous callable."""

import numpy as np
import pandas as pd


class Sequential:
    def __init__(self, backend, cache, draw=None):
        self.task = backend.task
        self.options = backend.model_options
        self.cache = cache
        self.draw = draw

    def prepare(self, x, y):
        from causilo import CausiloClassifier, CausiloRegressor

        classification = self.task == "classification"
        cls = CausiloClassifier if classification else CausiloRegressor
        key = (self.task, tuple(sorted(self.options.items())))
        if key not in self.cache:
            self.cache[key] = cls(**self.options)
        model = self.cache[key]
        model.fit(x, y)

        def predict(q):
            if self.draw is None:
                values = model.predict(q)
            elif classification:
                probs = model.predict_proba(q)
                u = self.draw.random((len(q), 1))
                values = model.classes_[
                    np.minimum((probs.cumsum(axis=1) < u).sum(axis=1), probs.shape[1] - 1)
                ]
            else:
                levels = (np.arange(19) + 1) / 20
                quantiles = model.predict(q, output_type="quantiles", quantiles=levels.tolist())
                values = quantiles[np.arange(len(q)), self.draw.integers(19, size=len(q))]
            return pd.Series(values, index=q.index)

        return predict


class ColumnBatch:
    """Use one fitted batch per task. Refit all contexts between tables."""

    def __init__(self):
        self.models = {}

    def predict(self, run, x, cats, members):
        import time

        from causilo import CausiloClassifier, CausiloRegressor

        out = x.astype({c: float for j, c in enumerate(x) if j not in cats})
        for kind, cls in [("classification", CausiloClassifier), ("regression", CausiloRegressor)]:
            train, query = {}, {}
            for j, c in enumerate(x):
                rows = x[c].isna()
                if not rows.any() or ((j in cats) != (kind == "classification")):
                    continue
                labels = x.loc[~rows, c]
                if labels.nunique() == 1:
                    out.loc[rows, c] = labels.iloc[0]
                    continue
                z = x.drop(columns=c)
                train[c] = (z.loc[~rows], labels)
                query[c] = z.loc[rows]
            if not train:
                continue
            t = time.perf_counter()
            options = run.backend(kind).model_options
            options["n_estimators"] = members
            key = (kind, tuple(sorted(options.items())))
            if key not in self.models:
                self.models[key] = cls(**options)
            estimator = self.models[key]
            estimator.fit_batched(train)
            run.fit += time.perf_counter() - t
            for c, values in estimator.predict_batched(query).items():
                out.loc[query[c].index, c] = values
        return out


class Downstream:
    """Refit synchronously on each fold, sharing only estimator construction."""

    def __init__(self, backend, cache):
        from causilo import CausiloClassifier, CausiloRegressor

        cls = CausiloClassifier if backend.task == "classification" else CausiloRegressor
        key = ("downstream", backend.task, tuple(sorted(backend.model_options.items())))
        if key not in cache:
            cache[key] = cls(**backend.model_options)
        self.model = cache[key]

    def fit(self, x, y):
        self.model.fit(x, y)
        return self

    def __call__(self, q):
        return pd.Series(self.model.predict(q), index=q.index)

    def predict_proba(self, q):
        return pd.DataFrame(self.model.predict_proba(q), index=q.index, columns=self.model.classes_)
