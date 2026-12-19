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
        labels, domain = pd.factorize(y) if classification else (y, None)
        model.fit(x, labels)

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
            if classification:
                values = domain.take(np.asarray(values, dtype=int))
            return pd.Series(values, index=q.index)

        return predict
