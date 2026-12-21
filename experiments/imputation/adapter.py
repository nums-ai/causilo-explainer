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

    def predict(
        self,
        run,
        x,
        cats,
        members,
        *,
        query_frame=None,
        limit=None,
        seed=42,
        targets=None,
        representation=None,
    ):
        import time

        from causilo import CausiloClassifier, CausiloRegressor

        q = x if query_frame is None else query_frame
        out = q.astype({c: float for j, c in enumerate(x) if j not in cats})
        for kind, cls in [("classification", CausiloClassifier), ("regression", CausiloRegressor)]:
            # Bound the resident contexts for large inductive tables.
            width = len(x.columns) if query_frame is None else max(1, min(32, 4_000_000 // x.size))
            for first in range(0, len(x.columns), width):
                train, query, levels = {}, {}, {}
                for j, c in enumerate(x.columns[first : first + width], start=first):
                    if targets is not None and c not in targets:
                        continue
                    rows = q[c].isna()
                    if not rows.any() or ((j in cats) != (kind == "classification")):
                        continue
                    observed = x[c].notna()
                    labels = x.loc[observed, c]
                    if labels.empty:
                        raise ValueError(f"No training labels for {c}")
                    if labels.nunique() == 1:
                        out.loc[rows, c] = labels.iloc[0]
                        continue
                    if limit is not None and len(labels) > limit:
                        order = x.loc[observed].isna().sum(axis=1).sort_values(kind="stable").index
                        kept = order[:limit]
                        if j in cats:
                            kept = kept.union(labels.drop_duplicates().index, sort=False)
                        labels = labels.loc[kept]
                    if query_frame is not None and j in cats:
                        codes, levels[c] = pd.factorize(labels, sort=True)
                        labels = pd.Series(codes, index=labels.index)
                    a, b = x.loc[labels.index].drop(columns=c), q.loc[rows].drop(columns=c)
                    if representation:
                        from .features import transform

                        a, b = transform(a, b, representation)
                    train[c] = (a, labels)
                    query[c] = b
                if not train:
                    continue
                t = time.perf_counter()
                options = run.backend(kind).model_options
                options["random_state"] = seed
                options["n_estimators"] = members
                key = (kind, tuple(sorted(options.items())))
                if key not in self.models:
                    self.models[key] = cls(**options)
                estimator = self.models[key]
                estimator.fit_batched(train)
                run.fit += time.perf_counter() - t
                for c, values in estimator.predict_batched(query).items():
                    if c in levels:
                        values = levels[c].take(np.asarray(values, dtype=int))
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


class CalibratedBatch:
    """Use empirical class proportions and discrete conditional means."""

    def __init__(self):
        self.models = {}

    def predict(
        self,
        run,
        x,
        cats,
        members=4,
        peer=None,
        *,
        evidence=False,
        disjoint=False,
        geometry=False,
        basis=False,
        em=False,
        guarded=False,
        frequency=False,
        arithmetic=False,
        reliability_pool=False,
        local=False,
    ):
        import time

        from causilo import CausiloClassifier, CausiloRegressor

        table = x.to_numpy(float)
        variants = {k: table.copy() for k in ("discrete", "marginal", "shrink", "expand")}
        mixes = {"light": 0.2, "equal": 0.5, "network": 1.0}
        if guarded:
            from .companion import pool, reliability

            if peer is None:
                raise ValueError("Missing peer")
            variants = {k: table.copy() for k in ("control", "fixed", "adaptive", "geometric")}
            if reliability_pool:
                variants = {k: table.copy() for k in ("geometric", "tempered", "common", "per_class")}
        elif peer is not None:
            variants = {k: table.copy() for k in mixes}
        for cls, task in [(CausiloRegressor, "regression"), (CausiloClassifier, "classification")]:
            contexts, queries = {}, {}
            for j, c in enumerate(x):
                unseen = x[c].isna()
                y = x.loc[~unseen, c]
                if not unseen.any():
                    continue
                if y.nunique() == 1:
                    for out in variants.values():
                        out[unseen.to_numpy(), j] = y.iloc[0]
                    continue
                discrete = j in cats or y.nunique() <= 10
                if discrete != (task == "classification"):
                    continue
                z = x.drop(columns=c)
                if discrete:
                    y = pd.Series(pd.factorize(y, sort=True)[0], index=y.index)
                a, b = z.loc[~unseen], z.loc[unseen]
                if local:
                    from .local_context import augment

                    a, b = augment(a, b)
                elif arithmetic:
                    from .arithmetic import transform

                    a, b = transform(a, b, y, discrete)
                elif frequency:
                    from .frequency import transform

                    a, b = transform(a, b)
                elif em:
                    from .conditional_em import transform

                    a, b = transform(a, b)
                elif basis:
                    from .basis import transform

                    a, b = transform(a, b)
                elif geometry:
                    from .geometry import transform

                    a, b = transform(a, b)
                elif disjoint:
                    from .encoding import split_context

                    a, b, y = split_context(a, b, y, discrete, evidence)
                elif evidence:
                    from .encoding import encode

                    a, b = encode(a, b, y, discrete)
                contexts[c] = (a, y)
                queries[c] = b
            if not contexts:
                continue
            start = time.perf_counter()
            options = run.backend(task).model_options
            options["n_estimators"] = members
            if task not in self.models:
                self.models[task] = cls(**options)
            estimator = self.models[task]
            estimator.fit_batched(contexts)
            run.fit += time.perf_counter() - start
            outputs = (
                estimator.predict_proba_batched(queries)
                if task == "classification"
                else estimator.predict_batched(queries)
            )
            for c, values in outputs.items():
                j = x.columns.get_loc(c)
                missing = x[c].isna().to_numpy()
                observed = table[~missing, j]
                if task == "classification":
                    levels, counts = np.unique(observed, return_counts=True)
                    order = np.asarray(estimator.classes_batched_[c], dtype=int)
                    levels = levels[order]
                    prior = counts[order] / counts.sum()
                    factors = (prior + 1e-6) / (values.mean(axis=0) + 1e-6)
                    for name, out in variants.items():
                        p = values.astype(float)
                        if guarded:
                            if reliability_pool:
                                p = reliability(p, peer[j][:, order], prior, name)
                            elif isinstance(peer[j], dict):
                                from .codebook import override

                                p = pool(p, override(p, order, peer[j]), name)
                            else:
                                p = pool(p, peer[j][:, order], name)
                        elif peer is not None:
                            p += mixes[name] * (peer[j][:, order] - p)
                        if name == "marginal":
                            p *= np.sqrt(factors)
                        if name == "shrink":
                            p *= prior**0.2
                        if name == "expand":
                            p *= prior ** (-0.2)
                        p /= p.sum(axis=1, keepdims=True)
                        out[missing, j] = levels[p.argmax(axis=1)] if j in cats else p @ levels
                else:
                    mean = np.mean(observed)
                    spread = np.std(observed)
                    # Estimate signal strength from predicted variation on missing rows.
                    weak = np.clip(1 - np.std(values) / (spread + 1e-10), 0, 1)
                    for name, out in variants.items():
                        pred = values
                        if reliability_pool:
                            pred = reliability(values, peer[j], mean, name, spread)
                        elif guarded:
                            pred = pool(values, peer[j], name, spread)
                        elif peer is not None:
                            pred = values + mixes[name] * (peer[j] - values)
                        if name == "marginal":
                            pred = values + 0.5 * (mean - np.mean(values))
                        if name == "shrink":
                            pred = mean + (values - mean) * (1 - 0.3 * weak)
                        if name == "expand":
                            pred = mean + (values - mean) * (1 + 0.1 * weak)
                        out[missing, j] = np.clip(pred, observed.min(), observed.max())
        return variants
