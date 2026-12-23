"""Small analytic functions used to test the explanation mathematics without weights."""

import pandas as pd

from causilo_explainer._prediction import PredictionRun
from causilo_explainer.explainer import _scorer


class ContextMean:
    task = "regression"

    def prepare(self, features, labels):
        return lambda rows: pd.Series(labels.mean(), index=rows.index)


class Fit:
    """Create a run from a known score function, with optional class labels."""

    def __init__(self, function):
        self.function = function

    def _prepare(self, features, labels):
        predict = self.function.prepare(features, labels)
        if self.function.task == "regression":
            return predict

        class Classifier:
            classes_ = labels.unique()

            def predict_proba(self, rows):
                return predict.predict_proba(rows).reindex(columns=self.classes_).to_numpy()

        return _scorer(Classifier(), pd.Index(labels.unique(), name="class"))

    def fit(self, features, labels):
        self.context = (features.copy(), labels.copy())
        self.score = self._prepare(*self.context)
        return self

    def run(self, queries):
        rows = queries.reindex(columns=self.context[0].columns).copy()
        scores = self.score(rows)
        if isinstance(scores, pd.DataFrame):
            return PredictionRun(
                rows, scores.idxmax(axis=1), self.score, scores, self.context, self._prepare
            )
        return PredictionRun(rows, scores, self.score, context=self.context, refit=self._prepare)
