"""Public entry point for Causilo classification and regression."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from copy import deepcopy
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ._prediction import Predict, PredictionRun, Usage, numeric_scores
from .analysis import PredictionAnalysis, analyze
from .shapley import FeatureShapley

if TYPE_CHECKING:
    from causilo import CausiloClassifier, CausiloRegressor


class Explainer:
    """Analyze a fitted Causilo model without changing it.

    Use context=(X_train, y_train) to supply the original DataFrame and
    targets for background values, inferred grids and training-row effects.
    For a counted fit, also pass the original sample_count vector. Keep the
    fitted model and its parameters unchanged for the life of the session.

    The older Explainer(model, X_train, y_train) form fits a separate
    estimator even when the supplied model is already fitted.
    """

    def __init__(
        self,
        model: CausiloClassifier | CausiloRegressor,
        X_train: pd.DataFrame | None = None,
        y_train: pd.Series | np.ndarray | None = None,
        *,
        context: tuple[pd.DataFrame, pd.Series | np.ndarray] | None = None,
        sample_count: pd.Series | np.ndarray | None = None,
    ) -> None:
        from causilo import CausiloClassifier, CausiloRegressor

        if not isinstance(model, (CausiloClassifier, CausiloRegressor)):
            raise TypeError("Expected a CausiloClassifier or CausiloRegressor.")
        if (X_train is None) != (y_train is None):
            raise ValueError("Supply both X_train and y_train, or a fitted Causilo model alone.")
        if context is not None and X_train is not None:
            raise ValueError("Use either context or positional training data.")
        if sample_count is not None and context is None:
            raise ValueError("Supply context=(X_train, y_train) with sample_count.")

        self._classification = isinstance(model, CausiloClassifier)
        self._context: tuple[pd.DataFrame, pd.Series] | None = None
        self._refit_model: CausiloClassifier | CausiloRegressor | None = None
        self._counts: pd.Series | None = None
        self._model = model
        if X_train is None:
            if not hasattr(model, "n_features_in_"):
                raise ValueError("Supply a fitted Causilo model or pass X_train and y_train.")
            if context is not None:
                if not isinstance(context, tuple) or len(context) != 2:
                    raise ValueError("Supply context=(X_train, y_train).")
                features = _table(context[0], "X_train")
                _validate_schema(model, features)
                if sample_count is not None:
                    self._counts = _active_counts(sample_count, features.index)
                labels = _labels(context[1], features.index, self._counts)
                if self._counts is not None:
                    features = features.iloc[self._counts.index]
                    features.index = self._counts.index
                if self._classification and set(labels) != set(model.classes_):
                    raise ValueError("Context labels must match the fitted classes.")
                self._context = (features, labels)
        else:
            features = _table(X_train, "X_train")
            labels = _labels(y_train, features.index)
            if self._classification and labels.nunique() < 2:
                raise ValueError("Causilo classification needs at least two classes.")
            self._context = (features, labels)

        self._columns = getattr(model, "feature_names_in_", None)
        if self._context is not None:
            features, labels = self._context
            if model.max_context is not None and model.max_context < len(features):
                raise ValueError(
                    "Context analysis needs a shared table within max_context. "
                    "Use Explainer(fitted_model) alone for sampled fits."
                )
            self._columns = features.columns
            self._parameters = deepcopy(model.get_params(deep=False))
            if X_train is not None:
                self._model = type(model)(**deepcopy(self._parameters)).fit(features, labels)

        self._classes = (
            pd.Index(self._model.classes_, name="class", tupleize_cols=False)
            if self._classification
            else None
        )
        self._predict = _scorer(self._model, self._classes)

    def _refit(self, features: pd.DataFrame, labels: pd.Series, usage: Usage) -> Predict:
        # Reuse weights for consecutive subsets, never replacing the full fit.
        start = perf_counter()
        if self._refit_model is None:
            self._refit_model = type(self._model)(**deepcopy(self._parameters))
        options = (
            {} if self._counts is None else {"sample_count": self._counts.loc[features.index].to_numpy()}
        )
        model = self._refit_model.fit(features, labels, **options)
        usage.subset_fits += 1
        usage.model_seconds += perf_counter() - start
        classes = pd.Index(model.classes_, tupleize_cols=False) if self._classification else None
        return usage.measure(_scorer(model, classes))

    def analyze(
        self,
        X: pd.DataFrame,
        *,
        class_label: Hashable | None = None,
        query_position: int | None = None,
        shapley: FeatureShapley | None = None,
        feature_labels: Mapping[Hashable, str] | None = None,
    ) -> PredictionAnalysis:
        """Predict once and explore questions on demand.

        Parameters
        ----------
        X
            Nonempty query table with the training columns.
        class_label
            Probability to explain. A single query defaults to its predicted
            class. Choose a shared label for multiple classification rows.
        query_position
            Optional zero-based row to focus on within X.
        shapley
            Optional masker and estimator settings for feature effects.
        feature_labels
            Optional display names keyed by column.

        Returns
        -------
        PredictionAnalysis
            A session with the original scores and a cache for your analyses.
        """
        queries = _table(X, "X")
        if self._columns is not None:
            if set(queries.columns) != set(self._columns):
                raise ValueError("X must contain the same feature columns as X_train.")
            queries = queries.reindex(columns=self._columns)
        elif queries.shape[1] != self._model.n_features_in_:
            raise ValueError("X must have the same number of features as the fitted model.")
        if self._classes is None:
            if class_label is not None:
                raise ValueError("class_label is only available for classification.")
        elif class_label is not None and class_label not in self._classes:
            raise ValueError(
                f"Unknown class label {class_label!r}. Choose from {self._classes.tolist()}."
            )

        usage = Usage()
        predict = usage.measure(self._predict)
        scores = predict(queries)
        if isinstance(scores, pd.DataFrame):
            probabilities = scores
            predictions = scores.idxmax(axis=1).rename("prediction")
        else:
            probabilities = None
            predictions = scores
        run = PredictionRun(
            queries,
            predictions,
            predict,
            probabilities,
            self._context,
            (lambda x, y: self._refit(x, y, usage)) if self._context is not None else None,
            usage=usage,
            active_positions=tuple(self._counts.index) if self._counts is not None else None,
        )
        return analyze(
            run,
            query_position=query_position,
            class_label=class_label,
            explainer=shapley,
            feature_labels=feature_labels,
        )

    explain = analyze


def _validate_schema(model, features: pd.DataFrame) -> None:
    names = getattr(model, "feature_names_in_", None)
    if features.shape[1] != model.n_features_in_ or (
        names is not None and not features.columns.equals(pd.Index(names))
    ):
        raise ValueError("Context columns must match the fitted features in order.")


def _active_counts(values, index: pd.Index) -> pd.Series:
    if isinstance(values, pd.Series) and not values.index.equals(index):
        raise ValueError("sample_count must have the same index as X_train.")
    counts = np.asarray(values)
    if (
        counts.shape != (len(index),)
        or counts.dtype.kind not in "iuf"
        or not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts != np.floor(counts)).any()
        or not 0 < sum(map(int, counts)) <= 2**53
    ):
        raise ValueError("Supply valid nonnegative integer sample_count values from fit.")
    result = pd.Series(counts, copy=True)
    return result[result > 0]


def _table(frame, name):
    if not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique:
        raise ValueError(f"{name} must be a nonempty pandas DataFrame with unique feature names.")
    return frame.copy()


def _labels(y, index, counts=None):
    if isinstance(y, pd.Series):
        if not y.index.equals(index):
            raise ValueError("y_train must have the same index as X_train.")
        labels = y.copy()
    else:
        if np.ndim(y) != 1 or len(y) != len(index):
            raise ValueError("Supply one y_train value per training row.")
        labels = pd.Series(y, index=index, copy=True)
    if counts is not None:
        labels = labels.iloc[counts.index]
        labels.index = counts.index
    if labels.isna().any():
        raise ValueError("y_train cannot contain missing values.")
    return labels


def _scorer(model, classes: pd.Index | None) -> Predict:
    if classes is None:

        def regress(rows: pd.DataFrame) -> pd.Series:
            values = np.asarray(model.predict(rows))
            if values.shape != (len(rows),):
                raise ValueError("Expected one Causilo prediction per row.")
            output = pd.Series(values, index=rows.index, name="prediction")
            numeric_scores(output, rows.index)
            return output

        return regress

    def classify(rows: pd.DataFrame) -> pd.DataFrame:
        if not classes.equals(pd.Index(model.classes_, tupleize_cols=False)):
            raise ValueError("The fitted classes changed. Create a new Explainer.")
        probabilities = np.asarray(model.predict_proba(rows), dtype=float)
        if (
            probabilities.shape != (len(rows), len(classes))
            or not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-6)
        ):
            raise ValueError("Expected finite Causilo probabilities in [0, 1] summing to one.")
        return pd.DataFrame(probabilities, index=rows.index, columns=classes)

    return classify
