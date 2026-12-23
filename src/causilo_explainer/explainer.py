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


def analyze_prediction(
    model: CausiloClassifier | CausiloRegressor,
    X: pd.DataFrame,
    *,
    class_label: Hashable | None = None,
) -> PredictionAnalysis:
    """Entry point for Causilo's optional predict_with_analysis method."""
    return Explainer(model).explain(X, class_label=class_label)


class Explainer:
    """Explain a Causilo model without mutating it.

    Parameters
    ----------
    model
        A CausiloClassifier or CausiloRegressor. With training data the
        explainer fits a fresh estimator using the supplied configuration.
        With no training data it uses the fitted model directly. Keep that
        model unchanged for the lifetime of the analysis.
    X_train
        Optional training DataFrame, with one unique column per feature.
        Omit when the model retained its analysis context at fit time.
    y_train
        The matching target Series, or a one-dimensional array in row order.

    Raises
    ------
    ValueError
        If the context is incomplete, misaligned or missing targets, or the
        model has no fit and no training data was supplied.
    """

    def __init__(
        self,
        model: CausiloClassifier | CausiloRegressor,
        X_train: pd.DataFrame | None = None,
        y_train: pd.Series | np.ndarray | None = None,
    ) -> None:
        from causilo import CausiloClassifier, CausiloRegressor

        if not isinstance(model, (CausiloClassifier, CausiloRegressor)):
            raise TypeError("Expected a CausiloClassifier or CausiloRegressor.")
        if (X_train is None) != (y_train is None):
            raise ValueError("Supply both X_train and y_train, or a fitted Causilo model alone.")

        self._classification = isinstance(model, CausiloClassifier)
        self._context: tuple[pd.DataFrame, pd.Series] | None = None
        self._refit_model: CausiloClassifier | CausiloRegressor | None = None
        self._counts = None
        self._parameters = None
        self._context_error = None
        if X_train is None:
            if not hasattr(model, "n_features_in_"):
                raise ValueError("Supply a fitted Causilo model or pass X_train and y_train.")
            self._model = model
            self._columns = getattr(model, "feature_names_in_", None)
        else:
            features = _table(X_train, "X_train")
            labels = _labels(y_train, features.index)
            if self._classification and labels.nunique() < 2:
                raise ValueError("Causilo classification needs at least two classes.")
            if model.max_context is not None and model.max_context < len(features):
                raise ValueError(
                    "Use the full context or pass a preselected training table that fits max_context. "
                    "For a sampled fit without context analysis use Explainer(fitted_model)."
                )
            self._context = (features, labels)
            self._columns = features.columns
            self._model = _fresh(model).fit(features, labels)

        self._token = None
        if hasattr(self._model, "_analysis_snapshot"):
            self._token, retained = self._model._analysis_snapshot()
            if retained is not None:
                self._columns = retained.features.columns
                limit = retained.parameters.get("max_context")
                if limit is not None and limit < len(retained.features):
                    self._context_error = (
                        "Context effects require a shared context. Refit without max_context."
                    )
                else:
                    self._context = (retained.features, retained.labels)
                    self._parameters = retained.parameters
                    self._counts = retained.counts

        self._classes = (
            pd.Index(self._model.classes_, name="class", tupleize_cols=False)
            if self._classification
            else None
        )
        self._score = _scorer(self._model, self._classes)

    def _check_fit(self) -> None:
        if self._token is not None and getattr(self._model, "_analysis_token", None) is not self._token:
            raise RuntimeError("The model fit changed. Create a new prediction analysis.")

    def _predict(self, rows: pd.DataFrame):
        self._check_fit()
        return self._score(rows)

    def _refit(self, features: pd.DataFrame, labels: pd.Series, usage: Usage) -> Predict:
        # Reuse weights for consecutive subsets, never replacing the full fit.
        self._check_fit()
        start = perf_counter()
        if self._refit_model is None:
            self._refit_model = (
                type(self._model)(**deepcopy(self._parameters))
                if self._parameters is not None
                else _fresh(self._model)
            )
        options = (
            {} if self._counts is None else {"sample_count": self._counts.loc[features.index].to_numpy()}
        )
        model = self._refit_model.fit(features, labels, **options)
        usage.subset_fits += 1
        usage.model_seconds += perf_counter() - start
        classes = pd.Index(model.classes_, tupleize_cols=False) if self._classification else None
        return usage.measure(_scorer(model, classes))

    def explain(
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
            context_error=self._context_error,
        )
        return analyze(
            run,
            query_position=query_position,
            class_label=class_label,
            explainer=shapley,
            feature_labels=feature_labels,
        )


def _fresh(model):
    return type(model)(**deepcopy(model.get_params(deep=False)))


def _table(frame, name):
    if not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique:
        raise ValueError(f"{name} must be a nonempty pandas DataFrame with unique feature names.")
    return frame.copy()


def _labels(y, index):
    if isinstance(y, pd.Series):
        if not y.index.equals(index):
            raise ValueError("y_train must have the same index as X_train.")
        labels = y.copy()
    else:
        if np.ndim(y) != 1 or len(y) != len(index):
            raise ValueError("Supply one y_train value per training row.")
        labels = pd.Series(y, index=index, copy=True)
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
