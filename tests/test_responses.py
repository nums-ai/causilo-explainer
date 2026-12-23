import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from causilo_explainer.feature_effects import feature_response
from causilo_explainer.responses import partial_dependence, what_if

from ._fixtures import ContextMean, Fit


class Regressor:
    task = "regression"

    def __init__(self):
        self.preparations = 0
        self.batches = []

    def prepare(self, features, labels):
        self.preparations += 1
        offset = labels.mean()

        def predict(rows):
            self.batches.append(rows.copy())
            return offset + rows["x"] * rows["z"] + (rows["plan"] == "plus")

        return predict


class Classifier:
    task = "classification"

    def prepare(self, features, labels):
        class Prepared:
            def __call__(self, rows):
                return self.predict_proba(rows).idxmax(axis=1)

            def predict_proba(self, rows):
                p = rows["x"] / 10
                return pd.DataFrame({"yes": p, "no": 1 - p})

        return Prepared()


class ResponseTests(unittest.TestCase):
    def setUp(self):
        history = pd.DataFrame({"x": [0, 10], "z": [1, 2], "plan": ["basic", "plus"]})
        self.queries = pd.DataFrame(
            {"x": [1, 9], "z": [2, 3], "plan": ["basic", "plus"]}, index=pd.Index([7, 7], name="id")
        )
        self.backend = Regressor()
        self.predictor = Fit(self.backend).fit(history, pd.Series([10, 10]))
        self.run = self.predictor.run(self.queries)
        self.backend.batches.clear()

    def test_one_axis_matches_each_fixed_context_response_after_refit(self):
        self.predictor.fit(self.queries, pd.Series([0, 0], index=self.queries.index))
        result = partial_dependence(self.run, {"x": iter([9, 1])})
        self.assertEqual(self.backend.preparations, 2)
        self.assertEqual(result.context_positions, range(2))
        pd.testing.assert_index_equal(result.individual.index, self.queries.index)
        pd.testing.assert_index_equal(result.individual.columns, pd.Index([9, 1], name="x"))
        np.testing.assert_allclose(result.individual, [[28, 12], [38, 14]])
        np.testing.assert_allclose(result.average, [33, 13])
        for i in range(2):
            curve = feature_response(self.run, "x", [9, 1], query_position=i)
            np.testing.assert_allclose(result.individual.iloc[i], curve["prediction"])

    def test_cartesian_grid_preserves_order_and_unedited_columns(self):
        result = partial_dependence(self.run, {"plan": ["plus", "basic"], "x": [9, 1]})
        grid = pd.MultiIndex.from_product([["plus", "basic"], [9, 1]], names=["plan", "x"])
        pd.testing.assert_index_equal(result.individual.columns, grid)
        pd.testing.assert_index_equal(result.average.index, grid)
        np.testing.assert_allclose(result.individual, [[29, 13, 28, 12], [38, 14, 37, 13]])
        np.testing.assert_allclose(result.average, result.individual.mean(axis=0))
        # One score in each row comes from its matching recorded input.
        self.assertEqual([b["z"].tolist() for b in self.backend.batches], [[2, 3]] * 4)
        pd.testing.assert_frame_equal(self.run.queries, self.queries)

    def test_scenarios_are_independent_and_changes_use_recorded_baseline(self):
        result = what_if(self.run, {"joint": {"x": 2, "plan": "plus"}, "z only": {"z": 1}})
        self.assertEqual(self.backend.preparations, 1)
        self.assertEqual([len(b) for b in self.backend.batches], [2, 2])
        self.assertEqual(result.context_positions, self.run.context_positions)
        self.assertEqual(result.predictions.columns.tolist(), ["joint", "z only"])
        pd.testing.assert_index_equal(result.changes.index, self.queries.index)
        np.testing.assert_allclose(result.original, [12, 38])
        np.testing.assert_allclose(result.predictions, [[15, 11], [17, 20]])
        np.testing.assert_allclose(result.changes, [[3, -1], [-21, -18]])
        pd.testing.assert_frame_equal(self.run.queries, self.queries)

    def test_classification_uses_one_probability_even_when_predicted_classes_differ(self):
        labels = pd.Series(["no", "yes"], index=self.queries.index)
        run = Fit(Classifier()).fit(self.queries, labels).run(self.queries)
        self.assertEqual(run.predictions.tolist(), ["no", "yes"])
        grid = {"x": [2, 7]}
        scenarios = {"change": {"x": 7}}
        for function, inputs in [(partial_dependence, grid), (what_if, scenarios)]:
            with self.assertRaisesRegex(ValueError, "class_label"):
                function(run, inputs)
            with self.assertRaisesRegex(ValueError, "Unknown class"):
                function(run, inputs, class_label="maybe")
        result = partial_dependence(run, grid, class_label="yes")
        self.assertEqual(result.class_label, "yes")
        np.testing.assert_allclose(result.average, [0.2, 0.7])
        edits = what_if(run, scenarios, class_label="no")
        self.assertEqual(edits.class_label, "no")
        np.testing.assert_allclose(edits.original, [0.9, 0.1])
        np.testing.assert_allclose(edits.changes, [[-0.6], [0.2]])

    def test_categorical_and_nullable_columns_keep_their_schema(self):
        table = pd.DataFrame(
            {
                "plan": pd.Categorical(["basic"], categories=["basic", "plus"]),
                "units": pd.Series([pd.NA], dtype="Int64"),
            }
        )

        class Typed:
            task = "regression"

            def prepare(self, features, labels):
                return lambda rows: rows["units"].fillna(0) + rows["plan"].cat.codes

        run = Fit(Typed()).fit(table, pd.Series([1])).run(table)
        result = what_if(run, {"buy": {"units": 3}, "upgrade": {"plan": "plus"}})
        np.testing.assert_array_equal(result.predictions, [[3, 1]])
        fractional = what_if(run, {"buy": {"units": 1.5}, "upgrade": {"plan": "plus"}})
        np.testing.assert_array_equal(fractional.predictions, [[1.5, 1]])
        curve = partial_dependence(run, {"plan": ["plus", "basic"]})
        np.testing.assert_array_equal(curve.individual, [[1, 0]])
        with self.assertRaisesRegex(ValueError, "category"):
            what_if(run, {"unknown": {"plan": "gold"}})
        pd.testing.assert_frame_equal(run.queries, table)

    def test_fractional_edits_cannot_round_an_unedited_integer(self):
        large = 2**53 + 1
        table = pd.DataFrame({"id": [large], "x": [0]})

        class Parity:
            task = "regression"

            def prepare(self, features, labels):
                return lambda rows: rows["id"].map(lambda value: int(value) % 2)

        run = Fit(Parity()).fit(table, pd.Series([1])).run(table)
        result = what_if(run, {"fraction": {"id": 1.5}, "other": {"x": 1}})
        np.testing.assert_array_equal(result.predictions, [[1, 1]])
        curve = partial_dependence(run, {"id": [large, 1.5], "x": [0]})
        self.assertEqual(curve.average.index[0][0], large)
        np.testing.assert_array_equal(curve.individual, [[1, 1]])
        fraction = what_if(self.run, {"change": {"x": 1.5}})
        np.testing.assert_allclose(fraction.predictions, [[13], [15.5]])

    def test_mixed_width_scenarios_are_independent(self):
        x = 2**24
        table = pd.DataFrame({"x": pd.Series([x], dtype="float32"), "z": [0]})
        batches = []

        class Typed:
            task = "regression"

            def prepare(self, features, labels):
                def predict(rows):
                    batches.append(rows.copy())
                    return rows["x"] + 1

                return predict

        run = Fit(Typed()).fit(table, pd.Series([0])).run(table)
        batches.clear()
        same = {"keep": {"x": x}}
        np.testing.assert_array_equal(what_if(run, same).changes, [[0]])
        self.assertEqual(batches, [])
        edits = {**same, "wide": {"x": x + 1}, "z only": {"z": 1}, "native": {"x": x + 4}}
        result = what_if(run, edits)
        np.testing.assert_array_equal(result.changes, [[0, 2, 0, 4]])
        for name, edit in edits.items():
            single = what_if(run, {name: edit})
            pd.testing.assert_series_equal(result.predictions[name], single.predictions[name])
        curve = partial_dependence(run, {"x": [x + 1, x, x + 4]})
        np.testing.assert_array_equal(curve.individual, [[x + 2, x, x + 4]])
        pd.testing.assert_frame_equal(run.queries, table)

    def test_float_edits_do_not_collapse_or_overflow(self):
        values = [1e-50, 1e40, 1.001, 1.00100001]

        class Identity:
            task = "regression"

            def prepare(self, features, labels):
                return lambda rows: rows["x"]

        for dtype in ("float32", "Float32"):
            table = pd.DataFrame({"x": pd.Series([0], dtype=dtype)})
            run = Fit(Identity()).fit(table, pd.Series([1])).run(table)
            with self.subTest(dtype=dtype):
                np.testing.assert_array_equal(partial_dependence(run, {"x": values}).average, values)
                edits = {str(i): {"x": value} for i, value in enumerate(values)}
                np.testing.assert_array_equal(what_if(run, edits).predictions, [values])

    def test_object_categories_with_equal_numeric_values_keep_their_type(self):
        class Tokens:
            task = "regression"

            def prepare(self, features, labels):
                return lambda rows: rows["code"].astype(str).map({"1": 10, "1.0": 3, "2.5": 5})

        table = pd.DataFrame({"code": pd.Series([1], dtype=object), "z": [0]})
        run = Fit(Tokens()).fit(table, pd.Series([0])).run(table)
        edits = {"code only": {"code": 1.0}, "both": {"code": 1.0, "z": 1}}
        np.testing.assert_array_equal(what_if(run, edits).predictions, [[3, 3]])
        curve = partial_dependence(run, {"code": [1, 2.5]})
        np.testing.assert_array_equal(curve.individual, [[10, 5]])
        self.assertIs(type(curve.average.index[0]), int)

    def test_nonfinite_baseline_fails_before_any_new_score(self):
        for bad in (np.nan, np.inf, -np.inf):
            run = replace(self.run, predictions=pd.Series([12.0, bad], index=self.queries.index))
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "finite"):
                what_if(run, {"valid": {"x": 2}})
            with self.assertRaisesRegex(ValueError, "finite"):
                partial_dependence(run, {"x": [2]})
        self.assertEqual(self.backend.batches, [])

    def test_reuses_unchanged_queries_and_preserves_original_batch(self):
        table = pd.concat([self.queries.iloc[[0]]] * 257)
        model = Fit(self.backend).fit(self.queries, pd.Series([0, 0], index=[7, 7]))
        run = model.run(table)
        edits = {"set": {"x": 2}, "keep": {"x": 1}}
        self.backend.batches.clear()
        with self.assertRaisesRegex(ValueError, "max_evaluations"):
            what_if(run, edits, max_evaluations=513)
        self.assertEqual(self.backend.batches, [])
        result = what_if(run, edits, max_evaluations=514)
        self.assertEqual([len(b) for b in self.backend.batches], [257])
        self.assertEqual(result.changes.values.tolist(), [[2, 0]] * 257)

    def test_query_batches_preserve_each_edit_and_direct_batch_shape(self):
        predictor = Fit(self.backend).fit(self.queries, pd.Series([0, 0], index=self.queries.index))
        run = predictor.run(self.queries)
        self.backend.batches.clear()
        grid = partial_dependence(run, {"x": [1, 2, 9]})
        self.assertEqual([b.x.tolist() for b in self.backend.batches], [[1, 1], [2, 2], [9, 9]])
        np.testing.assert_array_equal(grid.individual, [[2, 4, 18], [4, 7, 28]])
        self.backend.batches.clear()
        edits = what_if(run, {"a": {"x": 1}, "b": {"x": 9}})
        self.assertEqual([b.x.tolist() for b in self.backend.batches], [[1, 1], [9, 9]])
        np.testing.assert_array_equal(edits.changes, [[0, 16], [-24, 0]])

    def test_bad_edits_fail_before_inference(self):
        for grid in [
            {},
            {"x": [], "z": [1]},
            {"x": [1, 1]},
            {"x": [1], "z": [2], "plan": ["plus"]},
            {"unknown": [0]},
            {"x": [np.inf]},
            {"x": [[1]]},
            {"plan": "plus"},
            {"x": 2},
        ]:
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                partial_dependence(self.run, grid)
        for scenarios in [
            {},
            {"": {"x": 1}},
            {"bad": {}},
            {"good": {"x": 1}, "bad": {"unknown": 2}},
            {"bad": {"x": np.nan}},
            {"bad": {"x": [1, 2]}},
            {"x": 1},
        ]:
            with self.subTest(scenarios=scenarios), self.assertRaises(ValueError):
                what_if(self.run, scenarios)
        with self.assertRaisesRegex(ValueError, "classification"):
            partial_dependence(self.run, {"x": [1]}, class_label="yes")
        self.assertEqual(self.backend.batches, [])

    def test_partial_column_names_cannot_edit_multiple_features(self):
        columns = pd.MultiIndex.from_tuples([("sensor", "x"), ("sensor", "z")])
        table = pd.DataFrame([[1, 2]], columns=columns)
        run = Fit(ContextMean()).fit(table, pd.Series([4])).run(table)
        with self.assertRaisesRegex(ValueError, "complete column label"):
            what_if(run, {"ambiguous": {"sensor": 0}})
        result = partial_dependence(run, {("sensor", "x"): [1, 2]})
        self.assertEqual(result.average.index.name, ("sensor", "x"))

    def test_budget_counts_every_query(self):
        self.backend.batches.clear()
        with self.assertRaisesRegex(ValueError, "max_evaluations"):
            partial_dependence(self.run, {"x": range(1000), "z": range(1000)})
        with self.assertRaisesRegex(ValueError, "max_evaluations"):
            what_if(self.run, {"change": {"x": 1}}, max_evaluations=1)
        self.assertEqual(self.backend.batches, [])
        result = partial_dependence(self.run, {"x": range(257)}, max_evaluations=514)
        self.assertEqual([len(b) for b in self.backend.batches], [2] * 257)
        np.testing.assert_allclose(result.individual.iloc[:, -1], [522, 779])
        self.backend.batches.clear()
        result = partial_dependence(self.run, {"x": range(10, 267)}, max_evaluations=514)
        self.assertEqual([len(b) for b in self.backend.batches], [2] * 257)
        np.testing.assert_allclose(result.individual.iloc[:, -1], [542, 809])
