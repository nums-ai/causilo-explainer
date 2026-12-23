"""Domain checks run on each complete proposed table before prediction."""

import unittest

import pandas as pd

from causilo_explainer.responses import what_if, what_if_by_class

from ._fixtures import Fit


class Classifier:
    task = "classification"

    def __init__(self):
        self.calls = []

    def prepare(self, features, labels):
        return self

    def __call__(self, rows):
        return self.predict_proba(rows).idxmax(axis=1)

    def predict_proba(self, rows):
        self.calls.append(rows.copy())
        p = rows.price / 20
        return pd.DataFrame({"a": p, "b": 1 - p})


def allowed(rows):
    return rows.price.between(0, 10) & rows.paid.le(rows.price)


class EditRuleTests(unittest.TestCase):
    def setUp(self):
        self.backend = Classifier()
        self.table = pd.DataFrame(
            {"price": [4, 8], "paid": [1, 2], "zone": pd.Categorical(["A", "B"])},
            index=pd.Index([91, 91], name="customer"),
        )
        model = Fit(self.backend).fit(self.table, pd.Series(["a", "b"], index=self.table.index))
        self.run = model.run(self.table)
        self.backend.calls.clear()

    def test_invalid_later_edits_stop_before_prediction(self):
        for invalid in ({"price": -1}, {"price": 11}, {"paid": 5}):
            edits = {"fine": {"price": 7}, "bad": invalid}
            with self.assertRaisesRegex(ValueError, "bad"):
                what_if(self.run, edits, class_label="a", validate_edit=allowed)
            with self.assertRaisesRegex(ValueError, "bad"):
                what_if_by_class(self.run, edits, validate_edit=allowed)
            self.assertEqual(self.backend.calls, [])

    def test_validator_sees_the_whole_edit_and_cannot_change_the_scored_table(self):
        proposed = []

        def check(rows):
            proposed.append(rows.copy())
            valid = allowed(rows)
            rows["price"] = 0
            rows["extra"] = "ignored"
            rows.index.name = "temporary"
            return valid

        edits = {"joint": {"price": 7.5, "paid": 7}, "rare": {"price": 6, "zone": "B"}}
        result = what_if_by_class(self.run, edits, validate_edit=check)
        self.assertEqual(len(proposed), 2)
        self.assertEqual(proposed[0].price.tolist(), [7.5, 7.5])
        self.assertEqual(proposed[0].paid.tolist(), [7, 7])
        self.assertEqual(proposed[1].paid.tolist(), [1, 2])
        self.assertEqual(proposed[1].zone.dtype, self.table.zone.dtype)
        for rows in proposed:
            pd.testing.assert_index_equal(rows.index, self.table.index)
        for rows in self.backend.calls:
            self.assertListEqual(list(rows.columns), list(self.table.columns))
        self.assertEqual(result["a"].predictions["joint"].tolist(), [0.375, 0.375])
        pd.testing.assert_frame_equal(self.run.queries, self.table)

    def test_validator_rejects_missing_misaligned_or_non_boolean_results(self):
        for mask in (
            None,
            True,
            pd.Series([True, True]),
            pd.Series([1, 1], index=self.table.index),
            pd.Series([True, pd.NA], dtype="boolean", index=self.table.index),
        ):
            with self.assertRaisesRegex(ValueError, "offer"):
                what_if_by_class(self.run, {"offer": {"price": 7}}, validate_edit=lambda rows: mask)
        self.assertEqual(self.backend.calls, [])

    def test_budget_and_schema_are_checked_before_custom_rules(self):
        for edits, budget in [({"large": {"price": 5}}, 1), ({"bad": {"zone": "C"}}, 2)]:
            with self.assertRaises(ValueError):
                what_if_by_class(self.run, edits, max_evaluations=budget, validate_edit=self.fail)
        self.assertEqual(self.backend.calls, [])

    def test_regression_accepts_boundaries_and_preserves_nullable_features(self):
        class Regression:
            task = "regression"

            def prepare(self, features, labels):
                return lambda rows: rows.price + rows.paid + rows.units.fillna(0)

        table = self.table.assign(units=pd.array([None, 3], dtype="Int64"))
        model = Fit(Regression()).fit(table, pd.Series([5, 13], index=table.index))
        run = model.run(table)

        def check(rows):
            pd.testing.assert_series_equal(rows.units, table.units)
            return allowed(rows)

        edits = {"lower": {"price": 0, "paid": 0}, "upper": {"price": 10, "paid": 10}}
        result = what_if(run, edits, validate_edit=check)
        self.assertEqual(result.predictions["lower"].tolist(), [0, 3])
        self.assertEqual(result.predictions["upper"].tolist(), [20, 23])
        pd.testing.assert_index_equal(result.predictions.index, table.index)
