import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import explain_missing


class MissingAttributionTest(unittest.TestCase):
    def test_exact_mixed_columns_and_large_unsigned_value(self):
        large = 2**63 + 17
        query = pd.DataFrame({
            "flag": [True],
            "count": pd.Series([3], dtype="int32"),
            "identifier": pd.Series([large], dtype="uint64"),
            "group": pd.Categorical(["high"], categories=["low", "high"]),
        }, index=[0])
        original = query.copy(deep=True)

        def predict(rows):
            self.assertIsInstance(rows["group"].dtype, pd.CategoricalDtype)
            self.assertTrue(all(int(value) == large for value in rows["identifier"].dropna()))
            return (
                rows["flag"].fillna(False).astype(float)
                + 2 * rows["count"].fillna(0).astype(float)
                + 3 * rows["identifier"].notna().astype(float)
                + 5 * rows["group"].eq("high").astype(float)
            )

        for batch_size in (1, 5, 32):
            with self.subTest(batch_size=batch_size):
                result = explain_missing(predict, query, batch_size=batch_size, expected_prediction=15.)
                np.testing.assert_allclose(result.values, [1., 6., 3., 5.])
                self.assertListEqual(list(result.values.index), list(query.columns))
                self.assertEqual(result.baseline, 0.)
                self.assertAlmostEqual(result.residual, 0.)
                self.assertEqual(result.coalitions, 16)
        pd.testing.assert_frame_equal(query, original)

    def test_permutation_scores_additive_predictor_in_query_column_order(self):
        query = pd.DataFrame([np.arange(1, 13)], columns=[f"x{i}" for i in range(12)])
        query = query.loc[:, query.columns[::-1]]

        def predict(rows):
            return rows.sum(axis=1) + 2

        result = explain_missing(predict, query, permutations=2, seed=4)
        pd.testing.assert_series_equal(
            result.values, query.iloc[0].astype(float).rename("attribution"), check_exact=False,
        )
        self.assertIsNone(result.coalition_values)
        self.assertLess(result.coalitions, 2**12)
        self.assertEqual(result.baseline, 2.)
        self.assertAlmostEqual(result.residual, 0.)

    def test_rejects_predictor_with_different_full_coalition(self):
        query = pd.DataFrame({"x": [2.], "y": [3.]})

        def predict(rows):
            return rows.fillna(0).sum(axis=1) + len(rows)

        with self.assertRaisesRegex(ValueError, "full coalition"):
            explain_missing(predict, query, batch_size=4, expected_prediction=6.)

    def test_rejects_empty_or_ambiguous_query(self):
        for query in (pd.DataFrame(index=[0]), pd.DataFrame([[1, 2]], columns=["x", "x"])):
            with self.subTest(query=query), self.assertRaisesRegex(ValueError, "unique column"):
                explain_missing(lambda rows: rows.sum(axis=1), query)
