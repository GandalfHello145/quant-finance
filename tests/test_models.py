import unittest

import numpy as np
import pandas as pd
from qf_lab.models import (
    TORCH_AVAILABLE,
    LSTMForecaster,
    PurgedWalkForwardSplit,
    SequenceBuilder,
    classification_metrics,
    make_model,
    regression_metrics,
    walk_forward_predictions,
)


class PurgedWalkForwardTests(unittest.TestCase):
    def test_gap_and_purge_are_removed_before_test(self) -> None:
        values = np.arange(17)
        splitter = PurgedWalkForwardSplit(
            min_train_size=5,
            test_size=3,
            step_size=3,
            gap=1,
            purge=2,
        )
        train, test = next(splitter.split(values))
        np.testing.assert_array_equal(train, np.arange(5))
        np.testing.assert_array_equal(test, np.arange(8, 11))

    def test_exact_label_end_times_are_purged(self) -> None:
        dates = pd.date_range("2024-01-01", periods=12, freq="D")
        frame = pd.DataFrame({"x": np.arange(12)}, index=dates)
        label_ends = dates + pd.Timedelta(days=2)
        splitter = PurgedWalkForwardSplit(min_train_size=4, test_size=2)
        fold = next(splitter.iter_folds(frame, label_end_times=label_ends))
        self.assertEqual(fold.test_start, dates[6])
        self.assertTrue((label_ends[fold.train] < fold.test_start).all())

    def test_unsorted_samples_are_rejected(self) -> None:
        frame = pd.DataFrame({"x": [1, 2]}, index=[2, 1])
        splitter = PurgedWalkForwardSplit(min_train_size=1, test_size=1)
        with self.assertRaises(ValueError):
            list(splitter.split(frame))


class SklearnModelTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        index = pd.date_range("2020-01-01", periods=80, freq="B")
        self.X = pd.DataFrame({"x1": rng.normal(size=80), "x2": rng.normal(size=80)}, index=index)
        self.y = pd.Series(0.8 * self.X["x1"] - 0.2 * self.X["x2"], index=index)
        self.splitter = PurgedWalkForwardSplit(
            min_train_size=30, test_size=10, step_size=10, purge=1
        )

    def test_walk_forward_predictions_are_test_only(self) -> None:
        result = walk_forward_predictions(
            make_model("ridge", params={"alpha": 0.01}),
            self.X,
            self.y,
            self.splitter,
        )
        self.assertGreater(len(result), 0)
        self.assertTrue(result["prediction"].notna().all())
        self.assertTrue((result["train_end"] < result.index).all())
        self.assertFalse(result.index.duplicated().any())

    def test_random_forest_defaults_to_deterministic_single_thread_execution(self) -> None:
        pipeline = make_model("random_forest", seed=11, params={"n_estimators": 8})
        forest = pipeline.named_steps["model"]
        self.assertEqual(forest.n_jobs, 1)
        first = walk_forward_predictions(pipeline, self.X, self.y, self.splitter)
        second = walk_forward_predictions(pipeline, self.X, self.y, self.splitter)
        np.testing.assert_array_equal(first["prediction"], second["prediction"])

    def test_later_test_value_does_not_change_earlier_prediction(self) -> None:
        model = make_model("ridge", params={"alpha": 0.01})
        original = walk_forward_predictions(model, self.X, self.y, self.splitter)
        changed = self.X.copy()
        # Change the final row of the first test fold.  A global scaler would also
        # alter prediction at the first row; a training-fold scaler cannot.
        first_fold = original[original["fold"] == 0]
        changed.loc[first_fold.index[-1], "x1"] = 1e12
        rerun = walk_forward_predictions(model, changed, self.y, self.splitter)
        self.assertAlmostEqual(
            original.loc[first_fold.index[0], "prediction"],
            rerun.loc[first_fold.index[0], "prediction"],
            places=12,
        )

    def test_classification_outputs_probabilities(self) -> None:
        binary = (self.y > 0.0).astype(int)
        result = walk_forward_predictions(
            make_model("logistic", task="classification"),
            self.X,
            binary,
            self.splitter,
            task="classification",
        )
        self.assertTrue(result["prediction"].between(0.0, 1.0).all())

    def test_prediction_metrics(self) -> None:
        regression = regression_metrics(np.array([-1.0, 1.0]), np.array([-0.5, 0.5]))
        self.assertEqual(regression["directional_accuracy"], 1.0)
        classification = classification_metrics(np.array([0.0, 1.0]), np.array([0.1, 0.9]))
        self.assertEqual(classification["accuracy"], 1.0)
        self.assertEqual(classification["true_positive"], 1.0)
        self.assertEqual(classification["true_negative"], 1.0)
        self.assertEqual(classification["false_positive"], 0.0)
        self.assertEqual(classification["false_negative"], 0.0)
        self.assertGreater(classification["roc_auc"], 0.99)


class SequenceBuilderTests(unittest.TestCase):
    def test_sequences_do_not_cross_asset_boundaries(self) -> None:
        features = np.arange(12, dtype=float).reshape(6, 2)
        targets = np.arange(6, dtype=float)
        groups = np.array(["A", "B", "A", "B", "A", "B"])
        batch = SequenceBuilder(2).build(features, targets, groups=groups)
        np.testing.assert_array_equal(batch.decision_indices, np.array([2, 3, 4, 5]))
        np.testing.assert_array_equal(batch.x[0], features[[0, 2]])
        np.testing.assert_array_equal(batch.x[1], features[[1, 3]])

    def test_missing_sequence_is_dropped_or_masked(self) -> None:
        features = np.array([[1.0], [np.nan], [3.0]])
        targets = np.arange(3, dtype=float)
        dropped = SequenceBuilder(2, drop_missing=True).build(features, targets)
        self.assertEqual(len(dropped.x), 0)
        masked = SequenceBuilder(2, drop_missing=False).build(features, targets)
        self.assertEqual(len(masked.x), 2)
        self.assertTrue(masked.missing_mask.any())
        self.assertTrue(np.isfinite(masked.x).all())

    def test_optional_torch_has_clean_dependency_error(self) -> None:
        if TORCH_AVAILABLE:
            self.skipTest("PyTorch is installed")
        with self.assertRaisesRegex(ImportError, r"\[deep\]"):
            LSTMForecaster(input_dim=2)


if __name__ == "__main__":
    unittest.main()
