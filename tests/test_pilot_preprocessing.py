# pyright: reportMissingImports=false

import unittest

import numpy as np

from experiments.pilot_preprocessing import (
    apply_channelwise_zscore,
    fit_channelwise_zscore,
    normalize,
    normalize_with_reference,
)


class PilotPreprocessingTests(unittest.TestCase):
    def test_target_statistics_are_not_used(self):
        train = np.array([[[[0.0, 2.0]], [[10.0, 14.0]]]])
        target = np.array([[[[100.0, 102.0]], [[110.0, 114.0]]]])
        train_scaled, target_scaled = normalize(train, target)
        np.testing.assert_allclose(train_scaled.mean(axis=(0, 1, 3)), 0.0)
        np.testing.assert_allclose(train_scaled.std(axis=(0, 1, 3)), 1.0)
        self.assertGreater(float(np.abs(target_scaled).mean()), 10.0)

    def test_reference_transform_matches_combined_fit(self):
        reference = np.arange(8, dtype=np.float64).reshape(2, 1, 1, 4)
        target = np.array([[[[2.0, 3.0, 4.0, 5.0]]]])
        stats = fit_channelwise_zscore(reference)
        expected = apply_channelwise_zscore(target, stats)
        actual = normalize_with_reference(reference, target)
        np.testing.assert_allclose(actual, expected)

    def test_constant_channel_remains_finite(self):
        reference = np.ones((2, 1, 2, 3), dtype=np.float64)
        target = np.zeros((1, 1, 2, 3), dtype=np.float64)
        transformed = normalize_with_reference(reference, target)
        self.assertTrue(np.isfinite(transformed).all())


if __name__ == '__main__':
    unittest.main()
