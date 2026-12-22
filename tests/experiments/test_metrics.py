import unittest

import numpy as np

from wavepinn.data.systems import System
from wavepinn.experiments.metrics import reference_coefficients, relative_error, score


class TestMetrics(unittest.TestCase):
    def test_reference_uses_squared_speed_and_unsquared_diffusivity(self) -> None:
        # given
        wave = np.array([0, 0, 1, -2.25, -2.25, 0, 0])
        diffusion = np.array([0, 1, 0, -1.5, -1.5, 0, 0])
        for family in ("harmonic", "wave", "diffusion"):
            system = System(family, 1.5, 0.8, (1, 0, 1, -1, 0))

            # when
            coefficients = reference_coefficients(system)

            # then
            self.assertEqual(coefficients.dtype, np.float32)
            np.testing.assert_array_equal(
                coefficients, diffusion if family == "diffusion" else wave
            )

    def test_inactive_coefficients_count_as_zero_and_extra_terms_count_as_errors(
        self,
    ) -> None:
        # given
        reference = np.array([0, 0, 1, -2, -2, 0, 0])
        selected = np.array([False, True, False, True, True, False, False])
        learned = np.array([8, 2, 1, -3, -2, -1, 0])
        predictions = np.array([1, 4])
        target = np.array([3, 4])

        # when
        result = score(reference, selected, learned, predictions, target)
        perfect = score(reference, reference != 0, reference, target, target)

        # then
        self.assertFalse(result.exact)
        self.assertAlmostEqual(result.relative_coefficients, np.sqrt(6) / 3)
        self.assertAlmostEqual(result.relative_future, 0.4)
        np.testing.assert_array_equal(result.missed, [0, 0, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(result.false_positives, [0, 1, 0, 0, 0, 0, 0])
        self.assertTrue(perfect.exact)
        self.assertEqual(perfect.relative_coefficients, 0)
        self.assertEqual(perfect.relative_future, 0)

    def test_zero_target_has_no_relative_error(self) -> None:
        # given
        zeros = np.zeros(2)

        # when & then
        with self.assertRaises(ValueError):
            relative_error(zeros, zeros)
        self.assertEqual(relative_error(zeros, np.array([1, 0])), 1)
