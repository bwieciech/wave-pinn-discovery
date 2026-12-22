import unittest

import numpy as np

from wavepinn.data.observations import Sampling, sample_episode
from wavepinn.data.solutions import exact_fields
from wavepinn.data.systems import sample_system


class TestObservations(unittest.TestCase):
    def test_only_support_displacement_gets_rms_scaled_noise(self) -> None:
        # given
        sampling = Sampling(37, 24, 5, 11, split=1.7, horizon=4.2)
        system = sample_system(np.random.default_rng(2), "harmonic")
        random = np.random.default_rng(32)
        expected = []
        for count, start, stop in (
            (37, 0, 1.7),
            (24, 0, 4.2),
            (5, 0, 0),
            (11, 1.7, 4.2),
        ):
            points = random.random((count, 3)) * [np.pi, np.pi, stop - start] + [
                0,
                0,
                start,
            ]
            forcing, operators = exact_fields(system, points)
            expected.append(np.column_stack((points, forcing, operators[:, 0])))
        perturbation = (
            random.normal(size=37) * np.linalg.norm(expected[0][:, 4]) / np.sqrt(37)
        )
        for noise in (0, 0.01, 0.05):
            # when
            inputs, query = sample_episode(
                np.random.default_rng(32), system, sampling, noise
            )

            # then
            support = expected[0].copy()
            support[:, 4] += noise * perturbation
            for actual, reference in zip(
                (*inputs, query),
                (support, expected[1][:, :4], *expected[2:]),
                strict=True,
            ):
                self.assertEqual(actual.dtype, np.float32)
                np.testing.assert_array_equal(actual, reference.astype(np.float32))
            self.assertLess(inputs.support[:, 2].max(), query[:, 2].min())

    def test_bad_counts_intervals_and_noise_are_rejected(self) -> None:
        # given
        random = np.random.default_rng(8)
        system = sample_system(random, "wave")
        single = Sampling(1, 1, 1, 1)

        # when & then
        for field in ("support", "collocation", "initial", "query"):
            with self.assertRaises(ValueError):
                Sampling(**{field: 0})
        for split, horizon in ((0, 3), (3, 3), (2, np.inf), (3, 2)):
            with self.assertRaises(ValueError):
                Sampling(split=split, horizon=horizon)
        for noise in (-0.01, np.nan, np.inf):
            with self.assertRaises(ValueError):
                sample_episode(random, system, single, noise)
        self.assertEqual(sample_episode(random, system, single).query.shape, (1, 5))

    def test_default_observations_are_clean_even_on_short_windows(self) -> None:
        # given
        random = np.random.default_rng(13)
        system = sample_system(random, "wave")
        sampling = Sampling(split=0.25, horizon=0.5)

        # when
        support = sample_episode(random, system, sampling).inputs.support

        # then
        exact = exact_fields(system, support[:, :3].astype(float))
        np.testing.assert_allclose(support[:, 4], exact.operators[:, 0], atol=1e-8)
