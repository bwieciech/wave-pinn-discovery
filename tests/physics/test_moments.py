import unittest

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from wavepinn.data.systems import MODES
from wavepinn.physics.moments import integration_weights, observation_moments


class TestMoments(unittest.TestCase):
    def test_integrals_transfer_both_derivatives_by_parts(self) -> None:
        # given
        points, weights = leggauss(18)
        tests = legvander(points, 4) * (1 - points**2)[:, None] ** 2
        vandermonde = legvander(points, 10)
        first = np.polynomial.legendre.legder(np.eye(11))
        second = np.polynomial.legendre.legder(first)
        polynomials = [
            vandermonde,
            -vandermonde[:, :10] @ first,
            vandermonde[:, :9] @ second,
        ]

        # when
        actual = integration_weights()

        # then
        self.assertEqual(actual.shape, (3, 5, 11))
        for order in range(3):
            np.testing.assert_allclose(
                actual[order], (tests.T * weights) @ polynomials[order], atol=2e-13
            )

    def test_polynomial_response_matches_direct_quadrature_for_every_mode(self) -> None:
        # given
        random = np.random.default_rng(937)
        x, y, time = random.uniform(0, 3, (3, 155))
        time[-1] = 3
        space = np.stack([np.sin(m * x) * np.sin(n * y) for m, n in MODES])
        magnitude = np.array([0.1, -0.5, 0.3, 0.4, -0.2])
        field = (magnitude @ space) * (time**3 - time)
        force = (magnitude @ space) * (1 + time)
        support = np.column_stack((x, y, time, force, field)).astype(np.float32)
        points, weights = leggauss(21)
        instant = 1.5 * (1 + points)
        expected = []
        for coefficient, (m, n) in zip(magnitude, MODES):
            value = instant**3 - instant
            columns = np.column_stack(
                (
                    value,
                    3 * instant**2 - 1,
                    6 * instant,
                    -(m**2) * value,
                    -(n**2) * value,
                    m**4 * value,
                    n**4 * value,
                    1 + instant,
                )
            )
            test = legvander(points, 4) * (1 - points**2)[:, None] ** 2
            expected.extend(coefficient * (test.T * weights) @ columns)

        # when
        result = observation_moments(support)

        # then
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result, expected, rtol=1e-5, atol=2e-5)
        np.testing.assert_allclose(
            observation_moments(support[::-1]), result, atol=1e-6
        )

    def test_repeated_points_and_missing_time_variation_do_not_identify_a_fit(
        self,
    ) -> None:
        # given
        support = np.ones((128, 5), dtype=np.float32)

        # when & then
        with np.errstate(all="raise"), self.assertRaises(ValueError):
            observation_moments(support)
        with np.errstate(all="raise"), self.assertRaises(ValueError):
            observation_moments(np.zeros_like(support))

    def test_short_window_keeps_double_precision_during_reconstruction(self) -> None:
        # given
        points = np.random.default_rng(34).uniform(size=(170, 5)).astype(np.float32)
        points[:, :2] *= np.pi

        # when
        result = observation_moments(points)

        # then
        np.testing.assert_array_equal(result, observation_moments(points.astype(float)))
