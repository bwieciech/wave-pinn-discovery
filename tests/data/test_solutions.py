import unittest

import numpy as np

from wavepinn.data.solutions import exact_fields
from wavepinn.data.systems import System, sample_system


class TestSolutions(unittest.TestCase):
    def test_single_mode_has_expected_spatial_operators_and_time_derivatives(
        self,
    ) -> None:
        # given
        points = np.array([[0.7, 1.1, 0.6], [1.1, 1.6, 1.7]])
        x, y, time = points.T
        spatial = -0.8 * np.sin(x) * np.sin(3 * y)
        forcing = spatial * np.cos(0.7 * time)
        step = 1e-4
        for family in ("wave", "harmonic", "diffusion"):
            system = System(family, 1.3, 0.7, (0, 0, 0, 0, -0.8))

            def displacement(offset: float) -> np.ndarray:
                shifted = time + offset
                harmonic = np.exp(0.7j * shifted)
                if family == "diffusion":
                    solution = (harmonic - np.exp(-13 * shifted)) / (13 + 0.7j)
                else:
                    transient = (
                        np.cos(np.sqrt(16.9) * shifted) if family == "wave" else 0
                    )
                    solution = (harmonic - transient) / (16.9 - 0.49)
                return spatial * solution.real

            # when
            fields = exact_fields(system, points)

            # then
            value = displacement(0)
            velocity = (displacement(step) - displacement(-step)) / (2 * step)
            acceleration = (
                displacement(step) + displacement(-step) - 2 * value
            ) / step**2
            expected = np.column_stack(
                (value, velocity, acceleration, -value, -9 * value, value, 81 * value)
            )
            np.testing.assert_allclose(fields.forcing, forcing, atol=1e-14)
            np.testing.assert_allclose(fields.operators, expected, atol=2e-8)

    def test_multimode_fields_obey_forced_equations_and_harmonic_rank_defect(
        self,
    ) -> None:
        # given
        random = np.random.default_rng(37)
        points = random.uniform(0, np.pi, (100, 3))
        for family in ("wave", "harmonic", "diffusion"):
            system = sample_system(random, family)

            # when
            forcing, operators = exact_fields(system, points)

            # then
            value, velocity, acceleration, horizontal, vertical, _, _ = operators.T
            lhs = velocity if family == "diffusion" else acceleration
            factor = system.transport if family == "diffusion" else system.transport**2
            np.testing.assert_allclose(
                lhs - factor * (horizontal + vertical), forcing, atol=1e-13
            )
            self.assertEqual(
                np.linalg.matrix_rank(operators), 6 if family == "harmonic" else 7
            )
            if family == "harmonic":
                np.testing.assert_allclose(acceleration, -(system.frequency**2) * value)

    def test_fixed_edges_and_family_specific_initial_conditions(self) -> None:
        # given
        points = np.array(
            [[0, 1, 2], [1, np.pi, 1], [np.pi, 2, 1], [1, 0, 1], [1, 2, 0]]
        )
        for family in ("wave", "harmonic", "diffusion"):
            system = sample_system(np.random.default_rng(92), family)

            # when
            forcing, operators = exact_fields(system, points)

            # then
            np.testing.assert_allclose(operators[:4], 0, atol=1e-14)
            if family == "harmonic":
                self.assertNotAlmostEqual(operators[-1, 0], 0)
            else:
                self.assertEqual(operators[-1, 0], 0)
            expected = forcing[-1] if family == "diffusion" else 0
            self.assertAlmostEqual(operators[-1, 1], expected)

    def test_swapping_axes_swaps_second_and_fourth_derivatives(self) -> None:
        # given
        points = np.array([[1.1, 0.3, 0.7], [0.2, 1.8, 0.4]])
        horizontal = System("wave", 1.1, 0.8, (0, 0, 0, 1, 0))
        vertical = System("wave", 1.1, 0.8, (0, 0, 0, 0, 1))

        # when
        first = exact_fields(horizontal, points).operators
        second = exact_fields(vertical, points[:, [1, 0, 2]]).operators

        # then
        np.testing.assert_allclose(first, second[:, [0, 1, 2, 4, 3, 6, 5]])
