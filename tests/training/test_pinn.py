import unittest

import jax
import jax.numpy as jnp
import numpy as np

from wavepinn.training.operators import operator_library
from wavepinn.training.pinn import Network, initialize_network, predict


class TestPinn(unittest.TestCase):
    def test_initialization_uses_independent_seeded_inputs(self) -> None:
        # given
        key = jax.random.key(23)
        frequencies, phases, weights = jax.random.split(key, 3)

        # when
        model = initialize_network(key, 7)

        # then
        np.testing.assert_allclose(
            model.frequencies, jax.random.uniform(frequencies, (7,)) * 6.5
        )
        np.testing.assert_allclose(
            model.phases, jax.random.uniform(phases, (7,)) * 2 * np.pi
        )
        np.testing.assert_allclose(
            model.weights, jax.random.normal(weights, (7, 5)) * 0.01
        )
        np.testing.assert_array_equal(model.bias, np.zeros(5))

    def test_autodiff_library_matches_independent_closed_form_and_prediction(
        self,
    ) -> None:
        # given
        model = Network(
            jnp.array([2.5, 0.7]),
            jnp.array([-0.2, 0.6]),
            jnp.array([[0.1, 0.8, -0.4, 0.3, 0.2], [0.8, -0.2, 0.2, -0.4, 0.5]]),
            jnp.array([0.1, -0.2, -0.3, 0.1, 0.2]),
        )
        points = np.array(
            [[0.3, 1.3, 0.8], [1.9, 0.4, 1.7], [0, 0.4, 1.2], [1, np.pi, 0.6]]
        )
        expected = np.zeros((4, 7))
        for row, (x, y, time) in zip(expected, points):
            for index, (m, n) in enumerate(((1, 1), (2, 1), (1, 2), (3, 1), (1, 3))):
                frequencies, phases, weights, bias = map(np.asarray, model)
                angles = frequencies * time + phases
                value = np.sin(angles) @ weights[:, index] + bias[index]
                first = (frequencies * np.cos(angles)) @ weights[:, index]
                second = -(frequencies**2 * np.sin(angles)) @ weights[:, index]
                row += (
                    np.sin(m * x)
                    * np.sin(n * y)
                    * np.array(
                        [
                            value,
                            first,
                            second,
                            -m * m * value,
                            -n * n * value,
                            m**4 * value,
                            n**4 * value,
                        ]
                    )
                )

        # when
        library = operator_library(model, jnp.asarray(points))
        prediction = predict(model, jnp.asarray(points))

        # then
        np.testing.assert_allclose(library, expected, atol=2e-5)
        np.testing.assert_allclose(prediction, expected[:, 0], atol=5e-7)
        np.testing.assert_allclose(prediction[2:], 0, atol=5e-7)

    def test_extra_observation_columns_cannot_change_field_or_operators(self) -> None:
        # given
        network = initialize_network(jax.random.key(6), 4)
        points = jnp.array([[1.0, 0.7, 1.3], [0.2, 1.9, 0.6]], dtype=jnp.float16)
        rows = jnp.column_stack((points, jnp.full((2, 2), jnp.nan, dtype=points.dtype)))

        # when
        predictions = predict(network, rows)
        operators = operator_library(network, rows)

        # then
        self.assertTrue(np.isfinite(operators).all())
        np.testing.assert_allclose(predictions, predict(network, points))
        np.testing.assert_allclose(operators, operator_library(network, points))
