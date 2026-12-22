import unittest

import jax
import jax.numpy as jnp
import numpy as np

from wavepinn.data.observations import Sampling, sample_episode
from wavepinn.data.systems import sample_system
from wavepinn.training.inner import (
    Fit,
    FitSettings,
    fit_pinn,
    inner_loss,
    prediction_error,
)
from wavepinn.training.operators import operator_library
from wavepinn.training.pinn import initialize_network, predict


class TestInner(unittest.TestCase):
    def setUp(self) -> None:
        random = np.random.default_rng(36)
        self.inputs = sample_episode(
            random, sample_system(random, "harmonic"), Sampling(6, 4, 3, 2)
        ).inputs
        self.key = jax.random.key(17)
        self.mask = jnp.array([1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0])
        self.moments = jnp.column_stack((jnp.eye(7), jnp.arange(1.0, 8.0) / 10))
        self.settings = FitSettings(
            width=4,
            steps=1,
            learning_rate=0.007,
            coefficient_rate=0.04,
            physics_weight=0.13,
            initial_weight=1.3,
        )

    def test_loss_matches_independent_data_physics_and_initial_means(self) -> None:
        # given
        network = initialize_network(self.key, 4)
        fit = Fit(network, jnp.linspace(0.1, 0.7, 7))
        support, collocation, initial = self.inputs
        data = np.square(predict(network, support[:, :3]) - support[:, 4]).mean()
        start = np.square(predict(network, initial[:, :3]) - initial[:, 4]).mean()
        library = operator_library(network, jnp.asarray(collocation[:, :3]))
        physics = np.square(
            library @ (fit.coefficients * self.mask) - collocation[:, 3]
        ).mean()

        # when
        loss = inner_loss(fit, self.inputs, self.mask, self.settings)

        # then
        self.assertAlmostEqual(
            float(loss), float(data + 1.3 * start + 0.13 * physics), places=6
        )
        self.assertAlmostEqual(float(prediction_error(network, support)), float(data))

    def test_one_adam_update_matches_bias_corrected_gradients_for_both_rates(
        self,
    ) -> None:
        # given
        initial = Fit(
            initialize_network(self.key, 4),
            jnp.array([0.1, 0.05, 0.3, 0.4, 0.05, 0.05, 0.7]),
        )
        gradients = jax.grad(inner_loss)(initial, self.inputs, self.mask, self.settings)

        def normalized(gradient: jax.Array) -> jax.Array:
            return gradient / (jnp.sqrt(gradient**2 + 1e-8) + 1e-8)

        expected = jax.tree.map(
            lambda value, gradient: value - 0.007 * normalized(gradient),
            initial.network,
            gradients.network,
        )

        # when
        result = fit_pinn(self.key, self.inputs, self.mask, self.settings, self.moments)

        # then
        jax.tree.map(
            lambda actual, target: np.testing.assert_allclose(
                actual, target, atol=6e-7
            ),
            result.network,
            expected,
        )
        np.testing.assert_allclose(
            result.coefficients,
            initial.coefficients - 0.04 * normalized(gradients.coefficients),
            atol=6e-7,
        )

    def test_all_off_gates_fit_data_without_learning_any_coefficient(self) -> None:
        # given
        settings = FitSettings(width=4, steps=3)
        initial = initialize_network(self.key, 4)

        # when
        result = fit_pinn(self.key, self.inputs, jnp.zeros(7), settings, self.moments)

        # then
        np.testing.assert_allclose(result.coefficients, np.full(7, 0.05))
        self.assertGreater(
            float(jnp.linalg.norm(result.network.weights - initial.weights)), 0.001
        )

    def test_invalid_width_steps_rates_and_loss_weights_are_rejected(self) -> None:
        # given
        prohibited = dict(
            width=0,
            steps=0,
            learning_rate=0,
            coefficient_rate=0,
            physics_weight=-1,
            initial_weight=-1,
        )

        # when & then
        for field, value in prohibited.items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                FitSettings(**{field: value})
        FitSettings(width=1, steps=1, physics_weight=0, initial_weight=0)

    def test_nonfinite_hyperparameters_are_rejected(self) -> None:
        # given
        fields = (
            "learning_rate",
            "coefficient_rate",
            "physics_weight",
            "initial_weight",
        )

        # when & then
        for field in fields:
            for value in (np.nan, np.inf, -np.inf):
                with self.subTest(field=field, value=value), self.assertRaises(
                    ValueError
                ):
                    FitSettings(**{field: value})
