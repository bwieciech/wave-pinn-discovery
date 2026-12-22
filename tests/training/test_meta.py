import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from wavepinn.data.observations import Sampling
from wavepinn.training.batches import training_batches
from wavepinn.training.evidence import term_targets
from wavepinn.training.gates import binary_concrete, gate_logits, initialize_selector
from wavepinn.training.inner import FitSettings, fit_pinn, prediction_error
from wavepinn.training.meta import MetaSettings, episode_loss, train_selector


class TestMeta(unittest.TestCase):
    def test_one_mask_propagates_forecast_sparsity_and_guidance_gradients(self) -> None:
        # given
        key = jax.random.key(4)
        gate_key, network_key = jax.random.split(key)
        task = jax.tree.map(
            lambda rows: rows[0, 0], training_batches(14, 1, 1, Sampling(96, 4, 3, 2))
        )
        selector = initialize_selector(jax.random.key(5), 4)
        logits = gate_logits(selector, task.moments)
        inner = FitSettings(width=4, steps=3)
        outer = MetaSettings(
            temperature=0.65, sparsity=0.007, guidance=0.06, contribution_scale=0.08
        )
        uniform = jax.random.uniform(gate_key, (7,))
        mask = binary_concrete(logits, uniform, 0.65)
        targets = term_targets(task.moments, 0.08)
        expected_probabilities = jax.nn.sigmoid(logits)
        guidance = jnp.sum(jax.nn.softplus(logits) - targets * logits)

        def query_error(gates: jax.Array) -> jax.Array:
            fit = fit_pinn(network_key, task.episode.inputs, gates, inner, task.moments)
            return prediction_error(fit.network, task.episode.query)

        # when
        (loss, probabilities), gradient = jax.value_and_grad(
            episode_loss, has_aux=True
        )(selector, key, task, inner, outer)

        # then
        np.testing.assert_allclose(
            loss, query_error(mask) + 0.007 * mask.sum() + 0.06 * guidance, rtol=1e-5
        )
        np.testing.assert_allclose(probabilities, expected_probabilities)
        derivative = jax.grad(query_error)(mask)
        relaxed = jax.nn.sigmoid((logits + jax.scipy.special.logit(uniform)) / 0.65)
        expected = (derivative + 0.007) * relaxed * (1 - relaxed) / 0.65 + 0.06 * (
            probabilities - targets
        )
        self.assertGreater(float(jnp.linalg.norm(derivative)), 1e-7)
        np.testing.assert_allclose(gradient.bias, expected, rtol=1e-4, atol=2e-7)

    def test_update_uses_support_probabilities_and_mean_loss_from_distinct_episode_keys(
        self,
    ) -> None:
        # given
        key = jax.random.key(15)
        batches = training_batches(28, 1, 1, Sampling(96, 4, 3, 2))
        initial_key, training_key = jax.random.split(key)
        initial = initialize_selector(initial_key)
        inner = FitSettings(width=4, steps=2)
        outer = MetaSettings(sparsity=0.1, learning_rate=0.017)
        batch = jax.tree.map(lambda rows: rows[0], batches)
        keys = jax.random.split(training_key, (1, 2))[0]
        expected, probabilities = jax.vmap(episode_loss, (None, 0, 0, None, None))(
            initial, keys, batch, inner, outer
        )

        # when
        history = train_selector(key, batches, inner, outer)

        # then
        np.testing.assert_allclose(history.losses, [expected.mean()], rtol=1e-5)
        np.testing.assert_allclose(history.probabilities[0], probabilities, atol=1e-6)
        for before, after in zip(initial, history.selector):
            self.assertTrue(np.isfinite(after).all())
            self.assertAlmostEqual(
                float(jnp.max(jnp.abs(before - after))), 0.017, places=5
            )

    def test_invalid_settings_are_rejected(self) -> None:
        # given
        prohibited = dict(
            temperature=0,
            sparsity=-0.01,
            learning_rate=0,
            contribution_scale=0,
            guidance=-0.1,
        )

        # when & then
        for field, limit in prohibited.items():
            for value in (limit, np.nan, np.inf):
                with self.subTest(field=field, value=value), self.assertRaises(
                    ValueError
                ):
                    MetaSettings(**{field: value})
        MetaSettings(sparsity=0, guidance=0)

    def test_large_batch_gradient_is_clipped_before_accumulating_adam_moments(
        self,
    ) -> None:
        # given
        batches = training_batches(2, 2, 1, Sampling(96, 2, 2, 2))
        batches.episode.query[:, :, 0, 4] = [[2, 4], [-0.2, -0.8]]

        def linear_loss(selector, key, task, inner, outer):
            return selector.bias[0] * task.episode.query[0, 4], jax.nn.sigmoid(
                selector.bias
            )

        # The first batch gradient of 3 is clipped to 1, the second remains -0.5.
        first_moment = (0.9 - 0.5) / (1 + 0.9)
        second_moment = (0.999 + 0.25) / (1 + 0.999)
        expected = -0.015 * (1 + first_moment / np.sqrt(second_moment))

        # when
        with patch("wavepinn.training.meta.episode_loss", linear_loss):
            history = train_selector(jax.random.key(9), batches)

        # then
        np.testing.assert_allclose(
            history.selector.bias, [expected] + [0] * 6, atol=3e-7
        )
        np.testing.assert_allclose(history.losses, [0, 0.0075], atol=1e-7)
