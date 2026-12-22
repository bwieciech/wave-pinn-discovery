import unittest

import jax
import jax.numpy as jnp
import numpy as np

from wavepinn.training.gates import (
    DeepSets,
    binary_concrete,
    gate_logits,
    initialize_selector,
)


class TestGates(unittest.TestCase):
    def test_concrete_is_binary_and_uses_relaxed_jacobian(self) -> None:
        # given
        logits = jnp.array([-0.3, 2.4, 0.2, -1.5, 0.0, 3, -3])
        uniform = jnp.array([0.6, 0.1, 0.3, 0.8, 0.5, 0.0, 1.0])
        with np.errstate(divide="ignore"):
            noise = np.log(np.asarray(uniform) / (1 - np.asarray(uniform)))
        probabilities = 1 / (1 + np.exp(-(np.asarray(logits) + noise) / 0.7))

        # when
        mask = binary_concrete(logits, uniform, 0.7)
        jacobian = jax.jacrev(binary_concrete)(logits, uniform, 0.7)

        # then
        np.testing.assert_array_equal(mask, [1, 1, 0, 0, 0, 0, 1])
        np.testing.assert_allclose(
            jacobian, np.diag(probabilities * (1 - probabilities) / 0.7), atol=1e-7
        )

    def test_deep_sets_pools_normalized_correlations_regardless_of_row_order(
        self,
    ) -> None:
        # given
        moments = np.random.default_rng(15).normal(size=(25, 8)).astype(np.float32)
        selector = initialize_selector(jax.random.key(7), 6)._replace(
            bias=jnp.linspace(-1, 1, 7)
        )
        lengths = np.linalg.norm(moments, axis=0)
        normalized = moments / lengths
        features = np.r_[
            np.log(lengths[:-1] / lengths[-1]), (normalized.T @ normalized).ravel()
        ]
        hidden = np.tanh(features @ np.asarray(selector.encoder))
        expected = np.tanh(hidden @ np.asarray(selector.hidden)) @ np.asarray(
            selector.decoder
        ) + np.asarray(selector.bias)

        # when
        logits = gate_logits(selector, moments)
        repeated = gate_logits(selector, np.tile(-moments[::-1], (2, 1)))

        # then
        np.testing.assert_allclose(logits, expected, atol=5e-7)
        np.testing.assert_allclose(repeated, expected, atol=5e-7)

    def test_initial_scales_match_the_feature_and_hidden_dimensions(self) -> None:
        # given
        key = jax.random.key(17)
        first, second, third = jax.random.split(key, 3)

        # when
        selector = initialize_selector(key)

        # then
        self.assertIsInstance(selector, DeepSets)
        np.testing.assert_allclose(
            selector.encoder, jax.random.normal(first, (71, 32)) / jnp.sqrt(71)
        )
        np.testing.assert_allclose(
            selector.hidden, jax.random.normal(second, (32, 32)) / jnp.sqrt(32)
        )
        np.testing.assert_allclose(
            selector.decoder, jax.random.normal(third, (32, 7)) / jnp.sqrt(32)
        )
        np.testing.assert_array_equal(selector.bias, np.zeros(7))

    def test_concrete_preserves_half_precision_of_inputs(self) -> None:
        # given
        logits = jnp.array([-1, 1], dtype=jnp.float16)
        uniform = jnp.full_like(logits, 0.5)

        # when
        mask = binary_concrete(logits, uniform, 0.7)

        # then
        self.assertEqual(mask.dtype, jnp.float16)
        np.testing.assert_array_equal(mask, [0, 1])
