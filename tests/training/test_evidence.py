import unittest

import jax
import jax.numpy as jnp
import numpy as np

from wavepinn.data.observations import sample_episode
from wavepinn.data.systems import sample_system
from wavepinn.physics.moments import observation_moments
from wavepinn.training.evidence import (
    estimate_coefficients,
    moment_features,
    term_targets,
)


class TestEvidence(unittest.TestCase):
    def test_rescaled_columns_and_missing_signal_produce_finite_features(self) -> None:
        # given
        values = jnp.vstack((jnp.diag(jnp.array([0.0, 2.0, 4.0])), jnp.zeros(3)))

        # when
        features = moment_features(values)

        # then
        np.testing.assert_allclose(
            features,
            np.r_[np.log(1e-8 / 4), np.log(0.5), np.diag([0.0, 1.0, 1.0]).ravel()],
            rtol=1e-6,
        )
        np.testing.assert_array_equal(
            term_targets(jnp.zeros((3, 8)), 0.05), np.zeros(7)
        )

    def test_restricted_initial_fit_omits_inactive_terms_and_stops_initializer_gradients(
        self,
    ) -> None:
        # given
        random = np.random.default_rng(43)
        moments = random.normal(size=(20, 8)).astype(np.float32)
        mask = jnp.array([1.0, 0, 1, 0, 0, 1, 1])
        active = np.array(mask, dtype=bool)
        expected = np.zeros(7)
        expected[active] = np.linalg.lstsq(
            moments[:, :7][:, active], moments[:, 7], rcond=None
        )[0]

        # when
        estimates = estimate_coefficients(moments, mask)
        derivative = jax.jacrev(estimate_coefficients, argnums=1)(moments, mask)

        # then
        np.testing.assert_allclose(estimates, expected, atol=4e-7)
        np.testing.assert_array_equal(derivative, np.zeros((7, 7)))

    def test_small_singular_directions_do_not_amplify_roundoff(self) -> None:
        # given
        moments = jnp.column_stack(
            (jnp.diag(jnp.array([1.0, 1e-4, 7e-6])), jnp.ones(3))
        )

        # when
        result = estimate_coefficients(moments, jnp.ones(3))

        # then
        np.testing.assert_allclose(result, [1.0, 1e4, 0.0])

    def test_guidance_uses_relative_contributions_without_operator_preferences(
        self,
    ) -> None:
        # given
        moments = np.column_stack(
            (np.diag([2.0, 8.0, 1.0, 3.0]), [3.0, -4.0, 0.0, 0.0])
        ).astype(np.float32)
        expected = np.array([3 / 4, 4 / 5, 0, 0])

        # when
        targets = term_targets(moments, 0.2)
        shuffled = term_targets(-0.05 * moments[:, [2, 0, 3, 1, 4]], 0.2)

        # then
        np.testing.assert_allclose(targets, expected, atol=1e-6)
        np.testing.assert_allclose(shuffled, expected[[2, 0, 3, 1]], atol=1e-6)

    def test_early_measurements_recover_signed_coefficients_for_both_systems(
        self,
    ) -> None:
        # given
        random = np.random.default_rng(53)
        for family in ("wave", "diffusion"):
            system = sample_system(random, family)
            support = sample_episode(random, system).inputs.support
            wave = family == "wave"
            transport = system.transport**2 if wave else system.transport
            expected = np.array([0, not wave, wave, -transport, -transport, 0, 0])

            # when
            actual = estimate_coefficients(observation_moments(support), expected != 0)

            # then
            np.testing.assert_allclose(actual, expected, atol=2e-3)
