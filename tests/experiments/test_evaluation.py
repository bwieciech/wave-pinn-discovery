import unittest
from unittest.mock import patch

import jax
import numpy as np

from wavepinn.data.observations import Sampling, sample_episode
from wavepinn.data.systems import sample_system
from wavepinn.experiments.evaluation import benchmark, evaluate, compiled_fit
from wavepinn.experiments.metrics import reference_coefficients
from wavepinn.training.gates import initialize_selector, gate_logits
from wavepinn.physics.moments import observation_moments
from wavepinn.training.inner import FitSettings
from wavepinn.training.pinn import predict


class TestComparison(unittest.TestCase):
    def setUp(self) -> None:
        self.key = jax.random.key(44)
        self.sampling = Sampling(100, 5, 3, 4)
        self.settings = FitSettings(width=4, steps=2)
        self.selector = initialize_selector(self.key, 5)

    def test_prediction_and_coefficient_error_use_only_selected_terms(self) -> None:
        # given
        random = np.random.default_rng(22)
        system = sample_system(random, "wave")
        episode = sample_episode(random, system, self.sampling, 0.01)
        reference = reference_coefficients(system)
        moments = observation_moments(episode.inputs.support)
        expected_mask = gate_logits(self.selector, moments) > 0
        fit = compiled_fit(
            self.key, episode.inputs, expected_mask, self.settings, moments
        )
        values = np.asarray(predict(fit.network, episode.query[:, :3]))
        target = episode.query[:, 4]

        # when
        result = evaluate(self.key, system, episode, 0.01, self.selector, self.settings)

        # then
        self.assertEqual(result.system, system)
        self.assertEqual(result.noise, 0.01)
        np.testing.assert_array_equal(
            result.mask, np.asarray(expected_mask), strict=True
        )
        np.testing.assert_allclose(result.fit.coefficients, fit.coefficients)
        np.testing.assert_allclose(result.fit.network.weights, fit.network.weights)
        self.assertAlmostEqual(
            result.scores.relative_future,
            float(np.linalg.norm(values - target) / np.linalg.norm(target)),
        )
        difference = reference - np.asarray(fit.coefficients * expected_mask)
        self.assertAlmostEqual(
            result.scores.relative_coefficients,
            float(np.linalg.norm(difference) / np.linalg.norm(reference)),
        )

    def test_changing_query_and_reference_only_changes_scoring(self) -> None:
        # given
        random = np.random.default_rng(5)
        system = sample_system(random, "diffusion")
        other_system = sample_system(random, "wave")
        episode = sample_episode(random, system, self.sampling)
        changed = episode._replace(query=episode.query * 2)

        # when
        first = evaluate(self.key, system, episode, 0, self.selector, self.settings)
        second = evaluate(
            self.key, other_system, changed, 0, self.selector, self.settings
        )

        # then
        np.testing.assert_array_equal(first.mask, second.mask)
        jax.tree.map(np.testing.assert_array_equal, first.fit, second.fit)
        self.assertNotEqual(first.scores.relative_future, second.scores.relative_future)
        self.assertNotEqual(
            first.scores.relative_coefficients, second.scores.relative_coefficients
        )

    def test_benchmark_pairs_systems_points_noise_and_initialization_within_repeats(
        self,
    ) -> None:
        # given
        seeds = np.random.SeedSequence(92).spawn(2)

        # when
        with patch("wavepinn.experiments.evaluation.evaluate", return_value=[]) as run:
            results = list(
                benchmark(92, 2, self.selector, self.settings, self.sampling)
            )

        # then
        self.assertEqual(run.call_count, 18)
        self.assertEqual(results, [run.return_value] * 18)
        for repeat, seed in enumerate(seeds):
            system_seed, point_seed, network_seed = seed.generate_state(3)
            for offset in range(9):
                key, system, episode, noise, selector, settings = run.call_args_list[
                    repeat * 9 + offset
                ].args
                self.assertIs(selector, self.selector)
                self.assertIs(settings, self.settings)
                np.testing.assert_array_equal(
                    jax.random.key_data(key), [0, network_seed]
                )
                self.assertEqual(noise, (0.0, 0.01, 0.05)[offset % 3])
                family = ("wave", "diffusion", "harmonic")[offset // 3]
                self.assertEqual(
                    system, sample_system(np.random.default_rng(system_seed), family)
                )
                expected = sample_episode(
                    np.random.default_rng(point_seed), system, self.sampling, noise
                )
                jax.tree.map(np.testing.assert_array_equal, episode, expected)

    def test_probability_of_one_half_keeps_the_gate_closed(self) -> None:
        # given
        random = np.random.default_rng(84)
        system = sample_system(random, "wave")
        episode = sample_episode(random, system, self.sampling)
        selector = jax.tree.map(np.zeros_like, self.selector)

        # when
        result = evaluate(self.key, system, episode, 0.0, selector, self.settings)

        # then
        np.testing.assert_array_equal(result.mask, np.zeros(7, bool))
        self.assertEqual(result.scores.relative_coefficients, 1.0)
