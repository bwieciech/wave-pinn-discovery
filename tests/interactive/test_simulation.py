import unittest
from unittest.mock import patch

import jax
import numpy as np

from tests.interactive.examples import example_result
from wavepinn.data.observations import Sampling, sample_episode
from wavepinn.interactive.simulation import fit_wave, wave_movie
from wavepinn.training.gates import initialize_selector
from wavepinn.training.inner import FitSettings


class TestSimulation(unittest.TestCase):
    def test_true_and_predicted_frames_use_matching_positions_and_times(self) -> None:
        # given
        result = example_result()
        coordinates = np.linspace(0, np.pi, 8)
        x, y = np.meshgrid(coordinates, coordinates)
        times = np.linspace(0, 4, 6)[:, None, None]
        frequency = 1.5 * np.sqrt(5)
        expected = (
            -np.sin(2 * x)
            * np.sin(y)
            * (np.cos(0.9 * times) - np.cos(frequency * times))
            / (frequency**2 - 0.9**2)
        )
        predicted = 0.5 * np.sin(2 * times) * np.sin(x) * np.sin(2 * y)

        # when
        movie = wave_movie(result, 4.0, frames=6, resolution=8)

        # then
        self.assertIs(movie.result, result)
        np.testing.assert_array_equal(movie.times, times[:, 0, 0])
        np.testing.assert_allclose(movie.truth, expected, atol=1e-14)
        np.testing.assert_allclose(movie.prediction, predicted, atol=2e-7)

    def test_default_grid_includes_forecast_boundary_and_last_instant(self) -> None:
        # given
        result = example_result()

        # when
        movie = wave_movie(result, 3.0)

        # then
        self.assertEqual(movie.truth.shape, (61, 64, 64))
        self.assertEqual(movie.prediction.shape, movie.truth.shape)
        np.testing.assert_allclose(movie.times, np.arange(61) * 0.05)
        np.testing.assert_array_equal(movie.truth[0], 0)

    def test_refit_uses_new_measurements_with_fixed_point_and_network_seeds(
        self,
    ) -> None:
        # given
        result = example_result()
        sampling = Sampling(96, 17, 3, 5)
        settings = FitSettings(steps=5)
        selector = initialize_selector(jax.random.key(12))
        points, weights = np.random.SeedSequence(9).generate_state(2)
        expected = sample_episode(
            np.random.default_rng(points), result.system, sampling, 0.05
        )

        # when
        with patch(
            "wavepinn.interactive.simulation.evaluate", return_value=result
        ) as evaluate:
            actual = fit_wave(result.system, 0.05, selector, settings, sampling, 9)

        # then
        self.assertIs(actual, result)
        key, system, episode, noise, used_selector, used_settings = (
            evaluate.call_args.args
        )
        np.testing.assert_array_equal(jax.random.key_data(key), [0, weights])
        self.assertIs(system, result.system)
        self.assertIs(used_selector, selector)
        self.assertIs(used_settings, settings)
        self.assertEqual(noise, 0.05)
        jax.tree.map(np.testing.assert_array_equal, episode, expected)
