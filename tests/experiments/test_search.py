import unittest

import jax
import numpy as np

from wavepinn.data.observations import Sampling, sample_episode
from wavepinn.data.systems import sample_system
from wavepinn.experiments.search import enumerate_masks
from wavepinn.physics.moments import observation_moments
from wavepinn.training.inner import FitSettings, fit_pinn, prediction_error


class TestSearch(unittest.TestCase):
    def test_all_128_masks_rank_by_validation_mse_plus_sparsity(self) -> None:
        # given
        random = np.random.default_rng(35)
        validation = sample_episode(
            random, sample_system(random, "wave"), Sampling(128, 6, 3, 4)
        )
        key = jax.random.key(9)
        settings = FitSettings(width=4, steps=2)

        # when
        masks, errors, objectives = enumerate_masks(key, validation, settings, 0.017)

        # then
        self.assertEqual(masks.shape, (128, 7))
        self.assertEqual(masks.dtype, np.bool_)
        self.assertEqual(len(np.unique(masks, axis=0)), 128)
        self.assertTrue(np.all(np.diff(objectives) >= 0))
        np.testing.assert_allclose(
            objectives, errors + 0.017 * masks.sum(axis=1), atol=1e-7
        )
        for index in (0, 61, 127):
            fit = fit_pinn(
                key,
                validation.inputs,
                masks[index],
                settings,
                observation_moments(validation.inputs.support),
            )
            expected = prediction_error(fit.network, validation.query)
            np.testing.assert_allclose(errors[index], expected, atol=1e-7)
