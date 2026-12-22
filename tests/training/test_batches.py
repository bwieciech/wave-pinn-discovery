import unittest

import jax
import numpy as np

from wavepinn.data.observations import Sampling, sample_episode
from wavepinn.data.systems import sample_system
from wavepinn.physics.moments import observation_moments
from wavepinn.training.batches import training_batches


class TestBatches(unittest.TestCase):
    def test_every_update_contains_fresh_balanced_tasks_in_pair_order(self) -> None:
        # given
        sampling = Sampling(100, 7, 3, 4)
        random = np.random.default_rng(97)

        # when
        batches = training_batches(97, 3, 2, sampling, 0.05)

        # then
        for step in range(3):
            for index, family in enumerate(["wave", "diffusion"] * 2):
                episode = sample_episode(
                    random, sample_system(random, family), sampling, 0.05
                )
                np.testing.assert_array_equal(
                    batches.moments[step, index],
                    observation_moments(episode.inputs.support),
                )
                jax.tree.map(
                    lambda batch, values: np.testing.assert_array_equal(
                        batch[step, index], values
                    ),
                    batches.episode,
                    episode,
                )

    def test_single_pair_and_default_noise_match_clean_data(self) -> None:
        # given
        random = np.random.default_rng(1)
        task = sample_episode(random, sample_system(random, "wave"))

        # when
        batches = training_batches(1, 1, 1)

        # then
        np.testing.assert_array_equal(
            batches.episode.inputs.support[0, 0], task.inputs.support
        )
        for steps, pairs in [(0, 1), (2, 0)]:
            with self.assertRaises(ValueError):
                training_batches(1, steps, pairs)
