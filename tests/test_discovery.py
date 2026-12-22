import unittest

import jax
import numpy as np

from wavepinn.experiments.evaluation import benchmark
from wavepinn.training.batches import training_batches
from wavepinn.training.inner import FitSettings
from wavepinn.training.meta import train_selector


class TestDiscovery(unittest.TestCase):
    def test_new_clean_transient_systems_use_the_right_time_and_space_terms(
        self,
    ) -> None:
        # given
        tasks = training_batches(44, steps=256, pairs=4)
        inner = FitSettings(width=16, steps=12)

        # when
        trained = train_selector(jax.random.key(45), tasks, inner)
        results = list(
            benchmark(
                4721,
                3,
                trained.selector,
                FitSettings(width=16, steps=300),
                levels=(0.0,),
            )
        )

        # then
        self.assertTrue(np.isfinite(trained.losses).all())
        self.assertEqual(len(results), 9)
        for result in results:
            if result.system.family == "harmonic":
                continue
            wave = result.system.family == "wave"
            with self.subTest(system=result.system):
                np.testing.assert_array_equal(
                    result.mask, [0, not wave, wave, 1, 1, 0, 0]
                )
                self.assertLess(result.scores.relative_coefficients, 0.05)
                self.assertLess(result.scores.relative_future, 0.3)
