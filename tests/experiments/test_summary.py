import unittest
from dataclasses import replace

import numpy as np

from wavepinn.data.systems import sample_system
from wavepinn.experiments.evaluation import Result
from wavepinn.experiments.metrics import Scores
from wavepinn.experiments.summary import summarize
from wavepinn.training.inner import Fit
from wavepinn.training.pinn import Network


class TestSummary(unittest.TestCase):
    def test_metrics_average_per_system_and_noise_across_unordered_trials(
        self,
    ) -> None:
        # given
        system = sample_system(np.random.default_rng(1), "wave")
        empty = np.zeros(7, bool)
        network = Network(*[np.zeros(1) for _ in range(4)])
        first = Result(
            system,
            0.01,
            empty,
            Fit(network, empty),
            Scores(True, 0.3, 0.4, empty, empty),
        )
        other = Scores(False, 0.7, 0.2, np.arange(7) == 1, np.arange(7) == 2)
        results = [
            first,
            replace(first, noise=0.0),
            replace(first, system=replace(system, family="harmonic")),
            replace(first, scores=other),
        ]

        # when
        rows = list(summarize(results))

        # then
        self.assertEqual(
            [(row.family, row.noise) for row in rows],
            [
                ("wave", 0.01),
                ("wave", 0.0),
                ("harmonic", 0.01),
            ],
        )
        self.assertEqual(rows[0].recovery, 0.5)
        self.assertEqual(rows[0].coefficients, 0.5)
        self.assertAlmostEqual(rows[0].future, 0.3)
        self.assertEqual(rows[1].recovery, 1)
        np.testing.assert_array_equal(rows[0].false_positives, [0, 0.5, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(rows[0].missed, [0, 0, 0.5, 0, 0, 0, 0])
