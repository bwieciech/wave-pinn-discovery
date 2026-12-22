import unittest
from dataclasses import replace

import numpy as np

from wavepinn.data.systems import System, sample_system


class TestSystems(unittest.TestCase):
    def test_seed_reproduces_signed_modes_and_physical_ranges(self) -> None:
        for family, limits in (
            ("wave", (1, 2)),
            ("diffusion", (0.2, 1)),
            ("harmonic", (1, 2)),
        ):
            # given
            expected = np.random.default_rng(71)

            # when
            system = sample_system(np.random.default_rng(71), family)

            # then
            self.assertEqual(system.family, family)
            self.assertEqual(system.transport, expected.uniform(*limits))
            self.assertEqual(system.frequency, expected.uniform(0.5, 1.2))
            np.testing.assert_array_equal(system.amplitudes, expected.uniform(-1, 1, 5))

    def test_invalid_systems_and_wave_resonance_are_rejected(self) -> None:
        # given
        system = System("wave", 1.5, 0.9, (1, 0, -1, 0, 0))
        invalid = [
            dict(family="sound"),
            dict(amplitudes=(1,)),
            dict(amplitudes=(0,) * 5),
            dict(amplitudes=(1, 0, 0, 0, np.nan)),
            dict(transport=np.inf),
            dict(transport=0),
            dict(frequency=0),
            dict(frequency=np.inf),
            dict(frequency=1.5 * np.sqrt(5)),
            dict(family="harmonic", frequency=1.5 * np.sqrt(10)),
        ]

        # when & then
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(system, **changes)

    def test_diffusion_has_no_wave_resonance(self) -> None:
        # given
        frequency = 0.4 * np.sqrt(2)

        # when
        system = System("diffusion", 0.4, frequency, (1, 0, 0, 0, 0))

        # then
        self.assertEqual(system.frequency, frequency)
