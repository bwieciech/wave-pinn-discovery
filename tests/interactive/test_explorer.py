import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from tests.interactive.examples import example_movie, example_result
from wavepinn.data.observations import Sampling
from wavepinn.interactive.explorer import WaveExplorer
from wavepinn.training.gates import DeepSets
from wavepinn.training.inner import FitSettings


class TestWaveExplorer(unittest.TestCase):
    def setUp(self) -> None:
        self.result = example_result()
        self.movie = example_movie()
        self.selector = DeepSets(*[np.zeros(1) for _ in range(4)])
        self.settings = FitSettings(steps=4)
        self.sampling = Sampling(split=1.0, horizon=2.0)
        self.fit = self.enterContext(
            patch("wavepinn.interactive.explorer.fit_wave", return_value=self.result)
        )
        self.frames = self.enterContext(
            patch("wavepinn.interactive.explorer.wave_movie", return_value=self.movie)
        )
        self.explorer = WaveExplorer(
            self.result.system,
            self.selector,
            self.settings,
            self.sampling,
            15,
            tuple("ABCDEFG"),
        )
        self.addCleanup(self.explorer.link.unlink)
        self.controls = self.explorer.controls

    def test_controls_cover_physical_ranges_and_simulation_starts_ready(self) -> None:
        # given
        explorer = self.explorer
        expected = [
            "Speed c",
            "Frequency ω",
            "Noise",
            "Mode (1, 1)",
            "Mode (2, 1)",
            "Mode (1, 2)",
            "Mode (3, 1)",
            "Mode (1, 3)",
        ]

        # when
        system = self.controls.system()

        # then
        self.assertEqual(system, self.result.system)
        self.assertEqual(
            [field.description for field in self.controls.fields], expected
        )
        self.assertEqual(self.controls.panel.children, self.controls.fields)
        self.assertEqual(
            self.controls.noise.options, (("0%", 0.0), ("1%", 0.01), ("5%", 0.05))
        )
        for field, limits in zip(
            (self.controls.speed, self.controls.frequency, *self.controls.amplitudes),
            [(1, 2), (0.5, 1.2)] + [(-1, 1)] * 5,
            strict=True,
        ):
            self.assertEqual((field.min, field.max), limits)
            self.assertEqual(field.step, 0.01)
            self.assertFalse(field.continuous_update)
        controls, buttons, equations, image, playback = explorer.panel.children
        self.assertIs(controls, self.controls.panel)
        self.assertEqual(buttons.children, (explorer.fit_button, explorer.status))
        self.assertEqual(playback.children, (explorer.play, explorer.time))
        self.assertIs(image, explorer.image)
        self.assertEqual(image.format, "png")
        self.assertEqual(explorer.time.description, "Time")
        self.assertIs(equations, explorer.equations)
        self.assertEqual(explorer.fit_button.description, "Fit wave")
        self.assertEqual(explorer.play.max, 2)
        self.assertEqual(explorer.play.interval, 100)
        self.assertFalse(explorer.play.repeat)
        self.assertEqual(explorer.time.options, (("0.00", 0), ("1.00", 1), ("2.00", 2)))
        self.assertEqual(explorer.plot.split, 1.0)
        self.assertEqual(bytes(image.value), explorer.plot.frame(0))
        self.assertIn("Ready", explorer.status.value)

    def test_play_and_scrub_update_both_fields_without_refitting(self) -> None:
        # given
        explorer = self.explorer
        start = bytes(explorer.image.value)

        # when
        explorer.play.value = 1
        played = bytes(explorer.image.value)
        self.assertEqual(explorer.time.value, 1)
        explorer.time.value = 2

        # then
        self.assertNotEqual(start, played)
        self.assertEqual(played, explorer.plot.frame(1))
        self.assertEqual(explorer.play.value, 2)
        self.assertEqual(bytes(explorer.image.value), explorer.plot.frame(2))
        self.fit.assert_called_once()

    def test_fit_button_applies_all_changes_and_resets_playback(self) -> None:
        # given
        explorer = self.explorer
        explorer.time.value = 2
        for control, value in zip(
            self.controls.fields,
            [1.8, 0.65, 0.05, -1.0, 0.5, 0.45, -0.4, 1.0],
            strict=True,
        ):
            explorer.play.playing = True
            control.value = value
            self.assertFalse(explorer.play.playing)
        self.fit.assert_called_once()
        self.assertIn("Settings changed", explorer.status.value)
        system = replace(
            self.result.system,
            transport=1.8,
            frequency=0.65,
            amplitudes=(-1.0, 0.5, 0.45, -0.4, 1.0),
        )
        updated = replace(self.result, system=system)
        self.fit.return_value = updated
        movie = replace(self.movie, result=updated, truth=self.movie.truth + 5.0)
        self.frames.return_value = movie

        # when
        explorer.play.playing = True
        explorer.fit_button.click()

        # then
        self.assertEqual(self.fit.call_count, 2)
        self.fit.assert_called_with(
            system, 0.05, self.selector, self.settings, self.sampling, 15
        )
        self.frames.assert_called_with(updated, 2.0)
        self.assertIn("-3.240 D", explorer.equations.value)
        self.assertFalse(explorer.fit_button.disabled)
        self.assertFalse(explorer.play.playing)
        self.assertEqual(explorer.time.value, 0)
        self.assertEqual(explorer.play.value, 0)
        self.assertIs(explorer.plot.movie, movie)
        self.assertEqual(bytes(explorer.image.value), explorer.plot.frame(0))

    def test_zero_forcing_does_not_discard_previous_fit(self) -> None:
        # given
        explorer = self.explorer
        for field in self.controls.amplitudes:
            field.value = 0

        # when
        explorer.fit_button.click()

        # then
        self.fit.assert_called_once()
        self.assertIn("above or below zero", explorer.status.value)
        self.assertIs(explorer.plot.movie, self.movie)
        self.assertFalse(explorer.fit_button.disabled)

    def test_failed_refit_reenables_button_and_keeps_last_result(self) -> None:
        # given
        explorer = self.explorer

        def fail(*args):
            self.assertTrue(explorer.fit_button.disabled)
            self.assertIn("Fitting", explorer.status.value)
            raise ValueError("invalid fit")

        self.fit.side_effect = fail

        # when
        with self.assertRaisesRegex(ValueError, "invalid fit"):
            explorer.refit(explorer.fit_button)

        # then
        self.assertFalse(explorer.fit_button.disabled)
        self.assertIn("Fit failed", explorer.status.value)
        self.assertIs(explorer.plot.movie, self.movie)

    def test_changing_a_label_does_not_pause_or_invalidate_playback(self) -> None:
        # given
        self.explorer.play.playing = True

        # when
        self.controls.speed.description = "Wave speed"

        # then
        self.assertTrue(self.explorer.play.playing)
        self.assertIn("Ready", self.explorer.status.value)
