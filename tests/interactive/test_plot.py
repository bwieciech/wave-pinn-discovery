import unittest
from dataclasses import replace
from io import BytesIO

import numpy as np
from matplotlib.image import imread

from tests.interactive.examples import example_movie
from wavepinn.interactive.plot import WavePlot


class TestWavePlot(unittest.TestCase):
    def test_shared_color_range_and_frame_data_stay_synchronized(self) -> None:
        # given
        movie = example_movie()
        plot = WavePlot(movie, 1.0)

        # when
        early = plot.frame(0)
        first_label = plot.clock.get_text()
        future = plot.frame(1)

        # then
        self.assertEqual(first_label, "t = 0.00    ·    Observation interval")
        self.assertEqual(plot.clock.get_text(), "t = 1.00    ·    Forecast")
        self.assertNotEqual(early, future)
        self.assertEqual(imread(BytesIO(future)).shape, (365, 800, 4))
        for image, expected, title in zip(
            plot.images,
            [movie.truth, movie.prediction],
            ["True wave", "PINN prediction"],
            strict=True,
        ):
            self.assertEqual(image.get_clim(), (-22.0, 22.0))
            self.assertEqual(image.axes.get_title(), title)
            self.assertEqual(image.origin, "lower")
            self.assertEqual(image.get_cmap().name, "RdBu_r")
            np.testing.assert_array_equal(image.get_extent(), [0, np.pi, 0, np.pi])
            np.testing.assert_array_equal(image.get_array(), expected[1])

    def test_true_wave_can_set_the_color_limit_for_both_images(self) -> None:
        # given
        movie = example_movie()

        # when
        plot = WavePlot(replace(movie, truth=-3 * movie.truth), 1.0)

        # then
        for image in plot.images:
            self.assertEqual(image.get_clim(), (-33.0, 33.0))

    def test_axes_and_colorbar_are_visible_side_by_side_at_the_physical_endpoints(
        self,
    ) -> None:
        # given
        plot = WavePlot(example_movie(), 1.0)

        # when
        plot.frame(2)

        # then
        first, second, colorbar = plot.canvas.figure.axes
        self.assertEqual(colorbar.get_ylabel(), "Height")
        np.testing.assert_allclose(colorbar.get_ylim(), [-22, 22])
        self.assertLess(first.get_position().x1, second.get_position().x0)
        self.assertLess(second.get_position().x1, colorbar.get_position().x0)
        self.assertAlmostEqual(
            first.get_position().height, second.get_position().height
        )
        for axis in (first, second, colorbar):
            bounds = axis.get_position()
            self.assertTrue(0 < bounds.x0 < bounds.x1 < 1)
            self.assertTrue(0 < bounds.y0 < bounds.y1 < 1)
        for axis in (first, second):
            for dimension in (axis.xaxis, axis.yaxis):
                np.testing.assert_allclose(dimension.get_ticklocs(), [0, np.pi])
                self.assertEqual(
                    [tick.get_text() for tick in dimension.get_ticklabels()], ["0", "π"]
                )
