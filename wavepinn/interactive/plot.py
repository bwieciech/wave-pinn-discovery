from io import BytesIO

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from wavepinn.interactive.simulation import WaveMovie


class WavePlot:
    def __init__(self, movie: WaveMovie, split: float) -> None:
        self.movie = movie
        self.split = split
        figure = Figure(figsize=(8, 3.65), dpi=100)
        self.canvas = FigureCanvasAgg(figure)
        axes = figure.subplots(1, 2)
        figure.subplots_adjust(left=0.05, right=0.88, bottom=0.1, top=0.80)
        self.clock = figure.suptitle("")
        # A fixed scale makes changes in amplitude visible throughout playback.
        limit = max(np.abs(movie.truth).max(), np.abs(movie.prediction).max())
        self.images = []
        for axis, title in zip(axes, ("True wave", "PINN prediction")):
            axis.set(
                title=title,
                xticks=[0, np.pi],
                yticks=[0, np.pi],
                xticklabels=["0", "π"],
                yticklabels=["0", "π"],
            )
            self.images.append(
                axis.imshow(
                    movie.truth[0],
                    origin="lower",
                    extent=(0, np.pi, 0, np.pi),
                    cmap="RdBu_r",
                    vmin=-limit,
                    vmax=limit,
                    interpolation="bilinear",
                )
            )
        figure.colorbar(
            self.images[0],
            cax=figure.add_axes((0.9, 0.14, 0.015, 0.60)),
            label="Height",
        )

    def frame(self, index: int) -> bytes:
        instant = self.movie.times[index]
        phase = "Forecast" if instant >= self.split else "Observation interval"
        self.clock.set_text(f"t = {instant:.2f}    ·    {phase}")
        self.images[0].set_data(self.movie.truth[index])
        self.images[1].set_data(self.movie.prediction[index])
        buffer = BytesIO()
        self.canvas.print_png(buffer, pil_kwargs={"compress_level": 1})
        return buffer.getvalue()
