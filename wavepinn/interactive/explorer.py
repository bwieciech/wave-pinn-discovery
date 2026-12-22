from typing import Any, Dict, Tuple

import ipywidgets as widgets

from wavepinn.data.observations import Sampling
from wavepinn.data.systems import System
from wavepinn.interactive.controls import WaveControls
from wavepinn.interactive.equations import fitted_equations
from wavepinn.interactive.plot import WavePlot
from wavepinn.interactive.simulation import fit_wave, wave_movie
from wavepinn.training.gates import DeepSets
from wavepinn.training.inner import FitSettings


class WaveExplorer:
    def __init__(
        self,
        initial: System,
        selector: DeepSets,
        settings: FitSettings,
        sampling: Sampling,
        seed: int,
        symbols: Tuple[str, ...],
    ) -> None:
        self.selector = selector
        self.settings = settings
        self.sampling = sampling
        self.seed = seed
        self.symbols = symbols
        self.controls = WaveControls(initial)
        self.fit_button = widgets.Button(description="Fit wave", button_style="primary")
        self.status = widgets.Label()
        self.equations = widgets.HTMLMath()
        self.image = widgets.Image(format="png", layout=widgets.Layout(width="100%"))
        self.play = widgets.Play(interval=100, repeat=False)
        self.refit(self.fit_button)
        self.time = widgets.SelectionSlider(
            options=[
                (f"{instant:.2f}", index)
                for index, instant in enumerate(self.plot.movie.times)
            ],
            description="Time",
            layout=widgets.Layout(width="100%"),
        )
        self.panel = widgets.VBox(
            [
                self.controls.panel,
                widgets.HBox([self.fit_button, self.status]),
                self.equations,
                self.image,
                widgets.HBox([self.play, self.time]),
            ],
            layout=widgets.Layout(max_width="800px", width="100%"),
        )
        self.fit_button.on_click(self.refit)
        for control in self.controls.fields:
            control.observe(self.mark_changed, names="value")
        self.link = widgets.link((self.play, "value"), (self.time, "value"))
        self.time.observe(self.render, names="value")

    def mark_changed(self, change: Dict[str, Any]) -> None:
        self.play.playing = False
        self.status.value = "Settings changed. Fit wave to update both panels."

    def refit(self, button: widgets.Button) -> None:
        self.play.playing = False
        if not any(control.value for control in self.controls.amplitudes):
            self.status.value = "Set at least one mode above or below zero."
            return
        button.disabled = True
        self.status.value = "Fitting a new PINN…"
        try:
            result = fit_wave(
                self.controls.system(),
                self.controls.noise.value,
                self.selector,
                self.settings,
                self.sampling,
                self.seed,
            )
            movie = wave_movie(result, self.sampling.horizon)
            self.plot = WavePlot(movie, self.sampling.split)
            self.play.max = len(movie.times) - 1
            self.equations.value = fitted_equations(result, self.symbols)
            if self.play.value:
                self.play.value = 0
            else:
                self.image.value = self.plot.frame(0)
            self.status.value = "Ready. Press play or drag the time slider."
        except (ValueError, FloatingPointError):
            self.status.value = "Fit failed. Check the settings and try again."
            raise
        finally:
            button.disabled = False

    def render(self, change: Dict[str, Any]) -> None:
        self.image.value = self.plot.frame(change["new"])
