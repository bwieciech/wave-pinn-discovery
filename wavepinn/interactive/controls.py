import ipywidgets as widgets

from wavepinn.data.systems import MODES, System


def parameter(
    label: str, value: float, lower: float, upper: float
) -> widgets.FloatSlider:
    return widgets.FloatSlider(
        description=label,
        value=value,
        min=lower,
        max=upper,
        step=0.01,
        continuous_update=False,
        style={"description_width": "90px"},
        layout=widgets.Layout(width="100%"),
    )


class WaveControls:
    def __init__(self, initial: System) -> None:
        self.speed = parameter("Speed c", initial.transport, 1, 2)
        self.frequency = parameter("Frequency ω", initial.frequency, 0.5, 1.2)
        self.noise = widgets.SelectionSlider(
            description="Noise",
            options=[("0%", 0.0), ("1%", 0.01), ("5%", 0.05)],
            layout=widgets.Layout(width="100%"),
        )
        self.amplitudes = tuple(
            parameter(f"Mode ({m}, {n})", value, -1, 1)
            for (m, n), value in zip(MODES, initial.amplitudes)
        )
        self.fields = (self.speed, self.frequency, self.noise, *self.amplitudes)
        self.panel = widgets.GridBox(
            self.fields,
            layout=widgets.Layout(
                grid_template_columns="repeat(auto-fit, minmax(280px, 1fr))",
                grid_gap="2px 12px",
            ),
        )

    def system(self) -> System:
        return System(
            "wave",
            self.speed.value,
            self.frequency.value,
            tuple(control.value for control in self.amplitudes),
        )
