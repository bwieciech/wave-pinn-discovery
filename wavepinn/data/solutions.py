from typing import Tuple

import numpy as np
from numpy.typing import NDArray

from wavepinn.data.systems import MODES, Fields, System

Matrix = NDArray[np.float64]


def temporal_response(
    system: System, time: Matrix, eigenvalues: Matrix
) -> Tuple[Matrix, Matrix, Matrix]:
    frequency = system.frequency
    cosine = np.cos(frequency * time)
    sine = np.sin(frequency * time)
    if system.family == "diffusion":
        decay = system.transport * eigenvalues
        response = (decay * (cosine - np.exp(-decay * time)) + frequency * sine) / (
            decay**2 + frequency**2
        )
        velocity = cosine - decay * response
        return response, velocity, -frequency * sine - decay * velocity

    natural = system.transport * np.sqrt(eigenvalues)
    denominator = natural**2 - frequency**2
    if system.family == "harmonic":
        return (
            cosine / denominator,
            -frequency * sine / denominator,
            -(frequency**2) * cosine / denominator,
        )
    response = (cosine - np.cos(natural * time)) / denominator
    velocity = (natural * np.sin(natural * time) - frequency * sine) / denominator
    return response, velocity, cosine - natural**2 * response


def exact_fields(system: System, points: Matrix) -> Fields:
    horizontal, vertical = np.asarray(MODES).T
    x, y, time = points.T[:, :, None]
    forcing_modes = np.sin(horizontal * x) * np.sin(vertical * y) * system.amplitudes
    response, velocity, acceleration = temporal_response(
        system, time, horizontal**2 + vertical**2
    )
    displacement = forcing_modes * response
    return Fields(
        forcing_modes.sum(axis=1) * np.cos(system.frequency * time[:, 0]),
        np.column_stack(
            (
                displacement.sum(axis=1),
                (forcing_modes * velocity).sum(axis=1),
                (forcing_modes * acceleration).sum(axis=1),
                displacement @ -(horizontal**2),
                displacement @ -(vertical**2),
                displacement @ horizontal**4,
                displacement @ vertical**4,
            )
        ),
    )
