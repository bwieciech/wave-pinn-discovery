from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from wavepinn.data.solutions import exact_fields
from wavepinn.data.systems import System


@dataclass(frozen=True)
class Sampling:
    support: int = 128
    collocation: int = 128
    initial: int = 32
    query: int = 64
    split: float = 2.0
    horizon: float = 3.0

    def __post_init__(self) -> None:
        if min(self.support, self.collocation, self.initial, self.query) < 1:
            raise ValueError("All sample counts must be positive")
        if not 0 < self.split < self.horizon < np.inf:
            raise ValueError("Split must be inside a finite time interval")


class Inputs(NamedTuple):
    support: NDArray[np.float32]
    collocation: NDArray[np.float32]
    initial: NDArray[np.float32]


class Episode(NamedTuple):
    inputs: Inputs
    query: NDArray[np.float32]


def sample_episode(
    random: np.random.Generator,
    system: System,
    sampling: Sampling = Sampling(),
    noise: float = 0.0,
) -> Episode:
    if not 0 <= noise < np.inf:
        raise ValueError("Noise level must be finite and nonnegative")

    def observations(count: int, start: float, stop: float) -> NDArray[np.float64]:
        points = random.uniform((0, 0, start), (np.pi, np.pi, stop), (count, 3))
        fields = exact_fields(system, points)
        return np.column_stack((points, fields.forcing, fields.operators[:, 0]))

    support = observations(sampling.support, 0, sampling.split)
    collocation = observations(sampling.collocation, 0, sampling.horizon)
    initial = observations(sampling.initial, 0, 0)
    query = observations(sampling.query, sampling.split, sampling.horizon)
    scale = np.sqrt(np.mean(support[:, 4] ** 2))
    support[:, 4] += noise * scale * random.normal(size=sampling.support)
    return Episode(
        Inputs(
            support.astype(np.float32),
            collocation[:, :4].astype(np.float32),
            initial.astype(np.float32),
        ),
        query.astype(np.float32),
    )
