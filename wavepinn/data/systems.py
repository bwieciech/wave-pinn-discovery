from dataclasses import dataclass
from typing import Literal, NamedTuple, Tuple

import numpy as np
from numpy.typing import NDArray

Family = Literal["wave", "diffusion", "harmonic"]
MODES = ((1, 1), (2, 1), (1, 2), (3, 1), (1, 3))
OPERATORS = ("U", "Ut", "Utt", "Uxx", "Uyy", "Uxxxx", "Uyyyy")


@dataclass(frozen=True)
class System:
    family: Family
    transport: float
    frequency: float
    amplitudes: Tuple[float, ...]

    def __post_init__(self) -> None:
        if self.family not in ("wave", "harmonic", "diffusion"):
            raise ValueError("Unknown equation family")
        if len(self.amplitudes) != len(MODES) or not any(self.amplitudes):
            raise ValueError("Provide five amplitudes with nonzero forcing")
        if not np.isfinite((*self.amplitudes, self.transport, self.frequency)).all():
            raise ValueError("System parameters must be finite")
        if self.transport <= 0 or self.frequency <= 0:
            raise ValueError("Transport and frequency must be positive")
        if (
            self.family != "diffusion"
            and np.isclose(
                self.transport * np.linalg.norm(MODES, axis=1), self.frequency
            ).any()
        ):
            raise ValueError("Resonant forcing is unsupported")


class Fields(NamedTuple):
    forcing: NDArray[np.float64]
    operators: NDArray[np.float64]


def sample_system(random: np.random.Generator, family: Family) -> System:
    interval = (0.2, 1.0) if family == "diffusion" else (1.0, 2.0)
    return System(
        family,
        random.uniform(*interval),
        random.uniform(0.5, 1.2),
        tuple(random.uniform(-1, 1, len(MODES))),
    )
