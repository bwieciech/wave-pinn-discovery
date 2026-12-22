from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from wavepinn.data.systems import System


@dataclass(frozen=True)
class Scores:
    exact: bool
    relative_coefficients: float
    relative_future: float
    false_positives: NDArray[np.bool_]
    missed: NDArray[np.bool_]


def reference_coefficients(system: System) -> NDArray[np.float32]:
    diffusion = system.family == "diffusion"
    transport = system.transport if diffusion else system.transport**2
    return np.array(
        [0, diffusion, not diffusion, -transport, -transport, 0, 0], dtype=np.float32
    )


def relative_error(estimate: np.ndarray, target: np.ndarray) -> float:
    magnitude = np.linalg.norm(target)
    if magnitude == 0:
        raise ValueError("Relative error is undefined for a zero target")
    return float(np.linalg.norm(estimate - target) / magnitude)


def score(
    reference: np.ndarray,
    mask: np.ndarray,
    coefficients: np.ndarray,
    prediction: np.ndarray,
    future: np.ndarray,
) -> Scores:
    expected = reference != 0
    return Scores(
        np.array_equal(mask, expected),
        relative_error(mask * coefficients, reference),
        relative_error(prediction, future),
        mask & ~expected,
        expected & ~mask,
    )
