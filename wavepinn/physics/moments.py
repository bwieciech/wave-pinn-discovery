import numpy as np
from numpy.polynomial.legendre import Legendre, legvander
from numpy.typing import NDArray

from wavepinn.data.systems import MODES

TEMPORAL_DEGREE = 10


def integration_weights() -> NDArray[np.float64]:
    # Both the window and its slope vanish at the endpoints. Integration by
    # parts transfers time derivatives to the test functions, even for noisy U.
    window = (1 - Legendre.basis(1) ** 2) ** 2
    tests = [window * Legendre.basis(index) for index in range(5)]
    weights = np.zeros((3, len(tests), TEMPORAL_DEGREE + 1))
    for order, block in enumerate(weights):
        for row, test in zip(block, tests):
            coefficients = test.deriv(order).coef
            row[: len(coefficients)] = (
                coefficients * 2 / (2 * np.arange(len(coefficients)) + 1)
            )
    return weights


INTEGRALS = integration_weights()


def observation_moments(support: NDArray[np.float32]) -> NDArray[np.float32]:
    x, y, time, forcing, field = np.asarray(support, dtype=float).T
    half_interval = time.max() / 2
    if half_interval <= 0:
        raise ValueError("Support must include positive times")
    horizontal, vertical = np.asarray(MODES).T
    space = np.sin(x[:, None] * horizontal) * np.sin(y[:, None] * vertical)
    temporal = legvander(time / half_interval - 1, TEMPORAL_DEGREE)
    basis = (space[:, :, None] * temporal[:, None, :]).reshape(len(x), -1)
    fit, _, rank, _ = np.linalg.lstsq(
        basis, np.column_stack((field, forcing)), rcond=None
    )
    if rank < basis.shape[1]:
        raise ValueError("Need at least 55 independent early observations")
    values, force = fit.T.reshape(2, len(MODES), -1)
    displacement, velocity, acceleration = values @ INTEGRALS.transpose(0, 2, 1)
    columns = [
        displacement,
        -velocity / half_interval,
        acceleration / half_interval**2,
        -horizontal[:, None] ** 2 * displacement,
        -vertical[:, None] ** 2 * displacement,
        horizontal[:, None] ** 4 * displacement,
        vertical[:, None] ** 4 * displacement,
        force @ INTEGRALS[0].T,
    ]
    return np.column_stack([column.ravel() for column in columns]).astype(np.float32)
