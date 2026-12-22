import numpy as np

from wavepinn.data.systems import System
from wavepinn.experiments.evaluation import Result
from wavepinn.experiments.metrics import Scores
from wavepinn.interactive.simulation import WaveMovie
from wavepinn.training.inner import Fit
from wavepinn.training.pinn import Network


def example_result() -> Result:
    system = System("wave", 1.5, 0.9, (0.0, -1.0, 0.0, 0.0, 0.0))
    network = Network(
        np.array([2.0]), np.zeros(1), np.array([[0.0, 0.0, 0.5, 0.0, 0.0]]), np.zeros(5)
    )
    coefficients = np.array([0.05, 0.05, 0.99, -2.14, -2.22, 0.05, 0.05])
    mask = np.array([False, False, True, True, True, False, False])
    scores = Scores(True, 0.04, 0.062, np.zeros(7, bool), np.zeros(7, bool))
    return Result(system, 0.0, mask, Fit(network, coefficients), scores)


def example_movie() -> WaveMovie:
    values = np.arange(12, dtype=float).reshape(3, 2, 2)
    return WaveMovie(
        example_result(),
        np.array([0.0, 1.0, 2.0]),
        values,
        -2 * values.astype(np.float32),
    )
