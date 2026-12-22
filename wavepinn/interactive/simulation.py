from dataclasses import dataclass

import jax
import numpy as np
from numpy.typing import NDArray

from wavepinn.data.observations import Sampling, sample_episode
from wavepinn.data.solutions import exact_fields
from wavepinn.data.systems import System
from wavepinn.experiments.evaluation import Result, evaluate
from wavepinn.training.gates import DeepSets
from wavepinn.training.inner import FitSettings
from wavepinn.training.pinn import predict


@dataclass(frozen=True)
class WaveMovie:
    result: Result
    times: NDArray[np.float64]
    truth: NDArray[np.float64]
    prediction: NDArray[np.float32]


def wave_movie(
    result: Result, horizon: float, frames: int = 61, resolution: int = 64
) -> WaveMovie:
    times = np.linspace(0, horizon, frames)
    space = np.linspace(0, np.pi, resolution)
    time, y, x = np.meshgrid(times, space, space, indexing="ij")
    points = np.column_stack((x.ravel(), y.ravel(), time.ravel()))
    truth = exact_fields(result.system, points).operators[:, 0].reshape(time.shape)
    prediction = np.asarray(predict(result.fit.network, points)).reshape(time.shape)
    return WaveMovie(result, times, truth, prediction)


def fit_wave(
    system: System,
    noise: float,
    selector: DeepSets,
    settings: FitSettings,
    sampling: Sampling,
    seed: int,
) -> Result:
    point_seed, network_seed = np.random.SeedSequence(seed).generate_state(2)
    episode = sample_episode(np.random.default_rng(point_seed), system, sampling, noise)
    return evaluate(
        jax.random.key(network_seed), system, episode, noise, selector, settings
    )
