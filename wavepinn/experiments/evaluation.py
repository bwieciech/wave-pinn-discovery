from dataclasses import dataclass
from typing import Iterator, Tuple

import jax
import numpy as np
from jax import Array
from numpy.typing import NDArray

from wavepinn.data.observations import Episode, Sampling, sample_episode
from wavepinn.data.systems import System, sample_system
from wavepinn.experiments.metrics import Scores, reference_coefficients, score
from wavepinn.physics.moments import observation_moments
from wavepinn.training.gates import DeepSets, gate_logits
from wavepinn.training.inner import Fit, FitSettings, fit_pinn
from wavepinn.training.pinn import predict


@dataclass(frozen=True)
class Result:
    system: System
    noise: float
    mask: NDArray[np.bool_]
    fit: Fit
    scores: Scores


compiled_fit = jax.jit(fit_pinn, static_argnames=("settings",))


def evaluate(
    key: Array,
    system: System,
    episode: Episode,
    noise: float,
    selector: DeepSets,
    settings: FitSettings,
) -> Result:
    moments = observation_moments(episode.inputs.support)
    mask = gate_logits(selector, moments) > 0
    fit = compiled_fit(key, episode.inputs, mask, settings, moments)
    prediction = predict(fit.network, episode.query[:, :3])
    scores = score(
        reference_coefficients(system),
        np.asarray(mask),
        np.asarray(fit.coefficients),
        np.asarray(prediction),
        episode.query[:, 4],
    )
    return Result(system, noise, np.asarray(mask), fit, scores)


def benchmark(
    seed: int,
    repeats: int,
    selector: DeepSets,
    settings: FitSettings,
    sampling: Sampling = Sampling(),
    levels: Tuple[float, ...] = (0.0, 0.01, 0.05),
) -> Iterator[Result]:
    for repeat in np.random.SeedSequence(seed).spawn(repeats):
        system_seed, point_seed, network_seed = repeat.generate_state(3)
        for family in ("wave", "diffusion", "harmonic"):
            # Match forcing, points, noise draws and initial weights across noise levels.
            system = sample_system(np.random.default_rng(system_seed), family)
            for noise in levels:
                episode = sample_episode(
                    np.random.default_rng(point_seed), system, sampling, noise
                )
                yield evaluate(
                    jax.random.key(network_seed),
                    system,
                    episode,
                    noise,
                    selector,
                    settings,
                )
