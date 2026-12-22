from typing import NamedTuple

import jax
import numpy as np
from numpy.typing import NDArray

from wavepinn.data.observations import Episode, Sampling, sample_episode
from wavepinn.data.systems import sample_system
from wavepinn.physics.moments import observation_moments


class Task(NamedTuple):
    episode: Episode
    moments: NDArray[np.float32]


def training_batches(
    seed: int,
    steps: int,
    pairs: int,
    sampling: Sampling = Sampling(),
    noise: float = 0.0,
) -> Task:
    if min(steps, pairs) < 1:
        raise ValueError("Use at least one update and one pair of tasks")
    random = np.random.default_rng(seed)
    tasks = []
    for _ in range(steps * pairs):
        for family in ("wave", "diffusion"):
            episode = sample_episode(
                random, sample_system(random, family), sampling, noise
            )
            tasks.append(Task(episode, observation_moments(episode.inputs.support)))
    return jax.tree.map(
        lambda *rows: np.stack(rows).reshape(steps, 2 * pairs, *rows[0].shape),
        *tasks,
    )
