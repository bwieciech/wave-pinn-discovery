from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple, Tuple

import jax
import jax.numpy as jnp
import optax
from jax import Array

from wavepinn.training.batches import Task
from wavepinn.training.evidence import term_targets
from wavepinn.training.gates import (
    DeepSets,
    binary_concrete,
    gate_logits,
    initialize_selector,
)
from wavepinn.training.inner import FitSettings, fit_pinn, prediction_error


@dataclass(frozen=True)
class MetaSettings:
    temperature: float = 0.8
    sparsity: float = 0.0002
    learning_rate: float = 0.015
    guidance: float = 0.05
    contribution_scale: float = 0.035

    def __post_init__(self) -> None:
        if not all(
            map(
                isfinite,
                (
                    self.temperature,
                    self.sparsity,
                    self.learning_rate,
                    self.guidance,
                    self.contribution_scale,
                ),
            )
        ):
            raise ValueError("Training hyperparameters must be finite")
        if (
            min(self.temperature, self.learning_rate, self.contribution_scale) <= 0
            or min(self.sparsity, self.guidance) < 0
        ):
            raise ValueError("Use positive scales and nonnegative loss weights")


class History(NamedTuple):
    selector: DeepSets
    losses: Array
    probabilities: Array


def episode_loss(
    selector: DeepSets,
    key: Array,
    task: Task,
    inner: FitSettings,
    outer: MetaSettings,
) -> Tuple[Array, Array]:
    gate_key, network_key = jax.random.split(key)
    episode, moments = task
    logits = gate_logits(selector, moments)
    uniform = jax.random.uniform(gate_key, logits.shape)
    mask = binary_concrete(logits, uniform, outer.temperature)
    fit = fit_pinn(network_key, episode.inputs, mask, inner, moments)
    error = prediction_error(fit.network, episode.query)
    targets = term_targets(moments, outer.contribution_scale)
    guidance = optax.sigmoid_binary_cross_entropy(logits, targets).sum()
    loss = error + outer.sparsity * mask.sum() + outer.guidance * guidance
    return loss, jax.nn.sigmoid(logits)


def train_selector(
    key: Array,
    batches: Task,
    inner: FitSettings = FitSettings(),
    outer: MetaSettings = MetaSettings(),
) -> History:
    initial_key, training_key = jax.random.split(key)
    selector = initialize_selector(initial_key)
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0), optax.adam(outer.learning_rate)
    )

    def objective(
        parameters: DeepSets, batch: Task, keys: Array
    ) -> Tuple[Array, Array]:
        losses, probabilities = jax.vmap(episode_loss, (None, 0, 0, None, None))(
            parameters, keys, batch, inner, outer
        )
        return losses.mean(), probabilities

    def update(
        state: Tuple[DeepSets, optax.OptState], data: Tuple[Task, Array]
    ) -> Tuple[Tuple[DeepSets, optax.OptState], Tuple[Array, Array]]:
        parameters, moments = state
        batch, keys = data
        metrics, gradient = jax.value_and_grad(objective, has_aux=True)(
            parameters, batch, keys
        )
        updates, moments = optimizer.update(gradient, moments)
        return (optax.apply_updates(parameters, updates), moments), metrics

    keys = jax.random.split(training_key, batches.episode.query.shape[:2])
    (trained, _), (losses, probabilities) = jax.lax.scan(
        update, (selector, optimizer.init(selector)), (batches, keys)
    )
    return History(trained, losses, probabilities)
