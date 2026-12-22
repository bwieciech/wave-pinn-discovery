from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple, Tuple

import jax
import jax.numpy as jnp
import optax
from jax import Array

from wavepinn.data.observations import Inputs
from wavepinn.training.evidence import estimate_coefficients
from wavepinn.training.operators import operator_library
from wavepinn.training.pinn import Network, initialize_network, predict


@dataclass(frozen=True)
class FitSettings:
    width: int = 24
    steps: int = 40
    learning_rate: float = 0.005
    coefficient_rate: float = 0.0001
    physics_weight: float = 0.2
    initial_weight: float = 1.0

    def __post_init__(self) -> None:
        if not all(
            map(
                isfinite,
                (
                    self.learning_rate,
                    self.coefficient_rate,
                    self.physics_weight,
                    self.initial_weight,
                ),
            )
        ):
            raise ValueError("Training hyperparameters must be finite")
        if (
            min(self.width, self.steps) < 1
            or min(self.learning_rate, self.coefficient_rate) <= 0
        ):
            raise ValueError("Width, steps and learning rates must be positive")
        if min(self.physics_weight, self.initial_weight) < 0:
            raise ValueError("Loss weights must be nonnegative")


class Fit(NamedTuple):
    network: Network
    coefficients: Array


def prediction_error(network: Network, observations: Array) -> Array:
    error = predict(network, observations[:, :3]) - observations[:, 4]
    return jnp.mean(error**2)


def inner_loss(fit: Fit, inputs: Inputs, mask: Array, settings: FitSettings) -> Array:
    library = operator_library(fit.network, inputs.collocation[:, :3])
    residual = library @ (mask * fit.coefficients) - inputs.collocation[:, 3]
    return (
        prediction_error(fit.network, inputs.support)
        + settings.initial_weight * prediction_error(fit.network, inputs.initial)
        + settings.physics_weight * jnp.mean(residual**2)
    )


def fit_pinn(
    key: Array,
    inputs: Inputs,
    mask: Array,
    settings: FitSettings,
    moments: Array,
) -> Fit:
    estimated = estimate_coefficients(moments, mask)
    initial = Fit(
        initialize_network(key, settings.width),
        jnp.where(mask > 0, estimated, 0.05),
    )
    # eps_root keeps meta-gradients finite at zero inner gradients.
    optimizer = optax.scale_by_adam(eps_root=1e-8)

    def step(
        state: Tuple[Fit, optax.OptState], _: None
    ) -> Tuple[Tuple[Fit, optax.OptState], None]:
        fit, moments = state
        gradients = jax.grad(inner_loss)(fit, inputs, mask, settings)
        updates, moments = optimizer.update(gradients, moments)
        network = jax.tree.map(
            lambda value, update: value - settings.learning_rate * update,
            fit.network,
            updates.network,
        )
        coefficients = (
            fit.coefficients - settings.coefficient_rate * updates.coefficients
        )
        return (Fit(network, coefficients), moments), None

    (fitted, _), _ = jax.lax.scan(
        step, (initial, optimizer.init(initial)), xs=None, length=settings.steps
    )
    return fitted
