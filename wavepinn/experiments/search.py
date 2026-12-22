from itertools import product
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from wavepinn.data.observations import Episode
from wavepinn.data.systems import OPERATORS
from wavepinn.physics.moments import observation_moments
from wavepinn.training.inner import FitSettings, fit_pinn, prediction_error


class Ranking(NamedTuple):
    masks: Array
    errors: Array
    objectives: Array


def enumerate_masks(
    key: Array, validation: Episode, settings: FitSettings, sparsity: float
) -> Ranking:
    moments = observation_moments(validation.inputs.support)
    masks = jnp.asarray(list(product((False, True), repeat=len(OPERATORS))))

    def evaluate(mask: Array) -> Array:
        fit = fit_pinn(key, validation.inputs, mask, settings, moments)
        return prediction_error(fit.network, validation.query)

    errors = jax.lax.map(evaluate, masks)
    objectives = errors + sparsity * masks.sum(axis=1)
    order = jnp.argsort(objectives)
    return Ranking(masks[order], errors[order], objectives[order])
