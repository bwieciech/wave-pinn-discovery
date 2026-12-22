from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from wavepinn.data.systems import MODES


class Network(NamedTuple):
    frequencies: Array
    phases: Array
    weights: Array
    bias: Array


def initialize_network(key: Array, width: int) -> Network:
    frequency_key, phase_key, weight_key = jax.random.split(key, 3)
    return Network(
        jax.random.uniform(frequency_key, (width,), maxval=6.5),
        jax.random.uniform(phase_key, (width,), maxval=2 * jnp.pi),
        0.01 * jax.random.normal(weight_key, (width, len(MODES))),
        jnp.zeros(len(MODES)),
    )


def amplitudes(network: Network, time: Array) -> Array:
    hidden = jnp.sin(time * network.frequencies + network.phases)
    return hidden @ network.weights + network.bias


def spatial_basis(position: Array) -> Array:
    horizontal, vertical = jnp.asarray(MODES).T
    return jnp.sin(horizontal * position[0]) * jnp.sin(vertical * position[1])


def predict(network: Network, points: Array) -> Array:
    return jax.vmap(lambda point: spatial_basis(point) @ amplitudes(network, point[2]))(
        points
    )
