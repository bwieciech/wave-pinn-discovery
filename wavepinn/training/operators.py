from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
from jax import Array

from wavepinn.training.pinn import Network, amplitudes, spatial_basis


def directional_derivative(
    function: Callable[[Array], Array], direction: Array
) -> Callable[[Array], Array]:
    return lambda point: jax.jvp(function, (point,), (direction,))[1]


def spatial_operators(position: Array) -> Array:
    def derivatives(axis: Array) -> Array:
        first = directional_derivative(spatial_basis, axis)
        second = directional_derivative(first, axis)
        third = directional_derivative(second, axis)
        fourth = directional_derivative(third, axis)
        return jnp.stack((second(position), fourth(position)))

    return jax.vmap(derivatives, out_axes=1)(jnp.eye(2, dtype=position.dtype)).reshape(
        4, -1
    )


def operator_library(network: Network, points: Array) -> Array:
    def operators(point: Array) -> Array:
        position, time = point[:2], point[2]
        field = partial(amplitudes, network)
        velocity = directional_derivative(field, jnp.ones_like(time))
        acceleration = directional_derivative(velocity, jnp.ones_like(time))
        values = field(time)
        temporal = jnp.stack((values, velocity(time), acceleration(time)))
        return jnp.concatenate(
            (temporal @ spatial_basis(position), spatial_operators(position) @ values)
        )

    return jax.vmap(operators)(points)
