import jax
import jax.numpy as jnp
from jax import Array


def moment_features(moments: Array) -> Array:
    # Sum pooling of row outer products is invariant to row order and
    # simultaneous sign changes in the forcing and response.
    lengths = jnp.maximum(jnp.linalg.norm(moments, axis=0), 1e-8)
    normalized = moments / lengths
    correlations = normalized.T @ normalized
    relative_scales = jnp.log(lengths[:-1] / lengths[-1])
    return jnp.concatenate((relative_scales, correlations.ravel()))


def estimate_coefficients(moments: Array, mask: Array) -> Array:
    # The discrete least-squares initialization is outside the inner unroll.
    library = moments[:, :-1] * jax.lax.stop_gradient(mask)
    return jnp.linalg.pinv(library, rtol=1e-5) @ moments[:, -1]


def term_targets(moments: Array, scale: float) -> Array:
    library, forcing = moments[:, :-1], moments[:, -1]
    coefficients = estimate_coefficients(moments, jnp.ones(library.shape[1]))
    contribution = jnp.linalg.norm(library * coefficients, axis=0)
    threshold = scale * jnp.maximum(jnp.linalg.norm(forcing), 1e-8)
    return contribution / (contribution + threshold)
