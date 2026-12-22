from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from wavepinn.data.systems import OPERATORS
from wavepinn.training.evidence import moment_features


class DeepSets(NamedTuple):
    encoder: Array
    hidden: Array
    decoder: Array
    bias: Array


def initialize_selector(key: Array, width: int = 32) -> DeepSets:
    count = len(OPERATORS)
    features = count + (count + 1) ** 2
    encoder_key, hidden_key, decoder_key = jax.random.split(key, 3)
    return DeepSets(
        jax.random.normal(encoder_key, (features, width)) / jnp.sqrt(features),
        jax.random.normal(hidden_key, (width, width)) / jnp.sqrt(width),
        jax.random.normal(decoder_key, (width, count)) / jnp.sqrt(width),
        jnp.zeros(count),
    )


def gate_logits(selector: DeepSets, moments: Array) -> Array:
    encoded = jnp.tanh(moment_features(moments) @ selector.encoder)
    return jnp.tanh(encoded @ selector.hidden) @ selector.decoder + selector.bias


def binary_concrete(logits: Array, uniform: Array, temperature: float) -> Array:
    perturbed = logits + jnp.log(uniform) - jnp.log1p(-uniform)
    relaxed = jax.nn.sigmoid(perturbed / temperature)
    hard = (perturbed > 0).astype(relaxed.dtype)
    return hard + (relaxed - jax.lax.stop_gradient(relaxed))
