"""Tests for the runtime shape and dtype checks.

The annotations are only worth something if a wrong array is refused, under
jit as well, and a right one never is.
"""

from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

from mapox_trainer.model.positional_embeddings import apply_rope
from mapox_trainer.model.value import MseValueRepresentation
from mapox_trainer.rollout import lambda_returns


def rollout_arrays(
    batch: int, steps: int, bootstrap: int = 1
) -> tuple[jax.Array, jax.Array, jax.Array]:
    rewards = jnp.zeros((batch, steps), jnp.float32)
    terminated = jnp.zeros((batch, steps), jnp.bool_)
    values = jnp.zeros((batch, steps + bootstrap), jnp.float32)
    return rewards, terminated, values


def test_accepts_the_annotated_shapes():
    rewards, terminated, values = rollout_arrays(2, 4)

    returns = lambda_returns(rewards, terminated, values, 0.9, 0.9)

    assert returns.shape == (2, 4)


def test_refuses_sizes_that_disagree_between_arguments():
    # the values are missing the entry that bootstraps the last turn
    rewards, terminated, values = rollout_arrays(2, 4, bootstrap=0)

    with pytest.raises(TypeCheckError, match=r"parameter 'values'[\s\S]*B T\+1"):
        lambda_returns(rewards, terminated, values, 0.9, 0.9)


def test_refuses_the_wrong_dtype():
    rewards, terminated, values = rollout_arrays(2, 4)

    with pytest.raises(
        TypeCheckError, match=r"parameter 'next_terminated'[\s\S]*Bool\[Array"
    ):
        lambda_returns(rewards, terminated.astype(jnp.float32), values, 0.9, 0.9)


def test_refuses_an_array_that_is_not_jax():
    inputs = np.zeros((1, 4, 2, 8), np.float32)

    with pytest.raises(TypeCheckError, match=r"parameter 'inputs'[\s\S]*\(numpy\)"):
        apply_rope(cast(Any, inputs), jnp.arange(4)[None, :], head_dim=8)


def test_checks_the_tracers_under_jit():
    @jax.jit
    def returns(rewards, terminated, values):
        return lambda_returns(rewards, terminated, values, 0.9, 0.9)

    assert returns(*rollout_arrays(2, 4)).shape == (2, 4)
    with pytest.raises(TypeCheckError):
        returns(*rollout_arrays(2, 4, bootstrap=0))


def test_sizes_are_not_carried_over_to_the_next_call():
    """A name is bound for one call: the next is free to bind another size."""
    for shape in [(2, 4), (1, 2), (3, 3), (5,)]:
        values = jnp.zeros(shape)

        assert MseValueRepresentation(values).value().shape == shape
