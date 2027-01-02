import jax.numpy as jnp
import pytest

from mapox_trainer.model.network import get_dtype


@pytest.mark.parametrize(
    ("name", "dtype"),
    [
        ("float32", jnp.float32),
        ("bfloat16", jnp.bfloat16),
        ("float16", jnp.float16),
    ],
)
def test_get_dtype(name: str, dtype):
    assert get_dtype(name) == dtype
