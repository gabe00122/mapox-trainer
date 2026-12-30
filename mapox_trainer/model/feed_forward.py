import functools
from collections.abc import Callable

import jax
from flax import nnx
from jax import numpy as jnp
from jaxtyping import Array, Float

from mapox_trainer.config import ActivationType
from mapox_trainer.types import ModuleContext, typechecked


def parse_activation_fn(activation_name: str) -> Callable[[jax.Array], jax.Array]:
    match activation_name:
        case "relu":
            return jax.nn.relu
        case "relu2":
            # squared relu (primer, arXiv 2109.08668)
            return lambda x: jnp.square(jax.nn.relu(x))
        case "mish":
            return jax.nn.mish
        case "gelu":
            return jax.nn.gelu
        case "silu":
            return jax.nn.silu
        case _:
            raise ValueError(f"Activation function {activation_name} not recognized")


class FFBlock(nnx.Module):
    def __init__(
        self,
        in_size: int,
        inner_size: int,
        out_size: int,
        activation: ActivationType,
        *,
        ctx: ModuleContext,
        zero_init_out: bool = True,
        rngs: nnx.Rngs,
    ):
        linear = functools.partial(
            nnx.Linear,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            rngs=rngs,
        )

        self.activation = parse_activation_fn(activation)
        self.up_proj = linear(in_size, inner_size, kernel_init=ctx.kernel_init)
        self.down_proj = linear(
            inner_size,
            out_size,
            kernel_init=(
                nnx.initializers.zeros_init() if zero_init_out else ctx.kernel_init
            ),
        )

    @typechecked
    def __call__(self, inputs: Float[Array, "*Lead D"]) -> Float[Array, "*Lead O"]:
        x = self.up_proj(inputs)
        x = self.activation(x)
        out = self.down_proj(x)
        return out


class GLUBlock(nnx.Module):
    def __init__(
        self,
        in_size: int,
        inner_size: int,
        out_size: int,
        activation: ActivationType,
        *,
        ctx: ModuleContext,
        zero_init_out: bool = True,
        rngs: nnx.Rngs,
    ):
        linear = functools.partial(
            nnx.Linear,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            rngs=rngs,
        )

        self.activation = parse_activation_fn(activation)
        self.up_proj = linear(in_size, inner_size, kernel_init=ctx.kernel_init)
        self.up_gate = linear(in_size, inner_size, kernel_init=ctx.kernel_init)
        self.down_proj = linear(
            inner_size,
            out_size,
            kernel_init=(
                nnx.initializers.zeros_init() if zero_init_out else ctx.kernel_init
            ),
        )

    @typechecked
    def __call__(self, inputs: Float[Array, "*Lead D"]) -> Float[Array, "*Lead O"]:
        x = self.up_proj(inputs)
        gate = self.up_gate(inputs)
        x = self.activation(x) * gate
        out = self.down_proj(x)
        return out
