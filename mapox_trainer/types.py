from typing import NamedTuple

from beartype import BeartypeConf, beartype
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import jaxtyped


class ModuleContext(NamedTuple):
    dtype: DTypeLike
    param_dtype: DTypeLike
    kernel_init: nnx.Initializer


# Checks the annotations of the function it decorates against the arguments and
# the return value of every call. Under a jax transform that is once, with the
# tracers, so it goes beneath `jax.jit` and the like, directly on the function.
# An int is taken where a float is annotated, as the configs are full of them.
typechecked = jaxtyped(typechecker=beartype(conf=BeartypeConf(is_pep484_tower=True)))
