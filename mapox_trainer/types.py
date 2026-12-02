from beartype import BeartypeConf, beartype
from jaxtyping import jaxtyped

# Checks the annotations of the function it decorates against the arguments and
# the return value of every call. Under a jax transform that is once, with the
# tracers, so it goes beneath `jax.jit` and the like, directly on the function.
# An int is taken where a float is annotated, as the configs are full of them.
typechecked = jaxtyped(typechecker=beartype(conf=BeartypeConf(is_pep484_tower=True)))
