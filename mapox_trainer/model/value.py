from typing import Protocol, runtime_checkable

import optax
from einops import rearrange
from flax import nnx
from jax import numpy as jnp
from jax.scipy.stats import norm
from jaxtyping import Array, Float, Float32

from mapox_trainer.config import HlGaussConfig, MseCriticConfig
from mapox_trainer.types import typechecked


@runtime_checkable
class ValueRepresentation(Protocol):
    def __getitem__(self, idx) -> ValueRepresentation: ...

    def value(self) -> Float[Array, "*Lead"]: ...

    def loss(self, target: Float[Array, "*Lead"]) -> Float[Array, "*Lead"]: ...


@typechecked
def calculate_supports(
    config: HlGaussConfig,
) -> tuple[Float32[Array, "1 Edges"], Float32[Array, " Bins"]]:
    support = jnp.linspace(
        config.min, config.max, config.n_logits + 1, dtype=jnp.float32
    )
    centers = (support[:-1] + support[1:]) / 2
    support = support[None, :]

    return support, centers


class HlGaussValueRepresentation:
    @typechecked
    def __init__(self, config: HlGaussConfig, logits: Float[Array, "*Lead Bins"]):
        self.config = config
        self.logits = logits

    def __getitem__(self, idx):
        return HlGaussValueRepresentation(self.config, self.logits[idx])

    @typechecked
    def value(self) -> Float[Array, "*Lead"]:
        _, centers = calculate_supports(self.config)
        probs = nnx.softmax(self.logits, axis=-1)
        return (probs * centers).sum(-1)

    @typechecked
    def loss(self, target: Float[Array, "B T"]) -> Float[Array, "B T"]:
        b, t = target.shape
        supports, _ = calculate_supports(self.config)

        logits = rearrange(self.logits, "b t l -> (b t) l")
        target = rearrange(target, "b t -> (b t)")

        targets = jnp.clip(target, self.config.min, self.config.max)

        cdf_evals = norm.cdf(supports, loc=targets[:, None], scale=self.config.sigma)

        z = cdf_evals[:, -1] - cdf_evals[:, 0]

        bin_probs = cdf_evals[:, 1:] - cdf_evals[:, :-1]

        target_probs = bin_probs / z[:, None]

        loss = optax.softmax_cross_entropy(logits, target_probs, axis=-1)
        return loss.reshape(b, t)


class HlGaussHead(nnx.Module):
    def __init__(
        self,
        in_features: int,
        config: HlGaussConfig,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self._config = config
        self.dense = nnx.Linear(
            in_features,
            config.n_logits,
            dtype=jnp.bfloat16,
            param_dtype=jnp.float32,
            rngs=rngs,
        )

    @typechecked
    def __call__(self, x: Float[Array, "*Lead D"]) -> ValueRepresentation:
        x = self.dense(x).astype(jnp.float32)
        return HlGaussValueRepresentation(self._config, x)


class MseValueRepresentation:
    @typechecked
    def __init__(self, values: Float[Array, "*Lead"]):
        self.values = values

    def __getitem__(self, idx):
        return MseValueRepresentation(self.values[idx])

    @typechecked
    def value(self) -> Float[Array, "*Lead"]:
        return jnp.astype(self.values, jnp.float32)

    @typechecked
    def loss(self, target: Float[Array, "*Lead"]) -> Float[Array, "*Lead"]:
        return 0.5 * jnp.square(self.values - target)


class MseHead(nnx.Module):
    def __init__(
        self,
        in_features: int,
        config: MseCriticConfig,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self._config = config
        self.dense = nnx.Linear(
            in_features,
            1,
            dtype=jnp.bfloat16,
            param_dtype=jnp.float32,
            rngs=rngs,
        )

    @typechecked
    def __call__(self, x: Float[Array, "*Lead D"]) -> ValueRepresentation:
        x = self.dense(x).squeeze(axis=-1)
        return MseValueRepresentation(x)
