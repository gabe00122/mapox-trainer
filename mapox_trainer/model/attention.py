import functools
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from flax import nnx
from jaxtyping import Array, Float, Integer

from mapox_trainer.config import AttentionConfig
from mapox_trainer.model import positional_embeddings
from mapox_trainer.types import ModuleContext, typechecked


class KVCache(NamedTuple):
    key: Float[Array, "B Window KVHeads HeadDim"]
    value: Float[Array, "B Window KVHeads HeadDim"]


class AttentionBlock(nnx.Module):
    def __init__(
        self,
        d_model: int,
        config: AttentionConfig,
        *,
        max_seq_length: int,
        attention_impl: Literal["xla", "cudnn"] | None = None,
        ctx: ModuleContext,
        rngs: nnx.Rngs,
    ):
        super().__init__()

        self._config = config

        self.d_model = d_model
        self.max_seq_length = max_seq_length
        self.attention_impl: Literal["xla", "cudnn"] = (
            attention_impl
            if attention_impl is not None
            else ("cudnn" if jax.default_backend() == "gpu" else "xla")
        )
        self.dtype = ctx.dtype
        self.param_dtype = ctx.param_dtype

        if self.d_model % self._config.num_heads != 0:
            raise ValueError(
                f"Memory dimension ({self.d_model}) must be divisible by "
                f"'num_heads' heads ({self._config.num_heads})."
            )

        proj = functools.partial(
            nnx.LinearGeneral,
            in_features=self.d_model,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=ctx.kernel_init,
            rngs=rngs,
        )
        self.q_proj = proj(
            out_features=(self._config.num_heads, self._config.head_dim)
        )
        self.k_proj = proj(
            out_features=(self._config.num_kv_heads, self._config.head_dim)
        )
        self.v_proj = proj(
            out_features=(self._config.num_kv_heads, self._config.head_dim)
        )

        self.out = nnx.LinearGeneral(
            in_features=(self._config.num_heads, self._config.head_dim),
            out_features=self.d_model,
            axis=(-2, -1),
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=nnx.initializers.zeros_init(),
            rngs=rngs,
        )

        self.key_sink = nnx.Param(ctx.kernel_init(
            key=rngs(),
            shape=(self._config.num_kv_heads, self._config.head_dim),
            dtype=ctx.param_dtype,
        ))
        self.value_sink = nnx.Param(ctx.kernel_init(
            key=rngs(),
            shape=(self._config.num_kv_heads, self._config.head_dim),
            dtype=ctx.param_dtype,
        ))

    def _prepend_sink(self, key: jax.Array, value: jax.Array) -> tuple[jax.Array, jax.Array]:
        sink_shape = (key.shape[0], 1, *key.shape[2:])
        key_sink = jnp.broadcast_to(self.key_sink[None, None, ...].astype(self.dtype), sink_shape)
        value_sink = jnp.broadcast_to(self.value_sink[None, None, ...].astype(self.dtype), sink_shape)
        return (
            jnp.concatenate([key_sink, key], axis=1),
            jnp.concatenate([value_sink, value], axis=1),
        )

    def initialize_carry(self, batch_size: int, rngs: nnx.Rngs | None) -> KVCache:
        shape = (batch_size, self.max_seq_length, self._config.num_kv_heads, self._config.head_dim)
        key = jnp.zeros(shape, dtype=self.dtype)
        value = jnp.zeros(shape, dtype=self.dtype)

        key, value = self._prepend_sink(key, value)
        return KVCache(key, value)

    @typechecked
    def update_kv_cache(
        self,
        kv_cache: KVCache,
        seq_pos: Integer[Array, "#B T"],
        key: Float[Array, "B T KVHeads HeadDim"],
        value: Float[Array, "B T KVHeads HeadDim"],
    ) -> KVCache:
        pos = (seq_pos[0, 0] % self.max_seq_length) + 1

        key = jax.lax.dynamic_update_slice(kv_cache.key, key, (0, pos, 0, 0))
        value = jax.lax.dynamic_update_slice(kv_cache.value, value, (0, pos, 0, 0))

        return KVCache(key, value)

    @typechecked
    def __call__(
        self,
        inputs: Float[Array, "B T D"],
        seq_pos: Integer[Array, "#B T"],
        kv_cache: KVCache | None = None,
        inference: bool = False,
    ) -> tuple[Float[Array, "B T D"], KVCache | None]:
        batch = inputs.shape[0]

        rope = lambda x, pos: positional_embeddings.apply_rope(
            x, pos, self._config.head_dim, self._config.rope_max_wavelength
        )

        query = rope(self.q_proj(inputs), seq_pos)

        if kv_cache is None:
            inputs_tail = inputs[:, :-1]
            key = rope(self.k_proj(inputs_tail), seq_pos[:, :-1])
            value = self.v_proj(inputs_tail)
            key, value = self._prepend_sink(key, value)
        else:
            key, value = kv_cache

        is_decoding = inference and kv_cache is not None
        kv_length = jnp.full(
            (batch,), jnp.minimum(seq_pos[0, 0] + 1, self.max_seq_length + 1)
        ) if is_decoding else None

        x = jax.nn.dot_product_attention(
            query,
            key,
            value,
            key_value_seq_lengths=kv_length,
            is_causal=not is_decoding,
            implementation=self.attention_impl,
        )

        out = self.out(x)

        if is_decoding:
            new_key = rope(self.k_proj(inputs), seq_pos)
            new_value = self.v_proj(inputs)
            return out, self.update_kv_cache(kv_cache, seq_pos, new_key, new_value)

        return out, KVCache(key, value)
