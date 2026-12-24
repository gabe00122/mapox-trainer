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


    def initialize_carry(self, batch_size: int, rngs: nnx.Rngs | None) -> KVCache:
        shape = (batch_size, self.max_seq_length, self._config.num_kv_heads, self._config.head_dim)
        key = jnp.zeros(shape, dtype=self.dtype)
        value = jnp.zeros(shape, dtype=self.dtype)
        return KVCache(key, value)

    @typechecked
    def update_kv_cache(
        self,
        kv_cache: KVCache,
        seq_pos: Integer[Array, "#B T"],
        key: Float[Array, "B T KVHeads HeadDim"],
        value: Float[Array, "B T KVHeads HeadDim"],
    ) -> KVCache:
        pos = seq_pos[0, 0] % self.max_seq_length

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

        rope = lambda x: positional_embeddings.apply_rope(
            x, seq_pos, self._config.head_dim, self._config.rope_max_wavelength
        )

        query = rope(self.q_proj(inputs))

        if not inference and kv_cache is not None:
            # override the kv cache with one passed in
            key, value = kv_cache
        else:
            key = rope(self.k_proj(inputs))
            value = self.v_proj(inputs)
            if kv_cache is not None:
                key, value = self.update_kv_cache(kv_cache, seq_pos, key, value)

        is_decoding = inference and kv_cache is not None

        kv_length = jnp.full(
            (batch,), jnp.minimum(seq_pos[0, 0] + 1, self.max_seq_length)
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

        return out, KVCache(key, value)
