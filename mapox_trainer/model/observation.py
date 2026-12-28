from functools import partial
import math

import jax
from einops import rearrange
from flax import nnx
from flax.nnx.nn.linear import default_embed_init
from jax import numpy as jnp
from jax.typing import DTypeLike
from jaxtyping import Array, Float, Integer
from mapox import ObservationSpec

from mapox_trainer.config import (
    FlattenedObsEncoderConfig,
    GridCnnObsEncoderConfig,
    GridResnetObsEncoderConfig,
    LinearObsEncoderConfig,
)
from mapox_trainer.types import ModuleContext, typechecked
from mapox_trainer.util import FixedParam

# table copies the embedding gradient is spread across before they're summed
_GRAD_COPIES = 64


@partial(jax.custom_vjp, nondiff_argnums=(2,))
@typechecked
def embedding_lookup(
    table: Float[Array, "Vocab E"], ids: Integer[Array, "*Lead"], dtype: DTypeLike
) -> Float[Array, "*Lead E"]:
    """`table[ids]` cast to `dtype`, with a privatized scatter for its gradient.

    The default gradient of a gather is a scatter-add into the table. Every
    tile of every observation is a lookup and a few ids dominate (floor tiles
    are half of them), so its atomics pile up on a handful of rows. Here
    consecutive lookups add into different copies of the table, which are
    summed afterwards: the contention drops by the number of copies and the
    cost stays independent of the vocabulary size.
    """
    return jnp.take(table, ids, axis=0).astype(dtype)


def _embedding_lookup_fwd(table, ids, dtype):
    return embedding_lookup(table, ids, dtype), (table, ids)


def _embedding_lookup_bwd(dtype, residuals, grad):
    table, ids = residuals
    num_classes, features = table.shape
    ids = ids.reshape(-1).astype(jnp.int32)
    grad = grad.reshape(-1, features).astype(jnp.float32)

    copy = jnp.arange(ids.shape[0], dtype=jnp.int32) % _GRAD_COPIES
    # out-of-range ids get no gradient, as with the gather's own scatter,
    # rather than landing in a neighbouring copy
    slots = jnp.where(
        (ids >= 0) & (ids < num_classes),
        copy * num_classes + ids,
        _GRAD_COPIES * num_classes,
    )
    copies = jnp.zeros((_GRAD_COPIES * num_classes, features), jnp.float32)
    copies = copies.at[slots].add(grad, mode="drop")
    table_grad = copies.reshape(_GRAD_COPIES, num_classes, features).sum(0)
    return table_grad.astype(table.dtype), None


embedding_lookup.defvjp(_embedding_lookup_fwd, _embedding_lookup_bwd)


class LinearObsEncoder(nnx.Module):
    def __init__(
        self,
        config: LinearObsEncoderConfig,
        obs_spec: ObservationSpec,
        output_size: int,
        *,
        ctx: ModuleContext,
        rngs: nnx.Rngs,
    ) -> None:
        self.linear = nnx.Linear(
            obs_spec.shape[0],
            output_size,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            rngs=rngs,
        )

    @typechecked
    def __call__(self, x: Float[Array, "*Lead Features"]) -> Float[Array, "*Lead D"]:
        return self.linear(x)


class GridCnnObsEncoder(nnx.Module):
    def __init__(
        self,
        config: GridCnnObsEncoderConfig,
        obs_spec: ObservationSpec,
        output_size: int,
        *,
        ctx: ModuleContext,
        rngs: nnx.Rngs,
    ) -> None:
        assert obs_spec.max_value is not None, (
            "max_value must be specified in the observation spec"
        )

        self._config = config
        self.dtype = ctx.dtype
        self.params_dtype = ctx.param_dtype

        self._one_hot_sizes = obs_spec.max_value
        self.num_classes = (
            int(obs_spec.max_value)
            if isinstance(obs_spec.max_value, int)
            else sum(obs_spec.max_value)
        )

        embeddings = default_embed_init(
            rngs.params(), (self.num_classes, config.embedding_dim), ctx.param_dtype
        )
        self.embedding = (
            nnx.Param(embeddings)
            if config.learned_embeddings
            else FixedParam(embeddings)
        )
        channels = [*config.channels, output_size]

        in_channel = config.embedding_dim
        layers = []
        for kernel_size, strides, channel in zip(
            config.kernels, config.strides, channels
        ):
            layers.append(
                nnx.Conv(
                    in_features=in_channel,
                    out_features=channel,
                    kernel_size=kernel_size,
                    strides=strides,
                    padding="VALID",
                    dtype=ctx.dtype,
                    param_dtype=ctx.param_dtype,
                    rngs=rngs,
                )
            )
            in_channel = channel

        self.layers = nnx.List(layers)

    @typechecked
    def __call__(self, x: Integer[Array, "*Lead W H 1"]) -> Float[Array, "*Lead D"]:
        # only supports one channel for now
        assert x.shape[-1] == 1
        x = embedding_lookup(self.embedding[...], x[..., 0], self.dtype)

        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = jax.nn.gelu(x)

        x = x.squeeze((-3, -2))

        return x


class _ResNetBlock(nnx.Module):
    """Pre-activation ResNet-D residual block with RMSNorm and zero-init residual branch."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        downsample: bool,
        ctx: ModuleContext,
        rngs: nnx.Rngs,
    ) -> None:
        self.downsample = downsample
        self.norm1 = nnx.RMSNorm(
            in_features,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            rngs=rngs,
        )
        self.conv1 = nnx.Conv(
            in_features=in_features,
            out_features=out_features,
            kernel_size=(3, 3),
            strides=(2, 2) if downsample else (1, 1),
            padding="SAME",
            use_bias=False,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            kernel_init=ctx.kernel_init,
            rngs=rngs,
        )
        self.norm2 = nnx.RMSNorm(
            out_features,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            rngs=rngs,
        )
        self.conv2 = nnx.Conv(
            in_features=out_features,
            out_features=out_features,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding="SAME",
            use_bias=False,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            kernel_init=nnx.initializers.zeros_init(),
            rngs=rngs,
        )
        self.skip_proj = (
            nnx.Conv(
                in_features=in_features,
                out_features=out_features,
                kernel_size=(1, 1),
                strides=(1, 1),
                padding="SAME",
                use_bias=False,
                dtype=ctx.dtype,
                param_dtype=ctx.param_dtype,
                kernel_init=ctx.kernel_init,
                rngs=rngs,
            )
            if (downsample or in_features != out_features)
            else None
        )

    def __call__(self, x: Float[Array, "N H W C"]) -> Float[Array, "N H2 W2 C2"]:
        shortcut = x
        if self.downsample:
            shortcut = nnx.avg_pool(
                shortcut, window_shape=(2, 2), strides=(2, 2), padding="SAME"
            )
        if self.skip_proj is not None:
            shortcut = self.skip_proj(shortcut)

        h = self.conv1(jax.nn.gelu(self.norm1(x)))
        h = self.conv2(jax.nn.gelu(self.norm2(h)))
        return shortcut + h


class GridResnetObsEncoder(nnx.Module):
    """Pre-activation ResNet-D encoder for discrete grid observations.

    Preserves full tile resolution in the stem and first stage, uses learned 2D
    spatial positional embeddings (preserving egocentric and HUD coordinates),
    and applies ResNet-D avg-pool + 1x1 projection downsampling between stages.
    """

    def __init__(
        self,
        config: GridResnetObsEncoderConfig,
        obs_spec: ObservationSpec,
        output_size: int,
        *,
        ctx: ModuleContext,
        rngs: nnx.Rngs,
    ) -> None:
        assert obs_spec.max_value is not None, (
            "max_value must be specified in the observation spec"
        )
        assert len(obs_spec.shape) == 3 and obs_spec.shape[-1] == 1, (
            f"expected (H, W, 1) obs_spec.shape, got {obs_spec.shape}"
        )

        self._config = config
        self.dtype = ctx.dtype
        self.params_dtype = ctx.param_dtype
        self.remat = config.remat

        h, w, _ = obs_spec.shape
        self.num_classes = (
            int(obs_spec.max_value)
            if isinstance(obs_spec.max_value, int)
            else sum(obs_spec.max_value)
        )

        embeddings = default_embed_init(
            rngs.params(), (self.num_classes, config.embedding_dim), ctx.param_dtype
        )
        self.embedding = (
            nnx.Param(embeddings)
            if config.learned_embeddings
            else FixedParam(embeddings)
        )

        self.pos_embed = (
            nnx.Param(
                nnx.initializers.normal(stddev=0.02)(
                    rngs.params(), (h, w, config.embedding_dim), ctx.param_dtype
                )
            )
            if config.pos_embedding
            else None
        )

        self.stem = nnx.Conv(
            in_features=config.embedding_dim,
            out_features=config.channels[0],
            kernel_size=(3, 3),
            strides=(1, 1),
            padding="SAME",
            use_bias=False,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            kernel_init=ctx.kernel_init,
            rngs=rngs,
        )

        blocks: list[_ResNetBlock] = []
        in_ch = config.channels[0]
        cur_h, cur_w = h, w
        for stage_idx, (out_ch, n_blocks) in enumerate(
            zip(config.channels, config.blocks_per_stage, strict=True)
        ):
            for block_idx in range(n_blocks):
                downsample = stage_idx > 0 and block_idx == 0
                blocks.append(
                    _ResNetBlock(
                        in_ch,
                        out_ch,
                        downsample=downsample,
                        ctx=ctx,
                        rngs=rngs,
                    )
                )
                in_ch = out_ch
                if downsample:
                    cur_h = math.ceil(cur_h / 2)
                    cur_w = math.ceil(cur_w / 2)

        self.blocks = nnx.List(blocks)
        self.out_norm = nnx.RMSNorm(
            in_ch,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            rngs=rngs,
        )
        self.out_proj = nnx.Linear(
            cur_h * cur_w * in_ch,
            output_size,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            kernel_init=ctx.kernel_init,
            rngs=rngs,
        )

    def _run_trunk(self, x: Float[Array, "N H W E"]) -> Float[Array, "N D"]:
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        x = jax.nn.gelu(self.out_norm(x))
        x = x.reshape(x.shape[0], -1)
        return self.out_proj(x)

    @typechecked
    def __call__(self, x: Integer[Array, "*Lead H W 1"]) -> Float[Array, "*Lead D"]:
        assert x.shape[-1] == 1
        lead_shape = x.shape[:-3]
        h, w = x.shape[-3], x.shape[-2]

        emb = embedding_lookup(self.embedding[...], x[..., 0], self.dtype)
        if self.pos_embed is not None:
            emb = emb + self.pos_embed[...].astype(self.dtype)

        emb_flat = emb.reshape(-1, h, w, emb.shape[-1])
        if self.remat:
            graphdef, state = nnx.split(self)
            out = jax.checkpoint(
                lambda s, inp: nnx.merge(graphdef, s)._run_trunk(inp)
            )(state, emb_flat)
        else:
            out = self._run_trunk(emb_flat)

        return out.reshape(*lead_shape, out.shape[-1])


class FlattenedObsEncoder(nnx.Module):
    def __init__(
        self,
        config: FlattenedObsEncoderConfig,
        obs_spec: ObservationSpec,
        output_size: int,
        *,
        ctx: ModuleContext,
        rngs: nnx.Rngs,
    ) -> None:
        assert obs_spec.max_value is not None, (
            "max_value must be specified in the observation spec"
        )

        embed_features = 4

        self.params_dtype = ctx.param_dtype
        self.num_classes = (
            int(obs_spec.max_value)
            if isinstance(obs_spec.max_value, int)
            else sum(obs_spec.max_value)
        )
        in_features = embed_features * obs_spec.shape[0] * obs_spec.shape[1]

        self.embedding = nnx.Linear(
            self.num_classes,
            embed_features,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            rngs=rngs,
        )
        self.dense = nnx.Linear(
            in_features,
            output_size,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            rngs=rngs,
        )

    @typechecked
    def __call__(self, x: Integer[Array, "*Lead W H"]) -> Float[Array, "*Lead D"]:
        x = jax.nn.one_hot(x, self.num_classes, dtype=self.params_dtype)
        x = self.embedding(x)
        x = rearrange(x, "... w h c -> ... (w h c)")
        x = self.dense(x)

        return x


def create_obs_encoder(
    config: LinearObsEncoderConfig
    | GridCnnObsEncoderConfig
    | GridResnetObsEncoderConfig
    | FlattenedObsEncoderConfig,
    obs_spec: ObservationSpec,
    output_size: int,
    *,
    ctx: ModuleContext,
    rngs: nnx.Rngs,
):
    match config.obs_type:
        case "linear":
            return LinearObsEncoder(
                config,
                obs_spec,
                output_size,
                ctx=ctx,
                rngs=rngs,
            )
        case "grid_cnn":
            return GridCnnObsEncoder(
                config,
                obs_spec,
                output_size,
                ctx=ctx,
                rngs=rngs,
            )
        case "grid_resnet":
            return GridResnetObsEncoder(
                config,
                obs_spec,
                output_size,
                ctx=ctx,
                rngs=rngs,
            )
        case "grid_flattened":
            return FlattenedObsEncoder(
                config,
                obs_spec,
                output_size,
                ctx=ctx,
                rngs=rngs,
            )
