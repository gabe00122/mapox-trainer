from typing import NamedTuple

import distrax
import jax
from flax import nnx
from jax import numpy as jnp
from jax.typing import DTypeLike
from jaxtyping import Array, Float, Integer
from mapox import ObservationSpec, TimeStep

from mapox_trainer.config import (
    HlGaussConfig,
    LayerConfig,
    RnnConfig,
    TransformerActorCriticConfig,
    ActivationType,
)
from mapox_trainer.model.attention import AttentionBlock, KVCache
from mapox_trainer.model.feed_forward import FFBlock, GLUBlock
from mapox_trainer.model.observation import create_obs_encoder
from mapox_trainer.model.rnn import RnnBlock, RnnCarry
from mapox_trainer.model.value import HlGaussHead, MseHead, ValueRepresentation
from mapox_trainer.types import ModuleContext, typechecked

# what a layer carries from one step of a rollout to the next: the key/value
# cache of its attention, the hidden state of its rnn or, without a history,
# nothing
LayerCarry = KVCache | RnnCarry | None
ModelCarry = tuple[LayerCarry, ...]


def get_kernel_init(init_name: str) -> nnx.Initializer:
    """Convert a string kernel initializer name to an actual initializer."""
    match init_name:
        case "glorot_uniform":
            return nnx.initializers.glorot_uniform()
        case "he_uniform":
            return nnx.initializers.he_uniform()
        case "lecun_uniform":
            return nnx.initializers.lecun_uniform()
        case "normal":
            return nnx.initializers.normal()
        case _:
            raise ValueError(f"Unknown kernel initializer: {init_name}")


def get_dtype(dtype_str: str) -> DTypeLike:
    """Convert a string dtype to an actual dtype."""
    match dtype_str:
        case "float32":
            return jnp.float32
        case "bfloat16":
            return jnp.bfloat16
        case _:
            raise ValueError(f"Unknown dtype: {dtype_str}")


def get_norm(norm_type: str):
    match norm_type:
        case "layer_norm":
            return nnx.LayerNorm
        case "rms_norm":
            return nnx.RMSNorm
        case _:
            raise ValueError(f"Unknown norm type: {norm_type}")

class ModelReturn(NamedTuple):
    value: ValueRepresentation
    policy: distrax.Categorical
    carry: ModelCarry
    combined_obs_encoding: jax.Array
    hidden: jax.Array


class TransformerBlock(nnx.Module):
    def __init__(
        self,
        config: LayerConfig,
        hidden_features: int,
        normalizer,
        max_seq_length: int,
        *,
        ctx: ModuleContext,
        rngs: nnx.Rngs,
    ):
        self._config = config

        if config.history is not None:
            self.history_norm = normalizer(
                num_features=hidden_features,
                dtype=ctx.dtype,
                param_dtype=ctx.param_dtype,
                rngs=rngs,
            )

            if isinstance(config.history, RnnConfig):
                self.history = RnnBlock(
                    hidden_features,
                    config.history,
                    ctx=ctx,
                    rngs=rngs,
                )
            else:
                self.history = AttentionBlock(
                    hidden_features,
                    config.history,
                    max_seq_length=max_seq_length,
                    ctx=ctx,
                    rngs=rngs,
                )

        self.ffn_norm = normalizer(
            num_features=hidden_features,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            rngs=rngs,
        )
        ff_block = GLUBlock if config.feed_forward.glu else FFBlock
        self.ffn = ff_block(
            hidden_features,
            config.feed_forward.size,
            hidden_features,
            config.feed_forward.activation,
            ctx=ctx,
            rngs=rngs,
        )

    def initialize_carry(self, batch_size: int, rngs) -> LayerCarry:
        if self._config.history is None:
            return None
        return self.history.initialize_carry(batch_size, rngs)

    @typechecked
    def __call__(
        self,
        x: Float[Array, "B T D"],
        time_steps: Integer[Array, "#B T"],
        carry=None,
        inference: bool = False,
    ) -> tuple[Float[Array, "B T D"], LayerCarry]:
        if self._config.history is not None:
            history_input = self.history_norm(x)
            history_output, carry = self.history(history_input, time_steps, carry, inference)
            x = x + history_output

        feed_forward_input = self.ffn_norm(x)
        feed_forward_output = self.ffn(feed_forward_input)
        x = x + feed_forward_output

        return x, carry


class Embedder(nnx.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_features: int,
        *,
        ctx: ModuleContext,
        rngs: nnx.Rngs,
    ):
        self.dtype = ctx.dtype
        self.embedding_features = embedding_features
        self.param_dtype = ctx.param_dtype

        key = rngs.param()
        self.embedding_table = nnx.Param(
            jax.random.normal(key, (vocab_size, embedding_features)) * 0.01,
            dtype=ctx.param_dtype,
        )

    @typechecked
    def encode(self, x: Integer[Array, "*Lead"]) -> Float[Array, "*Lead D"]:
        x = jnp.take(self.embedding_table[...], x, axis=0, fill_value=0)

        x = jnp.asarray(x, dtype=self.dtype)
        x *= jnp.sqrt(self.embedding_features).astype(self.dtype)
        return x

    @typechecked
    def decode(self, x: Float[Array, "*Lead D"]) -> Float[Array, "*Lead Vocab"]:
        return jnp.dot(x, self.embedding_table.T)

class RunningNorm(nnx.Module):
    """Per-feature running EMA standardization to zero-mean, unit-variance.

    Applies frozen running statistics during forward passes (so rollout and PPO
    update log-probs match identically) and updates stats via `update_stats`
    outside gradient computation.
    """

    def __init__(
        self,
        num_features: int,
        *,
        decay: float = 0.8,
        eps: float = 1e-5,
        dtype: DTypeLike = jnp.float32,
    ):
        self.decay = decay
        self.eps = eps
        self.dtype = dtype
        self.mean = nnx.BatchStat(jnp.zeros((num_features,), dtype=jnp.float32))
        self.var = nnx.BatchStat(jnp.ones((num_features,), dtype=jnp.float32))
        self.initialized = nnx.BatchStat(jnp.array(False))

    @typechecked
    def __call__(self, x: Float[Array, "*Lead D"]) -> Float[Array, "*Lead D"]:
        mean = jax.lax.stop_gradient(self.mean[...])
        var = jax.lax.stop_gradient(self.var[...])
        normed = (x.astype(jnp.float32) - mean) / jnp.sqrt(var + self.eps)
        normed = jnp.clip(normed, -5.0, 5.0)
        return normed.astype(self.dtype)

    def update_from_moments(
        self, batch_mean: Float[Array, "D"], batch_var: Float[Array, "D"]
    ) -> None:
        batch_mean = jax.lax.stop_gradient(batch_mean).astype(jnp.float32)
        batch_var = jnp.maximum(jax.lax.stop_gradient(batch_var).astype(jnp.float32), 0.0)
        initialized = self.initialized[...]
        self.mean[...] = jnp.where(
            initialized,
            self.decay * self.mean[...] + (1.0 - self.decay) * batch_mean,
            batch_mean,
        )
        self.var[...] = jnp.where(
            initialized,
            self.decay * self.var[...] + (1.0 - self.decay) * batch_var,
            batch_var,
        )
        self.initialized[...] = jnp.array(True)


class ScalarEncoder(nnx.Module):
    def __init__(
        self,
        hidden_dim: int,
        out_dim: int,
        *,
        activation: ActivationType = "relu2",
        ctx: ModuleContext,
        rngs: nnx.Rngs,
    ):
        self.ff_block = FFBlock(
            1,
            hidden_dim,
            out_dim,
            activation,
            ctx=ctx,
            zero_init_out=False,
            rngs=rngs,
        )

    @typechecked
    def __call__(self, x: Float[Array, "*Lead"]) -> Float[Array, "*Lead O"]:
        return self.ff_block(jnp.expand_dims(x, axis=-1))

class _AdaLNResBlock(nnx.Module):
    """MAR / DiT-style AdaLN-Zero residual MLP block for flow denoising."""

    def __init__(
        self,
        hidden_features: int,
        mlp_features: int,
        *,
        ctx: ModuleContext,
        rngs: nnx.Rngs,
    ):
        self.norm = nnx.LayerNorm(
            hidden_features,
            use_scale=False,
            use_bias=False,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            rngs=rngs,
        )
        self.ada_ln = nnx.Linear(
            hidden_features,
            3 * hidden_features,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            kernel_init=nnx.initializers.zeros_init(),
            bias_init=nnx.initializers.zeros_init(),
            rngs=rngs,
        )
        self.fc1 = nnx.Linear(
            hidden_features,
            mlp_features,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            kernel_init=ctx.kernel_init,
            rngs=rngs,
        )
        self.fc2 = nnx.Linear(
            mlp_features,
            hidden_features,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            kernel_init=ctx.kernel_init,
            rngs=rngs,
        )

    def __call__(
        self, x: Float[Array, "*Lead D"], cond: Float[Array, "*Lead D"]
    ) -> Float[Array, "*Lead D"]:
        shift, scale, gate = jnp.split(self.ada_ln(jax.nn.silu(cond)), 3, axis=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        h = self.fc2(jax.nn.silu(self.fc1(h)))
        return x + gate * h


class FlowMlpHead(nnx.Module):
    """Conditioned AdaLN-Zero residual MLP head predicting next-step x1 from (xt, cond)."""

    def __init__(
        self,
        hidden_features: int,
        mlp_features: int,
        num_layers: int = 4,
        *,
        ctx: ModuleContext,
        rngs: nnx.Rngs,
    ):
        self.in_proj = nnx.Linear(
            hidden_features,
            hidden_features,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            kernel_init=ctx.kernel_init,
            rngs=rngs,
        )
        self.blocks = nnx.List(
            [
                _AdaLNResBlock(hidden_features, mlp_features, ctx=ctx, rngs=rngs)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nnx.LayerNorm(
            hidden_features,
            use_scale=False,
            use_bias=False,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            rngs=rngs,
        )
        self.final_ada_ln = nnx.Linear(
            hidden_features,
            2 * hidden_features,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            kernel_init=nnx.initializers.zeros_init(),
            bias_init=nnx.initializers.zeros_init(),
            rngs=rngs,
        )
        self.final_proj = nnx.Linear(
            hidden_features,
            hidden_features,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            kernel_init=nnx.initializers.zeros_init(),
            bias_init=nnx.initializers.zeros_init(),
            rngs=rngs,
        )

    @typechecked
    def __call__(
        self, xt: Float[Array, "*Lead D"], cond: Float[Array, "*Lead D"]
    ) -> Float[Array, "*Lead D"]:
        h = self.in_proj(xt)
        for block in self.blocks:
            h = block(h, cond)
        shift, scale = jnp.split(self.final_ada_ln(jax.nn.silu(cond)), 2, axis=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        return self.final_proj(h)


class TransformerActorCritic(nnx.Module):
    def __init__(
        self,
        config: TransformerActorCriticConfig,
        obs_spec: ObservationSpec,
        action_dim: int,
        max_seq_length: int,
        task_count: int,
        *,
        rngs: nnx.Rngs,
    ):
        self._config = config

        hidden_features = config.hidden_features

        ctx = ModuleContext(
            dtype=get_dtype(config.dtype),
            param_dtype=get_dtype(config.param_dtype),
            kernel_init=get_kernel_init(config.kernel_init),
        )
        self.dtype = ctx.dtype
        norm = get_norm(config.norm)

        self.reward_encoder = ScalarEncoder(hidden_features, hidden_features, ctx=ctx, rngs=rngs)
        self.flow_time_encoder = ScalarEncoder(hidden_features, hidden_features, ctx=ctx, rngs=rngs)
        self.action_embedder = Embedder(
            action_dim, hidden_features, ctx=ctx, rngs=rngs
        )
        self.obs_encoder = create_obs_encoder(
            config=config.obs_encoder,
            obs_spec=obs_spec,
            output_size=hidden_features,
            ctx=ctx,
            rngs=rngs,
        )
        # running EMA standardization keeps combined_obs_encoding zero-mean,
        # unit-variance per channel across observations to match the N(0, I)
        # flow-matching prior without constant-mean collapse
        self.obs_norm = RunningNorm(
            num_features=hidden_features,
            dtype=ctx.dtype,
        )

        self.task_embedder = (
            Embedder(
                task_count,
                hidden_features,
                ctx=ctx,
                rngs=rngs,
            )
            if task_count > 1 and config.task_embedding
            else None
        )

        layers = []
        for _ in range(config.num_layers):
            layers.append(
                TransformerBlock(
                    config=config.layer,
                    hidden_features=hidden_features,
                    normalizer=norm,
                    max_seq_length=max_seq_length,
                    ctx=ctx,
                    rngs=rngs,
                )
            )
        self.layers = nnx.List(layers)
        self.output_norm = norm(
            num_features=hidden_features,
            dtype=ctx.dtype,
            param_dtype=ctx.param_dtype,
            rngs=rngs,
        )

        if config.value.hidden_dim is not None:
            self.value_mlp = nnx.Linear(
                hidden_features,
                config.value.hidden_dim,
                dtype=ctx.dtype,
                param_dtype=ctx.param_dtype,
                rngs=rngs,
            )

        value_in_dim = (
            hidden_features
            if config.value.hidden_dim is None
            else config.value.hidden_dim
        )

        value_config = config.value
        if isinstance(value_config, HlGaussConfig):
            self.value_head = HlGaussHead(value_in_dim, value_config, rngs=rngs)
        else:
            self.value_head = MseHead(value_in_dim, value_config, rngs=rngs)

        self.obs_vec_head = FlowMlpHead(
            hidden_features=hidden_features,
            mlp_features=hidden_features * 2,
            num_layers=4,
            ctx=ctx,
            rngs=rngs,
        )

    def initialize_carry(self, batch_size: int, rngs) -> ModelCarry:
        return tuple(layer.initialize_carry(batch_size, rngs) for layer in self.layers)

    def encode_obs_raw(self, obs: jax.Array, reward: jax.Array) -> jax.Array:
        return self.obs_encoder(jnp.asarray(obs)) + self.reward_encoder(jnp.asarray(reward))

    @typechecked
    def predict_next_obs(
        self,
        z: Float[Array, "B T D"],
        actions: Integer[Array, "B T"],
        xt: Float[Array, "B T D"],
        flow_time: Float[Array, "B T"],
    ) -> Float[Array, "B T D"]:
        cond = (
            z.astype(self.dtype)
            + self.action_embedder.encode(jnp.asarray(actions))
            + self.flow_time_encoder(jnp.asarray(flow_time))
        )
        return self.obs_vec_head(xt.astype(self.dtype), cond).astype(jnp.float32)

    @typechecked
    def __call__(
        self,
        ts: TimeStep,
        inference: bool,
        flow_time: Float[Array, "B T"] | None = None,
        carry: ModelCarry | None = None,
        combined_obs_embed: Float[Array, "B T D"] | None = None,
    ) -> ModelReturn:
        time = jnp.asarray(ts.time)

        if combined_obs_embed is None:
            combined_obs_embed = self.encode_obs_raw(ts.obs, ts.reward)
            combined_obs_embed = self.obs_norm(combined_obs_embed)

        x = combined_obs_embed + self.action_embedder.encode(jnp.asarray(ts.last_action))
        if ts.task_ids is not None and self.task_embedder is not None:
            x = x + self.task_embedder.encode(jnp.asarray(ts.task_ids))

        layer_carry = carry if carry is not None else (None,) * len(self.layers)
        carry_out = []

        for layer, c in zip(self.layers, layer_carry, strict=True):
            x, c = layer(x, time, c, inference)
            carry_out.append(c)

        carry = tuple(carry_out)
        x = self.output_norm(x)

        # action head
        action_logits = self.action_embedder.decode(x)
        if ts.action_mask is not None:
            action_logits = jnp.where(
                ts.action_mask,
                action_logits,
                jnp.finfo(action_logits.dtype).min,
            )

        action_logits = action_logits.astype(jnp.float32)

        policy = distrax.Categorical(logits=action_logits)

        # value head
        prevalue = x
        if self._config.value.hidden_dim is not None:
            prevalue = self.value_mlp(prevalue)
            prevalue = nnx.gelu(prevalue)

        value = self.value_head(prevalue)

        return ModelReturn(
            value=value,
            policy=policy,
            carry=carry,
            combined_obs_encoding=combined_obs_embed,
            hidden=x,
        )
