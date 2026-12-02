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
)
from mapox_trainer.model.attention import AttentionBlock, KVCache
from mapox_trainer.model.feed_forward import FFBlock, GLUBlock
from mapox_trainer.model.observation import create_obs_encoder
from mapox_trainer.model.rnn import RnnBlock, RnnCarry
from mapox_trainer.model.value import HlGaussHead, MseHead, ValueRepresentation
from mapox_trainer.types import typechecked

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


class TransformerBlock(nnx.Module):
    def __init__(
        self,
        config: LayerConfig,
        hidden_features: int,
        normalizer,
        max_seq_length: int,
        kernel_init: nnx.Initializer,
        dtype: DTypeLike,
        param_dtype: DTypeLike,
        *,
        rngs: nnx.Rngs,
    ):
        self._config = config

        if config.history is not None:
            self.history_norm = normalizer(
                num_features=hidden_features,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )

            if isinstance(config.history, RnnConfig):
                self.history = RnnBlock(
                    hidden_features,
                    config.history,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    rngs=rngs,
                )
            else:
                self.history = AttentionBlock(
                    hidden_features,
                    config.history,
                    max_seq_length=max_seq_length,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    kernel_init=kernel_init,
                    rngs=rngs,
                )

        self.ffn_norm = normalizer(
            num_features=hidden_features,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        ff_block = GLUBlock if config.feed_forward.glu else FFBlock
        self.ffn = ff_block(
            hidden_features,
            config.feed_forward,
            kernel_init=kernel_init,
            dtype=dtype,
            param_dtype=param_dtype,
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
    ) -> tuple[Float[Array, "B T D"], LayerCarry]:
        if self._config.history is not None:
            history_input = self.history_norm(x)
            history_output, carry = self.history(history_input, time_steps, carry)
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
        dtype: DTypeLike,
        param_dtype: DTypeLike,
        rngs: nnx.Rngs,
    ):
        self.dtype = dtype
        self.embedding_features = embedding_features
        self.param_dtype = param_dtype

        key = rngs.param()
        self.embedding_table = nnx.Param(
            jax.random.normal(key, (vocab_size, embedding_features)) * 0.01,
            dtype=param_dtype,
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

        # Convert string representations to actual objects if needed
        kernel_init = get_kernel_init(config.kernel_init)
        dtype = get_dtype(config.dtype)
        param_dtype = get_dtype(config.param_dtype)
        norm = get_norm(config.norm)

        self.reward_encoder = nnx.Linear(
            1, hidden_features, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.action_embedder = Embedder(
            action_dim, hidden_features, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.obs_encoder = create_obs_encoder(
            config=config.obs_encoder,
            obs_spec=obs_spec,
            output_size=hidden_features,
            dtype=dtype,
            params_dtype=param_dtype,
            rngs=rngs,
        )

        self.task_embedder = (
            Embedder(
                task_count,
                hidden_features,
                dtype=dtype,
                param_dtype=param_dtype,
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
                    kernel_init=kernel_init,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    rngs=rngs,
                )
            )
        self.layers = nnx.List(layers)
        self.output_norm = norm(
            num_features=hidden_features,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

        if config.value.hidden_dim is not None:
            self.value_mlp = nnx.Linear(
                hidden_features,
                config.value.hidden_dim,
                dtype=dtype,
                param_dtype=param_dtype,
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

    def initialize_carry(self, batch_size: int, rngs) -> ModelCarry:
        return tuple(layer.initialize_carry(batch_size, rngs) for layer in self.layers)

    @typechecked
    def __call__(
        self, ts: TimeStep, carry: ModelCarry | None = None
    ) -> tuple[ValueRepresentation, distrax.Categorical, ModelCarry | None]:
        time = jnp.asarray(ts.time)
        obs_embedding = self.obs_encoder(jnp.asarray(ts.obs))
        reward_embedding = self.reward_encoder(jnp.asarray(ts.reward)[..., None])
        action_embedding = self.action_embedder.encode(jnp.asarray(ts.last_action))

        x = obs_embedding + reward_embedding + action_embedding
        if ts.task_ids is not None and self.task_embedder is not None:
            x = x + self.task_embedder.encode(jnp.asarray(ts.task_ids))

        if carry is not None:
            out_carry = []
            for layer, _carry in zip(self.layers, carry):
                x, _carry = layer(x, time, _carry)
                out_carry.append(_carry)
            carry = tuple(out_carry)
        else:
            for layer in self.layers:
                x, _ = layer(x, time)

        x = self.output_norm(x)

        action_logits = self.action_embedder.decode(x)
        if ts.action_mask is not None:
            action_logits = jnp.where(
                ts.action_mask,
                action_logits,
                jnp.finfo(action_logits.dtype).min,
            )

        action_logits = action_logits.astype(jnp.float32)

        policy = distrax.Categorical(logits=action_logits)

        prevalue = x
        if self._config.value.hidden_dim is not None:
            prevalue = self.value_mlp(prevalue)
            prevalue = nnx.gelu(prevalue)

        value = self.value_head(prevalue)

        return value, policy, carry
