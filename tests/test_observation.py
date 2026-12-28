"""Tests for GridResnetObsEncoder."""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from mapox import ObservationSpec
from pydantic import ValidationError

from mapox_trainer.config import GridResnetObsEncoderConfig
from mapox_trainer.model.observation import GridResnetObsEncoder, create_obs_encoder
from mapox_trainer.optimizer import muon_dim_numbers_fn, weight_decay_mask
from mapox_trainer.types import ModuleContext


def _make_ctx(dtype=jnp.float32) -> ModuleContext:
    return ModuleContext(
        dtype=dtype,
        param_dtype=jnp.float32,
        kernel_init=nnx.initializers.glorot_uniform(),
    )


def test_grid_resnet_output_shapes_and_remat_grad_parity():
    obs_spec = ObservationSpec(dtype=jnp.uint16, shape=(15, 17, 1), max_value=(52,))
    cfg_no_remat = GridResnetObsEncoderConfig(remat=False)
    cfg_remat = GridResnetObsEncoderConfig(remat=True)

    enc_a = create_obs_encoder(
        cfg_no_remat, obs_spec, output_size=64, ctx=_make_ctx(), rngs=nnx.Rngs(0)
    )
    enc_b = create_obs_encoder(
        cfg_remat, obs_spec, output_size=64, ctx=_make_ctx(), rngs=nnx.Rngs(0)
    )
    assert isinstance(enc_a, GridResnetObsEncoder)

    x_rollout = jax.random.randint(jax.random.key(1), (4, 15, 17, 1), 0, 52, jnp.uint16)
    x_train = jax.random.randint(jax.random.key(2), (2, 5, 15, 17, 1), 0, 52, jnp.uint16)

    assert enc_a(x_rollout).shape == (4, 64)
    assert enc_a(x_train).shape == (2, 5, 64)

    @nnx.jit
    def loss_and_grad(mod, x):
        return nnx.value_and_grad(lambda m: jnp.mean(jnp.square(m(x))))(mod)

    loss_a, grad_a = loss_and_grad(enc_a, x_train)
    loss_b, grad_b = loss_and_grad(enc_b, x_train)

    assert jnp.allclose(loss_a, loss_b, rtol=1e-5, atol=1e-6)
    for ga, gb in zip(jax.tree.leaves(grad_a), jax.tree.leaves(grad_b), strict=True):
        assert jnp.allclose(ga, gb, rtol=1e-5, atol=1e-6)
        assert jnp.isfinite(ga).all()

    # also verify remat works cleanly inside jax.lax.scan (used by rollout and _update_obs_norm)
    @nnx.jit
    def scan_forward(mod, xs):
        _, ys = jax.lax.scan(lambda c, x: (c, mod(x)), None, xs)
        return ys

    scanned = scan_forward(enc_b, x_train)
    assert scanned.shape == (2, 5, 64)


def test_grid_resnet_optimizer_routing():
    obs_spec = ObservationSpec(dtype=jnp.uint16, shape=(15, 17, 1), max_value=(52,))
    enc = create_obs_encoder(
        GridResnetObsEncoderConfig(),
        obs_spec,
        output_size=64,
        ctx=_make_ctx(),
        rngs=nnx.Rngs(0),
    )
    params = {"obs_encoder": nnx.state(enc, nnx.Param)}

    dim_nums = muon_dim_numbers_fn(params)
    assert all(
        leaf.get_value() is None
        for leaf in jax.tree.leaves(dim_nums, is_leaf=lambda x: isinstance(x, nnx.Variable))
    )

    decay = weight_decay_mask(params)
    decay_dict = nnx.to_pure_dict(decay["obs_encoder"])
    # 1D norm scales and output biases skip weight decay; conv/linear kernels decay
    assert decay_dict["out_norm"]["scale"] is False
    assert decay_dict["out_proj"]["bias"] is False
    assert decay_dict["out_proj"]["kernel"] is True
    assert decay_dict["stem"]["kernel"] is True


def test_grid_resnet_config_validation():
    with pytest.raises(ValidationError):
        GridResnetObsEncoderConfig(channels=(32, 64), blocks_per_stage=(1,))
    with pytest.raises(ValidationError):
        GridResnetObsEncoderConfig(channels=(), blocks_per_stage=())
    with pytest.raises(ValidationError):
        GridResnetObsEncoderConfig(channels=(32,), blocks_per_stage=(0,))


def test_ema_target_encoder_updates_and_no_aliasing():
    from mapox_trainer.config import (
        AttentionConfig,
        FeedForwardConfig,
        LayerConfig,
        MseCriticConfig,
        TransformerActorCriticConfig,
    )
    from mapox_trainer.model.network import TransformerActorCritic
    from mapox_trainer.train import EmaTargetEncoder

    obs_spec = ObservationSpec(dtype=jnp.uint16, shape=(15, 17, 1), max_value=(52,))
    mcfg = TransformerActorCriticConfig(
        obs_encoder=GridResnetObsEncoderConfig(
            channels=(8, 16), blocks_per_stage=(1, 1), embedding_dim=8, remat=True
        ),
        hidden_features=32,
        layer=LayerConfig(
            feed_forward=FeedForwardConfig(size=64, glu=False, activation="relu2"),
            history=AttentionConfig(num_heads=2, num_kv_heads=1, head_dim=16),
        ),
        num_layers=1,
        value=MseCriticConfig(),
        task_embedding=False,
        norm="rms_norm",
    )
    model = TransformerActorCritic(mcfg, obs_spec, 4, max_seq_length=8, task_count=1, rngs=nnx.Rngs(0))
    ema = EmaTargetEncoder(model)

    orig_stem = model.obs_encoder.stem.kernel[...].copy()
    # Mutate online weights and confirm no aliasing with EMA
    model.obs_encoder.stem.kernel[...] = orig_stem + 1.0
    assert jnp.allclose(ema.obs_encoder.stem.kernel[...], orig_stem)

    # One EMA step with decay=0.9 should move 10% toward online
    @nnx.jit
    def step_ema(m, e):
        e.update_weights(m, 0.9)
        return e

    ema = step_ema(model, ema)
    assert jnp.allclose(ema.obs_encoder.stem.kernel[...], orig_stem + 0.1, atol=1e-6)

