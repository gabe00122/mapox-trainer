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


def test_grid_resnet_output_shapes_and_grad():
    obs_spec = ObservationSpec(dtype=jnp.uint16, shape=(15, 17, 1), max_value=(52,))
    enc = create_obs_encoder(
        GridResnetObsEncoderConfig(),
        obs_spec,
        output_size=64,
        ctx=_make_ctx(),
        rngs=nnx.Rngs(0),
    )
    assert isinstance(enc, GridResnetObsEncoder)

    x_rollout = jax.random.randint(jax.random.key(1), (4, 15, 17, 1), 0, 52, jnp.uint16)
    x_train = jax.random.randint(
        jax.random.key(2), (2, 5, 15, 17, 1), 0, 52, jnp.uint16
    )

    assert enc(x_rollout[0]).shape == (64,)
    assert enc(x_rollout).shape == (4, 64)
    assert enc(x_train).shape == (2, 5, 64)

    @nnx.jit
    def loss_and_grad(mod, x):
        return nnx.value_and_grad(lambda m: jnp.mean(jnp.square(m(x))))(mod)

    loss, grad = loss_and_grad(enc, x_train)
    assert jnp.isfinite(loss)
    for g in jax.tree.leaves(grad):
        assert jnp.isfinite(g).all()

    # also verify the encoder works cleanly inside jax.lax.scan
    @nnx.jit
    def scan_forward(mod, xs):
        _, ys = jax.lax.scan(lambda c, x: (c, mod(x)), None, xs)
        return ys

    scanned = scan_forward(enc, x_train)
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
        for leaf in jax.tree.leaves(
            dim_nums, is_leaf=lambda x: isinstance(x, nnx.Variable)
        )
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
    with pytest.raises(ValidationError):
        GridResnetObsEncoderConfig(channels=(32, 64), blocks_per_stage=(1, 0))
    # Stage 0 with 0 blocks (stem-only at full res, then downsampling stages) is allowed
    cfg_s0 = GridResnetObsEncoderConfig(
        channels=(32, 64, 64), blocks_per_stage=(0, 1, 1)
    )
    assert cfg_s0.blocks_per_stage == (0, 1, 1)
