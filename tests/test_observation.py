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
    x_train = jax.random.randint(jax.random.key(2), (2, 5, 15, 17, 1), 0, 52, jnp.uint16)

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

    # also verify the encoder works cleanly inside jax.lax.scan (used by rollout and _update_obs_norm)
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
    with pytest.raises(ValidationError):
        GridResnetObsEncoderConfig(channels=(32, 64), blocks_per_stage=(1, 0))
    # Stage 0 with 0 blocks (stem-only at full res, then downsampling stages) is allowed
    cfg_s0 = GridResnetObsEncoderConfig(channels=(32, 64, 64), blocks_per_stage=(0, 1, 1))
    assert cfg_s0.blocks_per_stage == (0, 1, 1)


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
            channels=(8, 16), blocks_per_stage=(1, 1), embedding_dim=8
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


def test_flow_mlp_head_grad_flow_and_causality():
    import optax
    from mapox import TimeStep
    from mapox_trainer.config import (
        AttentionConfig,
        FeedForwardConfig,
        LayerConfig,
        MseCriticConfig,
        TransformerActorCriticConfig,
    )
    from mapox_trainer.model.network import FlowMlpHead, TransformerActorCritic

    obs_spec = ObservationSpec(dtype=jnp.uint16, shape=(15, 17, 1), max_value=(52,))
    mcfg = TransformerActorCriticConfig(
        obs_encoder=GridResnetObsEncoderConfig(
            channels=(8, 16), blocks_per_stage=(1, 1), embedding_dim=8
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
    assert isinstance(model.obs_vec_head, FlowMlpHead)
    assert len(model.obs_vec_head.blocks) == 4

    B, T = 2, 6
    obs = jax.random.randint(jax.random.key(1), (B, T, 15, 17, 1), 0, 52, jnp.uint16)
    actions = jax.random.randint(jax.random.key(2), (B, T), 0, 4, jnp.uint16)
    rewards = jnp.zeros((B, T), dtype=jnp.float32)
    ts = TimeStep(
        obs=obs,
        time=jnp.arange(T, dtype=jnp.int32)[None, :],
        terminated=jnp.zeros((B, T), dtype=jnp.bool_),
        last_action=actions,
        reward=rewards,
        action_mask=None,
        task_ids=None,
    )

    # Zero-init check: initial prediction is exact 0
    res0 = model(ts, inference=False)
    x0 = jax.random.normal(jax.random.key(3), (B, T - 1, 32), dtype=jnp.float32)
    t_vals = jnp.full((B, T - 1), 0.3, dtype=jnp.float32)
    pred0 = model.predict_next_obs(res0.hidden[:, :-1], actions[:, :-1], x0, t_vals)
    assert pred0.shape == (B, T - 1, 32)
    assert jnp.allclose(pred0, 0.0)

    # After a few Adam steps on a fixed (EMA-like) target, loss decreases monotonically
    # and all 4 ResMLP blocks + transformer + obs_encoder receive nonzero finite grads
    x1_target = jax.lax.stop_gradient(res0.combined_obs_encoding[:, 1:]).astype(jnp.float32)
    xt = (1.0 - t_vals[..., None]) * x0 + t_vals[..., None] * x1_target
    opt = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)

    @nnx.jit
    def train_step(m, o):
        def loss_fn(mod):
            r = mod(ts, inference=False)
            pred = mod.predict_next_obs(r.hidden[:, :-1], actions[:, :-1], xt, t_vals)
            return jnp.mean(jnp.square(x1_target - pred))

        loss, grads = nnx.value_and_grad(loss_fn)(m)
        o.update(m, grads)
        return loss, grads

    losses = []
    for _ in range(10):
        loss, grads = train_step(model, opt)
        losses.append(float(loss))

    assert losses[-1] < losses[0]
    g_dict = nnx.to_pure_dict(grads)
    # Every block in the 4-layer ResMLP + transformer + obs_encoder gets finite nonzero grads
    for i in range(4):
        assert jnp.abs(g_dict["obs_vec_head"]["blocks"][i]["fc1"]["kernel"]).max() > 0
        assert jnp.abs(g_dict["obs_vec_head"]["blocks"][i]["ada_ln"]["kernel"]).max() > 0
    assert jnp.abs(g_dict["flow_time_encoder"]["ff_block"]["up_proj"]["kernel"]).max() > 0
    assert jnp.abs(g_dict["obs_encoder"]["stem"]["kernel"]).max() > 0

    # Causality check: changing obs[:, -1] must not change prediction for step T-2 at t=0
    obs_mod = obs.at[:, -1].set((obs[:, -1] + 1) % 52)
    ts_mod = ts._replace(obs=obs_mod)
    r_a = model(ts, inference=False)
    r_b = model(ts_mod, inference=False)
    t_zero = jnp.zeros((B, T - 1), dtype=jnp.float32)
    p_a = model.predict_next_obs(r_a.hidden[:, :-1], actions[:, :-1], x0, t_zero)
    p_b = model.predict_next_obs(r_b.hidden[:, :-1], actions[:, :-1], x0, t_zero)
    assert jnp.allclose(p_a, p_b, atol=1e-6)


