"""Tests for the optimizer factory."""

from typing import Any, cast

import jax
import jax.numpy as jnp
import optax
import pytest
from flax import nnx
from pydantic import ValidationError

from mapox_trainer.config import AttentionConfig, OptimizerConfig
from mapox_trainer.model.attention import AttentionBlock
from mapox_trainer.optimizer import (
    create_optimizer,
    learning_rate_schedule,
    muon_dim_numbers_fn,
    weight_decay_mask,
)
from mapox_trainer.types import ModuleContext


def make_config(**overrides) -> OptimizerConfig:
    fields = {
        "type": "muon",
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "eps": 1e-8,
        "beta1": 0.9,
        "beta2": 0.99,
        "max_norm": 1.0,
    }
    return OptimizerConfig.model_validate({**fields, **overrides})


def first_update(config: OptimizerConfig):
    # the action embedder stays on adamw, a layer's 2D kernel goes to muon
    key_embed, key_kernel = jax.random.split(jax.random.PRNGKey(0))
    params = {
        "action_embedder": {"embedding_table": jnp.ones((5, 8))},
        "layers": {"ffn": {"up_proj": {"kernel": jnp.ones((8, 16))}}},
    }
    grads = {
        "action_embedder": {
            "embedding_table": jax.random.normal(key_embed, (5, 8))
        },
        "layers": {
            "ffn": {"up_proj": {"kernel": jax.random.normal(key_kernel, (8, 16))}}
        },
    }

    tx = create_optimizer(config, update_steps=100)
    updates, _ = tx.update(grads, tx.init(params), params)
    updates = cast(dict[str, Any], updates)
    return (
        updates["action_embedder"]["embedding_table"],
        updates["layers"]["ffn"]["up_proj"]["kernel"],
    )


class TestMuonAdamLearningRate:
    def test_defaults_to_learning_rate(self):
        adam_default, muon_default = first_update(make_config())
        adam_same, muon_same = first_update(make_config(adam_learning_rate=1e-3))

        assert jnp.array_equal(adam_default, adam_same)
        assert jnp.array_equal(muon_default, muon_same)

    def test_only_scales_adam_parameters(self):
        adam_base, muon_base = first_update(make_config())
        adam_fast, muon_fast = first_update(make_config(adam_learning_rate=1e-2))

        assert jnp.allclose(adam_fast, 10 * adam_base, rtol=1e-5)
        assert jnp.array_equal(muon_fast, muon_base)
        assert jnp.abs(muon_base).max() > 0


def updates_for(config: OptimizerConfig):
    """The first update of a 2D kernel, a bias and a norm scale."""
    keys = jax.random.split(jax.random.PRNGKey(1), 3)
    params = {
        "layers": {
            "ffn": {"up_proj": {"kernel": jnp.ones((8, 16)), "bias": jnp.ones(16)}},
            "ffn_norm": {"scale": jnp.ones(8)},
        },
    }
    grads = {
        "layers": {
            "ffn": {
                "up_proj": {
                    "kernel": jax.random.normal(keys[0], (8, 16)),
                    "bias": jax.random.normal(keys[1], (16,)),
                }
            },
            "ffn_norm": {"scale": jax.random.normal(keys[2], (8,))},
        },
    }

    tx = create_optimizer(config, update_steps=100)
    updates, _ = tx.update(grads, tx.init(params), params)
    layers = cast(dict[str, Any], updates)["layers"]
    return (
        layers["ffn"]["up_proj"]["kernel"],
        layers["ffn"]["up_proj"]["bias"],
        layers["ffn_norm"]["scale"],
    )


class TestWeightDecayMask:
    @pytest.mark.parametrize("optimizer_type", ["adamw", "muon"])
    def test_only_matrices_decay(self, optimizer_type):
        kernel, bias, scale = updates_for(make_config(type=optimizer_type))
        kernel_wd, bias_wd, scale_wd = updates_for(
            make_config(type=optimizer_type, weight_decay=0.1)
        )

        assert jnp.array_equal(bias_wd, bias)
        assert jnp.array_equal(scale_wd, scale)
        assert not jnp.allclose(kernel_wd, kernel)

    def test_muon_split_matches_plain_muon(self):
        # the parameters moved to their own adam update as muon's adam did
        config = make_config()
        _, bias, scale = updates_for(config)

        schedule = optax.linear_schedule(config.learning_rate, 0, 100)
        reference = optax.contrib.muon(
            schedule,
            beta=config.beta1,
            eps=config.eps,
            adam_learning_rate=schedule,
            adam_b1=config.beta1,
            adam_b2=config.beta2,
        )
        params = {"bias": jnp.ones(16), "scale": jnp.ones(8)}
        keys = jax.random.split(jax.random.PRNGKey(1), 3)
        grads = {
            "bias": jax.random.normal(keys[1], (16,)),
            "scale": jax.random.normal(keys[2], (8,)),
        }
        expected, _ = reference.update(grads, reference.init(params), params)
        expected = cast(dict[str, Any], expected)

        assert jnp.allclose(bias, expected["bias"], rtol=1e-6)
        assert jnp.allclose(scale, expected["scale"], rtol=1e-6)


class TestWarmup:
    def test_off_by_default(self):
        schedule = learning_rate_schedule(1e-3, 100, 0.0)

        assert jnp.isclose(schedule(0), 1e-3)
        assert jnp.isclose(schedule(50), 0.5e-3)
        assert jnp.isclose(schedule(100), 0.0)

    def test_ramps_up_then_decays(self):
        schedule = learning_rate_schedule(1e-3, 100, 0.1)

        assert jnp.isclose(schedule(0), 0.0)
        assert jnp.isclose(schedule(5), 0.5e-3)
        assert jnp.isclose(schedule(10), 1e-3)
        assert jnp.isclose(schedule(55), 0.5e-3)
        assert jnp.isclose(schedule(100), 0.0)

    @pytest.mark.parametrize("optimizer_type", ["adamw", "muon"])
    def test_first_update_is_zero(self, optimizer_type):
        updates = updates_for(make_config(type=optimizer_type, warmup_fraction=0.1))

        assert all(jnp.all(update == 0) for update in updates)


class TestMuonConsistentRms:
    def test_scales_only_muon_parameters(self):
        # kernel shape is (8, 16): default width scale is sqrt(16 / 8) = sqrt(2),
        # consistent_rms=0.2 scales by sqrt(max(8, 16)) * 0.2 = 0.8
        adam_base, muon_base = first_update(make_config())
        adam_rms, muon_rms = first_update(make_config(consistent_rms=0.2))

        expected_ratio = (jnp.sqrt(16.0) * 0.2) / jnp.sqrt(16.0 / 8.0)
        assert jnp.array_equal(adam_rms, adam_base)
        assert jnp.allclose(muon_rms, muon_base * expected_ratio, rtol=1e-5)
        assert jnp.abs(muon_base).max() > 0

    def test_defaults_to_none_and_accepts_null_json(self):
        config = make_config()
        assert config.consistent_rms is None

        parsed = OptimizerConfig.model_validate_json(
            config.model_dump_json(), strict=True
        )
        assert parsed.consistent_rms is None

    @pytest.mark.parametrize("value", [0.0, -0.2])
    def test_rejects_non_positive(self, value):
        with pytest.raises(ValidationError):
            make_config(consistent_rms=value)


class TestGradientClipping:
    @pytest.mark.parametrize("optimizer_type", ["adamw", "muon"])
    def test_clips_global_norm_across_steps(self, optimizer_type):
        keys = jax.random.split(jax.random.PRNGKey(2), 4)
        params = {
            "action_embedder": {"embedding_table": jnp.ones((5, 8))},
            "layers": {"ffn": {"up_proj": {"kernel": jnp.ones((8, 16))}}},
        }
        grads_step1 = {
            "action_embedder": {
                "embedding_table": 0.05 * jax.random.normal(keys[0], (5, 8))
            },
            "layers": {
                "ffn": {
                    "up_proj": {"kernel": 0.05 * jax.random.normal(keys[1], (8, 16))}
                }
            },
        }
        grads_step2 = {
            "action_embedder": {
                "embedding_table": jax.random.normal(keys[2], (5, 8))
            },
            "layers": {
                "ffn": {"up_proj": {"kernel": jax.random.normal(keys[3], (8, 16))}}
            },
        }

        def second_update(max_norm: float, spike: float):
            tx = create_optimizer(
                make_config(type=optimizer_type, max_norm=max_norm), update_steps=100
            )
            state = tx.init(params)
            _, state = tx.update(grads_step1, state, params)
            spiked = jax.tree.map(lambda g: spike * g, grads_step2)
            updates, _ = tx.update(spiked, state, params)
            return cast(dict[str, Any], updates)

        # once a gradient spike exceeds max_norm, further scaling clips to the same vector
        clipped_small = second_update(max_norm=1.0, spike=1.0)
        clipped_large = second_update(max_norm=1.0, spike=10.0)
        for leaf_a, leaf_b in zip(
            jax.tree.leaves(clipped_small), jax.tree.leaves(clipped_large)
        ):
            assert jnp.allclose(leaf_a, leaf_b, rtol=1e-4, atol=1e-6)

        # without clipping, a 10x larger spike shifts the momentum direction
        unclipped_small = second_update(max_norm=1e9, spike=1.0)
        unclipped_large = second_update(max_norm=1e9, spike=10.0)
        assert not jnp.allclose(
            unclipped_small["layers"]["ffn"]["up_proj"]["kernel"],
            unclipped_large["layers"]["ffn"]["up_proj"]["kernel"],
            rtol=1e-2,
        )


class TestAttentionMuonDimNumbers:
    def test_unfused_qkv_and_out_use_muon(self):
        attn = AttentionBlock(
            d_model=32,
            config=AttentionConfig(num_heads=4, num_kv_heads=2, head_dim=8),
            max_seq_length=16,
            attention_impl="xla",
            ctx=ModuleContext(
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                kernel_init=nnx.initializers.normal(),
            ),
            rngs=nnx.Rngs(default=0),
        )
        params = {
            "layers": {"history": nnx.to_pure_dict(nnx.state(attn, nnx.Param))}
        }
        dim_nums = cast(dict[str, Any], muon_dim_numbers_fn(params))
        history = dim_nums["layers"]["history"]

        expected_qkv = optax.contrib.MuonDimensionNumbers(
            reduction_axis=0, output_axis=(1, 2)
        )
        expected_out = optax.contrib.MuonDimensionNumbers(
            reduction_axis=(0, 1), output_axis=2
        )

        assert history["q_proj"]["kernel"] == expected_qkv
        assert history["k_proj"]["kernel"] == expected_qkv
        assert history["v_proj"]["kernel"] == expected_qkv
        assert history["out"]["kernel"] == expected_out

        # 2D QKV biases and per-head attention sinks stay on AdamW without weight decay
        assert history["q_proj"]["bias"] is None
        assert history["k_proj"]["bias"] is None
        assert history["v_proj"]["bias"] is None
        assert history["out"]["bias"] is None
        assert history["key_sink"] is None
        assert history["value_sink"] is None

        decay = cast(dict[str, Any], weight_decay_mask(params))["layers"]["history"]
        assert decay["q_proj"]["kernel"] is True
        assert decay["q_proj"]["bias"] is False
        assert decay["k_proj"]["bias"] is False
        assert decay["v_proj"]["bias"] is False
        assert decay["key_sink"] is False
        assert decay["value_sink"] is False

        # verify the same exclusions hold on real nnx.State paths (which end in `.value`)
        state_params = {"layers": {"history": nnx.state(attn, nnx.Param)}}
        state_dims = cast(Any, muon_dim_numbers_fn(state_params))["layers"]["history"]
        state_decay = cast(Any, weight_decay_mask(state_params))["layers"]["history"]
        assert state_dims["q_proj"]["kernel"].get_value() == expected_qkv
        assert state_dims["q_proj"]["bias"].get_value() is None
        assert state_dims["key_sink"].get_value() is None
        assert state_dims["value_sink"].get_value() is None
        assert state_decay["q_proj"]["kernel"].get_value() is True
        assert state_decay["q_proj"]["bias"].get_value() is False
        assert state_decay["key_sink"].get_value() is False
        assert state_decay["value_sink"].get_value() is False

    def test_flow_modules_use_adamw(self):
        params = {
            "flow_time_encoder": {
                "ff_block": {
                    "up_proj": {"kernel": jnp.ones((1, 32)), "bias": jnp.zeros(32)},
                    "down_proj": {"kernel": jnp.ones((32, 32)), "bias": jnp.zeros(32)},
                }
            },
            "obs_vec_head": {
                "up_proj": {"kernel": jnp.ones((32, 64)), "bias": jnp.zeros(64)},
                "down_proj": {"kernel": jnp.ones((64, 32)), "bias": jnp.zeros(32)},
            },
        }
        dim_nums = cast(dict[str, Any], muon_dim_numbers_fn(params))
        assert all(leaf is None for leaf in jax.tree.leaves(dim_nums, is_leaf=lambda x: x is None))

    def test_qkv_projections_orthogonalize_independently(self):
        attn = AttentionBlock(
            d_model=32,
            config=AttentionConfig(num_heads=4, num_kv_heads=2, head_dim=8),
            max_seq_length=16,
            attention_impl="xla",
            ctx=ModuleContext(
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                kernel_init=nnx.initializers.normal(),
            ),
            rngs=nnx.Rngs(default=0),
        )
        params = {
            "layers": {"history": nnx.to_pure_dict(nnx.state(attn, nnx.Param))}
        }
        leaves, treedef = jax.tree.flatten(params)
        keys = jax.random.split(jax.random.PRNGKey(3), len(leaves))
        grads = jax.tree.unflatten(
            treedef,
            [jax.random.normal(k, leaf.shape) for k, leaf in zip(keys, leaves)],
        )

        # large max_norm so global clipping does not couple q_proj and k_proj
        tx = create_optimizer(make_config(max_norm=1e9), update_steps=100)
        updates_base, _ = tx.update(grads, tx.init(params), params)

        grads_perturbed = jax.tree.map(lambda x: x, grads)
        grads_perturbed["layers"]["history"]["k_proj"]["kernel"] = (
            10.0 * grads_perturbed["layers"]["history"]["k_proj"]["kernel"]
        )
        updates_perturbed, _ = tx.update(grads_perturbed, tx.init(params), params)

        assert jnp.array_equal(
            updates_base["layers"]["history"]["q_proj"]["kernel"],
            updates_perturbed["layers"]["history"]["q_proj"]["kernel"],
        )
