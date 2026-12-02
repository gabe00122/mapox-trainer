"""Tests for the optimizer factory."""

from typing import Any, cast

import jax
import jax.numpy as jnp
import optax
import pytest

from mapox_trainer.config import OptimizerConfig
from mapox_trainer.optimizer import create_optimizer, learning_rate_schedule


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
