import math
import time
from functools import partial
from typing import cast

import jax
import jax.numpy as jnp
from flax import nnx
from jaxtyping import Array, Float, Float32, Integer
from mapox import Environment, TimeStep
from rich.console import Console
from rich.progress import track
from rich.table import Table

from mapox_trainer.checkpointer import Checkpointer
from mapox_trainer.config import Config, PPOConfig
from mapox_trainer.constants import index_type
from mapox_trainer.envs import create_env_factory
from mapox_trainer.experiment import Experiment
from mapox_trainer.logger import JaxLogger, describe
from mapox_trainer.model.network import TransformerActorCritic
from mapox_trainer.optimizer import create_optimizer
from mapox_trainer.rollout import (
    Rollout,
    RolloutState,
    discounted_episode_return,
)
from mapox_trainer.types import typechecked
from mapox_trainer.util import (
    add_seq_dim,
    count_parameters,
    format_count,
    json_normalize,
)


@typechecked
def explained_variance(
    values: Float[Array, "*Lead"], targets: Float[Array, "*Lead"]
) -> Float[Array, ""]:
    target_var = jnp.var(targets)
    return jnp.where(
        target_var > 0,
        1.0 - jnp.var(targets - values) / target_var,
        0.0,
    )


@typechecked
def create_training_logs() -> dict[str, Float32[Array, ""]]:
    return {
        "rewards": jnp.array(0.0),
        "discounted_return": jnp.array(0.0),
        "value_loss": jnp.array(0.0),
        "actor_loss": jnp.array(0.0),
        "entropy_loss": jnp.array(0.0),
        "total_loss": jnp.array(0.0),
        "value": jnp.array(0.0),
        "value_min": jnp.array(0.0),
        "value_max": jnp.array(0.0),
        "approx_kl": jnp.array(0.0),
        "explained_variance": jnp.array(0.0),
        "flow_loss": jnp.array(0.0),
    }


def evaluate(
    model: TransformerActorCritic,
    rollout: Rollout,
    rngs: nnx.Rngs,
    env: Environment,
    hypers: PPOConfig,
):
    reset_key = rngs.env()
    env_state, timestep = env.reset(reset_key)

    rollout_state = rollout.create_state()
    carry = model.initialize_carry(rollout.batch_size, rngs)

    def _step(i, x):
        rollout_state, rngs, env_state, env_timestep, carry = x

        action_key = rngs.action()
        env_key = rngs.env()

        model_result = model(
            add_seq_dim(env_timestep),
            True,
            jnp.ones((rollout.batch_size, 1), dtype=jnp.float32),
            carry,
        )

        action = model_result.policy.sample(seed=action_key)
        log_prob = cast(jax.Array, model_result.policy.log_prob(action)).squeeze(axis=-1)
        action = action.squeeze(axis=-1).astype(index_type)
        value = model_result.value.value().squeeze(axis=-1)

        env_state, next_timestep = env.step(env_state, action, env_key)

        rollout_state = rollout.store(
            rollout_state,
            step=i,
            timestep=env_timestep,
            next_timestep=next_timestep,
            log_prob=log_prob,
            value=value,
        )

        return (
            rollout_state,
            rngs,
            env_state,
            next_timestep,
            model_result.carry,
        )

    rollout_state, rngs, env_state, timestep, carry = nnx.fori_loop(
        0,
        rollout.trajectory_length,
        _step,
        init_val=(
            rollout_state,
            rngs,
            env_state,
            timestep,
            carry,
        ),
    )

    # save the last value
    model_result = model(
        add_seq_dim(timestep),
        True,
        jnp.ones((rollout.batch_size, 1), dtype=jnp.float32),
        carry
    )
    value = model_result.value.value().squeeze(axis=-1)
    rollout_state = rollout_state._replace(
        values=rollout_state.values.at[:, -1].set(value)
    )

    rollout_state = rollout.calculate_advantage(
        rollout_state,
        discount=hypers.discount,
        gae_lambda=hypers.gae_lambda,
        norm_adv=hypers.normalize_advantage,
    )

    env_logs = env.create_logs(env_state)

    return rollout_state, env_logs, rngs


class EmaTargetEncoder(nnx.Module):
    """EMA copy of the observation/reward encoder + RunningNorm for flow targets."""

    def __init__(self, model: TransformerActorCritic):
        self.obs_encoder = nnx.clone(model.obs_encoder)
        self.reward_encoder = nnx.clone(model.reward_encoder)
        self.obs_norm = nnx.clone(model.obs_norm)

    def encode_obs_raw(self, obs: jax.Array, reward: jax.Array) -> jax.Array:
        return self.obs_encoder(jnp.asarray(obs)) + self.reward_encoder(
            jnp.asarray(reward)
        )

    def __call__(self, obs: jax.Array, reward: jax.Array) -> jax.Array:
        return self.obs_norm(self.encode_obs_raw(obs, reward))

    def update_weights(self, model: TransformerActorCritic, decay: float) -> None:
        ema_params = nnx.state((self.obs_encoder, self.reward_encoder), nnx.Param)
        online_params = nnx.state((model.obs_encoder, model.reward_encoder), nnx.Param)
        updated = jax.tree.map(
            lambda e, o: decay * e + (1.0 - decay) * jax.lax.stop_gradient(o),
            ema_params,
            online_params,
        )
        nnx.update((self.obs_encoder, self.reward_encoder), updated)


@typechecked
def ppo_loss(
    model: TransformerActorCritic,
    rollout: RolloutState,
    hypers: PPOConfig,
    rng: jax.Array,
    progress: Float[Array, ""],
    ema_encoder: EmaTargetEncoder | None = None,
) -> tuple[Float[Array, ""], dict[str, Float[Array, ""]]]:
    batch_obs = rollout.obs
    batch_target = rollout.targets
    batch_log_prob = rollout.log_prob
    batch_actions = rollout.actions
    batch_action_masks = rollout.action_mask
    batch_advantage = rollout.advantages
    batch_terminated = rollout.terminated

    batch_last_actions = rollout.last_actions
    batch_last_rewards = rollout.last_rewards
    batch_task_ids = rollout.task_ids

    positions = jnp.arange(batch_obs.shape[1], dtype=jnp.int32)[None, :]

    timestep = TimeStep(
        obs=batch_obs,
        time=positions,
        terminated=batch_terminated,
        last_action=batch_last_actions,
        reward=batch_last_rewards,
        action_mask=batch_action_masks,
        task_ids=batch_task_ids,
    )
    model_result = model(timestep, inference=False)
    log_probs = model_result.policy.log_prob(batch_actions)

    value_loss = model_result.value.loss(batch_target).mean()
    value = model_result.value.value()

    log_ratio = log_probs - batch_log_prob
    ratio = jnp.exp(log_ratio)

    pg_loss1 = ratio * batch_advantage
    pg_loss2 = (
        jnp.clip(ratio, 1.0 - hypers.pg_clip, 1.0 + hypers.pg_clip) * batch_advantage
    )

    actor_loss = -jnp.minimum(pg_loss1, pg_loss2).mean()

    entropy_loss = -model_result.policy.entropy().mean()

    total_loss = (
        hypers.vf_coef * value_loss + actor_loss + hypers.entropy_coef * entropy_loss
    )

    # next-state flow loss: single transformer pass + 4-layer AdaLN-Zero ResMLP head
    flow_loss = jnp.array(0.0)
    if hypers.flow_coef > 0.0:
        flow_key, x0_key = jax.random.split(rng)
        if hypers.flow_time_mode == "zero":
            flow_time = jnp.zeros(
                batch_last_rewards[:, 1:].shape, dtype=jnp.float32
            )
        else:
            flow_time = jax.nn.sigmoid(
                jax.random.normal(
                    flow_key, batch_last_rewards[:, 1:].shape, dtype=jnp.float32
                )
                * 0.8
                - 0.8
            )
        if hypers.flow_ema_decay > 0.0 and ema_encoder is not None:
            x1 = jax.lax.stop_gradient(
                ema_encoder(batch_obs[:, 1:], batch_last_rewards[:, 1:])
            ).astype(jnp.float32)
        else:
            x1 = jax.lax.stop_gradient(
                model_result.combined_obs_encoding[:, 1:]
            ).astype(jnp.float32)
        x0 = jax.random.normal(x0_key, x1.shape, dtype=jnp.float32)
        t = flow_time[..., None]
        xt = (1.0 - t) * x0 + t * x1
        obs_pred = model.predict_next_obs(
            z=model_result.hidden[:, :-1],
            actions=batch_actions[:, :-1],
            xt=xt,
            flow_time=flow_time,
        )
        denom = jnp.maximum(1.0 - t, 0.05)
        per_step_loss = jnp.mean(jnp.square((x1 - obs_pred) / denom), axis=-1)
        valid = (~rollout.next_terminated[:, :-1]).astype(jnp.float32)
        flow_loss = jnp.sum(per_step_loss * valid) / jnp.maximum(jnp.sum(valid), 1.0)
        total_loss = total_loss + hypers.flow_coef * flow_loss

    logs = {
        "rewards": rollout.rewards.sum(axis=1).mean(),
        "discounted_return": discounted_episode_return(
            rollout.rewards, rollout.next_terminated, hypers.discount
        ),
        "value_loss": value_loss,
        "actor_loss": actor_loss,
        "entropy_loss": entropy_loss,
        "total_loss": total_loss,
        "value": jnp.mean(value),
        "value_min": jnp.min(value),
        "value_max": jnp.max(value),
        "approx_kl": (ratio - 1 - log_ratio).mean(),
        "explained_variance": explained_variance(value, batch_target),
        "flow_loss": flow_loss,
    }

    return total_loss, logs


@typechecked
def train(
    model: TransformerActorCritic,
    ema_encoder: EmaTargetEncoder | None,
    optimizer: nnx.Optimizer,
    rngs: nnx.Rngs,
    step: Integer[Array, ""],
    rollout: Rollout,
    env: Environment,
    config: Config,
):
    hypers = config.learner.trainer

    @partial(nnx.grad, has_aux=True)
    def _vec_grad(model, ema_encoder, rollout_state, rng, progress):
        return ppo_loss(
            model, rollout_state, hypers, rng, progress, ema_encoder=ema_encoder
        )

    def _minibatch_step(carry, rollout_state, rng):
        model, ema_encoder, optimizer, logs, progress = carry
        grad, step_logs = _vec_grad(model, ema_encoder, rollout_state, rng, progress)

        optimizer.update(model, grad)
        if hypers.flow_ema_decay > 0.0 and ema_encoder is not None:
            ema_encoder.update_weights(model, hypers.flow_ema_decay)
        logs = jax.tree.map(lambda x, y: x + y, logs, step_logs)

        return (model, ema_encoder, optimizer, logs, progress)

    def _epoch_step(i, x):
        model, ema_encoder, optimizer, rollout_state, logs, rngs, progress = x

        minibatch_rng = rngs.shuffle()
        ppo_rng = rngs.ppo()
        minibatch_rollout_state = rollout.create_minibatches(
            rollout_state, hypers.minibatch_count, minibatch_rng
        )
        ppo_rngs = jax.random.split(ppo_rng, hypers.minibatch_count)
        model, ema_encoder, optimizer, logs, progress = nnx.scan(
            _minibatch_step, in_axes=(nnx.Carry, 0, 0), out_axes=nnx.Carry
        )(
            (model, ema_encoder, optimizer, logs, progress),
            minibatch_rollout_state,
            ppo_rngs,
        )

        return model, ema_encoder, optimizer, rollout_state, logs, rngs, progress

    def _update_obs_norm(
        model: TransformerActorCritic,
        ema_encoder: EmaTargetEncoder | None,
        rollout_state: RolloutState,
    ) -> None:
        # scan over minibatch chunks to compute exact rollout moments without
        # allocating the full (B, T) CNN activation tensor at once
        mb_count = hypers.minibatch_count
        obs_chunks = rollout_state.obs.reshape(mb_count, -1, *rollout_state.obs.shape[1:])
        rew_chunks = rollout_state.last_rewards.reshape(
            mb_count, -1, *rollout_state.last_rewards.shape[1:]
        )

        use_ema = hypers.flow_ema_decay > 0.0 and ema_encoder is not None
        d = model.obs_norm.mean[...].shape[0]

        def _chunk_moments(carry, chunk):
            sum_m, sum_m2, ema_m, ema_m2 = carry
            obs_c, rew_c = chunk
            raw = model.encode_obs_raw(obs_c, rew_c).astype(jnp.float32)
            sum_m = sum_m + jnp.mean(raw, axis=(0, 1))
            sum_m2 = sum_m2 + jnp.mean(jnp.square(raw), axis=(0, 1))
            if use_ema:
                ema_raw = ema_encoder.encode_obs_raw(obs_c, rew_c).astype(jnp.float32)
                ema_m = ema_m + jnp.mean(ema_raw, axis=(0, 1))
                ema_m2 = ema_m2 + jnp.mean(jnp.square(ema_raw), axis=(0, 1))
            return (sum_m, sum_m2, ema_m, ema_m2), None

        zeros = jnp.zeros((d,), dtype=jnp.float32)
        init = (zeros, zeros, zeros, zeros)
        (sum_m, sum_m2, ema_m, ema_m2), _ = jax.lax.scan(
            _chunk_moments, init, (obs_chunks, rew_chunks)
        )
        batch_mean = sum_m / mb_count
        batch_var = jnp.maximum(sum_m2 / mb_count - jnp.square(batch_mean), 0.0)
        model.obs_norm.update_from_moments(batch_mean, batch_var)
        if use_ema:
            ema_batch_mean = ema_m / mb_count
            ema_batch_var = jnp.maximum(
                ema_m2 / mb_count - jnp.square(ema_batch_mean), 0.0
            )
            ema_encoder.obs_norm.update_from_moments(ema_batch_mean, ema_batch_var)

    def _global_step(i, x):
        model, ema_encoder, optimizer, logs, env_logs, rngs, step_value = x
        progress = step_value / config.update_steps

        rollout_state, env_log_update, rngs = evaluate(
            model,
            rollout,
            rngs,
            env,
            hypers,
        )
        model, ema_encoder, optimizer, rollout_state, logs, rngs, _ = nnx.fori_loop(
            0,
            hypers.epoch_count,
            _epoch_step,
            init_val=(
                model,
                ema_encoder,
                optimizer,
                rollout_state,
                logs,
                rngs,
                progress,
            ),
        )
        _update_obs_norm(model, ema_encoder, rollout_state)

        env_logs = jax.tree.map(lambda x, y: x + y, env_logs, env_log_update)

        return model, ema_encoder, optimizer, logs, env_logs, rngs, step_value + 1

    logs = create_training_logs()
    env_logs = env.create_placeholder_logs()

    model, ema_encoder, optimizer, logs, env_logs, rngs, step = nnx.fori_loop(
        0,
        config.updates_per_jit,
        _global_step,
        init_val=(model, ema_encoder, optimizer, logs, env_logs, rngs, step),
    )

    logs = jax.tree.map(
        lambda x: (
            x / (config.updates_per_jit * hypers.epoch_count * hypers.minibatch_count)
        ),
        logs,
    )
    env_logs = jax.tree.map(lambda x: x / config.updates_per_jit, env_logs)

    return model, ema_encoder, optimizer, rngs, step, {"algo": logs, "env": env_logs}


def replicate_model(optimizer, sharding):
    state = nnx.state(optimizer)
    state = jax.device_put(state, sharding)
    nnx.update(optimizer, state)


def print_run_summary(
    console: Console,
    experiment: Experiment,
    elapsed: float,
    total_env_steps: int,
    logs: dict | None,
):
    hours, rem = divmod(int(elapsed), 3600)
    minutes, seconds = divmod(rem, 60)

    console.rule("[bold green]Run complete")
    console.print(f"Run: {experiment.unique_token}")
    console.print(f"Time: {hours:d}:{minutes:02d}:{seconds:02d}")
    console.print(
        f"Env steps: {format_count(total_env_steps)} "
        f"({format_count(int(total_env_steps / max(elapsed, 1e-9)))}/s)"
    )
    console.print(f"Checkpoints: {experiment.checkpoints_url}")

    if logs is None:
        return

    table = Table(title="Final metrics")
    table.add_column("metric")
    table.add_column("value", justify="right")
    for key, value in json_normalize(jax.tree.map(describe, logs), sep=".").items():
        value = float(value)
        table.add_row(key, f"{value:.4f}")
    console.print(table)


def block_all(xs):
    return jax.tree_util.tree_map(lambda x: x.block_until_ready(), xs)


def load_init_weights(model: nnx.Module, experiment: Experiment):
    """Start `model` from the latest checkpoint of the run named by
    `config.init_from`. The optimizer state is not carried over."""
    name = experiment.config.init_from
    if name is None:
        return

    source = Experiment.load(name, experiment.base_dir)
    if source.config.learner.model != experiment.config.learner.model:
        raise ValueError(f"init_from: learner.model differs from the config of {name}")

    with Checkpointer(source.checkpoints_url) as checkpointer:
        if checkpointer.mngr.latest_step() is None:
            raise ValueError(f"init_from: {name} has no checkpoints")
        # orbax raises if a parameter is missing or has a different shape
        checkpointer.restore_latest(model)


def train_run(experiment: Experiment):
    console = Console()

    max_steps = experiment.config.max_env_steps

    logger = JaxLogger(experiment, console)
    checkpointer = Checkpointer(experiment.checkpoints_url)

    env_factory = create_env_factory()
    env = env_factory.create_env(experiment.config.environment, max_steps)
    task_count = env.num_tasks

    batch_size = env.num_agents

    rollout_size = batch_size

    rngs = nnx.Rngs(default=experiment.default_seed)
    rollout = Rollout(rollout_size, max_steps, env.observation_spec, env.action_spec)

    model = TransformerActorCritic(
        experiment.config.learner.model,
        env.observation_spec,
        env.action_spec.n,
        max_seq_length=max_steps,
        task_count=task_count,
        rngs=rngs,
    )
    load_init_weights(model, experiment)

    ema_encoder = (
        EmaTargetEncoder(model)
        if experiment.config.learner.trainer.flow_ema_decay > 0.0
        else None
    )

    optimizer = nnx.Optimizer(
        model,
        tx=create_optimizer(
            experiment.config.learner.optimizer,
            experiment.config.update_steps
            * experiment.config.learner.trainer.minibatch_count
            * experiment.config.learner.trainer.epoch_count,
        ),
        wrt=nnx.Param,
    )

    jitted_train = nnx.jit(train, static_argnums=(5, 6, 7))

    env_steps_per_update = (
        batch_size
        * max_steps
        # * device_rngs.shape[0]
        * experiment.config.updates_per_jit
    )
    outer_updates = experiment.config.update_steps // experiment.config.updates_per_jit

    console.print(f"Starting Training: {experiment.unique_token}")
    console.print(f"Parameter Count: {count_parameters(model)}")
    console.print(f"Agent Count: {env.num_agents}")

    checkpoint_interval: int | None = None
    if experiment.config.num_checkpoints > 0 and outer_updates > 0:
        checkpoint_interval = max(
            1,
            math.ceil(outer_updates / experiment.config.num_checkpoints),
        )

    run_start_time = time.time()
    logs = None

    step = jnp.asarray(0, dtype=jnp.int32)
    for i in track(range(outer_updates), description="Training", console=console):
        start_time = time.time()

        model, ema_encoder, optimizer, rngs, step, logs = jitted_train(
            model, ema_encoder, optimizer, rngs, step, rollout, env, experiment.config
        )
        rust_logs = env.consume_metrics()
        logs["env"] = rust_logs

        # this should be delayed n-1 for jax to use async dispatch
        logger.log(logs, i)

        stop_time = time.time()

        delta_time = stop_time - start_time
        console.print(
            f"Steps per second: {format_count(int(env_steps_per_update / delta_time))}"
        )
        console.print(
            f"Updates per second: {experiment.config.updates_per_jit / delta_time}"
        )

        if checkpoint_interval is not None and (i + 1) % checkpoint_interval == 0:
            completed_updates = (i + 1) * experiment.config.updates_per_jit
            checkpointer.save(model, optimizer, completed_updates)

    checkpointer.save(model, optimizer, experiment.config.update_steps)

    logger.close()
    checkpointer.close()

    print_run_summary(
        console,
        experiment,
        time.time() - run_start_time,
        env_steps_per_update * outer_updates,
        logs,
    )

    return -1.0
