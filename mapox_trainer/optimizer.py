import jax
import optax

from mapox_trainer.config import OptimizerConfig


def learning_rate_schedule(
    peak: float, update_steps: int, warmup_fraction: float
) -> optax.Schedule:
    """Linear decay from `peak` to zero, after a linear warmup from zero over
    the first `warmup_fraction` of the steps."""
    warmup_steps = int(update_steps * warmup_fraction)
    if warmup_steps == 0:
        return optax.linear_schedule(peak, 0, update_steps)

    return optax.join_schedules(
        [
            optax.linear_schedule(0, peak, warmup_steps),
            optax.linear_schedule(peak, 0, update_steps - warmup_steps),
        ],
        [warmup_steps],
    )


def weight_decay_mask(params):
    """Weight decay is for the matrices: biases, norm scales, and sinks are left out."""

    def decide(path, x):
        names = _path_names(path)
        if any(name in NO_DECAY_LEAVES for name in names):
            return False
        return getattr(x, "ndim", 0) >= 2

    return jax.tree.map_with_path(decide, params)


def create_optimizer(
    optimizer_config: OptimizerConfig, update_steps: int
) -> optax.GradientTransformation:
    learning_rate = learning_rate_schedule(
        optimizer_config.learning_rate,
        update_steps,
        optimizer_config.warmup_fraction,
    )

    match optimizer_config.type:
        case "adamw":
            tx = optax.adamw(
                learning_rate,
                b1=optimizer_config.beta1,
                b2=optimizer_config.beta2,
                weight_decay=optimizer_config.weight_decay,
                eps=optimizer_config.eps,
                mask=weight_decay_mask,
            )
        case "muon":
            adam_peak = optimizer_config.adam_learning_rate
            if adam_peak is None:
                adam_peak = optimizer_config.learning_rate
            adam_learning_rate = learning_rate_schedule(
                adam_peak, update_steps, optimizer_config.warmup_fraction
            )

            muon = optax.contrib.muon(
                learning_rate,
                # beta1 drives both momentum terms: muon's and adam's
                beta=optimizer_config.beta1,
                eps=optimizer_config.eps,
                weight_decay=optimizer_config.weight_decay,
                adam_learning_rate=adam_learning_rate,
                adam_weight_decay=optimizer_config.weight_decay,
                adam_b1=optimizer_config.beta1,
                adam_b2=optimizer_config.beta2,
                muon_weight_dimension_numbers=muon_dim_numbers_fn,
                consistent_rms=optimizer_config.consistent_rms,
            )
            # optax's muon has no decay mask for its adam side, so the
            # parameters that skip weight decay get the same adam without it
            # (nesterov is what muon gives its own adam)
            undecayed_adam = optax.adamw(
                adam_learning_rate,
                b1=optimizer_config.beta1,
                b2=optimizer_config.beta2,
                eps=optimizer_config.eps,
                weight_decay=0.0,
                nesterov=True,
            )

            tx = optax.partition(
                {"decay": muon, "no_decay": undecayed_adam},
                lambda params: jax.tree.map(
                    lambda decays: "decay" if decays else "no_decay",
                    weight_decay_mask(params),
                ),
            )

    return optax.chain(optax.clip_by_global_norm(optimizer_config.max_norm), tx)


# top-level modules that stay on AdamW: embeddings (the action embedder is
# also the tied policy head), input encoders, and output heads
EXCLUDE_TOP = {
    "action_embedder",
    "task_embedder",
    "reward_encoder",
    "flow_time_encoder",
    "obs_encoder",
    "value_head",
    "obs_vec_head",
}

# leaf names that are not linear transformation matrices (even when 2D, such as
# LinearGeneral QKV biases or per-head attention sinks)
NO_DECAY_LEAVES = {"bias", "key_sink", "value_sink"}

# attention kernels are 3D, so they need explicit axes to be treated as one
# matrix: q/k/v_proj are (d_model, heads, head_dim), out is (heads, head_dim, d_model)
_QKV_DIM_NUMBERS = optax.contrib.MuonDimensionNumbers(
    reduction_axis=0, output_axis=(1, 2)
)
ATTENTION_DIM_NUMBERS = {
    "q_proj": _QKV_DIM_NUMBERS,
    "k_proj": _QKV_DIM_NUMBERS,
    "v_proj": _QKV_DIM_NUMBERS,
    "out": optax.contrib.MuonDimensionNumbers(reduction_axis=(0, 1), output_axis=2),
}


def _path_names(path) -> list:
    return [
        getattr(k, "key", getattr(k, "idx", getattr(k, "name", None))) for k in path
    ]


def muon_dim_numbers_fn(params):
    """Return a pytree mirroring `params` with:
    - MuonDimensionNumbers for leaves you want Muon on
    - None for leaves you want AdamW on
    """

    def decide(path, x):
        names = _path_names(path)
        # ignore whole subtrees by their top-level module name
        if names and names[0] in EXCLUDE_TOP:
            return None
        if not hasattr(x, "ndim"):
            return None
        if any(name in NO_DECAY_LEAVES for name in names):
            return None
        if x.ndim == 3 and "history" in names and "kernel" in names:
            for module, dim_numbers in ATTENTION_DIM_NUMBERS.items():
                if module in names:
                    return dim_numbers
        if x.ndim == 2:
            return optax.contrib.MuonDimensionNumbers()
        return None  # biases, norm scales, conv kernels -> AdamW

    return jax.tree.map_with_path(decide, params)
