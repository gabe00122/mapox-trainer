import random
from typing import Literal

from mapox import EnvironmentConfig
from pydantic import BaseModel, ConfigDict, Field, model_validator


class GridCnnObsEncoderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    obs_type: Literal["grid_cnn"] = "grid_cnn"
    kernels: tuple[tuple[int, int], ...]
    strides: tuple[tuple[int, int], ...]
    channels: tuple[int, ...]
    embedding_dim: int = 16
    learned_embeddings: bool = False


class GridResnetObsEncoderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    obs_type: Literal["grid_resnet"] = "grid_resnet"
    channels: tuple[int, ...] = (32, 64, 64)
    blocks_per_stage: tuple[int, ...] = (1, 2, 2)
    embedding_dim: int = 32
    learned_embeddings: bool = True
    pos_embedding: bool = True

    @model_validator(mode="after")
    def _validate_stages(self) -> "GridResnetObsEncoderConfig":
        if len(self.channels) == 0:
            raise ValueError("channels must be non-empty")
        if len(self.channels) != len(self.blocks_per_stage):
            raise ValueError("channels and blocks_per_stage must have the same length")
        if any(b < 0 for b in self.blocks_per_stage):
            raise ValueError("blocks_per_stage entries must be >= 0")
        if sum(self.blocks_per_stage) < 1:
            raise ValueError("blocks_per_stage must contain at least one block")
        if any(b < 1 for b in self.blocks_per_stage[1:]):
            raise ValueError("downsampling stages (index >= 1) must have >= 1 block")
        return self


class FlattenedObsEncoderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    obs_type: Literal["grid_flattened"] = "grid_flattened"


class LinearObsEncoderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    obs_type: Literal["linear"] = "linear"


class AttentionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    type: Literal["attention"] = "attention"

    num_heads: int
    num_kv_heads: int
    head_dim: int
    sliding_window: int | None = None

    rope_max_wavelength: float = 10_000


class RnnConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    type: Literal["rnn"] = "rnn"

type ActivationType = Literal["relu", "relu2", "gelu", "silu", "mish"]

class FeedForwardConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    size: int
    glu: bool = True
    activation: ActivationType


class LayerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    feed_forward: FeedForwardConfig
    history: AttentionConfig | RnnConfig | None = Field(
        default=None, discriminator="type"
    )


class MseCriticConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    type: Literal["mse"] = "mse"

    hidden_dim: int | None = None


class HlGaussConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    type: Literal["hl_gauss"] = "hl_gauss"

    min: float
    max: float
    n_logits: int
    sigma: float

    hidden_dim: int | None = None


class TransformerActorCriticConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    obs_encoder: (
        LinearObsEncoderConfig
        | GridCnnObsEncoderConfig
        | GridResnetObsEncoderConfig
        | FlattenedObsEncoderConfig
    ) = Field(discriminator="obs_type")
    hidden_features: int

    layer: LayerConfig
    num_layers: int

    value: MseCriticConfig | HlGaussConfig = Field(discriminator="type")
    task_embedding: bool = True

    norm: Literal["layer_norm", "rms_norm"]
    kernel_init: Literal["glorot_uniform", "he_uniform", "lecun_uniform", "normal"] = (
        "glorot_uniform"
    )
    dtype: Literal["float32", "bfloat16", "float16"] = "float32"
    param_dtype: Literal["float32", "bfloat16"] = "float32"


class LoggerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    use_console: bool = True
    use_tb: bool = False
    use_neptune: bool = False
    use_wandb: bool = False
    use_jsonl: bool = True


class OptimizerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["adamw", "muon"]
    learning_rate: float
    # muon only: learning rate for the parameters it leaves on adamw,
    # defaults to learning_rate
    adam_learning_rate: float | None = None
    # muon only: scale updates by sqrt(max(fan_in, fan_out)) * consistent_rms
    # instead of width scaling sqrt(max(1, fan_out / fan_in)); 0.2 matches adamw
    consistent_rms: float | None = Field(default=None, gt=0.0)
    # share of the optimizer steps spent ramping the learning rate up from zero
    warmup_fraction: float = Field(default=0.0, ge=0.0, lt=1.0)
    weight_decay: float
    eps: float
    beta1: float
    beta2: float
    max_norm: float


class PPOConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    trainer_type: Literal["ppo"]

    epoch_count: int = 1
    minibatch_count: int = 1
    vf_coef: float = 0.05
    entropy_coef: float = 0.005
    pg_clip: float = 0.2
    discount: float = 0.95
    gae_lambda: float = 0.95
    normalize_advantage: bool = False

    flow_coef: float = 0.0
    flow_ema_decay: float = Field(default=0.0, ge=0.0, lt=1.0)
    flow_time_mode: Literal["jit", "zero"] = "jit"


class LearnerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    optimizer: OptimizerConfig
    model: TransformerActorCriticConfig
    trainer: PPOConfig


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int | Literal["random"] = "random"
    # run whose latest checkpoint the weights start from
    init_from: str | None = None
    max_env_steps: int

    updates_per_jit: int = 1
    update_steps: int
    num_checkpoints: int = 5

    learner: LearnerConfig
    environment: EnvironmentConfig
    logger: LoggerConfig = LoggerConfig()


def load_config(json_config: str) -> Config:
    config = Config.model_validate_json(json_config, strict=True)
    if config.seed == "random":
        config = config.model_copy(update={"seed": random.getrandbits(31)})

    return config
