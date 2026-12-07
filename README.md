# Partially Observable Multi-Agent RL with Transformers

This project provides a JAX-based framework for training Transformer-based agents in custom, partially observable multi-agent reinforcement learning (MARL) environments. The custom grid environments are designed to test memory, planning, multi-task learning and cooperation.

https://github.com/user-attachments/assets/cf2a4c5b-37ce-4cc5-a63f-404277562152

Blog Posts:
[Online Transformer RL](https://valm.gabrielkeith.pages.dev/posts/transformer_rl)
[Memory and Implicit Communication](https://gabrielkeith.dev/posts/memory)


### ✨ Key features

* **Transformer-based Agents**: Uses a Transformer-over-time architecture to handle partial observability. Uses updated transformer architecture such as RoPE and pre-layer norm.
* **High Performance**: Two-layer transformers train at **3.8 million+** steps per second and an 8-layer transformer trains at **1.36 million** steps per second on a single 5090. cuDNN, grouped query attention, and bfloat16 training significantly boost performance.
* **Custom Environments**: Includes several challenging MARL environments designed to test memory and coordination.
* **PPO Implementation**: A clean and efficient Proximal Policy Optimization (PPO) implementation.
* **Multi-task training**: One model can be trained on multiple environments simultaneously with unique task ID embeddings.
* **Snapshot League self play**: Policy snapshots can be rotated into the opponent pool during training.
* **League Evaluations**: The checkpoints of any number of runs are compared by playing them together in one shared batch, as each other's random teammates and opponents.
* **Discretized Value Functions**: Option to either minimize MSE or HL-Gauss discretized values.

---

## 🚀 Getting started

### Prerequisites

* Python 3.13+
* [uv](https://github.com/astral-sh/uv) (a fast Python package installer and resolver)
* [FFmpeg](https://ffmpeg.org/) (required for recording videos)

### Installation

Clone the repository and install the dependencies:

```bash
git clone git@github.com:gabe00122/mapox-trainer.git
cd mapox-trainer
uv sync --extra cuda
```


## 💻 Usage

### Download the pretrained model

Install hf cli: https://huggingface.co/docs/huggingface_hub/guides/cli
```bash
hf download gabe00122/mapox-checkpoint --local-dir ./results
```

This downloads `multitask`, a pretrained model that supports the following environments: `return`, `koth`, `prey`, and `scouts`.

### Run the browser viewer

The Mapox environments and multitask policy can be exported to WebAssembly
with WHLO and run entirely in the browser:

```bash
JAX_PLATFORMS=cpu uv run python web/export.py --whlo /path/to/whlo
python3 -m http.server 8123 -d web
```

Open <http://localhost:8123>. See [`web/README.md`](web/README.md) for controls
and validation commands.

### Watch a trained agent
To render an environment with a trained agent, use the enjoy command with the run name.

```bash
uv run pmarl enjoy multitask --seed 5 --env return --video-path out.mp4
```

### Play an environment yourself
You can control an agent in the environment yourself using the `pov` and `human` options for enjoy.

```bash
uv run pmarl enjoy multitask --env return --pov --human
```

Typical control scheme
Keyboard:
w: up
d: right
s: down
a: left
e: dig a wall
space: attack
n: cycle to the next agent

### Train an agent
To start a training run, use the train command and provide a configuration file.

```bash
uv run pmarl train --config ./config/multitask.json
```
A unique run name will be generated for you.
To view recently trained models you can use:

```bash
uv run pmarl runs
```

### Configuration

Training is configured via JSON files. See `config/` for examples. The key sections are:

**Top-level**
| Field | Description |
|---|---|
| `seed` | Random seed, or `"random"` to generate one |
| `init_from` | Name of a run to copy the starting weights from (default: none) |
| `max_env_steps` | Maximum steps per episode |
| `update_steps` | Total number of PPO updates to run |
| `num_checkpoints` | Number of model checkpoints to save during training (default: 50) |

**Model** (`learner.model`)
| Field | Description |
|---|---|
| `num_layers` | Number of transformer layers |
| `hidden_features` | Embedding dimension |
| `layer.history.type` | Sequence model: `"attention"` or `"rnn"` |
| `layer.history.num_heads` / `num_kv_heads` | Query heads and key-value heads (for grouped query attention) |
| `layer.feed_forward.size` | Feed-forward hidden size |
| `layer.feed_forward.glu` | Use gated linear units (default: true) |
| `layer.feed_forward.activation` | Activation: `"relu"`, `"relu2"`, `"gelu"`, `"silu"` or `"mish"` |
| `value.type` | Value function head: `"mse"` or `"hl_gauss"` |
| `value.hidden_dim` | Width of a hidden layer in front of the value head (default: none) |
| `dtype` | Compute dtype: `"float32"`, `"bfloat16"`, or `"float16"` |

**Optimizer** (`learner.optimizer`)
| Field | Description |
|---|---|
| `type` | `"adamw"` or `"muon"` |
| `learning_rate` | Learning rate |
| `adam_learning_rate` | With `"muon"`, learning rate for the parameters left on AdamW (default: same as `learning_rate`) |
| `consistent_rms` | With `"muon"`, scales updates by `sqrt(max(fan_in, fan_out)) * consistent_rms` for shape-independent RMS (e.g. `0.2` to match AdamW; default: none, uses width scaling) |
| `warmup_fraction` | Share of the optimizer steps spent ramping the learning rate up from zero, before the linear decay (default: 0) |
| `weight_decay` | Decoupled weight decay, applied to the weight matrices only: biases and norm scales are left out |
| `max_norm` | Gradient clipping max norm |

**PPO** (`learner.trainer`)
| Field | Description |
|---|---|
| `epoch_count` | PPO epochs per update |
| `minibatch_count` | Number of minibatches per epoch |
| `discount` | Discount factor (gamma) |
| `gae_lambda` | GAE lambda |
| `entropy_coef` | Entropy bonus coefficient |

**Environment** (`environment`)

Set `env_type` directly for a single environment (e.g. `"find_return"`, `"king_hill"`, `"scouts"`). To run parallel copies, wrap the env config in a vector wrapper: `{"env_type": "vec", "num": 512, "env": {...}}` for JAX environments, `{"env_type": "rust_vec", "num": 512, "env": {...}}` for rust environments. For multi-task training, set `env_type` to `"multi"` with an `envs` array — see `config/multitask.json` for an example.

---

### Evaluating Runs

To track progress and compare training runs, `eval` loads every checkpoint of the given runs into one pool and plays them together. Each round all of the env's agent slots are shuffled and dealt out between the checkpoints as evenly as they go, so a checkpoint's teammates and opponents are random draws from the pool. A checkpoint's score is the mean return of the first life of the slots it played, per task.

```bash
uv run pmarl eval --run blue-whale --run red-fish --rounds 8 --out ./analysis/graph
```

This writes `graph.csv` (mean, standard error and sample count for each checkpoint and task) and `graph.png`. The runs must have trained on the same tasks; they are played in the env of the first run.

To play in a different env, pass `--env-config` a training config: its `environment` and `max_env_steps` are used in place of the first run's. It needs the same tasks as the runs, but their settings can differ.

```bash
uv run pmarl eval --run blue-whale --env-config ./config/blue-whale-small.json --out ./analysis/graph
```

That is how a league is fit to a smaller GPU than the runs trained on. All the checkpoints are on the GPU at once, and every agent keeps an attention cache for the whole episode, so memory grows with both the pool and the batch. Copy the training config and lower the `num` of each task. `eval` takes 95% of the GPU's memory by default, which `XLA_PYTHON_CLIENT_MEM_FRACTION` overrides.

The env's agent count doesn't have to be a multiple of the number of checkpoints in the pool. When it isn't, some checkpoints play one agent fewer than the others in a round, and which ones is redrawn every round. How many agents of each task a checkpoint gets varies from round to round as well, so the `count` column differs a little between checkpoints. A pool with more checkpoints than the env has agents works too: each round some of them sit out, so give it enough `--rounds` for every checkpoint to get samples of every task.

---

### Multi-task Training

If the observation and action spaces are shared across environments, then one policy can be trained on multiple environments simultaneously.
See the `multitask.json` config for an example.

If multitask training was used, the `--env name` argument is required for playback to specify which task you are viewing. For non-multitask environments this option is unnecessary.

## 🏋️‍♂️ Environments

The environments were originally developed as part of this project and have been extracted into a standalone package so they can be used independently: https://github.com/gabe00122/mapox

### Grid Return

A multi-agent 2D grid world task requiring spatial memory.

* Description: One or more goal tiles are placed at random locations. When an agent finds a goal, it receives a `+1` reward, and the agent is moved to a new random location. Agents must remember goal locations and navigate around obstacles to return to them efficiently. The number of goals can be configured via `num_flags` and defaults to one.

Agents can "dig" through obstacle tiles. Moving into an obstacle removes the tile but adds a timeout before the agent can move again.

https://github.com/user-attachments/assets/257f65fe-7c54-4879-8ea0-2d744dcc65f2

### Scouts
A multi-agent coordination task with two specialized agent types. A Harvester must first unlock a resource tile, which a Scout can then gather.

Scout: Fast-moving agents that can gather resources only after they are "unlocked."
Harvester: Slow agents (can only move every 6th turn). When a Harvester reaches a resource tile, it gets a reward and unlocks the resource, allowing Scouts to gather it.

https://github.com/user-attachments/assets/3d0cfc40-f0fd-47a0-bd14-fc5e7b0af968

### Traveling Salesman

Several waypoints are randomly scattered across the map. Agents receive a reward the first time they reach each waypoint. When all waypoints have been collected, they reset.

https://github.com/user-attachments/assets/af009d24-c65e-4195-99af-0a4e703652cd

### King of the Hill

A multi-agent gridworld where two teams of Knights and Archers battle to capture and hold flags.

* Randomly generated maps with destructible walls and central control points
* Knights: melee fighters with higher HP
* Archers: ranged fighters with arrows and cooldowns
* Teams score points every turn for each flag they control
* Agents can move, attack, dig through walls, or fire arrows
* Rewards are fully team-shared, encouraging coordination

https://github.com/user-attachments/assets/b3a3810b-41a5-4d49-b851-00d305c200f6

## Scaling Results

Performance scales predictably with network depth.
<img width="956" height="400" alt="image" src="https://github.com/user-attachments/assets/698dc9d9-3a37-4959-aa2c-5e9f06e3ba59" />

## Craftax

The craftax environment is also supported: https://github.com/MichaelTMatthews/Craftax

20.8% reward with 1b samples.
Episodes need to be truncated to fit within the context window, I truncated to 1024 step episodes.

https://github.com/user-attachments/assets/b6c40151-6012-4930-89af-928bea54352b

---

## 🙏 Acknowledgements

This project was made possible thanks to:

* **Google Research Cloud TPU Program** — for providing access to TPUs that enabled training and experimentation.  
* **[Urizen Onebit Tileset](https://vurmux.itch.io/urizen-onebit-tileset)** by Vurmux — for the excellent pixel art tileset used in the gridworld environments.
