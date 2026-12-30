from einops import rearrange
from flax import nnx
from jaxtyping import Array, Float, Integer

from mapox_trainer.config import RnnConfig
from mapox_trainer.types import ModuleContext, typechecked

# the GRU's hidden state
RnnCarry = Float[Array, "B D"]


class RnnBlock(nnx.Module):
    def __init__(
        self,
        d_model: int,
        config: RnnConfig,
        *,
        ctx: ModuleContext,
        rngs: nnx.Rngs,
    ) -> None:
        self._config = config
        self.d_model = d_model
        self.rnn = nnx.RNN(
            nnx.GRUCell(
                d_model,
                d_model,
                dtype=ctx.dtype,
                param_dtype=ctx.param_dtype,
                rngs=rngs,
            )
        )

    def initialize_carry(self, batch_size: int, rngs: nnx.Rngs | None) -> RnnCarry:
        return self.rnn.cell.initialize_carry((batch_size, self.d_model), rngs)

    @typechecked
    def __call__(
        self,
        inputs: Float[Array, "B T D"],
        seq_pos: Integer[Array, "#B T"],
        carry: RnnCarry | None = None,
        inference: bool = False,
    ) -> tuple[Float[Array, "B T D"], RnnCarry | None]:
        if carry is not None:
            x = rearrange(inputs, "b t x -> (b t) x")
            carry, x = self.rnn.cell(carry, x)
            x = x[:, None]
        else:
            x = self.rnn(inputs)

        return x, carry
