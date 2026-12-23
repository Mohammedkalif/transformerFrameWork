from torch import Tensor, nn
from ...registry import register_component
from .mlp import make_activation


class GatedFeedForward(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        bias: bool = False,
        activation: str = "silu",
    ):
        super().__init__()
        if d_model <= 0 or d_ff <= 0 or not 0 <= dropout < 1:
            raise ValueError("dimensions must be positive and dropout in [0, 1)")
        self.gate_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.up_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.down_proj = nn.Linear(d_ff, d_model, bias=bias)
        self.activation = make_activation(activation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(self.dropout(self.activation(self.gate_proj(x)) * self.up_proj(x)))


@register_component("feedforward", "swiglu")
class SwiGLU(GatedFeedForward):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0, bias: bool = False):
        super().__init__(d_model, d_ff, dropout, bias, "silu")


@register_component("feedforward", "geglu")
class GEGLU(GatedFeedForward):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0, bias: bool = False):
        super().__init__(d_model, d_ff, dropout, bias, "gelu")
