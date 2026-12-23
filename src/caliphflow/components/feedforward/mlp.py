from torch import Tensor, nn
from ...registry import register_component


def make_activation(activation):
    if activation is None:
        return nn.GELU()
    if isinstance(activation, nn.Module):
        return activation
    options = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh}
    if isinstance(activation, str) and activation.lower() in options:
        return options[activation.lower()]()
    raise ValueError(f"activation must be an nn.Module or one of {tuple(options)}")


@register_component("feedforward", "mlp")
class FeedForward(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        activation: nn.Module | str | None = None,
        bias: bool = True,
    ):
        super().__init__()
        if d_model <= 0 or d_ff <= 0 or not 0 <= dropout < 1:
            raise ValueError("dimensions must be positive and dropout in [0, 1)")
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=bias),
            make_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model, bias=bias),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)
