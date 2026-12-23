from torch import Tensor, nn
from ...registry import register_component


@register_component("embedding", "linear")
class LinearEmbedding(nn.Linear):
    def __init__(self, input_dim: int, d_model: int, bias: bool = True):
        if input_dim <= 0 or d_model <= 0:
            raise ValueError("input_dim and d_model must be positive")
        super().__init__(input_dim, d_model, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or not x.is_floating_point() or x.shape[-1] != self.in_features:
            raise ValueError("features must be floating [B,T,input_dim]")
        return super().forward(x)
