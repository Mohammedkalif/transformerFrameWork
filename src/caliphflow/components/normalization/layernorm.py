from torch import nn
from ...registry import register_component


@register_component("normalization", "layernorm")
class LayerNorm(nn.LayerNorm):
    def __init__(
        self, d_model: int, eps: float = 1e-5, bias: bool = True, elementwise_affine: bool = True
    ):
        if d_model <= 0 or eps <= 0:
            raise ValueError("d_model and eps must be positive")
        super().__init__(d_model, eps=eps, bias=bias, elementwise_affine=elementwise_affine)


register_component("normalization", "identity", nn.Identity)
