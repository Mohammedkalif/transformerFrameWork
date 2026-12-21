from torch import nn
from ...registry import register_component


@register_component("normalization", "layernorm")
class LayerNorm(nn.LayerNorm):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__(d_model, eps=eps)
