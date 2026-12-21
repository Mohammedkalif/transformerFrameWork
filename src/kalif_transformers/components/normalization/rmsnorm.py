import torch
from torch import Tensor, nn
from ...registry import register_component


@register_component("normalization", "rmsnorm")
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        if d_model <= 0 or eps <= 0:
            raise ValueError("d_model and eps must be positive")
        self.d_model, self.eps = d_model, eps
        self.weight = nn.Parameter(torch.ones(d_model)) if elementwise_affine else None

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.d_model:
            raise ValueError("last dimension must equal d_model")
        value = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        output = (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)).to(x.dtype)
        return output if self.weight is None else output * self.weight.to(x.dtype)
