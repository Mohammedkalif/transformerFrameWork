import math
import torch
from torch import Tensor, nn


class RotaryPositionEncoding(nn.Module):
    """RoPE rotates pairs of projected Q/K channels, never value channels.

    Input is [B,H,T,D] and position_ids is [B,T]. Frequencies are computed
    in float32 (float64 for double inputs), including under autocast.
    """

    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        if head_dim <= 0 or head_dim % 2:
            raise ValueError("rotary position encoding requires a positive even head_dim")
        if not math.isfinite(base) or base <= 1:
            raise ValueError("rotary base must be finite and greater than one")
        self.head_dim, self.base = head_dim, base

    def forward(self, x: Tensor, position_ids: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[-1] != self.head_dim:
            raise ValueError("rotary input must be [B,H,T,head_dim]")
        if position_ids.shape != (x.shape[0], x.shape[2]):
            raise ValueError("position_ids must be [B,T]")
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=x.device.type, enabled=False):
            inv_freq = self.base ** (
                -torch.arange(0, self.head_dim, 2, device=x.device, dtype=dtype) / self.head_dim
            )
            angles = position_ids.to(device=x.device, dtype=dtype)[..., None] * inv_freq
            cos, sin = angles.cos()[:, None], angles.sin()[:, None]
            even, odd = x[..., 0::2].to(dtype), x[..., 1::2].to(dtype)
            rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
        return rotated.flatten(-2).to(x.dtype)
