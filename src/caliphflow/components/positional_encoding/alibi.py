import math
import torch
from torch import Tensor, nn


class ALiBiPositionBias(nn.Module):
    """Per-head distance penalties. Bidirectional attention uses absolute distance."""

    def __init__(self, n_heads: int):
        super().__init__()
        if n_heads <= 0:
            raise ValueError("n_heads must be positive")
        power = 2 ** math.floor(math.log2(n_heads))
        start = 2 ** (-8 / power)
        slopes = [start ** (i + 1) for i in range(power)]
        extra_start = 2 ** (-4 / power)
        slopes += [extra_start ** (2 * i + 1) for i in range(n_heads - power)]
        self.register_buffer("slopes", torch.tensor(slopes, dtype=torch.float32), persistent=False)

    def forward(self, query_positions: Tensor, key_positions: Tensor) -> Tensor:
        distances = (query_positions[:, :, None] - key_positions[:, None, :]).abs()
        return -self.slopes.float()[None, :, None, None] * distances[:, None].float()
