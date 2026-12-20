import math
import torch
from torch import Tensor
from ...interfaces import PositionEncoding
from ...registry import register_component


@register_component("position", "sinusoidal")
class SinusoidalPositionEncoding(PositionEncoding):
    def __init__(self, d_model: int, max_seq_len: int = 2048):
        super().__init__()
        positions = torch.arange(max_seq_len, dtype=torch.float32)[:, None]
        freq = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        table = torch.zeros(max_seq_len, d_model)
        table[:, 0::2] = torch.sin(positions * freq)
        table[:, 1::2] = torch.cos(positions * freq[:d_model // 2])
        self.register_buffer("table", table, persistent=False)

    def forward(self, x: Tensor, *, offset: int = 0, position_ids: Tensor | None = None) -> Tensor:
        if position_ids is None:
            if offset < 0 or offset + x.shape[1] > len(self.table):
                raise ValueError("sequence positions exceed max_seq_len")
            pos = self.table[offset:offset + x.shape[1]]
        else:
            if position_ids.shape != x.shape[:2] or position_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("position_ids must be integer [B,T]")
            if position_ids.numel() and (position_ids.min() < 0 or position_ids.max() >= len(self.table)):
                raise ValueError("position_ids exceed max_seq_len")
            pos = self.table[position_ids.to(self.table.device)]
        return x + pos.to(dtype=x.dtype, device=x.device)
