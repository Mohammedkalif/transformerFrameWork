import math
import torch
from torch import Tensor
from ...interfaces import PositionEncoding
from ...registry import register_component
from .common import resolve_positions, validate_input


@register_component("position", "sinusoidal")
class SinusoidalPositionEncoding(PositionEncoding):
    def __init__(self, d_model: int, max_seq_len: int = 2048):
        super().__init__()
        if d_model <= 0 or max_seq_len <= 0:
            raise ValueError("d_model and max_seq_len must be positive")
        positions = torch.arange(max_seq_len, dtype=torch.float32)[:, None]
        freq = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        table = torch.zeros(max_seq_len, d_model)
        table[:, 0::2] = torch.sin(positions * freq)
        table[:, 1::2] = torch.cos(positions * freq[: d_model // 2])
        self.register_buffer("table", table, persistent=False)

    def forward(self, x: Tensor, *, offset: int = 0, position_ids: Tensor | None = None) -> Tensor:
        validate_input(x, self.table.shape[1])
        if (
            position_ids is None
            and isinstance(offset, int)
            and 0 <= offset <= len(self.table) - x.shape[1]
        ):
            return x + self.table[offset : offset + x.shape[1]].to(x)
        positions = resolve_positions(
            *x.shape[:2],
            device=self.table.device,
            offset=offset,
            position_ids=position_ids,
            max_seq_len=len(self.table),
        )
        pos = self.table[positions]
        return x + pos.to(dtype=x.dtype, device=x.device)
