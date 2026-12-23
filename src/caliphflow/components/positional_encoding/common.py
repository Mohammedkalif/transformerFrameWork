"""Validation shared by absolute and attention-level positional encodings."""

import torch
from torch import Tensor


def resolve_positions(
    batch: int,
    length: int,
    *,
    device,
    offset: int = 0,
    position_ids: Tensor | None = None,
    max_seq_len: int | None = None,
) -> Tensor:
    if not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be a nonnegative integer")
    if position_ids is None:
        if max_seq_len is not None and offset + length > max_seq_len:
            raise ValueError("sequence positions exceed max_seq_len")
        return torch.arange(offset, offset + length, device=device).expand(batch, -1)
    if (
        not isinstance(position_ids, Tensor)
        or position_ids.shape != (batch, length)
        or position_ids.dtype
        not in (
            torch.int32,
            torch.int64,
        )
    ):
        raise ValueError("position_ids must be integer [B,T]")
    positions = position_ids.to(device=device, dtype=torch.long)
    if positions.numel() and (
        positions.min() < 0 or (max_seq_len is not None and positions.max() >= max_seq_len)
    ):
        raise ValueError("sequence positions exceed max_seq_len or are negative")
    return positions


def validate_input(x: Tensor, d_model: int) -> None:
    if x.ndim != 3 or x.shape[-1] != d_model or not x.is_floating_point():
        raise ValueError(f"expected floating [B,T,{d_model}] input")
