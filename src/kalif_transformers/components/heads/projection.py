import torch
from torch import Tensor, nn
from typing import Any
from ...interfaces import OutputHead
from ...registry import register_component, registry


def pool_sequence(x: Tensor, padding_mask: Tensor | None, pooling: str) -> Tensor:
    if x.ndim != 3 or x.shape[1] == 0:
        raise ValueError("pooling requires nonempty [B,T,D] input")
    if padding_mask is not None:
        if padding_mask.dtype != torch.bool or padding_mask.shape != x.shape[:2]:
            raise ValueError("padding mask must be bool [B,T]")
        padding_mask = padding_mask.to(x.device)
    if pooling == "first":
        if padding_mask is None:
            return x[:, 0]
        idx = padding_mask.long().argmax(dim=1)
        return x[torch.arange(x.shape[0], device=x.device), idx] * padding_mask.any(
            dim=1, keepdim=True
        )
    if pooling == "last":
        if padding_mask is None:
            return x[:, -1]
        idx = (
            torch.arange(x.shape[1], device=x.device)[None]
            .expand_as(padding_mask)
            .masked_fill(~padding_mask, -1)
            .max(dim=1)
            .values
        )
        return x[torch.arange(x.shape[0], device=x.device), idx.clamp_min(0)] * (idx >= 0)[:, None]
    if pooling == "mean":
        if padding_mask is None:
            return x.mean(dim=1)
        return x.masked_fill(~padding_mask[..., None], 0).sum(dim=1) / padding_mask.sum(
            dim=1, keepdim=True
        ).clamp_min(1)
    if pooling == "max":
        if padding_mask is None:
            return x.max(dim=1).values
        pooled = x.masked_fill(~padding_mask[..., None], float("-inf")).max(dim=1).values
        return pooled.masked_fill(~padding_mask.any(dim=1, keepdim=True), 0)
    raise ValueError(f"Unknown pooling: {pooling}")


@register_component("head", "projection")
class ProjectionHead(OutputHead):
    def __init__(
        self,
        d_model: int,
        output_dim: int | None = None,
        vocab_size: int | None = None,
        num_classes: int | None = None,
        pooling: Any = None,
        bias: bool = True,
    ):
        super().__init__()
        dim = (
            output_dim
            if output_dim is not None
            else (num_classes if num_classes is not None else vocab_size)
        )
        if dim is None or dim <= 0:
            raise ValueError("projection head requires output_dim, num_classes or vocab_size")
        self.pooling = (
            pooling
            if pooling is None
            or isinstance(pooling, str)
            and pooling in ("first", "last", "mean", "max")
            else registry.build("pooling", pooling, d_model=d_model)
        )
        self.proj = nn.Linear(d_model, dim, bias=bias)

    @property
    def supports_cache(self) -> bool:
        return self.pooling is None

    @property
    def weight(self) -> nn.Parameter:
        return self.proj.weight

    def tie_weight(self, weight: nn.Parameter) -> None:
        if self.proj.weight.shape != weight.shape:
            raise ValueError("head and embedding weights must have the same shape")
        self.proj.weight = weight

    def forward(self, x: Tensor, *, padding_mask: Tensor | None = None) -> Tensor:
        if self.pooling is not None:
            x = (
                pool_sequence(x, padding_mask, self.pooling)
                if isinstance(self.pooling, str)
                else self.pooling(x, padding_mask=padding_mask)
            )
        return self.proj(x)
