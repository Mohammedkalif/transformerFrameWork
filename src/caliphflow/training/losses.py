import torch
from torch import Tensor, nn
from ..registry import register_component


@register_component("loss", "cross_entropy")
class CrossEntropy(nn.Module):
    def __init__(self, ignore_index: int = -100, label_smoothing: float = 0.0):
        super().__init__()
        if not 0 <= label_smoothing <= 1:
            raise ValueError("label_smoothing must be in [0, 1]")
        self.loss = nn.CrossEntropyLoss(
            ignore_index=ignore_index, label_smoothing=label_smoothing, reduction="sum"
        )

    def valid_count(self, targets: Tensor) -> Tensor:
        return targets.ne(self.loss.ignore_index).sum()

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        if logits.ndim < 2 or targets.shape != logits.shape[:-1]:
            raise ValueError(
                "targets must match all logits dimensions except the final class dimension"
            )
        if targets.dtype != torch.long:
            raise ValueError("cross-entropy targets must have dtype torch.long")
        # Sum in at least float32 and exclude ignored targets from the denominator.
        # The sum for a completely ignored batch is a differentiable zero.
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        total = self.loss(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return total / self.valid_count(targets).clamp_min(1)


register_component("loss", "mse", nn.MSELoss)
register_component("loss", "bce_logits", nn.BCEWithLogitsLoss)
