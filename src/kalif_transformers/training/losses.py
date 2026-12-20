from torch import Tensor, nn
from ..registry import register_component


@register_component("loss", "cross_entropy")
class CrossEntropy(nn.Module):
    def __init__(self, ignore_index: int = -100, label_smoothing: float = 0.0):
        super().__init__()
        self.loss = nn.CrossEntropyLoss(ignore_index=ignore_index, label_smoothing=label_smoothing)

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return self.loss(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))


register_component("loss", "mse", nn.MSELoss)
register_component("loss", "bce_logits", nn.BCEWithLogitsLoss)
