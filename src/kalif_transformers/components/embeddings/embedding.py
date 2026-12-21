from torch import Tensor, nn
from ...registry import register_component


@register_component("embedding", "token")
class TokenEmbedding(nn.Embedding):
    def __init__(self, vocab_size: int | None, d_model: int, padding_idx: int | None = None):
        if vocab_size is None or vocab_size <= 0 or d_model <= 0:
            raise ValueError("token embedding requires positive vocab_size and d_model")
        super().__init__(vocab_size, d_model, padding_idx=padding_idx)

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x)
