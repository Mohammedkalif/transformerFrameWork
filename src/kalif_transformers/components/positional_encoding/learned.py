from torch import Tensor, nn
from ...interfaces import PositionEncoding
from ...registry import register_component
from .common import resolve_positions, validate_input


@register_component("position", "learned")
class LearnedPositionEncoding(PositionEncoding):
    """Trainable absolute positions; supports explicit IDs and cached offsets."""

    def __init__(self, d_model: int, max_seq_len: int = 2048):
        super().__init__()
        if d_model <= 0 or max_seq_len <= 0:
            raise ValueError("d_model and max_seq_len must be positive")
        self.embedding = nn.Embedding(max_seq_len, d_model)
        nn.init.normal_(self.embedding.weight, std=0.02)

    def forward(self, x: Tensor, *, offset: int = 0, position_ids: Tensor | None = None) -> Tensor:
        validate_input(x, self.embedding.embedding_dim)
        if (
            position_ids is None
            and isinstance(offset, int)
            and 0 <= offset <= self.embedding.num_embeddings - x.shape[1]
        ):
            return x + self.embedding.weight[offset : offset + x.shape[1]].to(x.dtype)
        positions = resolve_positions(
            *x.shape[:2],
            device=x.device,
            offset=offset,
            position_ids=position_ids,
            max_seq_len=self.embedding.num_embeddings,
        )
        return x + self.embedding(positions).to(x.dtype)
