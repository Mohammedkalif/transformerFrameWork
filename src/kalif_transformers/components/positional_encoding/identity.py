from torch import Tensor
from ...interfaces import PositionEncoding
from ...registry import register_component


@register_component("position", "none")
class IdentityPositionEncoding(PositionEncoding):
    def forward(self, x: Tensor, *, offset: int = 0, position_ids: Tensor | None = None) -> Tensor:
        return x
