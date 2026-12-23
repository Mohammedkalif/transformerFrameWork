from torch import Tensor, nn
from ...registry import register_component


@register_component("embedding", "patch")
class PatchEmbedding(nn.Module):
    """Project non-overlapping image patches into a [B,T,D] sequence."""

    def __init__(self, d_model: int, patch_size: int = 16, in_channels: int = 3, bias: bool = True):
        super().__init__()
        if min(d_model, patch_size, in_channels) <= 0:
            raise ValueError("d_model, patch_size and in_channels must be positive")
        self.patch_size, self.in_channels = patch_size, in_channels
        self.projection = nn.Conv2d(
            in_channels, d_model, kernel_size=patch_size, stride=patch_size, bias=bias
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels or not x.is_floating_point():
            raise ValueError("images must be floating [B,C,H,W] with matching in_channels")
        if min(x.shape[-2:]) < self.patch_size or any(
            size % self.patch_size for size in x.shape[-2:]
        ):
            raise ValueError("image height and width must be positive multiples of patch_size")
        return self.projection(x).flatten(2).transpose(1, 2)
