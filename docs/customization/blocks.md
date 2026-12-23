# Change the order of operations in a block

A block can use existing attention and feed-forward modules in parallel.
Here both branches see the same normalized input and contribute to one residual
update. This encoder example accepts the stack's attention mask and returns
the optional attention weights for inspection.

```python
import torch
from torch import nn
from caliphflow import (
    BlockOutput,
    Encoder,
    FeedForward,
    MultiHeadAttention,
    StackConfig,
    TransformerBlock,
)


class ParallelEncoderBlock(TransformerBlock):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.ff = FeedForward(d_model, 2 * d_model)

    def forward(self, x, *, mask=None, return_attentions=False, **kwargs):
        h = self.norm(x)
        a = self.attention(h, mask=mask, return_weights=return_attentions)
        return BlockOutput(x + a.hidden + self.ff(h), attentions=a.weights)


stack = Encoder(StackConfig(d_model=8, n_heads=2, blocks=[ParallelEncoderBlock]))
out = stack(torch.randn(2, 5, 8), return_attentions=True)
assert out.last_hidden_state.shape == (2, 5, 8)
assert out.attentions[0].shape == (2, 2, 5, 5)
```

A decoder block must implement causality and, for translation, consume encoder
memory and its mask. Advertise cache or explicit position-ID support only when
the forward method implements that contract. Use a registered factory name
to reconstruct a custom block from a JSON configuration.
