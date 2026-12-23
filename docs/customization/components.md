# Register a component

```python
from torch import nn
from caliphflow import register_component


@register_component("feedforward", "custom_ff")
class CustomFF(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


from caliphflow import BlockConfig, Encoder, StackConfig
import torch

encoder = Encoder(StackConfig(d_model=8, n_heads=2, block=BlockConfig(feedforward="custom_ff")))
assert encoder(torch.randn(2, 3, 8)).last_hidden_state.shape == (2, 3, 8)
```

Select this module with `BlockConfig(feedforward="custom_ff")`. A module
instance passed directly to a block is cloned per use. Wrap it in
`Shared(module)` to share parameters. A stack's `blocks` list can mix block
configs, module instances and registered block specs. Custom blocks return
`BlockOutput` and custom attention returns `AttentionOutput`. Declare
`supports_cache=True` when implementing caches. To receive position IDs, set
`supports_position_ids=True` and accept `position_ids=None` as a keyword in
`forward` (or accept `**kwargs`). Blocks and self-attention receive integer
`[batch, current_chunk_length]` IDs when supplied. Legacy overrides without
that keyword skip inherited support. Explicitly claiming support with an
incompatible signature raises an error when the component is wired into a model.
See the [interfaces](../../src/caliphflow/interfaces.py).
