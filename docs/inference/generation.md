# Masks, generation and KV caching

- Boolean masks use **True for valid tokens or allowed attention**. This is the
  inverse of the boolean attention mask in `torch.nn.MultiheadAttention`.
- A boolean `padding_mask` of shape `[B,K]` masks keys and controls pooling.
  Padded query outputs can still be nonzero. Use `-100` for ignored
  cross-entropy targets by default.
- `attention_mask` accepts boolean or floating additive masks shaped `[Q,K]`,
  `[B,Q,K]` or `[B,H,Q,K]`. Use `-inf` to block a key in an additive mask.
  Fully masked rows return zero attention weights.
- Encoder-decoder models accept `decoder_padding_mask`, `decoder_attention_mask`
  and `cross_attention_mask`. The source `padding_mask` also masks encoder memory.

To reuse a cache, pass only the new tokens. The padding mask must cover all
cached and new keys. For padded or nonconsecutive positions, pass integer
`position_ids` of shape `[B,Q]` for the new tokens. Keep the model, batch,
encoder memory, device and dtype consistent across calls.

Cached calls return only the current chunk. The token projection head and
headless decoder support this. Sequence pooling (including `last` with padding)
requires the full sequence, so pooled heads reject both `use_cache=True` and
incoming `past_key_values`. Set `supports_cache=True` on a custom token head
only if it can operate on each chunk independently. Generation recomputes
prefixes for token heads without that flag.

```python
from caliphflow import StackConfig, Transformer, TransformerConfig
import torch

model = Transformer(TransformerConfig(decoder=StackConfig(), tgt_vocab_size=12)).eval()
tokens = torch.tensor([[1, 2, 3, 4, 5]])
with torch.no_grad():
    prefix = model(tokens[:, :3], use_cache=True)
    tail = model(tokens[:, 3:5], past_key_values=prefix.past_key_values, use_cache=True)
```

`Generator` supports greedy decoding, temperature and top-k/top-p sampling,
EOS, stopping callbacks, streaming and beam search. Supply a padding mask for
left- or right-padded prompts. Encoder-decoder generation requires
`decoder_start_token_id` or `decoder_input_ids`. Keep learned and sinusoidal
positions within the configured table.

`Generator.stream(...)` yields one `[B,1]` token tensor per step. Close the
iterator when stopping early. Generation and trainer evaluation restore every
module's previous training flag, including mixed modes. Beam search recomputes
prefixes one example at a time and does not stream or cache. All strategies
require floating logits, reject NaN and positive infinity, and allow negative
infinity to mask tokens provided every row has a finite choice.
