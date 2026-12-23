# Build a decoder-only language model

```python
import torch
from caliphflow import (
    BlockConfig,
    ComponentSpec,
    GenerationConfig,
    Generator,
    StackConfig,
    Transformer,
    TransformerConfig,
)

config = TransformerConfig(
    decoder=StackConfig(
        d_model=128,
        n_heads=4,
        n_layers=2,
        block=BlockConfig(
            attention=ComponentSpec("grouped_query", {"n_kv_heads": 2}),
            normalization="rmsnorm",
            feedforward="swiglu",
        ),
        final_norm="rmsnorm",
    ),
    tgt_vocab_size=1000,
    tgt_position="rotary",
    head="projection",
    loss="cross_entropy",
    tie_weights=True,
    initializer="normal",
)
model = Transformer(config)
tokens = torch.randint(0, 1000, (2, 17))
out = model(tokens[:, :-1], targets=tokens[:, 1:])
out.loss.backward()
print(out.logits.shape)  # [2, 16, 1000]

ids = Generator(model).generate(
    tokens[:, :3],
    config=GenerationConfig(max_new_tokens=8, strategy="sampling", top_k=40, top_p=0.9),
)
```

Token IDs have shape `[batch, time]`. Embeddings, hidden states and token
logits use `[batch, time, features]`. For next-token training, **shift the
targets yourself** as shown above. A `ModelOutput` includes `logits`,
`last_hidden_state`, `loss` when targets are supplied, and the active
`encoder_output` and `decoder_output`. Request intermediate values with
`return_hidden_states=True` or `return_attentions=True`.

For encoder-decoder models, call
`model(source, decoder_inputs=target_prefix, targets=target_next)`.
For classification, set `head="projection"`, `num_classes` and `pooling`.
For per-token regression, set `head="projection"`, `output_dim` and `loss="mse"`.
For a backbone, leave `head=None`. Set the relevant embedding to `None` to
accept floating features of width `d_model` directly.

With `share_embeddings=True`, the encoder and decoder use **one source embedding**.
Both stacks need equal widths and vocabulary sizes. Specify matching nonempty
embedding names and arguments on both sides (`"token"` equals `ComponentSpec("token")`),
or supply the same custom module or factory to both. Conflicting specs and
missing embeddings raise a configuration error.
