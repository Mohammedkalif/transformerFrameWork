# Architecture and configuration

The model separates how data enters a stack from how each block transforms it.
Use an encoder for bidirectional context, a decoder for causal prediction, or
both for conditional generation. Each side owns its width, embedding, position
encoding and block list. Cross-attention projects encoder memory to the decoder's
key/value space, so the stack widths may differ.

The forward path embeds the source, adds absolute positions when configured,
then applies the encoder blocks and final normalization. A decoder embeds the
target prefix, applies causal self-attention, optionally attends to source memory,
and applies its feed-forward network. In the default block each sublayer has
a residual connection with dropout and pre- or post-normalization. A head maps
the final activations to predictions. Supplying targets and a loss adds a scalar
training objective to the output.

Use one BlockConfig for repeated layers or an explicit StackConfig.blocks list
for heterogeneous stacks. Each custom block consumes and returns the same hidden
width. The stack keeps the original architecture settings even when the caller
changes a nested list or dictionary later.

| Setting | Options |
| --- | --- |
| `src_embedding`, `tgt_embedding` | `token` with optional `padding_idx`, `linear` with `input_dim`, `patch` with `patch_size` and `in_channels`, or `None` |
| `src_position`, `tgt_position` | `sinusoidal`, `learned`, `rotary` (also `rope`), `alibi`, `none` or `None` |
| `attention`, `cross_attention` | `multihead`, `grouped_query` with `n_kv_heads`, `multi_query` |
| `normalization`, `final_norm` | `layernorm`, `rmsnorm`, `identity` |
| `norm_style` | `pre` or `post` |
| `feedforward` | `mlp` with GELU, ReLU, SiLU, tanh or a module, `swiglu`, `geglu` |
| `pooling` | `mean`, `first`, `last`, `max` or a custom component |
| `loss` | `cross_entropy` with optional `ignore_index` and `label_smoothing`, `mse`, `bce_logits` |
| `initializer` | `default`, `normal`, `xavier` or a registered callable |

Use `ComponentSpec("mlp", {"activation": "relu", "bias": False})` for
component-specific arguments. Inspect registered options with
`registry.names("attention")` or another category. The number of query
heads must divide `d_model`. The number of K/V heads must divide the number
of query heads. Grouped-query caches store only the K/V heads and expand
them during attention for portability.

For custom blocks, explicit `ComponentSpec.kwargs` take priority over the
individual `BlockConfig`, which takes priority over stack defaults. Factories
receive the resolved `n_heads` and `dropout` when accepted. Declare `d_ff` or
`norm_style` by name to receive those settings as separate arguments.

Pass a loss function as `loss=fn` when `fn(logits, targets)` computes the loss.
Loss module instances and module classes are supported. Register a factory
with `register_component("loss", "my_loss", factory)` and select it with
`loss="my_loss"` or a `ComponentSpec`. A bare zero-argument function is rejected.

**Positional encodings** can differ between source and target. Learned and
sinusoidal positions use tables bounded by `max_seq_len`. RoPE rotates projected
queries and keys and requires an even head dimension. ALiBi adds a distance
penalty per head and uses absolute distance for bidirectional encoders. Both
operate inside self-attention without a fixed table. Attention memory still
grows with sequence length.

For a different encoding in each layer, set the stack's `src_position` or
`tgt_position` to `None` and set each block's `attention` separately. For
example, `ComponentSpec("multihead", {"position_encoding": "rotary", "rotary_base": 5000.0})`
adjusts the RoPE frequency base. Custom blocks and attention modules implement
their own relative position handling. Cross-attention uses its own component
and the encoder memory.
