# Kalif Transformers

Build encoder, decoder, encoder-decoder and image models in PyTorch. Each stack
can have its own width, number of heads, positions, normalization and feed-forward
layers. The same model API handles training, cached decoding and export.

## Install and run

Use Python 3.10+ and PyTorch `>=2.10.0,!=2.14.*`. Install a supported PyTorch
build for your hardware, then run these commands from the repository root.

```bash
python -m pip install -e '.[dev]'
python -m pytest
python samples/decoder_only.py
```

For the core library alone, use `python -m pip install -e .`. The optional
`serialization` extra adds safetensors and the `plot` extra adds matplotlib.

The minimum PyTorch version includes the fixes for
[CVE-2025-32434](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6)
and [CVE-2026-24747](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p).
PyTorch 2.14.x has a separate
[checkpoint file-read vulnerability](https://github.com/pytorch/pytorch/security/advisories/GHSA-v32g-mr63-3j83)
fixed in 2.15.0. Use a supported, up-to-date patch release.

| Example | What it shows |
| --- | --- |
| [Language modeling](samples/decoder_only.py) | RoPE, grouped-query attention, SwiGLU and cached generation |
| [Sequence classification](samples/encoder_only.py) | Learned positions and padding-aware pooling |
| [Sequence to sequence](samples/encoder_decoder.py) | Teacher forcing, different stack widths and generation |
| [Image classification](samples/visionTransformer.py) | Patch embeddings and a classification head |

## Build a language model

```python
import torch
from kalif_transformers import (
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

## Choose components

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

## Masks and decoding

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
model.eval()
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

## Train and resume

```python
from torch.utils.data import DataLoader, TensorDataset
from kalif_transformers import Trainer, TrainerConfig, CheckpointCallback

loader = DataLoader(TensorDataset(tokens[:, :-1], tokens[:, 1:]), batch_size=2)
trainer = Trainer(
    model,
    train_loader=loader,
    config=TrainerConfig(epochs=2, accumulation_steps=2, log_every=1),
    callbacks=[CheckpointCallback("checkpoints/run")],
)
history = trainer.fit()
```

Batches can be `(inputs, targets)` or dictionaries of model arguments. A custom
`step_fn(model, batch, loss_fn)` returns `(scalar_loss, logits, targets)`.
With the default step, built-in cross-entropy weights loss and gradients by
the number of valid targets, including incomplete accumulation groups.
Entirely ignored batches contribute no optimizer update. Other losses and
metric callbacks should return means per example.

Choose `fp32`, `bf16` or CUDA-only `fp16`. The trainer supports gradient
clipping and AMP scaling. Regular schedulers advance after successful
optimizer updates. `ReduceLROnPlateau` advances once per epoch using validation
loss when available. `PlotCallback` saves plots and JSON history.

Use `trainer.load_checkpoint(path)` before `fit()` and set `epochs` to the
desired total. Epoch checkpoints include the optimizer, scheduler, scaler,
model, serializable model configuration, history, RNG states and training
DataLoader generator. Exact resume assumes matching model and trainer settings
and reproducible datasets. Persistent worker and custom sampler state are
outside the checkpoint.

Save and restore checkpoints only between epochs. Both `fit()` and direct
`train_epoch()` guard against checkpoint I/O and nested training during an
epoch, starting with the `epoch_start` callbacks. Use `fit()` for epoch counters,
validation, scheduler updates and `epoch_end` checkpoint callbacks.

The training CLI accepts a local UTF-8 file and saves a character vocabulary,
history, checkpoint and exported model. It uses the full splits by default.
For a quick run, limit the number of batches per split.

```bash
python train.py --data input.txt --output checkpoints/character-lm --epochs 1 --max-batches 5
python train.py --data input.txt --output checkpoints/character-lm --epochs 2 --max-batches 5 \
    --resume checkpoints/character-lm/checkpoint.pt
```

## Save, load and extend

```python
model.save_pretrained("checkpoints/export")
restored = Transformer.from_pretrained("checkpoints/export", map_location="cpu")
```

Exports include JSON metadata and prefer SafeTensors when installed. The fallback
stores a PyTorch state dict loaded with `weights_only=True`. **Only load
training, legacy and fallback PyTorch checkpoints from trusted sources.**
Restricted loading still requires a patched runtime. Loading restores
tied weights, parameter dtypes and frozen parameters in evaluation mode.
Writes are staged. Use a new directory when publishing to concurrent readers
because the export spans multiple files.

Construction records a structural snapshot. Editing the input config, `model.config`
or `model.get_config()` leaves the recorded architecture unchanged. To change
the architecture, edit a copy and construct a new model. Snapshots keep references
to injected modules, so changing a module's weights still changes that module.

Registry names and JSON-compatible `ComponentSpec` arguments serialize to JSON. Register
custom factories before loading their configs. Direct module instances,
`Shared` values and arbitrary callables require a matching configuration
via `Transformer.from_pretrained(path, config=model.get_config())`.

Ordinary construction keeps directly injected embeddings, positions, heads,
pooling and loss modules by identity. The per-block cloning rules below still
apply. On explicit-config **restore**, the loader copies the component graph
once. Ties and `Shared` aliases stay together inside the restored model and
are independent of the original. If a module cannot be copied independently,
use a registered factory that creates a fresh instance. Factories and functions
must not capture or return existing model state.

```python
from torch import nn
from kalif_transformers import register_component


@register_component("feedforward", "custom_ff")
class CustomFF(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)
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
See the [interfaces](src/kalif_transformers/interfaces.py).

## Existing models

The root-level builder, config, factory and block modules provide compatibility
for source checkouts. New code should import `kalif_transformers`. The legacy
`kalif` wrapper returns `(logits, loss)` and supports rolling-window sampling.
Its original boolean masks use True for blocked keys.

To migrate the original decoder checkpoint, use a PyTorch build with
`torch.serialization.safe_globals`. The loader allows the original local
configuration class while keeping `weights_only=True`.

```python
from transformerBuilder import kalif

legacy = kalif.load("kalif_nanogpt.pt")
legacy.model.save_pretrained("checkpoints/migrated")
```

Load the existing directory export with
`Transformer.from_pretrained("kalif_nanogpt_shakespeare")` and the
`serialization` extra. Corrected attention layout, scaling, causality and
encoder memory can change predictions from models trained with the earlier
package. Compare task quality before relying on an existing checkpoint.

## Development

The installable package lives under `src/kalif_transformers/`. All automated
tests and the two original notebooks live under [tests](tests/README.md).
The notebooks are separate from test discovery. The training notebook can
run a long job and saves under `checkpoints/notebook-shakespeare/`.

```bash
python -m pytest -v --cov=kalif_transformers --cov-report=term-missing
python -m ruff check .
python -m ruff format --check .
python -m build
```

CI covers CPU execution on Python 3.10 with PyTorch 2.10.0 and Python 3.12
with PyTorch 2.12.0, all four examples, and installed-wheel checks outside
the checkout. CUDA checks run when a GPU is available. The trainer currently
runs in one process.

The attention implementation follows the [PyTorch SDPA API](https://docs.pytorch.org/docs/2.10/generated/torch.nn.functional.scaled_dot_product_attention.html)
and the [RoPE](https://arxiv.org/abs/2104.09864) and
[ALiBi](https://arxiv.org/abs/2108.12409) papers.
