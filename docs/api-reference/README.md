# Public API

Import the names below from `caliphflow`. These are the supported entry points
for the 0.2 series. Internal module locations, private helpers and the source
checkout's compatibility wrappers are outside that contract. Use Python's
`help()` on an exported object to inspect the installed signature and defaults.

In the shapes below B is batch size, T is sequence length, D is hidden width,
H is the number of query heads and V is vocabulary size. Examples of each
construction path are linked from the [guide index](../README.md).

## Configuration and composition

| API | Input, result and constraints |
| --- | --- |
| `TransformerConfig` | Supply an encoder, decoder or both plus embedding, position, head and loss specifications. Validation checks positive sizes and shared-embedding compatibility. The record describes the full model for reconstruction. |
| `StackConfig` | Define width, default heads, dropout and repeated layers. An explicit nonempty list of blocks overrides repetition. This allows heterogeneous stacks. |
| `BlockConfig` | Set sublayer specifications, head/width/dropout overrides and pre/post normalization. Omitted values inherit stack defaults. Set `block` to replace the whole computation. |
| `ComponentSpec` | A nonempty registry name and a dictionary with string keys describe a factory and its explicit arguments. JSON-compatible values support checkpoint reconstruction. |
| `Shared` | Wrap a module instance to retain its identity across block uses. Ordinary block module instances are cloned for independent parameters. |
| `Registry` | Create a category-to-factory map. `register` takes a class or factory, `get` returns it, `names` lists choices, and `build` instantiates a module using supported defaults. Unknown names and duplicate registrations raise errors. |
| `registry`, `register_component` | The built-in model builder uses this registry instance. The decorator registers a factory under a category and name and returns the factory. Use `replace=True` only to intentionally replace an entry. |

## Execution and return values

| API | Input, result and constraints |
| --- | --- |
| `Transformer` | Build from a validated TransformerConfig. Call with source or decoder tokens, features, masks and optional targets to obtain ModelOutput. For translation supply decoder_inputs separately. `encode` and `decode` expose each stack for reuse. |
| `Stack`, `Encoder`, `Decoder` | Construct from stack settings. Embedded floating [B,T,D] input returns StackOutput. Encoder enables bidirectional attention, Decoder enables causality, and optional context_dim requires matching memory. Supply nonempty batches and sequences. |
| `Block` | Build from BlockConfig and dimensions. Embedded tokens pass through self-attention, optional cross-attention, then feed-forward and residual updates. Returns BlockOutput. Memory is required when context_dim was configured. |
| `TransformerBlock`, `Attention`, `PositionEncoding`, `OutputHead` | Subclass the relevant interface to replace a stage. Respectively map hidden states to BlockOutput, queries and optional context to AttentionOutput, embedded tokens and positions to shape-preserving activations, or hidden states and padding mask to logits. Cache and position support require explicit opt-in where applicable. |
| `ModelOutput` | Exposes final hidden states, logits, optional scalar loss, component stack outputs and optional diagnostics. Without a head, logits are the hidden states. |
| `StackOutput`, `BlockOutput`, `AttentionOutput` | Carry hidden activations plus optional diagnostics or cache. A stack reads `BlockOutput.hidden` and requires its shape to match the input. An attention module returns `hidden`, optional `weights` and optional KVCache. |
| `KVCache`, `BlockCache` | Carry projected key/value tensors [B,KV_heads,T,head_dim] and optional position IDs. BlockCache groups self- and cross-attention entries. Reuse one block entry per layer with matching device, batch and dtype. |

Use `model.config` or `model.get_config()` to inspect a structural snapshot.
`get_layer(name)` accepts a PyTorch submodule path. `freeze` and `unfreeze`
toggle gradients. `count_parameters`, `estimate_memory` and `summary` inspect
the model. The memory estimate counts parameters and buffers, excluding
training activations and optimizer state.

## Built-in components

| API | Mapping, purpose and constraints |
| --- | --- |
| `TokenEmbedding` | Integer IDs [B,T] index a learned vocabulary table to produce [B,T,D]. Keep IDs in range. |
| `LinearEmbedding` | Floating [B,T,input_dim] features project to model width for continuous inputs. The last dimension must match input_dim. |
| `PatchEmbedding` | A strided convolution maps floating [B,C,H,W] images to a sequence of nonoverlapping patches. Image dimensions must be divisible by patch_size. |
| `SinusoidalPositionEncoding`, `LearnedPositionEncoding` | Add a fixed sinusoidal or trainable vector to each embedded token, preserving shape. Offsets/IDs must fit the position table. |
| `IdentityPositionEncoding` | Returns the input unchanged when an explicit no-position module is desired. |
| `RotaryPositionEncoding` | Rotates adjacent pairs in projected [B,H,T,head_dim] queries or keys using [B,T] IDs. Requires positive even head_dim and a finite base greater than one. |
| `ALiBiPositionBias` | Query/key position arrays produce [B,H,Q,K] additive distance penalties with per-head slopes. Positive head count required. |
| `MultiHeadAttention`, `GroupedQueryAttention`, `MultiQueryAttention` | Project queries and context to attention heads and return AttentionOutput. Grouped heads share K/V projections and multi-query uses one K/V head. D must divide evenly by H, and H by the K/V head count. |
| `LayerNorm`, `RMSNorm` | Normalize the last model dimension using centered variance or root mean square respectively. Both preserve hidden shape for residual addition. |
| `FeedForward` | Project D to positive d_ff, apply an activation and dropout, then project back to D. Supports a module activation or a registered built-in choice in the configuration guide. |
| `GatedFeedForward`, `SwiGLU`, `GEGLU` | Multiply an activated gate projection by an up projection before dropout and down projection. SwiGLU selects SiLU, GEGLU selects GELU. Input/output width is D. |
| `ProjectionHead`, `pool_sequence` | Project tokens or pool [B,T,D] into [B,D] before projecting to classes. Pooling uses first, last, mean or max over valid tokens. Supply boolean [B,T] padding masks. |
| `CrossEntropy` | Floating logits [...,classes] and long labels [...] yield a scalar mean over valid targets. Entirely ignored batches give differentiable zero. |

## Training, inference and I/O

| API | Input, result and constraints |
| --- | --- |
| `TrainerConfig`, `Trainer` | Configure epochs, device, precision, accumulation and clipping. Supply a model and iterable of batches. fit returns TrainingHistory, evaluate returns validation metrics. FP16 training requires CUDA. |
| `Callback`, `CheckpointCallback`, `PlotCallback` | Override on_event(event, trainer, data) for lifecycle hooks. Built-ins write resumable epoch checkpoints or PNG and JSON history in the supplied directory. Intervals must be positive. Plotting requires matplotlib. |
| `TrainingHistory` | Stores step and epoch dictionaries. Use state_dict/load_state_dict for resumption, save for JSON, and plot for a Matplotlib figure. |
| `GenerationConfig`, `Generator` | Supply a decoder with a token head, integer prompts and a decoding policy. generate returns token sequences including the prompt or decoder prefix. stream yields new tokens individually. Encoder–decoder inference requires a starting decoder token or prefix. |
| `sample_token` | Floating [B,V] logits and greedy/sampling configuration produce one [B,1] ID per row. Every row needs a finite candidate. An optional torch.Generator controls sampling. |
| `padding_mask`, `causal_mask`, `combine_masks` | IDs and a padding token give a validity mask. Query/key lengths and an optional offset give a boolean causal matrix. Combine an attention mask and [B,K] key validity mask into broadcastable attention constraints. |
| `save_config`, `load_config` | Write a validated model configuration to JSON or reconstruct one from a path. Unknown types and Python-only objects cannot be reconstructed from JSON. |
| `save_pretrained`, `load_pretrained` | Export a model to a directory and reconstruct an evaluation-mode model. A registered configuration is self-describing. Injected modules may require an explicit config. A SafeTensors export requires its optional reader. |
| `seed_everything` | Set Python, NumPy and torch random seeds, including available CUDA devices. The deterministic flag controls PyTorch deterministic algorithms. Seeds alone cannot reproduce external loader or sampler state. |
| `__version__` | The installed framework version as a string, derived from the same source as the distribution metadata. |
