# Save and load a trained model

Run this example after the [trainer tutorial](../training/trainer.md).

```python
from caliphflow import Transformer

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


See also the [migration guide](migration.md).
