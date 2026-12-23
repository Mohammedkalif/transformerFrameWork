# Loading earlier checkpoints

Caliph installs and imports as `caliphflow`. Replace Python imports from
`kalif_transformers` with `caliphflow`. Existing format-1 pretrained exports
store class names and registry keys in JSON and parameter names in tensor files.
The package rename changes none of these keys. Load the original directory
with `Transformer.from_pretrained(path)`. Register any custom components under
their original names first. When the original configuration contained injected
Python objects, supply the corresponding configuration explicitly.

Trainer checkpoints contain state dictionaries and RNG state. Reconstruct the
model, optimizer and trainer before calling `trainer.load_checkpoint(path)`.
The repository's legacy `transformerBuilder.kalif.load` adapter retains its
original config class path for older Shakespeare checkpoints.

Whole-model Python pickles created outside these APIs can contain the original
module path. In the original environment, export a trusted model with
`model.save_pretrained(directory)` before switching packages. Use a fresh
environment for Caliph and keep the original checkpoint until inference matches.
