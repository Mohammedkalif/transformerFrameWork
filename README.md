# Caliph

Caliph is a modular PyTorch framework for building transformer models. Choose
an encoder, a decoder or both, then specify what each block does. Embeddings,
attention, residual paths, feed-forward layers and output heads can vary without
rewriting the training loop, generation code or checkpoint format.

**Project status.** Caliph is an early-stage research framework. Its first public release is version 0.2.0
under the distribution and import name `caliphflow`. See the
[verification record](https://github.com/Mohammedkalif/transformerFrameWork/blob/main/RELEASE_VERIFICATION.md) for executed checks and publication status.

## Installation

Use Python 3.10+ with PyTorch `>=2.10.0,!=2.14.*`. Install the PyTorch build
for your CPU or GPU first. For development, install from the repository.

```sh
git clone https://github.com/Mohammedkalif/transformerFrameWork.git
cd transformerFrameWork
python -m pip install -e .
```

To install a published release, use `pip install caliphflow`. SafeTensors and
matplotlib are available through the optional serialization and plot extras.
CI targets Python 3.10 / PyTorch 2.10.0 and Python 3.12 / PyTorch 2.12.0.
[Installation guide](https://github.com/Mohammedkalif/transformerFrameWork/blob/main/docs/getting-started/installation.md)

## Train a small causal language model

```python
import torch
from caliphflow import BlockConfig, StackConfig, Transformer, TransformerConfig

model = Transformer(
    TransformerConfig(
        decoder=StackConfig(
            d_model=32, n_heads=4, n_layers=2, block=BlockConfig(feedforward="swiglu")
        ),
        tgt_vocab_size=100,
        head="projection",
        loss="cross_entropy",
    )
)
tokens = torch.randint(0, 100, (2, 9))
out = model(tokens[:, :-1], targets=tokens[:, 1:])
out.loss.backward()
assert out.logits.shape == (2, 8, 100)
```

| Architecture | Example |
| --- | --- |
| Bidirectional encoder | [Text classification with padding-aware pooling](https://github.com/Mohammedkalif/transformerFrameWork/blob/main/docs/tutorials/classification.md) |
| Causal decoder | [Language modeling and generation with a KV cache](https://github.com/Mohammedkalif/transformerFrameWork/blob/main/docs/getting-started/quickstart.md) |
| Encoder–decoder | [Translation with teacher forcing and cross-attention](https://github.com/Mohammedkalif/transformerFrameWork/blob/main/docs/tutorials/translation.md) |
| Encoder over continuous features | [Image classification with patch embeddings](https://github.com/Mohammedkalif/transformerFrameWork/blob/main/samples/visionTransformer.py) |

## Try a different component

Register a factory that accepts the dimensions it needs. Select its name in
one block or throughout a stack. This example delegates to a PyTorch module.

```python
from torch import nn
from caliphflow import BlockConfig, Encoder, StackConfig, register_component


@register_component("feedforward", "linear_tanh")
def linear_tanh(d_model):
    return nn.Sequential(nn.Linear(d_model, d_model), nn.Tanh())


encoder = Encoder(StackConfig(block=BlockConfig(feedforward="linear_tanh")))
```

For a different order of operations, supply a custom transformer block.
For reusable experiments, register your component before restoring its model.
[Custom block tutorial](https://github.com/Mohammedkalif/transformerFrameWork/blob/main/docs/customization/blocks.md) ·
[Public API](https://github.com/Mohammedkalif/transformerFrameWork/blob/main/docs/api-reference/README.md)

## Training and inference

The trainer supports gradient accumulation, AMP, callbacks, plots and
epoch-boundary checkpoints. Generation supports greedy, sampling and beam
decoding. Beam search recomputes prefixes, sequence pooling needs the full
sequence, and the trainer runs in one process.
[Documentation](https://github.com/Mohammedkalif/transformerFrameWork/blob/main/docs/README.md) · [Limitations](https://github.com/Mohammedkalif/transformerFrameWork/blob/main/docs/troubleshooting.md)

## Contributing and license

See the [contribution guide](https://github.com/Mohammedkalif/transformerFrameWork/blob/main/CONTRIBUTING.md) for installation, testing and
pull requests. Caliph framework code uses the [MIT License](https://github.com/Mohammedkalif/transformerFrameWork/blob/main/LICENSE). Training artifacts
and external datasets retain their separate terms. See the
[Multi30K attribution](https://github.com/Mohammedkalif/transformerFrameWork/blob/main/docs/tutorials/translation.md#dataset-attribution).
The repository’s Shakespeare model exports have no separate redistribution
license recorded and are excluded from the Python distributions.
