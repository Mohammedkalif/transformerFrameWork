# Installation

Use Python 3.10 or newer and PyTorch satisfying `>=2.10.0,!=2.14.*`.
Install the CPU or CUDA PyTorch build for your hardware. The CI matrix pairs
Python 3.10 with PyTorch 2.10.0 and Python 3.12 with PyTorch 2.12.0.
[PyTorch installation selector](https://pytorch.org/get-started/locally/)

For the release candidate, run the following from the checkout in a virtual
environment. Use `python -m pip install caliphflow` once the public release
appears on PyPI.

```sh
python -m pip install -e .
python -c "from caliphflow import Transformer, BlockConfig, StackConfig"
```

Use the serialization extra for SafeTensors and the plot extra for matplotlib.
From the checkout, install both with `python -m pip install -e '.[serialization,plot]'`.
Development tools are in the dev extra.
