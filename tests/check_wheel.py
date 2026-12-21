"""Run with python -I after installing the supplied wheel, outside the checkout."""

import importlib
import sys
from pathlib import Path
from zipfile import ZipFile

import torch
import kalif_transformers as kt


def check_wheel(path: Path) -> None:
    with ZipFile(path) as wheel:
        files = wheel.namelist()
    assert len(files) == len({name.casefold() for name in files}), "duplicate archive paths"
    modules = {f for f in files if f.endswith(".py")}
    assert all(name.startswith("kalif_transformers/") for name in modules)
    assert not any(name.startswith("kalif_transformers/model/") for name in modules)
    for obsolete, active in (
        ("attention/attention", "attention/multihead"),
        ("embeddings/embeddings", "embeddings/embedding"),
        ("normalization/LayerNorm", "normalization/layernorm"),
        ("feedforward/MLP", "feedforward/mlp"),
    ):
        assert f"kalif_transformers/components/{obsolete}.py" not in modules
        assert f"kalif_transformers/components/{active}.py" in modules
    for name in ("block", "stacks", "transformer"):
        assert f"kalif_transformers/models/{name}.py" in modules
    assert Path(kt.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    for name in sorted(modules):
        module = name.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
        importlib.import_module(module)
    assert kt.registry.get("attention", "multihead") is kt.MultiHeadAttention
    assert kt.registry.get("embedding", "token") is kt.TokenEmbedding
    assert kt.registry.get("normalization", "layernorm") is kt.LayerNorm
    assert kt.registry.get("feedforward", "mlp") is kt.FeedForward
    model = kt.Transformer(
        kt.TransformerConfig(
            decoder=kt.StackConfig(d_model=8, n_heads=2, n_layers=1),
            tgt_vocab_size=11,
            head="projection",
        )
    )
    assert model(torch.ones(1, 3, dtype=torch.long), use_cache=True).logits.shape == (1, 3, 11)
    print(f"Verified {len(modules)} Python files from {path.name} using {kt.__file__}")


if __name__ == "__main__":
    (wheel_path,) = sys.argv[1:]
    check_wheel(Path(wheel_path))
