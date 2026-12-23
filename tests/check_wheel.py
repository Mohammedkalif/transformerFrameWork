"""Run with python -I after installing the supplied wheel, outside the checkout."""

import importlib
import sys
from importlib.metadata import version
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile

import torch
import caliphflow as kt


def check_wheel(path: Path) -> None:
    with ZipFile(path) as wheel:
        files = wheel.namelist()
    assert len(files) == len({name.casefold() for name in files}), "duplicate archive paths"
    assert "caliphflow/py.typed" in files
    assert any(name.endswith(".dist-info/licenses/LICENSE") for name in files)
    assert kt.__version__ == version("caliphflow")
    modules = {f for f in files if f.endswith(".py")}
    assert all(name.startswith("caliphflow/") for name in modules)
    assert not any(name.startswith("caliphflow/model/") for name in modules)
    for obsolete, active in (
        ("attention/attention", "attention/multihead"),
        ("embeddings/embeddings", "embeddings/embedding"),
        ("normalization/LayerNorm", "normalization/layernorm"),
        ("feedforward/MLP", "feedforward/mlp"),
    ):
        assert f"caliphflow/components/{obsolete}.py" not in modules
        assert f"caliphflow/components/{active}.py" in modules
    for name in ("block", "stacks", "transformer"):
        assert f"caliphflow/models/{name}.py" in modules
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
            loss="cross_entropy",
        )
    )
    tokens = torch.tensor([[1, 2, 3]])
    optimizer = torch.optim.AdamW(model.parameters())
    model(tokens[:, :-1], targets=tokens[:, 1:]).loss.backward()
    optimizer.step()
    model.eval()
    expected = model(tokens, use_cache=True).logits
    assert expected.shape == (1, 3, 11) and torch.isfinite(expected).all()
    config = kt.GenerationConfig(max_new_tokens=2)
    generated = kt.Generator(model).generate(tokens, config=config)
    assert generated.shape == (1, 5)
    with TemporaryDirectory() as directory:
        model.save_pretrained(directory)
        restored = kt.Transformer.from_pretrained(directory)
        torch.testing.assert_close(restored(tokens).logits, expected)
        assert torch.equal(kt.Generator(restored).generate(tokens, config=config), generated)

    print(f"Verified {len(modules)} Python files from {path.name} using {kt.__file__}")


if __name__ == "__main__":
    (wheel_path,) = sys.argv[1:]
    check_wheel(Path(wheel_path))
