"""Check public imports and every PyTorch deserialization entry point."""

import importlib
import pkgutil

import pytest
import torch
from torch import nn

import kalif_transformers as kt
from kalif_transformers.serialization import io


def test_import_all_modules_and_compatibility_wrappers():
    modules = [item.name for item in pkgutil.walk_packages(kt.__path__, kt.__name__ + ".")]
    assert len(modules) == len({name.casefold() for name in modules})
    for name in modules + ["config", "factory", "block", "transformerBuilder"]:
        importlib.import_module(name)
    assert kt.registry.get("attention", "multihead") is kt.MultiHeadAttention
    assert kt.registry.get("embedding", "token") is kt.TokenEmbedding
    assert kt.registry.get("normalization", "layernorm") is kt.LayerNorm
    assert kt.registry.get("feedforward", "mlp") is kt.FeedForward


@pytest.mark.parametrize("version", ["2.3.1", "2.9.1+cu128", "2.14.0", "2.14.1+cpu"])
def test_unsupported_checkpoint_versions_fail_before_deserialization(monkeypatch, version):
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("unsafe torch.load call"))
    with pytest.raises(RuntimeError, match="PyTorch"):
        io.load_restricted("unused.pt")


def test_model_trainer_and_legacy_use_restricted_load(tmp_path, monkeypatch):
    from transformerBuilder import kalif

    model = kt.Transformer(
        kt.TransformerConfig(
            encoder=kt.StackConfig(d_model=8, n_heads=2, n_layers=1), src_vocab_size=11
        )
    )
    trainer = kt.Trainer(nn.Linear(1, 1), train_loader=[])
    with pytest.warns(DeprecationWarning):
        legacy = kalif(False, True, 11, 8, 2, 1, 8)

    monkeypatch.setattr(io, "save_file", None)
    model.save_pretrained(tmp_path)
    trainer.save_checkpoint(tmp_path / "trainer.pt")
    legacy.save(tmp_path / "legacy.pt")
    original_load, calls = torch.load, []

    def check_load(path, **kwargs):
        assert kwargs == {"map_location": "cpu", "weights_only": True}
        calls.append(path.name)
        return original_load(path, **kwargs)

    monkeypatch.setattr(torch, "load", check_load)
    kt.Transformer.from_pretrained(tmp_path)
    trainer.load_checkpoint(tmp_path / "trainer.pt")
    with pytest.warns(DeprecationWarning):
        kalif.load(tmp_path / "legacy.pt")
    assert calls == ["model.pt", "trainer.pt", "legacy.pt"]
