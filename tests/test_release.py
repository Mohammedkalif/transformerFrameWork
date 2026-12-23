"""Check public imports and every PyTorch deserialization entry point."""

import importlib
import pkgutil

import pytest
import torch
from torch import nn

import caliphflow as kt
from caliphflow.serialization import io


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


def test_testpypi_waits_for_both_distributions(tmp_path, monkeypatch):
    import hashlib
    import io
    import json
    from unittest.mock import Mock
    from urllib.error import HTTPError

    import check_testpypi as verifier

    files = []
    for name in ("caliphflow-0.2.0-py3-none-any.whl", "caliphflow-0.2.0.tar.gz"):
        payload = name.encode()
        (tmp_path / name).write_bytes(payload)
        files.append({"filename": name, "digests": {"sha256": hashlib.sha256(payload).hexdigest()}})

    def response(entries):
        return io.BytesIO(json.dumps({"urls": entries}).encode())

    missing = HTTPError("test", 404, "Not Found", {}, None)
    fetch = Mock(side_effect=[missing] * 12 + [response(files[:1]), response(files)])
    install = Mock()
    monkeypatch.setattr(verifier, "urlopen", fetch)
    monkeypatch.setattr(verifier.time, "sleep", lambda delay: None)
    monkeypatch.setattr(verifier.subprocess, "run", install)
    verifier.check_testpypi(tmp_path)
    assert len({call.args[0] for call in fetch.call_args_list}) == 14
    install.assert_called_once()
    assert files[0]["digests"]["sha256"] in install.call_args.kwargs["input"]

    files[1]["digests"]["sha256"] = "0" * 64
    fetch.side_effect = [response(files)]
    with pytest.raises(ValueError, match="differ"):
        verifier.check_testpypi(tmp_path)
    install.assert_called_once()
