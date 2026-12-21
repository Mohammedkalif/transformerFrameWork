import copy
import importlib
import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from kalif_transformers import (
    BlockCache,
    Callback,
    ComponentSpec,
    CrossEntropy,
    GenerationConfig,
    Generator,
    KVCache,
    MultiHeadAttention,
    StackConfig,
    Trainer,
    TrainerConfig,
    Transformer,
    TransformerConfig,
    sample_token,
    seed_everything,
)


def simple_lm():
    return Transformer(
        TransformerConfig(
            decoder=StackConfig(d_model=8, n_heads=2, n_layers=1, dropout=0),
            tgt_vocab_size=11,
            tgt_position="learned",
            max_seq_len=16,
            head="projection",
        )
    )


def test_accumulation_matches_large_uneven_batch():
    seed_everything(4)
    x, y = torch.randn(5, 3), torch.randn(5, 2)
    a = nn.Linear(3, 2)
    b = copy.deepcopy(a)
    for model, batch_size, accumulation in ((a, 5, 1), (b, 2, 3)):
        trainer = Trainer(
            model,
            train_loader=DataLoader(TensorDataset(x, y), batch_size=batch_size),
            optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
            loss_fn=nn.MSELoss(),
            config=TrainerConfig(accumulation_steps=accumulation, max_grad_norm=None, log_every=0),
        )
        trainer.fit()
        assert trainer.global_step == 1
    for actual, expected in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(actual, expected)


def test_evaluation_is_weighted_by_examples_and_restores_mode():
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    x, y = torch.ones(3, 1), torch.tensor([[0.0], [0.0], [3.0]])
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    trainer = Trainer(model, train_loader=loader, val_loader=loader, loss_fn=nn.MSELoss())
    assert trainer.evaluate()["val_loss"] == 3
    assert model.training
    model.eval()
    trainer.evaluate()
    assert not model.training


def test_accumulation_and_validation_ignore_padding_like_one_large_batch():
    torch.manual_seed(2)
    x = torch.randn(4, 3, 2)
    y = torch.tensor([[0, 1, 2], [1, -100, -100], [-100, -100, -100], [2, 0, -100]])
    model = nn.Linear(2, 3)
    reference = copy.deepcopy(model)
    loader = DataLoader(TensorDataset(x, y), batch_size=1)
    trainer = Trainer(
        model,
        train_loader=loader,
        val_loader=loader,
        loss_fn=CrossEntropy(label_smoothing=0.1),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        config=TrainerConfig(accumulation_steps=3, max_grad_norm=None, log_every=0),
    )
    expected = nn.functional.cross_entropy(
        reference(x).flatten(0, 1), y.flatten(), label_smoothing=0.1
    )
    assert trainer.evaluate()["val_loss"] == pytest.approx(expected.item())
    expected.backward()
    torch.optim.SGD(reference.parameters(), lr=0.1).step()
    trainer.fit()
    assert trainer.global_step == 1
    for actual, target in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, target)


def test_resume_rejects_different_position_rules_with_identical_weights(tmp_path):
    def trainer(position):
        return Trainer(
            Transformer(
                TransformerConfig(
                    decoder=StackConfig(d_model=8, n_heads=2, n_layers=1),
                    tgt_vocab_size=7,
                    tgt_position=position,
                )
            ),
            train_loader=[],
        )

    path = tmp_path / "model.pt"
    trainer("alibi").save_checkpoint(path)
    with pytest.raises(ValueError, match="configuration"):
        trainer("rope").load_checkpoint(path)


def test_plateau_scheduler_steps_per_epoch():
    model = nn.Linear(1, 1)
    loader = [(torch.ones(2, 1), torch.zeros(2, 1))] * 3
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    trainer = Trainer(
        model,
        train_loader=loader,
        val_loader=loader,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=nn.MSELoss(),
        config=TrainerConfig(epochs=2, log_every=0),
    )
    trainer.fit()
    assert scheduler.last_epoch == 2 and trainer.global_step == 6


def test_checkpoint_resume_matches_shuffled_dropout_training(tmp_path):
    def build(epochs):
        model = nn.Sequential(nn.Linear(3, 8), nn.Dropout(0.2), nn.Linear(8, 2))
        x = torch.arange(30, dtype=torch.float32).reshape(10, 3) / 30
        y = torch.arange(20, dtype=torch.float32).reshape(10, 2) / 20
        loader = DataLoader(
            TensorDataset(x, y),
            batch_size=3,
            shuffle=True,
            generator=torch.Generator().manual_seed(8),
        )
        return Trainer(
            model,
            train_loader=loader,
            loss_fn=nn.MSELoss(),
            config=TrainerConfig(epochs=epochs, accumulation_steps=2, log_every=0),
        )

    seed_everything(5)
    full = build(3)
    full.fit()
    seed_everything(5)
    first = build(1)
    first.fit()
    first.save_checkpoint(tmp_path / "resume.pt")
    resumed = build(3)
    resumed.load_checkpoint(tmp_path / "resume.pt")
    resumed.fit()
    assert resumed.global_step == full.global_step
    for a, b in zip(resumed.model.parameters(), full.model.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_training_rejects_nonfinite_loss():
    model = nn.Linear(1, 1)
    loader = [(torch.ones(2, 1), torch.full((2, 1), float("nan")))]
    trainer = Trainer(model, train_loader=loader, loss_fn=nn.MSELoss())
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="non-finite loss"):
        trainer.fit()
    for name, tensor in before.items():
        torch.testing.assert_close(tensor, model.state_dict()[name])


def test_checkpoint_callback_cannot_save_mid_epoch(tmp_path):
    class SaveEveryStep(Callback):
        def on_event(self, event, trainer, data):
            if event == "step_end":
                trainer.save_checkpoint(tmp_path / "bad.pt")

    model = nn.Linear(1, 1)
    trainer = Trainer(
        model,
        train_loader=[(torch.ones(2, 1), torch.zeros(2, 1))],
        loss_fn=nn.MSELoss(),
        callbacks=[SaveEveryStep()],
    )
    with pytest.raises(RuntimeError, match="epoch boundaries"):
        trainer.fit()
    assert not (tmp_path / "bad.pt").exists()


@pytest.mark.parametrize(
    "cache",
    [(), (None,), (BlockCache(None),), (BlockCache(KVCache(torch.zeros(2), torch.zeros(2))),)],
)
def test_malformed_cache_has_clear_error(cache):
    with pytest.raises(ValueError, match="cache"):
        simple_lm()(torch.ones(2, 1, dtype=torch.long), past_key_values=cache)


def test_mismatched_cache_batch_and_dtype():
    attention = MultiHeadAttention(8, 2).eval()
    cache = attention(torch.randn(2, 3, 8), use_cache=True).cache
    with pytest.raises(ValueError, match="cache"):
        attention(torch.randn(3, 1, 8), cache=cache)
    bad = KVCache(cache.key.double(), cache.value.double())
    with pytest.raises(ValueError, match="dtype"):
        attention(torch.randn(2, 1, 8), cache=bad)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(max_new_tokens=-1),
        dict(temperature=float("nan")),
        dict(top_k=0),
        dict(top_p=0),
        dict(num_beams=0),
    ],
)
def test_invalid_generation_options(kwargs):
    with pytest.raises(ValueError):
        GenerationConfig(**kwargs).validate()


def test_sampling_reproducibility_and_top_k():
    logits = torch.arange(11, dtype=torch.float32).expand(16, -1)
    config = GenerationConfig(strategy="sampling", top_k=2, top_p=0.95)
    a = sample_token(logits, config, torch.Generator().manual_seed(9))
    b = sample_token(logits, config, torch.Generator().manual_seed(9))
    assert torch.equal(a, b) and (a >= 9).all()
    with pytest.raises(ValueError, match="allowed token"):
        sample_token(torch.full((2, 11), float("-inf")), config)


def test_generation_zero_tokens_errors_and_stream_close_restore_mode():
    model = simple_lm().train()
    prompt = torch.ones(2, 3, dtype=torch.long)
    generator = Generator(model)
    assert torch.equal(
        generator.generate(prompt, config=GenerationConfig(max_new_tokens=0)), prompt
    )
    assert model.training
    iterator = generator.stream(prompt)
    next(iterator)
    assert not model.training
    iterator.close()
    assert model.training
    with pytest.raises(ValueError, match="valid token"):
        generator.generate(prompt, padding_mask=torch.zeros_like(prompt, dtype=torch.bool))
    assert model.training


def test_torch_serialization_fallback_and_failed_export(tmp_path, monkeypatch):
    from kalif_transformers.serialization import io

    monkeypatch.setattr(io, "save_file", None)
    model = simple_lm().eval()
    model.save_pretrained(tmp_path)
    assert json.loads((tmp_path / "metadata.json").read_text())["weights_file"] == "model.pt"
    x = torch.ones(2, 3, dtype=torch.long)
    restored = Transformer.from_pretrained(tmp_path)
    torch.testing.assert_close(restored(x).logits, model(x).logits)
    original_metadata = (tmp_path / "metadata.json").read_bytes()
    original_weights = (tmp_path / "model.pt").read_bytes()

    def fail(*args, **kwargs):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="disk failure"):
        model.save_pretrained(tmp_path)
    assert (tmp_path / "metadata.json").read_bytes() == original_metadata
    assert (tmp_path / "model.pt").read_bytes() == original_weights


def test_safetensors_and_half_precision_roundtrip(tmp_path):
    pytest.importorskip("safetensors")
    model = simple_lm().half().eval()
    model.freeze("decoder")
    model.save_pretrained(tmp_path)
    assert (tmp_path / "model.safetensors").exists()
    restored = Transformer.from_pretrained(tmp_path)
    assert next(restored.parameters()).dtype == torch.float16
    assert not next(restored.decoder.parameters()).requires_grad
    x = torch.ones(2, 3, dtype=torch.long)
    torch.testing.assert_close(restored(x).logits, model(x).logits)


def test_rejects_unexpected_metadata_filename(tmp_path):
    model = simple_lm()
    model.save_pretrained(tmp_path)
    path = tmp_path / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["weights_file"] = "../another-file.pt"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="weights_file"):
        Transformer.from_pretrained(tmp_path)


@pytest.mark.parametrize(
    "kwargs", [dict(d_model=0), dict(n_heads=0), dict(n_layers=1.5), dict(dropout=float("nan"))]
)
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        StackConfig(**kwargs).validate()


def test_invalid_component_specs():
    with pytest.raises(ValueError):
        ComponentSpec("")
    with pytest.raises(ValueError):
        ComponentSpec("mlp", {1: 2})


def test_legacy_constructor_factories_and_safe_checkpoint(tmp_path):
    from transformerBuilder import kalif
    from factory import attentionFactory, positionalEncodingFactory, FeedForwardNNfactory

    with pytest.warns(DeprecationWarning):
        model = kalif(False, True, 11, 8, 2, 1, 8, dropout=0)
    x = torch.randint(0, 11, (2, 4))
    logits, loss = model(x, targets=x)
    assert logits.shape == (2, 4, 11)
    loss.backward()
    model.save(tmp_path / "legacy.pt")
    with pytest.warns(DeprecationWarning):
        loaded = kalif.load(tmp_path / "legacy.pt")
    torch.testing.assert_close(loaded(x)[0], model(x)[0])
    assert loaded.generate(x, max_new_tokens=7).shape == (2, 11)
    hidden = torch.randn(2, 4, 8)
    for name in attentionFactory.availableOptions():
        assert attentionFactory.create(name, dModel=8, nHeads=2)(hidden).shape == hidden.shape
    assert positionalEncodingFactory.create("learned", dModel=8)(hidden).shape == hidden.shape
    assert FeedForwardNNfactory.create("SILU", dModel=8)(hidden).shape == hidden.shape


def test_importing_training_script_is_side_effect_free(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    importlib.import_module("train")
    assert list(tmp_path.iterdir()) == []


def test_all_decoder_parameters_receive_gradients():
    model = simple_lm()
    output = model(torch.ones(2, 3, dtype=torch.long))
    output.logits.square().sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_old_export_unused_norm_migration(tmp_path, monkeypatch):
    from kalif_transformers.serialization import io

    monkeypatch.setattr(io, "save_file", None)
    model = simple_lm().eval()
    model.save_pretrained(tmp_path)
    state = torch.load(tmp_path / "model.pt", weights_only=True)
    state["decoder.blocks.0.norm_cross.weight"] = torch.ones(8)
    state["decoder.blocks.0.norm_cross.bias"] = torch.zeros(8)
    torch.save(state, tmp_path / "model.pt")
    metadata_path = tmp_path / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["framework_version"] = "0.1.0"
    metadata_path.write_text(json.dumps(metadata))
    restored = Transformer.from_pretrained(tmp_path)
    tokens = torch.ones(2, 3, dtype=torch.long)
    torch.testing.assert_close(restored(tokens).logits, model(tokens).logits)


def test_generation_rejects_out_of_vocab_special_tokens():
    with pytest.raises(ValueError, match="eos_token_id"):
        Generator(simple_lm()).generate(
            torch.ones(2, 3, dtype=torch.long),
            config=GenerationConfig(max_new_tokens=1, eos_token_id=11),
        )
