"""Generation, validation, evaluation and checkpoint lifecycle regressions."""

import pytest
import torch
from torch import nn

from kalif_transformers import (
    Callback,
    CheckpointCallback,
    CrossEntropy,
    GenerationConfig,
    Generator,
    StackConfig,
    Trainer,
    TrainerConfig,
    Transformer,
    TransformerConfig,
    sample_token,
)


def lm(head="projection"):
    return Transformer(
        TransformerConfig(
            decoder=StackConfig(d_model=8, n_heads=2, n_layers=1),
            tgt_vocab_size=11,
            head=head,
        )
    )


def modes(model):
    return {name: module.training for name, module in model.named_modules()}


@pytest.mark.parametrize("mode", ["train", "eval", "mixed"])
@pytest.mark.parametrize("action", ["generate", "close", "raise"])
def test_generation_restores_module_modes(mode, action):
    model = lm().train(mode != "eval")
    if mode == "mixed":
        model.decoder.eval()
        model.decoder.blocks[0].feedforward.train()
    before = modes(model)
    x = torch.tensor([[1, 2]])
    gen = Generator(model)
    config = GenerationConfig(max_new_tokens=3)
    if action == "generate":
        gen.generate(x, config=config)
    elif action == "close":
        stream = gen.stream(x, config=config)
        next(stream)
        assert not any(modes(model).values()) and torch.is_grad_enabled()
        stream.close()
    else:

        def fail(*args):
            assert not any(modes(model).values())
            raise RuntimeError("stopping failed")

        with pytest.raises(RuntimeError, match="stopping failed"):
            gen.generate(x, config=config, stopping_criteria=[fail])
    assert modes(model) == before


def test_legacy_generate_restores_mixed_modes():
    from transformerBuilder import kalif

    with pytest.warns(DeprecationWarning):
        legacy = kalif(False, True, 11, 8, 2, 1, 8)
    legacy.train()
    legacy.model.decoder.eval()
    before = modes(legacy)
    legacy.generate(torch.tensor([[1, 2]]), max_new_tokens=2)
    assert modes(legacy) == before


def training(callbacks=None):
    model = nn.Sequential(nn.Linear(2, 2), nn.Dropout(0.1))
    data = [(torch.ones(2, 2), torch.zeros(2, 2))]
    return Trainer(
        model, train_loader=data, val_loader=data, callbacks=callbacks, loss_fn=nn.MSELoss()
    )


def test_evaluation_restores_mixed_modes_even_after_exception():
    trainer = training()
    trainer.model.train()
    trainer.model[1].eval()
    before = modes(trainer.model)
    assert "val_loss" in trainer.evaluate()
    assert modes(trainer.model) == before
    with pytest.raises(ValueError, match="empty evaluation"):
        trainer.evaluate([])
    assert modes(trainer.model) == before


@pytest.mark.parametrize("entry", ["fit", "train_epoch"])
def test_epoch_guards_save_load_and_reentry(tmp_path, entry):
    events = []
    path = tmp_path / "start.pt"

    class Probe(Callback):
        def on_event(self, event, trainer, data):
            if event in ("epoch_start", "step_end"):
                events.append(event)
                with pytest.raises(RuntimeError, match="epoch boundaries"):
                    trainer.save_checkpoint(tmp_path / "incomplete.pt")
                with pytest.raises(RuntimeError, match="epoch boundaries"):
                    trainer.load_checkpoint(path)
                with pytest.raises(RuntimeError, match="epoch"):
                    trainer.train_epoch()
                with pytest.raises(RuntimeError, match="epoch"):
                    trainer.fit()

    trainer = training([Probe(), CheckpointCallback(tmp_path)])
    trainer.save_checkpoint(path)
    getattr(trainer, entry)()
    assert events == ["epoch_start", "step_end"]
    assert not (tmp_path / "incomplete.pt").exists()
    if entry == "train_epoch":
        trainer.save_checkpoint(tmp_path / "checkpoint.pt")
    resumed = training()
    resumed.load_checkpoint(tmp_path / "checkpoint.pt")
    assert resumed.global_step == trainer.global_step == 1
    assert resumed.epoch == trainer.epoch
    if entry == "fit":
        assert resumed.epoch == 1


@pytest.mark.parametrize("entry", ["fit", "train_epoch"])
def test_epoch_guard_clears_on_callback_error(tmp_path, entry):
    class Fail(Callback):
        def on_event(self, event, trainer, data):
            if event == "step_end":
                raise RuntimeError("callback failed")

    trainer = training([Fail()])
    path = tmp_path / "initial.pt"
    trainer.save_checkpoint(path)
    with pytest.raises(RuntimeError, match="callback failed"):
        getattr(trainer, entry)()
    trainer.load_checkpoint(path)
    trainer.callbacks.clear()
    trainer.fit()
    assert trainer.epoch == trainer.global_step == 1


class FixedHead(nn.Module):
    supports_cache = True

    def __init__(self, scores):
        super().__init__()
        self.register_buffer("scores", scores)

    def forward(self, x, *, padding_mask=None):
        if self.scores.ndim != 1:
            return self.scores
        return self.scores.expand(*x.shape[:2], -1)


@pytest.mark.parametrize("strategy", ["greedy", "sampling", "beam"])
@pytest.mark.parametrize(
    "scores",
    [
        torch.tensor([0.0, float("nan")]),
        torch.tensor([0.0, float("inf")]),
        torch.tensor([-torch.inf, -torch.inf]),
        torch.empty(0),
        torch.tensor([0, 1]),
        torch.ones(1, 2),
    ],
    ids=["nan", "inf", "blocked", "empty", "integer", "wrong_shape"],
)
def test_generation_rejects_invalid_logits(strategy, scores):
    generator = Generator(lm(FixedHead(scores)))
    with pytest.raises(ValueError, match="logits"):
        generator.generate(
            torch.tensor([[1, 2]]), config=GenerationConfig(strategy=strategy, max_new_tokens=1)
        )


@pytest.mark.parametrize("strategy", ["greedy", "sampling", "beam"])
@pytest.mark.parametrize("masked", [True, False])
def test_generation_allowed_tokens_only(strategy, masked):
    scores = torch.tensor([-torch.inf if masked else 0.0, 2.0])
    seen = []

    def record(tokens, logits):
        seen.append(int(tokens[0, -1]))
        return False

    generator = Generator(lm(FixedHead(scores)))
    result = generator.generate(
        torch.tensor([[1]]),
        config=GenerationConfig(strategy=strategy, max_new_tokens=2, num_beams=3),
        stopping_criteria=[record],
    )
    assert result.shape == (1, 3)
    if masked:
        assert torch.all(result == 1)
        assert seen == [1, 1]


def test_logits_validation_checks_every_row():
    with pytest.raises(ValueError, match="logits"):
        sample_token(torch.tensor([[1.0, 2.0], [-torch.inf, -torch.inf]]), GenerationConfig())
    for logits in (None, torch.empty(0, 2), torch.zeros(2)):
        with pytest.raises(ValueError, match="logits"):
            sample_token(logits, GenerationConfig())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_amp_checkpoint_resume_and_cached_generation(tmp_path):
    x = torch.tensor([[1, 2, 3], [3, 2, 1]])
    data = [(x, x.roll(-1, dims=1))] * 2

    def build(epochs):
        return Trainer(
            lm(),
            train_loader=data,
            loss_fn=CrossEntropy(),
            config=TrainerConfig(
                device="cuda", precision="fp16", epochs=epochs, accumulation_steps=2
            ),
        )

    trainer = build(1)
    trainer.fit()
    trainer.save_checkpoint(tmp_path / "cuda.pt")
    resumed = build(2)
    resumed.load_checkpoint(tmp_path / "cuda.pt")
    assert trainer.scaler.state_dict() == resumed.scaler.state_dict()
    assert resumed.epoch == trainer.epoch == 1
    resumed.fit()
    assert resumed.epoch == 2
    model = resumed.model.eval()
    model.save_pretrained(tmp_path / "model")
    copy = Transformer.from_pretrained(tmp_path / "model", map_location="cuda")
    torch.testing.assert_close(model(x.cuda()).logits, copy(x.cuda()).logits)
    cached = Generator(copy).generate(x, config=GenerationConfig(max_new_tokens=3))
    full = Generator(copy).generate(x, config=GenerationConfig(max_new_tokens=3, use_cache=False))
    assert cached.is_cuda and torch.equal(cached, full)
