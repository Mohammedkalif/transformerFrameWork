from kalif_transformers import (
    PlotCallback,
    StackConfig,
    Trainer,
    TrainerConfig,
    Transformer,
    TransformerConfig,
    seed_everything,
)
import torch
from torch.utils.data import DataLoader, TensorDataset


def build_trainer(epochs=2, callbacks=None, precision="fp32"):
    x = torch.arange(24).reshape(8, 3) % 7
    y = x[:, 0] % 2
    loader = DataLoader(TensorDataset(x, y), batch_size=3, shuffle=False)
    model = Transformer(
        TransformerConfig(
            encoder=StackConfig(d_model=8, n_heads=2, n_layers=1, dropout=0),
            src_vocab_size=7,
            head="projection",
            num_classes=2,
            loss="cross_entropy",
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.9)
    return Trainer(
        model,
        train_loader=loader,
        val_loader=loader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=TrainerConfig(epochs=epochs, accumulation_steps=2, log_every=0, precision=precision),
        callbacks=callbacks,
        metrics={"accuracy": lambda logits, y: (logits.argmax(-1) == y).float().mean()},
    )


def test_resume_and_visualization(tmp_path):
    seed_everything(17)
    full = build_trainer()
    full.fit()
    seed_everything(17)
    first = build_trainer(1, callbacks=[PlotCallback(tmp_path)])
    first.fit()
    assert (tmp_path / "training_status.png").stat().st_size > 1000
    assert (tmp_path / "training_history.json").exists()
    first.save_checkpoint(tmp_path / "checkpoint.pt")
    resumed = build_trainer()
    resumed.load_checkpoint(tmp_path / "checkpoint.pt")
    resumed.fit()
    assert resumed.global_step == 4 and len(resumed.history.epochs) == 2
    for a, b in zip(full.model.parameters(), resumed.model.parameters()):
        torch.testing.assert_close(a, b)


def test_cpu_bf16():
    t = build_trainer(1, precision="bf16")
    h = t.fit()
    assert h.epochs[0]["train_loss"] > 0


def test_tiny_overfit():
    seed_everything(3)
    x = torch.tensor([[1, 1, 1], [2, 2, 2], [1, 1, 1], [2, 2, 2]])
    y = torch.tensor([0, 1, 0, 1])
    loader = DataLoader(TensorDataset(x, y), batch_size=4)
    model = Transformer(
        TransformerConfig(
            encoder=StackConfig(d_model=8, n_heads=2, n_layers=1, dropout=0),
            src_vocab_size=5,
            head="projection",
            num_classes=2,
            loss="cross_entropy",
        )
    )
    t = Trainer(
        model,
        train_loader=loader,
        optimizer=torch.optim.AdamW(model.parameters(), lr=0.03),
        config=TrainerConfig(epochs=25, log_every=0),
    )
    h = t.fit()
    assert h.epochs[-1]["train_loss"] < 0.05
    assert h.epochs[-1]["train_loss"] < h.epochs[0]["train_loss"]
