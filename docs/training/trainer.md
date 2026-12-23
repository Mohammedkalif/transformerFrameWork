# Training, evaluation and resumption

```python
from torch.utils.data import DataLoader, TensorDataset
from caliphflow import (
    CheckpointCallback,
    StackConfig,
    Trainer,
    TrainerConfig,
    Transformer,
    TransformerConfig,
)
import torch

model = Transformer(
    TransformerConfig(
        decoder=StackConfig(), tgt_vocab_size=12, head="projection", loss="cross_entropy"
    )
)
tokens = torch.tensor([[1, 2, 3], [4, 5, 6]])

loader = DataLoader(TensorDataset(tokens[:, :-1], tokens[:, 1:]), batch_size=2)
trainer = Trainer(
    model,
    train_loader=loader,
    config=TrainerConfig(epochs=2, accumulation_steps=2, log_every=1),
    callbacks=[CheckpointCallback("checkpoints/run")],
)
history = trainer.fit()
```

Batches can be `(inputs, targets)` or dictionaries of model arguments. A custom
`step_fn(model, batch, loss_fn)` returns `(scalar_loss, logits, targets)`.
With the default step, built-in cross-entropy weights loss and gradients by
the number of valid targets, including incomplete accumulation groups.
Entirely ignored batches contribute no optimizer update. Other losses and
metric callbacks should return means per example.

Choose `fp32`, `bf16` or CUDA-only `fp16`. The trainer supports gradient
clipping and AMP scaling. Regular schedulers advance after successful
optimizer updates. `ReduceLROnPlateau` advances once per epoch using validation
loss when available. `PlotCallback` saves plots and JSON history.

Use `trainer.load_checkpoint(path)` before `fit()` and set `epochs` to the
desired total. Epoch checkpoints include the optimizer, scheduler, scaler,
model, serializable model configuration, history, RNG states and training
DataLoader generator. Exact resume assumes matching model and trainer settings
and reproducible datasets. Persistent worker and custom sampler state are
outside the checkpoint.

Save and restore checkpoints only between epochs. Both `fit()` and direct
`train_epoch()` guard against checkpoint I/O and nested training during an
epoch, starting with the `epoch_start` callbacks. Use `fit()` for epoch counters,
validation, scheduler updates and `epoch_end` checkpoint callbacks.

The training CLI accepts a local UTF-8 file and saves a character vocabulary,
history, checkpoint and exported model. It uses the full splits by default.
For a quick run, limit the number of batches per split.

```bash
python train.py --data input.txt --output checkpoints/character-lm --epochs 1 --max-batches 5
python train.py --data input.txt --output checkpoints/character-lm --epochs 2 --max-batches 5 \
    --resume checkpoints/character-lm/checkpoint.pt
```

Pass a validation loader to the constructor or call `trainer.evaluate(loader)` for a dictionary with `val_loss` and any configured metrics. Set `TrainerConfig(device="cuda")` for a CUDA-enabled PyTorch installation. Supply an optimizer whose parameters belong to the device-placed model.
