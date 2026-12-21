"""Train a character language model from a local UTF-8 text file.

Run `python train.py --help` after installing the package. Importing this module
never downloads data, trains a model, or overwrites a checkpoint.
"""

import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from kalif_transformers import (
    BlockConfig,
    CheckpointCallback,
    StackConfig,
    Trainer,
    TrainerConfig,
    Transformer,
    TransformerConfig,
    seed_everything,
)


class CharacterWindows(Dataset):
    def __init__(self, data, block_size):
        self.data, self.block_size = data, block_size

    def __len__(self):
        return max(0, (len(self.data) - 1) // self.block_size)

    def __getitem__(self, index):
        start = index * self.block_size
        window = self.data[start : start + self.block_size + 1]
        return window[:-1], window[1:]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("input.txt"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/character-lm"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--max-batches", type=int, help="Limit batches per split for short runs")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument(
        "--position", choices=["sinusoidal", "learned", "rotary", "alibi"], default="rotary"
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv)
    if min(args.batch_size, args.block_size) <= 0 or (
        args.max_batches is not None and args.max_batches <= 0
    ):
        parser.error("batch-size, block-size and max-batches must be positive")
    if not args.data.is_file():
        parser.error(f"text file not found: {args.data}; supply --data with a local UTF-8 file")
    seed_everything(1337)
    text = args.data.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {char: i for i, char in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    split = int(len(data) * 0.9)
    datasets = [
        CharacterWindows(data[:split], args.block_size),
        CharacterWindows(data[split:], args.block_size),
    ]
    if any(len(dataset) == 0 for dataset in datasets):
        parser.error("both the training and validation splits need more than block-size characters")
    loaders = [
        DataLoader(
            dataset
            if args.max_batches is None
            else Subset(dataset, range(min(len(dataset), args.max_batches * args.batch_size))),
            batch_size=args.batch_size,
            shuffle=i == 0,
            generator=torch.Generator().manual_seed(1337 + i),
        )
        for i, dataset in enumerate(datasets)
    ]
    model = Transformer(
        TransformerConfig(
            decoder=StackConfig(
                d_model=args.d_model,
                n_heads=args.heads,
                n_layers=args.layers,
                block=BlockConfig(
                    normalization="rmsnorm",
                    feedforward="swiglu",
                ),
                final_norm="rmsnorm",
            ),
            tgt_vocab_size=len(chars),
            tgt_position=args.position,
            max_seq_len=args.block_size,
            head="projection",
            loss="cross_entropy",
            tie_weights=True,
            initializer="normal",
        )
    )
    trainer = Trainer(
        model,
        train_loader=loaders[0],
        val_loader=loaders[1],
        config=TrainerConfig(epochs=args.epochs, device=args.device, precision=args.precision),
        callbacks=[CheckpointCallback(args.output)],
    )
    if args.resume is not None:
        tokenizer_path = args.resume.parent / "tokenizer.json"
        if (
            not tokenizer_path.is_file()
            or json.loads(tokenizer_path.read_text(encoding="utf-8"))["characters"] != chars
        ):
            parser.error("resume requires the same character vocabulary as the saved tokenizer")
        trainer.load_checkpoint(args.resume)
        if args.epochs <= trainer.epoch:
            parser.error(f"--epochs must exceed the {trainer.epoch} completed epochs when resuming")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "tokenizer.json").write_text(
        json.dumps({"characters": chars}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    history = trainer.fit()
    model.save_pretrained(args.output / "model")
    history.save(args.output / "history.json")
    print(f"Saved model, tokenizer, history and resumable checkpoint to {args.output}")


if __name__ == "__main__":
    main()
