"""Padding-aware sequence classification with learned absolute positions."""

import torch
from kalif_transformers import ComponentSpec, StackConfig, Transformer, TransformerConfig


def main():
    model = Transformer(
        TransformerConfig(
            encoder=StackConfig(d_model=32, n_heads=4, n_layers=2),
            src_vocab_size=100,
            src_embedding=ComponentSpec("token", {"padding_idx": 0}),
            src_position="learned",
            max_seq_len=64,
            head="projection",
            num_classes=3,
            pooling="mean",
            loss="cross_entropy",
        )
    )
    tokens = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    output = model(tokens, padding_mask=tokens.ne(0), targets=torch.tensor([1, 2]))
    output.loss.backward()
    print("Logits:", output.logits.shape, "Loss:", output.loss.item())


if __name__ == "__main__":
    main()
