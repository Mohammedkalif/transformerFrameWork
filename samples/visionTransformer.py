"""Image classification using the same Transformer and component registry."""

import torch
from kalif_transformers import ComponentSpec, StackConfig, Transformer, TransformerConfig


def main():
    model = Transformer(
        TransformerConfig(
            encoder=StackConfig(d_model=48, n_heads=4, n_layers=2),
            src_embedding=ComponentSpec("patch", {"patch_size": 4, "in_channels": 3}),
            src_position="learned",
            max_seq_len=64,
            head="projection",
            num_classes=10,
            pooling="mean",
            loss="cross_entropy",
        )
    )
    images = torch.randn(2, 3, 32, 32)
    output = model(images, targets=torch.tensor([1, 5]))
    output.loss.backward()
    print("Logits:", output.logits.shape, "Loss:", output.loss.item())


if __name__ == "__main__":
    main()
