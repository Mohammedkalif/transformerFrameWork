"""A small causal language model with RoPE, grouped-query attention and SwiGLU."""

import torch
from kalif_transformers import (
    BlockConfig,
    ComponentSpec,
    GenerationConfig,
    Generator,
    StackConfig,
    Transformer,
    TransformerConfig,
)


def main():
    model = Transformer(
        TransformerConfig(
            decoder=StackConfig(
                d_model=64,
                n_heads=4,
                n_layers=2,
                dropout=0,
                block=BlockConfig(
                    normalization="rmsnorm",
                    feedforward="swiglu",
                    attention=ComponentSpec("grouped_query", {"n_kv_heads": 2}),
                ),
                final_norm="rmsnorm",
            ),
            tgt_vocab_size=100,
            tgt_position="rotary",
            head="projection",
            loss="cross_entropy",
            tie_weights=True,
            initializer="normal",
        )
    )
    tokens = torch.randint(0, 100, (2, 9))
    output = model(tokens[:, :-1], targets=tokens[:, 1:])
    output.loss.backward()
    print("Logits:", output.logits.shape, "Loss:", output.loss.item())
    print(
        "Generated:",
        Generator(model).generate(tokens[:, :3], config=GenerationConfig(max_new_tokens=5)).shape,
    )


if __name__ == "__main__":
    main()
