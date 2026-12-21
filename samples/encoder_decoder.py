"""Teacher forcing and generation with different encoder/decoder dimensions."""

import torch
from kalif_transformers import (
    GenerationConfig,
    Generator,
    StackConfig,
    Transformer,
    TransformerConfig,
)


def main():
    model = Transformer(
        TransformerConfig(
            encoder=StackConfig(d_model=32, n_heads=4, n_layers=2),
            decoder=StackConfig(d_model=48, n_heads=4, n_layers=2),
            src_vocab_size=100,
            tgt_vocab_size=120,
            tgt_position="learned",
            max_seq_len=64,
            head="projection",
            loss="cross_entropy",
        )
    )
    source = torch.randint(0, 100, (2, 7))
    target = torch.randint(0, 120, (2, 6))
    output = model(source, decoder_inputs=target[:, :-1], targets=target[:, 1:])
    output.loss.backward()
    print("Logits:", output.logits.shape, "Loss:", output.loss.item())
    generated = Generator(model).generate(
        source, config=GenerationConfig(max_new_tokens=5, decoder_start_token_id=1)
    )
    print("Generated:", generated.shape)


if __name__ == "__main__":
    main()
