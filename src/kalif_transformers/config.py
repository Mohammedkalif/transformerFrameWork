from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class ComponentSpec:
    name: str
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Shared:
    module: Any


@dataclass
class BlockConfig:
    n_heads: int | None = None
    d_ff: int | None = None
    dropout: float | None = None
    norm_style: Literal["pre", "post"] = "pre"
    attention: Any = "multihead"
    cross_attention: Any = "multihead"
    normalization: Any = "layernorm"
    feedforward: Any = "mlp"
    block: Any = None

    def validate(self, d_model: int, n_heads: int, dropout: float) -> None:
        if self.norm_style not in ("pre", "post"):
            raise ValueError("norm_style must be 'pre' or 'post'")
        heads = n_heads if self.n_heads is None else self.n_heads
        if heads <= 0 or d_model <= 0:
            raise ValueError("d_model and n_heads must be positive")
        if self.d_ff is not None and self.d_ff <= 0:
            raise ValueError("d_ff must be positive")
        p = dropout if self.dropout is None else self.dropout
        if not 0 <= p < 1:
            raise ValueError("dropout must be in [0, 1)")


@dataclass
class StackConfig:
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    block: BlockConfig = field(default_factory=BlockConfig)
    blocks: list[Any] | None = None
    final_norm: Any = "layernorm"

    def validate(self) -> None:
        if self.d_model <= 0 or self.n_heads <= 0 or self.n_layers <= 0:
            raise ValueError("stack dimensions and n_layers must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("stack dropout must be in [0, 1)")
        if self.blocks is not None and not self.blocks:
            raise ValueError("blocks cannot be empty")
        for block in self.expanded_blocks():
            if isinstance(block, BlockConfig):
                block.validate(self.d_model, self.n_heads, self.dropout)

    def expanded_blocks(self) -> list[Any]:
        return list(self.blocks) if self.blocks is not None else [self.block] * self.n_layers


@dataclass
class TransformerConfig:
    encoder: StackConfig | None = None
    decoder: StackConfig | None = None
    src_vocab_size: int | None = None
    tgt_vocab_size: int | None = None
    src_embedding: Any = "token"
    tgt_embedding: Any = "token"
    src_position: Any = "sinusoidal"
    tgt_position: Any = "sinusoidal"
    max_seq_len: int = 2048
    head: Any = None
    num_classes: int | None = None
    output_dim: int | None = None
    pooling: Any = "mean"
    loss: Any = None
    tie_weights: bool = False
    share_embeddings: bool = False
    initializer: Any = "default"

    def validate(self) -> None:
        if self.encoder is None and self.decoder is None:
            raise ValueError("at least one of encoder or decoder is required")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        for name in ("src_vocab_size", "tgt_vocab_size", "num_classes", "output_dim"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive")
        for stack in (self.encoder, self.decoder):
            if stack is not None:
                stack.validate()
        if self.share_embeddings and (self.encoder is None or self.decoder is None):
            raise ValueError("share_embeddings requires encoder and decoder")
        if self.share_embeddings and (self.encoder.d_model != self.decoder.d_model or self.src_vocab_size != self.tgt_vocab_size):
            raise ValueError("shared embeddings require equal dimensions and vocabulary sizes")
