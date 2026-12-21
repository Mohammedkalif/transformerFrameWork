from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal
from numbers import Integral


def positive_integer(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class ComponentSpec:
    name: str
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("component name must be a nonempty string")
        if not isinstance(self.kwargs, dict) or not all(isinstance(k, str) for k in self.kwargs):
            raise ValueError("component kwargs must be a dictionary with string keys")


@dataclass(frozen=True)
class Shared:
    module: Any


def _same_embedding(source, target) -> bool:
    def normalize(spec):
        if isinstance(spec, Shared):
            return spec.module
        return ComponentSpec(spec) if isinstance(spec, str) else spec

    source, target = normalize(source), normalize(target)
    if source is None or target is None:
        return False
    if source is target:
        return True
    if isinstance(source, ComponentSpec) and isinstance(target, ComponentSpec):
        try:
            return source == target
        except (RuntimeError, ValueError):
            # Tensor-valued options may not define scalar equality.
            return False
    return False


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
        positive_integer("d_model", d_model)
        positive_integer("n_heads", heads)
        if self.d_ff is not None:
            positive_integer("d_ff", self.d_ff)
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
        for name in ("d_model", "n_heads", "n_layers"):
            positive_integer(name, getattr(self, name))
        if not 0 <= self.dropout < 1:
            raise ValueError("stack dropout must be in [0, 1)")
        if not isinstance(self.block, BlockConfig):
            raise ValueError("block must be a BlockConfig; use blocks for custom modules")
        if self.blocks is not None and (
            not isinstance(self.blocks, (list, tuple)) or not self.blocks
        ):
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
        positive_integer("max_seq_len", self.max_seq_len)
        for name in ("src_vocab_size", "tgt_vocab_size", "num_classes", "output_dim"):
            value = getattr(self, name)
            if value is not None:
                positive_integer(name, value)
        for stack in (self.encoder, self.decoder):
            if stack is not None:
                if not isinstance(stack, StackConfig):
                    raise ValueError("encoder and decoder must be StackConfig instances")
                stack.validate()
        if self.share_embeddings and (self.encoder is None or self.decoder is None):
            raise ValueError("share_embeddings requires encoder and decoder")
        if self.share_embeddings and (
            self.encoder.d_model != self.decoder.d_model
            or self.src_vocab_size != self.tgt_vocab_size
        ):
            raise ValueError("shared embeddings require equal dimensions and vocabulary sizes")
        if self.share_embeddings and not _same_embedding(self.src_embedding, self.tgt_embedding):
            raise ValueError(
                "shared embeddings require matching nonempty src_embedding and tgt_embedding "
                "specs or the same injected module"
            )


def snapshot(value: Any) -> Any:
    """Copy configuration containers while retaining injected modules and callables."""
    if isinstance(value, (TransformerConfig, StackConfig, BlockConfig, ComponentSpec)):
        return replace(value, **{f.name: snapshot(getattr(value, f.name)) for f in fields(value)})
    if isinstance(value, dict):
        return {k: snapshot(v) for k, v in value.items()}
    if isinstance(value, list):
        return [snapshot(v) for v in value]
    if isinstance(value, tuple):
        return tuple(snapshot(v) for v in value)
    return value
