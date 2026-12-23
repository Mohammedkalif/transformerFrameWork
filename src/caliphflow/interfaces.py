from abc import ABC, abstractmethod
from dataclasses import dataclass
from inspect import Parameter, signature
from torch import Tensor, nn


@dataclass
class KVCache:
    key: Tensor
    value: Tensor
    position_ids: Tensor | None = None


@dataclass
class AttentionOutput:
    hidden: Tensor
    weights: Tensor | None = None
    cache: KVCache | None = None


@dataclass
class BlockCache:
    self_attention: KVCache | None
    cross_attention: KVCache | None = None


@dataclass
class BlockOutput:
    hidden: Tensor
    attentions: Tensor | None = None
    cross_attention: Tensor | None = None
    cache: BlockCache | None = None


@dataclass
class StackOutput:
    last_hidden_state: Tensor
    hidden_states: tuple[Tensor, ...] | None = None
    attentions: tuple[Tensor | None, ...] | None = None
    cross_attentions: tuple[Tensor | None, ...] | None = None
    past_key_values: tuple[BlockCache, ...] | None = None


@dataclass
class ModelOutput:
    last_hidden_state: Tensor
    logits: Tensor
    loss: Tensor | None = None
    hidden_states: tuple[Tensor, ...] | None = None
    attentions: tuple[Tensor | None, ...] | None = None
    cross_attentions: tuple[Tensor | None, ...] | None = None
    encoder_output: StackOutput | None = None
    decoder_output: StackOutput | None = None
    past_key_values: tuple[BlockCache, ...] | None = None


def _position_keyword(forward) -> bool:
    params = signature(forward).parameters
    return any(p.kind == Parameter.VAR_KEYWORD for p in params.values()) or (
        "position_ids" in params
        and params["position_ids"].kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
    )


def accepts_position_ids(module: nn.Module) -> bool:
    """Validate explicit claims once, including for plain nn.Module components."""
    if not getattr(module, "supports_position_ids", False):
        return False
    if not _position_keyword(module.forward):
        raise ValueError(
            f"{type(module).__name__} declares supports_position_ids=True "
            "but forward must accept position_ids as a keyword"
        )
    return True


class _PositionAware(nn.Module, ABC):
    supports_cache = False
    supports_position_ids = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # A legacy override need not know about a newer base class's opt-in.
        if (
            cls.supports_position_ids
            and "forward" in vars(cls)
            and "supports_position_ids" not in vars(cls)
        ):
            cls.supports_position_ids = _position_keyword(cls.forward)


class Attention(_PositionAware):
    """Opt in to integer [B,Q] position_ids for the current self-attention queries."""

    @abstractmethod
    def forward(
        self,
        x: Tensor,
        *,
        context: Tensor | None = None,
        mask: Tensor | None = None,
        causal: bool = False,
        cache: KVCache | None = None,
        use_cache: bool = False,
        return_weights: bool = False,
        position_ids: Tensor | None = None,
    ) -> AttentionOutput:
        raise NotImplementedError


class TransformerBlock(_PositionAware):
    """Opt in to integer [B,Q] position_ids for the current chunk, excluding past keys."""

    @abstractmethod
    def forward(
        self,
        x: Tensor,
        *,
        mask: Tensor | None = None,
        memory: Tensor | None = None,
        memory_mask: Tensor | None = None,
        cache: BlockCache | None = None,
        use_cache: bool = False,
        return_attentions: bool = False,
        position_ids: Tensor | None = None,
    ) -> BlockOutput:
        raise NotImplementedError


class PositionEncoding(nn.Module, ABC):
    @abstractmethod
    def forward(self, x: Tensor, *, offset: int = 0, position_ids: Tensor | None = None) -> Tensor:
        raise NotImplementedError


class OutputHead(nn.Module, ABC):
    # Opt in only if the head can consume just the current decoder chunk.
    supports_cache = False

    @abstractmethod
    def forward(self, x: Tensor, *, padding_mask: Tensor | None = None) -> Tensor:
        raise NotImplementedError
