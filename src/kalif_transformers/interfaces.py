from abc import ABC , abstractmethod
from dataclasses import dataclass
import torch
from torch import Tensor , nn

@dataclass
class KVCache:
    key: Tensor
    value: Tensor

@dataclass
class AttentionOutput:
    hidden: Tensor
    weights: Tensor | None=None
    cache: KVCache | None=None

@dataclass
class BlockCache:
    self_attention: KVCache
    cross_attention: KVCache

@dataclass
class BlockOutput:
    hidden: Tensor
    attentions: Tensor | None=None
    cross_attention: Tensor | None=None
    cache: BlockCache | None=None

@dataclass
class StackOutput:
    last_hidden_state: Tensor
    hidden_states: tuple[Tensor , ...] | None=None
    attentions: tuple[Tensor , ...] | None=None
    cross_attentions : tuple[Tensor | None , ...] | None=None
    past_key_values: tuple[Tensor , ...] | None=None

@dataclass
class ModelOutput:
    last_hidden_state: Tensor
    logits: Tensor
    loss: Tensor | None=None
    hidden_states: tuple[Tensor , ...] | None=None
    attentions: tuple[Tensor , ...] | None=None
    cross_attentions: tuple[Tensor | None , ...] | None=None
    encoder_output: StackOutput | None=None
    decoder_output: StackOutput | None=None
    past_key_values: tuple[BlockCache , ...] | None=None

class Attention(nn.Module):
    supports_cache = False

    @abstractmethod
    def forward(self , x:Tensor , * , context: Tensor | None=None, 
                mask: Tensor | None=None , causal: bool = False , 
                cache: KVCache | None=None , use_cache: bool=False , 
                return_weights: bool = False) -> AttentionOutput:
        raise NotImplementedError

class TransformerBlock(nn.Module , ABC):
    supports_cache = False

    @abstractmethod
    def forward(self , x: Tensor , * , mask: Tensor | None = None,
                memory: Tensor | None=None , memory_mask: Tensor | None=None,
                cache: BlockCache | None=None , use_cache: bool = False , return_attentions: bool = False) -> BlockOutput:
        raise NotImplementedError

class PositionEncoding(nn.Module, ABC):
    @abstractmethod
    def forward(self, x: Tensor, *, offset: int = 0, position_ids: Tensor | None = None) -> Tensor:
        raise NotImplementedError


class OutputHead(nn.Module, ABC):
    @abstractmethod
    def forward(self, x: Tensor, *, padding_mask: Tensor | None = None) -> Tensor:
        raise NotImplementedError
