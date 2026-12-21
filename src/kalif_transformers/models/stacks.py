from torch import Tensor, nn
from ..config import BlockConfig, StackConfig
from ..interfaces import BlockCache, BlockOutput, KVCache, StackOutput
from ..registry import registry
from ..utils.masks import combine_masks
from .block import Block


class Stack(nn.Module):
    def __init__(
        self, config: StackConfig, *, causal: bool = False, context_dim: int | None = None
    ):
        super().__init__()
        config.validate()
        self.config = config
        self.causal = causal
        self.context_dim = context_dim
        common = dict(
            d_model=config.d_model,
            n_heads=config.n_heads,
            dropout=config.dropout,
            causal=causal,
            context_dim=context_dim,
        )
        modules = []
        for block in config.expanded_blocks():
            if isinstance(block, BlockConfig):
                module = (
                    Block(block, **common)
                    if block.block is None
                    else registry.build("block", block.block, clone=True, config=block, **common)
                )
            else:
                module = registry.build("block", block, clone=True, **common)
            modules.append(module)
        self.blocks = nn.ModuleList(modules)
        self.norm = (
            nn.Identity()
            if config.final_norm is None
            else registry.build("normalization", config.final_norm, d_model=config.d_model)
        )
        self.supports_cache = causal and all(
            getattr(b, "supports_cache", False) for b in self.blocks
        )

    def cache_length(self, past_key_values) -> int:
        if past_key_values is None:
            return 0
        if not self.supports_cache:
            raise ValueError("this stack does not support caching")
        if not isinstance(past_key_values, (tuple, list)) or len(past_key_values) != len(
            self.blocks
        ):
            raise ValueError("cache requires one self-attention entry per block")
        for cache in past_key_values:
            if (
                not isinstance(cache, BlockCache)
                or not isinstance(cache.self_attention, KVCache)
                or not isinstance(cache.self_attention.key, Tensor)
                or not isinstance(cache.self_attention.value, Tensor)
                or cache.self_attention.key.ndim != 4
                or cache.self_attention.value.ndim != 4
            ):
                raise ValueError(
                    "cache requires one self-attention KVCache with 4D tensors per block"
                )
        length = past_key_values[0].self_attention.key.shape[-2]
        if any(c.self_attention.key.shape[-2] != length for c in past_key_values):
            raise ValueError("cache lengths must match across blocks")
        return length

    def forward(
        self,
        x: Tensor,
        *,
        attention_mask: Tensor | None = None,
        padding_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        memory: Tensor | None = None,
        memory_mask: Tensor | None = None,
        memory_padding_mask: Tensor | None = None,
        past_key_values: tuple[BlockCache, ...] | None = None,
        use_cache: bool = False,
        return_hidden_states: bool = False,
        return_attentions: bool = False,
    ) -> StackOutput:
        if x.ndim != 3 or x.shape[-1] != self.config.d_model or x.shape[1] == 0 or x.shape[0] == 0:
            raise ValueError(f"expected nonempty [B,T,{self.config.d_model}] embedded input")
        if (use_cache or past_key_values is not None) and not self.supports_cache:
            raise ValueError("this stack does not support caching")
        past_len = self.cache_length(past_key_values)
        batch, length, _ = x.shape
        mask = combine_masks(
            attention_mask,
            padding_mask,
            batch=batch,
            query_len=length,
            key_len=past_len + length,
            device=x.device,
        )
        cross_mask = None
        if memory is not None:
            if memory.ndim != 3 or memory.shape[0] != batch or memory.shape[-1] != self.context_dim:
                raise ValueError("memory must be [B,S,context_dim]")
            cross_mask = combine_masks(
                memory_mask,
                memory_padding_mask,
                batch=batch,
                query_len=length,
                key_len=memory.shape[1],
                device=x.device,
            )
        elif self.context_dim is not None:
            raise ValueError("decoder requires encoder memory")
        elif memory_mask is not None or memory_padding_mask is not None:
            raise ValueError("memory masks require memory")
        states = [x] if return_hidden_states else None
        attentions = [] if return_attentions else None
        cross_attentions = [] if return_attentions and memory is not None else None
        caches = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            position_kwargs = (
                {"position_ids": position_ids}
                if getattr(block, "supports_position_ids", False)
                else {}
            )
            out = block(
                x,
                mask=mask,
                memory=memory,
                memory_mask=cross_mask,
                cache=None if past_key_values is None else past_key_values[i],
                use_cache=use_cache,
                return_attentions=return_attentions,
                **position_kwargs,
            )
            if not isinstance(out, BlockOutput) or out.hidden.shape != x.shape:
                raise ValueError(f"block {i} must return BlockOutput with unchanged hidden shape")
            x = out.hidden
            if states is not None:
                states.append(x)
            if attentions is not None:
                attentions.append(out.attentions)
            if cross_attentions is not None:
                cross_attentions.append(out.cross_attention)
            if caches is not None:
                if out.cache is None or out.cache.self_attention is None:
                    raise ValueError(f"block {i} did not return a self-attention cache")
                caches.append(out.cache)
        x = self.norm(x)
        if states is not None:
            states[-1] = x
        return StackOutput(
            x,
            None if states is None else tuple(states),
            None if attentions is None else tuple(attentions),
            None if cross_attentions is None else tuple(cross_attentions),
            None if caches is None else tuple(caches),
        )


class Encoder(Stack):
    def __init__(self, config: StackConfig | None = None, **kwargs):
        if config is not None and kwargs:
            raise ValueError("pass config or stack keyword arguments, not both")
        super().__init__(config or StackConfig(**kwargs))


class Decoder(Stack):
    def __init__(
        self, config: StackConfig | None = None, *, context_dim: int | None = None, **kwargs
    ):
        if config is not None and kwargs:
            raise ValueError("pass config or stack keyword arguments, not both")
        super().__init__(config or StackConfig(**kwargs), causal=True, context_dim=context_dim)
