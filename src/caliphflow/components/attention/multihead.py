"""Scaled dot-product attention with grouped K/V heads and relative positions."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from ...interfaces import Attention, AttentionOutput, KVCache
from ...registry import register_component
from ...utils.masks import causal_mask, normalize_mask
from ..positional_encoding.alibi import ALiBiPositionBias
from ..positional_encoding.common import resolve_positions
from ..positional_encoding.rotary import RotaryPositionEncoding


@register_component("attention", "multihead")
class MultiHeadAttention(Attention):
    supports_cache = True
    supports_position_ids = True

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        context_dim: int | None = None,
        bias: bool = True,
        n_kv_heads: int | None = None,
        position_encoding: str | None = None,
        rotary_base: float = 10000.0,
    ):
        super().__init__()
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads:
            raise ValueError("multihead attention requires positive d_model divisible by n_heads")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if context_dim is not None and context_dim <= 0:
            raise ValueError("context_dim must be positive")
        n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        if n_kv_heads <= 0 or n_heads % n_kv_heads:
            raise ValueError("n_kv_heads must be positive and divide n_heads")
        if position_encoding not in (None, "none", "rotary", "rope", "alibi"):
            raise ValueError("attention position_encoding must be None, rotary, rope or alibi")
        if context_dim is not None and position_encoding not in (None, "none"):
            raise ValueError("rotary and ALiBi positions are supported for self-attention only")
        self.d_model, self.n_heads, self.n_kv_heads = d_model, n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        source_dim = d_model if context_dim is None else context_dim
        self.k_proj = nn.Linear(source_dim, n_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(source_dim, n_kv_heads * self.head_dim, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        self.rotary = (
            RotaryPositionEncoding(self.head_dim, rotary_base)
            if position_encoding in ("rotary", "rope")
            else None
        )
        self.alibi = ALiBiPositionBias(n_heads) if position_encoding == "alibi" else None

    def _split(self, x: Tensor, heads: int) -> Tensor:
        return x.reshape(x.shape[0], x.shape[1], heads, self.head_dim).transpose(1, 2)

    def _validate_cache(self, cache: KVCache, q: Tensor) -> None:
        if not isinstance(cache, KVCache):
            raise ValueError("cache must be a KVCache")
        if (
            not isinstance(cache.key, Tensor)
            or not isinstance(cache.value, Tensor)
            or cache.key.ndim != 4
            or cache.key.shape != cache.value.shape
            or cache.key.shape[:2] != (q.shape[0], self.n_kv_heads)
            or cache.key.shape[-1] != self.head_dim
        ):
            raise ValueError("cache must contain matching [B,kv_heads,T,head_dim] keys and values")
        if any(t.device != q.device or t.dtype != q.dtype for t in (cache.key, cache.value)):
            raise ValueError("cache device and dtype must match projected queries")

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
        if x.ndim != 3 or x.shape[-1] != self.d_model or x.shape[1] == 0:
            raise ValueError(f"expected nonempty [B,T,{self.d_model}] queries")
        source = x if context is None else context
        if (
            source.ndim != 3
            or source.shape[0] != x.shape[0]
            or source.shape[1] == 0
            or source.shape[-1] != self.k_proj.in_features
        ):
            raise ValueError("context must be nonempty [B,S,context_dim]")
        if context is not None and (self.rotary is not None or self.alibi is not None):
            raise ValueError("rotary and ALiBi positions are supported for self-attention only")
        if context is not None and causal:
            raise ValueError("causal masking is only defined for self-attention")
        q = self._split(self.q_proj(x), self.n_heads)
        if cache is not None:
            self._validate_cache(cache, q)
        past_len = cache.key.shape[-2] if cache is not None and context is None else 0
        positions = None
        if self.rotary is not None or self.alibi is not None:
            positions = resolve_positions(
                *x.shape[:2], device=x.device, offset=past_len, position_ids=position_ids
            )
        key_positions = None
        if context is not None and cache is not None:
            k, v = cache.key, cache.value
            if k.shape[-2] != context.shape[1]:
                raise ValueError("cross-attention cache length must match encoder memory")
        else:
            k = self._split(self.k_proj(source), self.n_kv_heads)
            v = self._split(self.v_proj(source), self.n_kv_heads)
            if self.rotary is not None:
                q, k = self.rotary(q, positions), self.rotary(k, positions)
            if context is None:
                # RoPE has already rotated the cached keys. Only ALiBi needs
                # the preceding positions when computing a new score bias.
                if self.alibi is not None:
                    key_positions = positions
                if cache is not None:
                    if self.alibi is not None:
                        previous_positions = resolve_positions(
                            x.shape[0],
                            past_len,
                            device=x.device,
                            position_ids=cache.position_ids,
                        )
                        key_positions = torch.cat((previous_positions, positions), dim=1)
                    k = torch.cat((cache.key, k), dim=-2)
                    v = torch.cat((cache.value, v), dim=-2)
        output_cache = KVCache(k, v, key_positions) if use_cache else None
        # Keep caches compact and support backends without native GQA.
        repeats = self.n_heads // self.n_kv_heads
        if repeats != 1:
            k, v = k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)
        b, _, nq, _ = q.shape
        nk = k.shape[-2]
        if mask is not None:
            mask = normalize_mask(
                mask.to(q.device), batch=b, query_len=nq, key_len=nk, heads=self.n_heads
            )
            if mask.dtype != torch.bool:
                mask = mask.to(q.dtype)
        # SDPA's causal fast path is upper-left aligned. Cached chunks need
        # an explicit mask aligned with the end of the K/V sequence.
        fast_causal = (
            causal and cache is None and mask is None and self.alibi is None and not return_weights
        )
        if causal and not fast_causal and nq > 1:
            cm = causal_mask(nq, nk, offset=nk - nq, device=q.device)
            mask = (
                cm
                if mask is None
                else (
                    mask & cm if mask.dtype == torch.bool else mask.masked_fill(~cm, float("-inf"))
                )
            )
        if self.alibi is not None:
            bias = self.alibi(positions, key_positions).to(q.dtype)
            mask = (
                bias
                if mask is None
                else (
                    bias.masked_fill(~mask, float("-inf"))
                    if mask.dtype == torch.bool
                    else mask + bias
                )
            )
        p = self.dropout if self.training else 0.0
        weights = None
        if return_weights:
            with torch.autocast(device_type=q.device.type, enabled=False):
                q_math = q.float() if q.dtype in (torch.float16, torch.bfloat16) else q
                scores = q_math @ k.to(q_math.dtype).transpose(-2, -1) / self.head_dim**0.5
                if mask is not None:
                    scores = (
                        scores.masked_fill(~mask, float("-inf"))
                        if mask.dtype == torch.bool
                        else scores + mask
                    )
                valid = ~torch.isneginf(scores).all(dim=-1, keepdim=True)
                weights = (
                    scores.masked_fill(~valid, 0).softmax(dim=-1).masked_fill(~valid, 0).to(q.dtype)
                )
            y = F.dropout(weights, p=p, training=self.training) @ v
        else:
            valid_rows = None
            if mask is not None:
                valid_rows = (
                    mask.any(dim=-1, keepdim=True)
                    if mask.dtype == torch.bool
                    else ~torch.isneginf(mask).all(dim=-1, keepdim=True)
                )
                # Older SDPA backends produce NaNs for an entirely masked row.
                # Evaluate a harmless row and zero its output and gradients.
                mask = mask.masked_fill(~valid_rows, True if mask.dtype == torch.bool else 0)
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=p, is_causal=fast_causal
            )
            if valid_rows is not None:
                y = y.masked_fill(~valid_rows, 0)
        y = self.out_proj(y.transpose(1, 2).contiguous().reshape(b, nq, self.d_model))
        return AttentionOutput(y, weights, output_cache)


@register_component("attention", "grouped_query")
class GroupedQueryAttention(MultiHeadAttention):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int = 1, **kwargs):
        super().__init__(d_model, n_heads, n_kv_heads=n_kv_heads, **kwargs)


@register_component("attention", "multi_query")
class MultiQueryAttention(MultiHeadAttention):
    def __init__(self, d_model: int, n_heads: int, **kwargs):
        if kwargs.pop("n_kv_heads", 1) != 1:
            raise ValueError("multi-query attention requires n_kv_heads=1")
        super().__init__(d_model, n_heads, n_kv_heads=1, **kwargs)
