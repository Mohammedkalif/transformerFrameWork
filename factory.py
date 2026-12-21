"""Legacy factory names backed by the package's tested components."""

import torch
from torch import nn
from kalif_transformers import FeedForward, LayerNorm, MultiHeadAttention, registry


class _AttentionAdapter(nn.Module):
    def __init__(self, dModel, nHeads, dropout=0.0, bias=True, causal=False):
        super().__init__()
        self.attention = MultiHeadAttention(dModel, nHeads, dropout=dropout, bias=bias)
        self.causal = causal

    def forward(self, x, key=None, value=None, mask=None):
        if value is not None and key is None:
            raise ValueError("value requires key")
        if value is not None and value is not key and not torch.equal(value, key):
            raise ValueError("legacy adapter expects the same encoder memory for key and value")
        context = None if key is x else key
        if mask is not None and mask.dtype == torch.bool:
            mask = ~mask  # The original builder used True for blocked keys.
        return self.attention(x, context=context, mask=mask, causal=self.causal).hidden


class attentionFactory:
    @classmethod
    def create(cls, attentionType, **kwargs):
        kind = attentionType.lower()
        if kind not in cls.availableOptions():
            raise ValueError(f"unknown attention type: {attentionType}")
        return _AttentionAdapter(**kwargs, causal=kind in ("casual", "causal"))

    @classmethod
    def availableOptions(cls):
        return ["self", "cross", "causal", "casual"]


class positionalEncodingFactory:
    @classmethod
    def create(cls, peType, *, dModel, maxLen=2048, dropout=0.0):
        return nn.Sequential(
            registry.build("position", peType.lower(), d_model=dModel, max_seq_len=maxLen),
            nn.Dropout(dropout),
        )

    @classmethod
    def availableOptions(cls):
        return list(registry.names("position"))


class LayerNormFactory:
    @staticmethod
    def create(*, ndim, bias=True, eps=1e-5):
        return LayerNorm(ndim, eps=eps, bias=bias)


class FeedForwardNNfactory:
    @classmethod
    def create(cls, activeFunct="GELU", *, dModel, bias=True, dropout=0.0, dff=None):
        return FeedForward(
            dModel, dff or 4 * dModel, dropout=dropout, activation=activeFunct.lower(), bias=bias
        )

    @classmethod
    def availableOptions(cls):
        return ["RELU", "GELU", "SILU", "TANH"]
