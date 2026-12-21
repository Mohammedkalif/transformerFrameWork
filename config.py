"""Compatibility configuration for the original transformerBuilder API.

New applications should use kalif_transformers.TransformerConfig directly.
"""

from dataclasses import dataclass
from kalif_transformers import BlockConfig, ComponentSpec, StackConfig, TransformerConfig


@dataclass
class TransformerConfiguration:
    encoder: bool
    decoder: bool
    vocabSize: int
    dModel: int
    nHead: int
    nLayers: int
    maxLen: int
    encoderAttentionType: str | None = None
    decoderAttentionType: str | None = None
    peType: str | None = "learned"
    activeFunc: str = "GELU"
    layerNormType: str = "pre"
    bias: bool = True
    dropout: float = 0.1
    attentionBias: bool | None = None

    def __post_init__(self):
        for name in ("encoderAttentionType", "decoderAttentionType", "peType", "layerNormType"):
            value = getattr(self, name)
            if isinstance(value, str):
                setattr(self, name, value.lower())
        if self.encoderAttentionType not in (None, "self"):
            raise ValueError("encoderAttentionType must be 'self'")
        if self.decoderAttentionType not in (None, "casual", "causal"):
            raise ValueError(
                "decoderAttentionType must be 'causal' (legacy 'casual' is also accepted)"
            )
        self.to_config().validate()

    def block_config(self):
        relative = self.peType in ("rotary", "rope", "alibi")
        attention_bias = self.bias if self.attentionBias is None else self.attentionBias
        return BlockConfig(
            norm_style=self.layerNormType,
            attention=ComponentSpec(
                "multihead",
                {"bias": attention_bias, "position_encoding": self.peType if relative else None},
            ),
            cross_attention=ComponentSpec("multihead", {"bias": attention_bias}),
            normalization=ComponentSpec("layernorm", {"bias": self.bias}),
            feedforward=ComponentSpec(
                "mlp", {"activation": self.activeFunc.lower(), "bias": self.bias}
            ),
        )

    def to_config(self):
        def stack(*, final_norm=True):
            return StackConfig(
                d_model=self.dModel,
                n_heads=self.nHead,
                n_layers=self.nLayers,
                dropout=self.dropout,
                block=self.block_config(),
                final_norm=ComponentSpec("layernorm", {"bias": self.bias})
                if final_norm and self.layerNormType == "pre"
                else None,
            )

        position = None if self.peType in ("rotary", "rope", "alibi") else self.peType
        return TransformerConfig(
            encoder=stack(final_norm=not self.decoder) if self.encoder else None,
            decoder=stack() if self.decoder else None,
            src_vocab_size=self.vocabSize,
            tgt_vocab_size=self.vocabSize,
            src_position=position,
            tgt_position=position,
            max_seq_len=self.maxLen,
            head=ComponentSpec("projection", {"bias": False}),
            loss="cross_entropy",
            tie_weights=True,
            share_embeddings=self.encoder and self.decoder,
            initializer="normal",
        )
