from dataclasses import dataclass
from typing import Optional

@dataclass
class TransformerConfiguration:
    encoder: bool   # True or False to tell whether encoder exists
    decoder: bool   # True or False to tell whether decoder exists
    vocabSize: int
    dModel: int
    nHead: int
    nLayers: int    # Number of encoder / decoder layers
    maxLen: int

    # Attention types (auto-assigned in __post_init__ if left as None)
    encoderAttentionType: Optional[str] = None
    decoderAttentionType: Optional[str] = None

    # Default, overridden if needed
    peType: str = "learned"
    activeFunc: str = "GELU"
    layerNormType: str = "pre"
    normFirst: bool = True
    bias: bool = True
    dropout: float = 0.1

    def __post_init__(self):
        assert self.encoder or self.decoder, "At least one of encoder or decoder must be True"
        assert self.dModel % self.nHead == 0, "dModel must be divisible by nHead"
        assert self.dModel % 2 == 0, "dModel must be even"
        assert self.layerNormType == "pre" or self.layerNormType == "post" , (f"Unknown layernorm type {self.layerNormType}")

        # Encoder validation
        if self.encoder:
            if self.encoderAttentionType is None:
                self.encoderAttentionType = "self"
            assert self.encoderAttentionType.lower() == "self", (
                f"Invalid encoderAttentionType '{self.encoderAttentionType}'. Encoder must use 'self'."
            )
        else:
            assert self.encoderAttentionType is None, "encoderAttentionType set, but encoder=False"

        # Decoder validation
        if self.decoder:
            if self.decoderAttentionType is None:
                self.decoderAttentionType = "casual"
            assert self.decoderAttentionType.lower() in ("casual", "self"), (
                f"Invalid decoderAttentionType '{self.decoderAttentionType}'. Choose 'casual' or 'self'."
            )
        else:
            assert self.decoderAttentionType is None, "decoderAttentionType set, but decoder=False"
