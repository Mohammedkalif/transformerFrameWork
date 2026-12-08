from factory import (attentionFactory , LayerNormFactory , FeedForwardNNfactory)
from config import TransformerConfiguration
import torch.nn as nn
class Block(nn.Module):
    def __init__(self , config : TransformerConfiguration , blockType):
        super().__init__()
        self.blockType = blockType.lower()
        self.layerNormType = config.layerNormType.lower()
        self.hasCrossAttentoion = (self.blockType == "decoder" and config.encoder)
        self.ln1 = LayerNormFactory.create(ndim = config.dModel , bias = config.bias)
        self.attention = attentionFactory.create(config.encoderAttentionType if blockType == "encoder" else config.decoderAttentionType , dModel = config.dModel , nHeads = config.nHead , dropout = config.dropout)
        self.ln2 = LayerNormFactory.create(ndim = config.dModel , bias = config.bias)
        self.mlp = FeedForwardNNfactory.create(config.activeFunc , dModel = config.dModel , bias = config.bias , dropout = config.dropout)

    def forward(self , x , config : TransformerConfiguration):
        if config.layerNormType == "pre":
            x = x+self.attention(self.ln1(x))
            x = x+self.mlp(self.ln2(x))
        else:
            x = x + self.attention(x)
            x = self.ln1(x)
            x = x + self.mlp(x)
            x = self.ln2(x)

        return x