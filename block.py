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
        self.attention = attentionFactory.create(config.encoderAttentionType if self.blockType == "encoder" else config.decoderAttentionType , dModel = config.dModel , nHeads = config.nHead , dropout = config.dropout)
        if(self.hasCrossAttentoion):
            self.crossAttention = attentionFactory.create("cross" , dModel = config.dModel , nHeads = config.nHead , dropout = config.dropout)
            self.lnCross = LayerNormFactory.create(ndim = config.dModel , bias = config.bias)
        self.ln2 = LayerNormFactory.create(ndim = config.dModel , bias = config.bias)
        self.mlp = FeedForwardNNfactory.create(config.activeFunc , dModel = config.dModel , bias = config.bias , dropout = config.dropout)

    def forward(self , x , encOut = None , mask = None):
        if self.layerNormType == "pre":
            x = x+self.attention(self.ln1(x) , mask = mask)
            if self.hasCrossAttentoion:
                x = x + self.crossAttention(self.lnCross(x) , encOut , encOut)
            x = x+self.mlp(self.ln2(x))
        else:
            x = self.ln1(x + self.attention(x , mask = mask))
            if self.hasCrossAttentoion:
                x = self.lnCross(x+self.crossAttention(x , encOut , encOut))
            x = self.ln2(x + self.mlp(x))
        return x