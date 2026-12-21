"""Compatibility wrapper for the original Block(config, blockType) API."""

import torch
from torch import nn
from kalif_transformers import Block as TransformerBlock
from config import TransformerConfiguration


class Block(nn.Module):
    def __init__(self, config: TransformerConfiguration, blockType):
        super().__init__()
        kind = blockType.lower()
        if kind not in ("encoder", "decoder"):
            raise ValueError("blockType must be encoder or decoder")
        self.block = TransformerBlock(
            config.block_config(),
            d_model=config.dModel,
            n_heads=config.nHead,
            dropout=config.dropout,
            causal=kind == "decoder",
            context_dim=config.dModel if kind == "decoder" and config.encoder else None,
        )

    def forward(self, x, encOut=None, mask=None):
        if mask is not None and mask.dtype == torch.bool:
            mask = ~mask
        return self.block(x, memory=encOut, mask=mask).hidden
