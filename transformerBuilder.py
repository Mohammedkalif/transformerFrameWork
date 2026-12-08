import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import TransformerConfiguration
from block import Block
from factory import positionalEncodingFactory, LayerNormFactory

class kalif(nn.Module):
    def __init__(
        self,
        encoder: bool,
        decoder: bool,
        vocab_size: int,
        d_model: int,
        n_head: int,
        n_layer: int,
        max_len: int,
        encoder_attention_type: str = None,
        decoder_attention_type: str = None,
        pe: str = "learned",
        activation: str = "GELU",
        layer_norm_type: str = "pre",
        bias: bool = True,
        dropout: float = 0.1
    ):
        super().__init__()
        self.config = TransformerConfiguration(
            encoder=encoder,
            decoder=decoder,
            vocabSize=vocab_size,
            dModel=d_model,
            nHead=n_head,
            nLayers=n_layer,
            maxLen=max_len,
            encoderAttentionType=encoder_attention_type,
            decoderAttentionType=decoder_attention_type,
            peType=pe,
            activeFunc=activation,
            layerNormType=layer_norm_type,
            bias=bias,
            dropout=dropout
        )

        # 1. Token Embeddings & Positional Encoding
        self.tokEmb = nn.Embedding(self.config.vocabSize, self.config.dModel)
        self.posEnc = positionalEncodingFactory.create(
            self.config.peType,
            dModel=self.config.dModel,
            maxLen=self.config.maxLen,
            dropout=self.config.dropout
        )

        # 2. Encoder & Decoder Stacks
        if self.config.encoder:
            self.encoderBlocks = nn.ModuleList(
                [Block(self.config, "encoder") for _ in range(self.config.nLayers)]
            )
        if self.config.decoder:
            self.decoderBlocks = nn.ModuleList(
                [Block(self.config, "decoder") for _ in range(self.config.nLayers)]
            )

        # 3. Final LayerNorm & Language Model Head
        self.finalLn = LayerNormFactory.create(ndim=self.config.dModel, bias=self.config.bias)
        self.lmHead = nn.Linear(self.config.dModel, self.config.vocabSize, bias=False)

        # Weight tying
        self.tokEmb.weight = self.lmHead.weight

        # 4. Apply GPT-2 / nanoGPT weight initialization
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            # Scale residual output projections by 1 / sqrt(2 * nLayers)
            if pn.endswith("wo.weight") or pn.endswith("outLayer.weight") or pn.endswith("out_layer.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * self.config.nLayers))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, enc_idx=None, targets=None):
        if self.config.encoder and self.config.decoder:
            assert enc_idx is not None, "enc_idx is required when both encoder and decoder are True"
            enc_out = self.posEnc(self.tokEmb(enc_idx))
            for block in self.encoderBlocks:
                enc_out = block(enc_out)

            x = self.posEnc(self.tokEmb(idx))
            for block in self.decoderBlocks:
                x = block(x, encOut=enc_out)

        elif self.config.decoder:
            x = self.posEnc(self.tokEmb(idx))
            for block in self.decoderBlocks:
                x = block(x)

        else:
            x = self.posEnc(self.tokEmb(idx))
            for block in self.encoderBlocks:
                x = block(x)

        if self.config.layerNormType.lower() == "pre":
            x = self.finalLn(x)

        logits = self.lmHead(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int = None):
        """
        Autoregressive text generation for Decoder-only models (e.g., nanoGPT).
        idx: LongTensor of shape (batch_size, seq_len)
        """
        assert self.config.decoder and not self.config.encoder, (
            "generate() currently supports Decoder-only models"
        )
        was_training = self.training
        self.eval()

        for _ in range(max_new_tokens):
            # Crop context window if sequence exceeds maxLen
            idx_cond = idx if idx.size(1) <= self.config.maxLen else idx[:, -self.config.maxLen:]

            # Forward pass & extract logits for the final token position
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            # Optional top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_idx), dim=1)

        if was_training:
            self.train()
        return idx

    def save(self, path: str):
        torch.save({
            "config": self.config,
            "model_state_dict": self.state_dict()
        }, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu"):
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        cfg = checkpoint["config"]
        model = cls(
            encoder=cfg.encoder,
            decoder=cfg.decoder,
            vocab_size=cfg.vocabSize,
            d_model=cfg.dModel,
            n_head=cfg.nHead,
            n_layer=cfg.nLayers,
            max_len=cfg.maxLen,
            encoder_attention_type=cfg.encoderAttentionType,
            decoder_attention_type=cfg.decoderAttentionType,
            pe=cfg.peType,
            activation=cfg.activeFunc,
            layer_norm_type=cfg.layerNormType,
            bias=cfg.bias,
            dropout=cfg.dropout
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        return model.to(device)
