"""Compatibility facade for the original kalif constructor and tuple outputs."""

from dataclasses import asdict
from contextlib import nullcontext
import warnings
import torch
from torch import nn
from kalif_transformers import GenerationConfig, Transformer, sample_token
from config import TransformerConfiguration


def _original_weights(state, cfg):
    """Translate the original builder's parameter names, keeping strict loading."""
    names = {
        "decoderBlocks": "decoder.blocks",
        "encoderBlocks": "encoder.blocks",
        "ln1": "norm1",
        "ln2": "norm2",
        "lnCross": "norm_cross",
        "crossAttention": "cross_attention",
        "wq": "q_proj",
        "wk": "k_proj",
        "wv": "v_proj",
        "wo": "out_proj",
        "mlp": "feedforward",
        "inLayer": "net.0",
        "outLayer": "net.3",
        "lmHead": "head.proj",
        "finalLn": "decoder.norm" if cfg.decoder else "encoder.norm",
    }
    converted = {}
    for key, value in state.items():
        if key in ("tokEmb.weight", "posEnc.positionalEmbedding.weight"):
            suffix = "embedding.weight" if key == "tokEmb.weight" else "position.embedding.weight"
            if cfg.encoder:
                converted[f"src_{suffix}"] = value
            if cfg.decoder:
                converted[f"tgt_{suffix}"] = value
        elif key == "posEnc.pe" or (key.startswith("finalLn.") and cfg.layerNormType == "post"):
            # The fixed table is regenerated. The old post-norm path skipped finalLn.
            continue
        else:
            converted[".".join(names.get(part, part) for part in key.split("."))] = value
    return converted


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
        encoder_attention_type: str | None = None,
        decoder_attention_type: str | None = None,
        pe: str | None = "learned",
        activation: str = "GELU",
        layer_norm_type: str = "pre",
        bias: bool = True,
        dropout: float = 0.1,
        *,
        attention_bias: bool | None = None,
    ):
        super().__init__()
        warnings.warn(
            "transformerBuilder.kalif is deprecated; use kalif_transformers.Transformer",
            DeprecationWarning,
            stacklevel=2,
        )
        self.config = TransformerConfiguration(
            encoder,
            decoder,
            vocab_size,
            d_model,
            n_head,
            n_layer,
            max_len,
            encoder_attention_type,
            decoder_attention_type,
            pe,
            activation,
            layer_norm_type,
            bias,
            dropout,
            attention_bias,
        )
        self.model = Transformer(self.config.to_config())

    def forward(self, idx, enc_idx=None, targets=None):
        if self.config.encoder and self.config.decoder:
            if enc_idx is None:
                raise ValueError("enc_idx is required for encoder-decoder models")
            output = self.model(enc_idx, decoder_inputs=idx, targets=targets)
        else:
            if enc_idx is not None:
                raise ValueError("enc_idx requires an encoder-decoder model")
            output = self.model(idx, targets=targets)
        return output.logits, output.loss

    @torch.no_grad()
    def generate(
        self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None
    ):
        if not self.config.decoder or self.config.encoder:
            raise ValueError("legacy generate supports decoder-only models")
        config = GenerationConfig(
            max_new_tokens=max_new_tokens, strategy="sampling", temperature=temperature, top_k=top_k
        )
        config.validate()
        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                logits = self.model(idx[:, -self.config.maxLen :]).logits[:, -1]
                idx = torch.cat((idx, sample_token(logits, config)), dim=1)
            return idx
        finally:
            self.train(was_training)

    def save(self, path):
        torch.save(
            {
                "format_version": 2,
                "config": asdict(self.config),
                "model_state_dict": self.model.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path, device="cpu"):
        # Original files stored this local dataclass. Never enable unrestricted pickle.
        safe_globals = getattr(torch.serialization, "safe_globals", None)
        with safe_globals([TransformerConfiguration]) if safe_globals else nullcontext():
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint["model_state_dict"]
        if checkpoint.get("format_version") == 2:
            cfg = TransformerConfiguration(**checkpoint["config"])
        elif (
            "format_version" not in checkpoint
            and type(checkpoint["config"]) is TransformerConfiguration
        ):
            cfg = TransformerConfiguration(**asdict(checkpoint["config"]))
            # The original attention projections always included bias, even when
            # the MLP and normalization layers were configured without it.
            cfg.attentionBias = True
            state = _original_weights(state, cfg)
        else:
            raise ValueError("unsupported kalif checkpoint format")
        model = cls(
            cfg.encoder,
            cfg.decoder,
            cfg.vocabSize,
            cfg.dModel,
            cfg.nHead,
            cfg.nLayers,
            cfg.maxLen,
            cfg.encoderAttentionType,
            cfg.decoderAttentionType,
            cfg.peType,
            cfg.activeFunc,
            cfg.layerNormType,
            cfg.bias,
            cfg.dropout,
            attention_bias=cfg.attentionBias,
        )
        model.model.load_state_dict(state)
        return model.to(device).eval()
