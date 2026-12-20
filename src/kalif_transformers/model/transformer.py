from typing import Any
import torch
from torch import Tensor, nn
from ..config import TransformerConfig, ComponentSpec
from ..interfaces import ModelOutput, StackOutput
from ..registry import registry
from .stacks import Encoder, Decoder


class Transformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.encoder = None if config.encoder is None else Encoder(config.encoder)
        self.decoder = None if config.decoder is None else Decoder(config.decoder, context_dim=None if config.encoder is None else config.encoder.d_model)
        self.src_embedding, self.src_position = self._input_modules(config.encoder, config.src_embedding, config.src_position, config.src_vocab_size)
        if config.share_embeddings:
            self.tgt_embedding = self.src_embedding
            _, self.tgt_position = self._input_modules(config.decoder, None, config.tgt_position, config.tgt_vocab_size)
        else:
            self.tgt_embedding, self.tgt_position = self._input_modules(config.decoder, config.tgt_embedding, config.tgt_position, config.tgt_vocab_size)
        stack = config.decoder or config.encoder
        vocab = config.tgt_vocab_size if self.decoder is not None else config.src_vocab_size
        self.head = None if config.head is None else registry.build("head", config.head, d_model=stack.d_model,
                        vocab_size=vocab, output_dim=config.output_dim, num_classes=config.num_classes,
                        pooling=config.pooling if config.num_classes is not None else None)
        self.loss_fn = (None if config.loss is None else config.loss if callable(config.loss) and not isinstance(config.loss, type) else registry.build("loss", config.loss))
        if config.tie_weights:
            embedding = self.tgt_embedding if self.decoder is not None else self.src_embedding
            if not hasattr(embedding, "weight") or not callable(getattr(self.head, "tie_weight", None)):
                raise ValueError("weight tying requires an embedding weight and a head with tie_weight()")
            self.head.tie_weight(embedding.weight)
        self.initialize(config.initializer)

    def _input_modules(self, stack, embedding, position, vocab):
        if stack is None:
            return None, None
        emb = None if embedding is None else registry.build("embedding", embedding, d_model=stack.d_model, vocab_size=vocab)
        pos = None if position is None else registry.build("position", position, d_model=stack.d_model, max_seq_len=self.config.max_seq_len)
        return emb, pos

    def initialize(self, policy: Any = "default") -> None:
        if policy in (None, "default"):
            return
        if isinstance(policy, ComponentSpec):
            from functools import partial
            policy = partial(registry.get("initializer", policy.name), **policy.kwargs)
        elif isinstance(policy, str) and policy not in ("xavier", "normal"):
            policy = registry.get("initializer", policy)
        if policy not in ("xavier", "normal") and not callable(policy):
            raise ValueError("initializer must be default, xavier, normal or callable(parameter)")
        with torch.no_grad():
            for param in self.parameters():
                if callable(policy):
                    policy(param)
                elif param.ndim >= 2:
                    nn.init.xavier_uniform_(param) if policy == "xavier" else nn.init.normal_(param, std=0.02)
            for module in self.modules():
                if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                    module.weight[module.padding_idx].zero_()

    def _embed(self, inputs, inputs_embeds, embedding, position, *, offset=0, position_ids=None):
        if (inputs is None) == (inputs_embeds is None):
            raise ValueError("provide exactly one of inputs or inputs_embeds")
        x = inputs_embeds if inputs_embeds is not None else (inputs if embedding is None else embedding(inputs))
        if x.ndim != 3 or not x.is_floating_point():
            raise ValueError("embedding must produce a floating [B,T,D] tensor")
        return x if position is None else position(x, offset=offset, position_ids=position_ids)

    def encode(self, inputs: Tensor | None = None, *, inputs_embeds: Tensor | None = None,
               attention_mask: Tensor | None = None, padding_mask: Tensor | None = None,
               position_ids: Tensor | None = None, return_hidden_states: bool = False,
               return_attentions: bool = False) -> StackOutput:
        if self.encoder is None:
            raise ValueError("model has no encoder")
        x = self._embed(inputs, inputs_embeds, self.src_embedding, self.src_position, position_ids=position_ids)
        return self.encoder(x, attention_mask=attention_mask, padding_mask=padding_mask,
                            return_hidden_states=return_hidden_states, return_attentions=return_attentions)

    def decode(self, inputs: Tensor | None = None, *, inputs_embeds: Tensor | None = None,
               attention_mask: Tensor | None = None, padding_mask: Tensor | None = None,
               position_ids: Tensor | None = None, memory: Tensor | None = None,
               memory_mask: Tensor | None = None, memory_padding_mask: Tensor | None = None,
               past_key_values=None, use_cache: bool = False, return_hidden_states: bool = False,
               return_attentions: bool = False) -> StackOutput:
        if self.decoder is None:
            raise ValueError("model has no decoder")
        if past_key_values is not None and (not past_key_values or past_key_values[0].self_attention is None):
            raise ValueError("past_key_values must contain self-attention cache entries")
        offset = 0 if past_key_values is None else past_key_values[0].self_attention.key.shape[-2]
        x = self._embed(inputs, inputs_embeds, self.tgt_embedding, self.tgt_position, offset=offset, position_ids=position_ids)
        return self.decoder(x, attention_mask=attention_mask, padding_mask=padding_mask, memory=memory,
                            memory_mask=memory_mask, memory_padding_mask=memory_padding_mask, past_key_values=past_key_values,
                            use_cache=use_cache, return_hidden_states=return_hidden_states, return_attentions=return_attentions)

    def forward(self, inputs: Tensor | None = None, *, inputs_embeds: Tensor | None = None,
                decoder_inputs: Tensor | None = None, decoder_inputs_embeds: Tensor | None = None,
                attention_mask: Tensor | None = None, padding_mask: Tensor | None = None,
                decoder_attention_mask: Tensor | None = None, decoder_padding_mask: Tensor | None = None,
                cross_attention_mask: Tensor | None = None, position_ids: Tensor | None = None,
                decoder_position_ids: Tensor | None = None, encoder_output: StackOutput | None = None,
                targets: Tensor | None = None, past_key_values=None, use_cache: bool = False,
                return_hidden_states: bool = False, return_attentions: bool = False) -> ModelOutput:
        flags = dict(return_hidden_states=return_hidden_states, return_attentions=return_attentions)
        enc = encoder_output
        if enc is not None and (inputs is not None or inputs_embeds is not None):
            raise ValueError("provide encoder_output or encoder inputs, not both")
        if self.encoder is not None and enc is None:
            enc = self.encode(inputs, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                              padding_mask=padding_mask, position_ids=position_ids, **flags)
        if self.decoder is None:
            if any(v is not None for v in (decoder_inputs, decoder_inputs_embeds, decoder_attention_mask, decoder_padding_mask, decoder_position_ids, cross_attention_mask, past_key_values)) or use_cache:
                raise ValueError("decoder options require a decoder")
            out, active_padding = enc, padding_mask
        else:
            if self.encoder is None:
                if any(v is not None for v in (decoder_inputs, decoder_inputs_embeds, encoder_output, cross_attention_mask, decoder_attention_mask, decoder_padding_mask, decoder_position_ids)):
                    raise ValueError("decoder-only model uses inputs, not decoder_inputs or encoder memory")
                out = self.decode(inputs, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                                  padding_mask=padding_mask, position_ids=position_ids, past_key_values=past_key_values, use_cache=use_cache, **flags)
                active_padding = padding_mask
            else:
                out = self.decode(decoder_inputs, inputs_embeds=decoder_inputs_embeds, attention_mask=decoder_attention_mask,
                                  padding_mask=decoder_padding_mask, position_ids=decoder_position_ids,
                                  memory=enc.last_hidden_state, memory_mask=cross_attention_mask, memory_padding_mask=padding_mask,
                                  past_key_values=past_key_values, use_cache=use_cache, **flags)
                active_padding = decoder_padding_mask
        h = out.last_hidden_state
        head_mask = None if active_padding is None else active_padding[:, -h.shape[1]:].to(h.device)
        logits = h if self.head is None else self.head(h, padding_mask=head_mask)
        if targets is not None and self.loss_fn is None:
            raise ValueError("targets require a configured loss or an external loss function")
        loss = None if targets is None else self.loss_fn(logits, targets)
        return ModelOutput(h, logits, loss, out.hidden_states, out.attentions, out.cross_attentions, enc, out.past_key_values)

    def get_config(self) -> TransformerConfig:
        return self.config

    def count_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if not trainable_only or p.requires_grad)

    def get_layer(self, name: str) -> nn.Module:
        return self.get_submodule(name)

    def freeze(self, name: str = "") -> None:
        self.get_submodule(name).requires_grad_(False)

    def unfreeze(self, name: str = "") -> None:
        self.get_submodule(name).requires_grad_(True)

    def estimate_memory(self) -> int:
        return sum(p.numel()*p.element_size() for p in self.parameters()) + sum(b.numel()*b.element_size() for b in self.buffers())

    def summary(self, *, print_output: bool = True) -> dict:
        seen = set()
        parts = {}
        for name, module in self.named_children():
            count = 0
            for p in module.parameters():
                if id(p) not in seen:
                    count += p.numel()
                    seen.add(id(p))
            parts[name] = count
        result = dict(architecture="encoder-decoder" if self.encoder is not None and self.decoder is not None else ("encoder-only" if self.encoder is not None else "decoder-only"),
                      parameters=self.count_parameters(), trainable=self.count_parameters(True), parameter_buffer_bytes=self.estimate_memory(), modules=parts)
        if print_output:
            print(f"Transformer ({result['architecture']}) | parameters={result['parameters']:,} | trainable={result['trainable']:,} | parameter+buffer MiB={result['parameter_buffer_bytes']/2**20:.2f}")
            for name, count in parts.items():
                print(f"  {name:20s} {count:>12,}")
        return result

    def validate(self) -> None:
        self.config.validate()

    def save_pretrained(self, path) -> None:
        from ..serialization.io import save_pretrained
        save_pretrained(self, path)

    @classmethod
    def from_pretrained(cls, path, *, config=None, map_location="cpu", strict=True):
        from ..serialization.io import load_pretrained
        return load_pretrained(path, model_class=cls, config=config, map_location=map_location, strict=strict)
