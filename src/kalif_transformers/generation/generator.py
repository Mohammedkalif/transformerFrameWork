from dataclasses import dataclass
from typing import Callable, Iterator
import math
import torch
from torch import Tensor
from ..utils.mode import temporary_eval


@dataclass
class GenerationConfig:
    max_new_tokens: int = 32
    strategy: str = "greedy"
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float = 1.0
    eos_token_id: int | None = None
    pad_token_id: int | None = None
    decoder_start_token_id: int | None = None
    use_cache: bool = True
    num_beams: int = 3
    length_penalty: float = 1.0

    def validate(self) -> None:
        if (
            not isinstance(self.max_new_tokens, int)
            or isinstance(self.max_new_tokens, bool)
            or self.max_new_tokens < 0
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
            or not 0 < self.top_p <= 1
        ):
            raise ValueError("invalid max_new_tokens, temperature or top_p")
        if self.strategy not in ("greedy", "sampling", "beam"):
            raise ValueError("strategy must be greedy, sampling or beam")
        if self.top_k is not None and (type(self.top_k) is not int or self.top_k <= 0):
            raise ValueError("top_k must be positive")
        if (
            type(self.num_beams) is not int
            or self.num_beams <= 0
            or not math.isfinite(self.length_penalty)
            or self.length_penalty < 0
        ):
            raise ValueError("invalid beam settings")
        for token in (self.eos_token_id, self.pad_token_id, self.decoder_start_token_id):
            if token is not None and (type(token) is not int or token < 0):
                raise ValueError("special token IDs must be nonnegative")


def _validate_logits(logits: Tensor) -> None:
    if (
        not isinstance(logits, Tensor)
        or logits.ndim != 2
        or logits.numel() == 0
        or not logits.is_floating_point()
    ):
        raise ValueError("generation logits must be nonempty floating [B,V]")
    if (
        torch.isnan(logits).any()
        or torch.isposinf(logits).any()
        or torch.isneginf(logits).all(-1).any()
    ):
        raise ValueError(
            "logits must exclude NaN and +inf and have at least one allowed token per row"
        )


def sample_token(logits: Tensor, config: GenerationConfig, generator=None) -> Tensor:
    config.validate()
    _validate_logits(logits)
    if config.strategy == "greedy":
        return logits.argmax(dim=-1, keepdim=True)
    if config.strategy != "sampling":
        raise ValueError("sample_token supports greedy or sampling")
    # Center before scaling to keep small temperatures from overflowing.
    logits = (logits - logits.amax(dim=-1, keepdim=True)).float() / config.temperature
    if config.top_k is not None and config.top_k < logits.shape[-1]:
        values, indices = logits.topk(config.top_k, dim=-1)
        logits = torch.full_like(logits, float("-inf")).scatter(-1, indices, values)
    if config.top_p < 1:
        sorted_logits, indices = logits.sort(descending=True, dim=-1)
        cumulative = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        remove = cumulative >= config.top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        logits = torch.full_like(logits, float("-inf")).scatter(
            -1, indices, sorted_logits.masked_fill(remove, float("-inf"))
        )
    return torch.multinomial(logits.softmax(dim=-1), 1, generator=generator)


class Generator:
    def __init__(self, model):
        if model.decoder is None or model.head is None:
            raise ValueError("generation needs a decoder and token-logit output head")
        self.model = model

    @staticmethod
    def _validate_special_tokens(config, vocab_size):
        for name in ("eos_token_id", "pad_token_id", "decoder_start_token_id"):
            token_id = getattr(config, name)
            if token_id is not None and token_id >= vocab_size:
                raise ValueError(f"{name} must be smaller than the output vocabulary size")

    def _prepare(self, input_ids, config, padding_mask, decoder_input_ids, decoder_padding_mask):
        if (
            input_ids.ndim != 2
            or input_ids.shape[0] == 0
            or input_ids.shape[1] == 0
            or input_ids.dtype not in (torch.int64, torch.int32)
        ):
            raise ValueError("input_ids must be nonempty integer [B,T]")
        device = next(self.model.parameters()).device
        vocab_size = getattr(self.model.tgt_embedding, "num_embeddings", None)
        if vocab_size is not None:
            self._validate_special_tokens(config, vocab_size)
        input_ids = input_ids.to(device)
        if padding_mask is not None:
            if padding_mask.shape != input_ids.shape or padding_mask.dtype != torch.bool:
                raise ValueError("padding_mask must be bool and match input_ids")
            padding_mask = padding_mask.to(device)
        if self.model.encoder is not None:
            source_positions = None
            if padding_mask is not None:
                if not padding_mask.any(dim=1).all():
                    raise ValueError("every encoder prompt needs at least one valid token")
                source_positions = (padding_mask.long().cumsum(dim=1) - 1).clamp_min(0)
            enc = self.model.encode(
                input_ids, padding_mask=padding_mask, position_ids=source_positions
            )
            if decoder_input_ids is None:
                if config.decoder_start_token_id is None:
                    raise ValueError(
                        "encoder-decoder generation requires decoder_start_token_id or decoder_input_ids"
                    )
                seq = torch.full(
                    (input_ids.shape[0], 1),
                    config.decoder_start_token_id,
                    dtype=input_ids.dtype,
                    device=device,
                )
            else:
                seq = decoder_input_ids.to(device)
            valid = (
                torch.ones_like(seq, dtype=torch.bool)
                if decoder_padding_mask is None
                else decoder_padding_mask.to(device)
            )
        else:
            if decoder_input_ids is not None or decoder_padding_mask is not None:
                raise ValueError("decoder-only generation uses input_ids and padding_mask")
            enc = None
            seq = input_ids
            valid = torch.ones_like(seq, dtype=torch.bool) if padding_mask is None else padding_mask
        if (
            seq.ndim != 2
            or seq.shape[0] != input_ids.shape[0]
            or seq.shape[1] == 0
            or seq.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("decoder prompt must be nonempty integer [B,T]")
        if valid.dtype != torch.bool or valid.shape != seq.shape or not valid.any(dim=1).all():
            raise ValueError("every decoder prompt needs at least one valid token")
        return seq, valid, enc, padding_mask

    def _next_logits(self, seq, valid, enc, source_mask, cache, use_cache):
        current = seq if cache is None else seq[:, -1:]
        pos = (valid.long().cumsum(dim=1) - 1).clamp_min(0)[:, -current.shape[1] :]
        if enc is None:
            out = self.model(
                current,
                padding_mask=valid,
                position_ids=pos,
                past_key_values=cache,
                use_cache=use_cache,
            )
        else:
            out = self.model(
                encoder_output=enc,
                padding_mask=source_mask,
                decoder_inputs=current,
                decoder_padding_mask=valid,
                decoder_position_ids=pos,
                past_key_values=cache,
                use_cache=use_cache,
            )
        if (
            not isinstance(out.logits, Tensor)
            or out.logits.ndim != 3
            or out.logits.shape[:2] != current.shape
        ):
            raise ValueError("generation head must return [B,T,V] logits")
        vocab_size = getattr(self.model.tgt_embedding, "num_embeddings", None)
        if vocab_size is not None and out.logits.shape[-1] > vocab_size:
            raise ValueError("generation head can produce token IDs outside the decoder vocabulary")
        if cache is None:
            last = (
                torch.arange(valid.shape[1], device=valid.device)[None]
                .expand_as(valid)
                .masked_fill(~valid, -1)
                .max(dim=1)
                .values
            )
            logits = out.logits[torch.arange(len(seq), device=seq.device), last]
        else:
            logits = out.logits[:, -1]
        return logits, out.past_key_values

    def _iterate(self, seq, valid, enc, source_mask, config, stopping_criteria, generator):
        cache = None
        use_cache = (
            config.use_cache
            and self.model.decoder.supports_cache
            and getattr(self.model.head, "supports_cache", False)
        )
        finished = torch.zeros(seq.shape[0], dtype=torch.bool, device=seq.device)
        filler = (
            config.pad_token_id
            if config.pad_token_id is not None
            else (config.eos_token_id if config.eos_token_id is not None else 0)
        )
        for _ in range(config.max_new_tokens):
            logits, cache = self._next_logits(seq, valid, enc, source_mask, cache, use_cache)
            self._validate_special_tokens(config, logits.shape[-1])
            token = sample_token(logits, config, generator)
            token = torch.where(finished[:, None], filler, token)
            valid = torch.cat((valid, ~finished[:, None]), dim=1)
            seq = torch.cat((seq, token), dim=1)
            if config.eos_token_id is not None:
                finished |= token[:, 0].eq(config.eos_token_id)
            yield token, seq
            if bool(finished.all()) or any(bool(fn(seq, logits)) for fn in stopping_criteria):
                break

    def stream(
        self,
        input_ids: Tensor,
        *,
        config: GenerationConfig | None = None,
        padding_mask=None,
        decoder_input_ids=None,
        decoder_padding_mask=None,
        stopping_criteria: list[Callable] | None = None,
        generator=None,
    ) -> Iterator[Tensor]:
        config = config or GenerationConfig()
        config.validate()
        if config.strategy == "beam":
            raise ValueError("beam search is not streamable")
        with temporary_eval(self.model):
            with torch.no_grad():
                seq, valid, enc, source_mask = self._prepare(
                    input_ids, config, padding_mask, decoder_input_ids, decoder_padding_mask
                )
            iterator = self._iterate(
                seq, valid, enc, source_mask, config, stopping_criteria or [], generator
            )
            while True:
                with torch.no_grad():
                    try:
                        token, _ = next(iterator)
                    except StopIteration:
                        break
                yield token

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        *,
        config: GenerationConfig | None = None,
        padding_mask=None,
        decoder_input_ids=None,
        decoder_padding_mask=None,
        stopping_criteria: list[Callable] | None = None,
        generator=None,
    ) -> Tensor:
        config = config or GenerationConfig()
        config.validate()
        with temporary_eval(self.model):
            if config.strategy == "beam":
                return self._beam(
                    input_ids,
                    config,
                    padding_mask,
                    decoder_input_ids,
                    decoder_padding_mask,
                    stopping_criteria or [],
                )
            seq, valid, enc, source_mask = self._prepare(
                input_ids, config, padding_mask, decoder_input_ids, decoder_padding_mask
            )
            for _, seq in self._iterate(
                seq, valid, enc, source_mask, config, stopping_criteria or [], generator
            ):
                pass
            return seq

    def _beam(
        self,
        input_ids,
        config,
        padding_mask,
        decoder_input_ids,
        decoder_padding_mask,
        stopping_criteria,
    ):
        from ..interfaces import StackOutput

        prompts, masks, encoder, source_masks = self._prepare(
            input_ids, config, padding_mask, decoder_input_ids, decoder_padding_mask
        )
        outputs = []
        for i in range(prompts.shape[0]):
            seq, valid = prompts[i : i + 1], masks[i : i + 1]
            enc = None if encoder is None else StackOutput(encoder.last_hidden_state[i : i + 1])
            source_mask = None if source_masks is None else source_masks[i : i + 1]
            prompt_len = seq.shape[1]
            beams = [(seq, valid, 0.0, False)]
            for _ in range(config.max_new_tokens):
                candidates = []
                for tokens, mask, score, done in beams:
                    if done:
                        candidates.append((tokens, mask, score, True))
                        continue
                    logits, _ = self._next_logits(tokens, mask, enc, source_mask, None, False)
                    _validate_logits(logits)
                    self._validate_special_tokens(config, logits.shape[-1])
                    values, indices = (
                        (logits - logits.amax(dim=-1, keepdim=True))
                        .float()
                        .log_softmax(dim=-1)
                        .topk(min(config.num_beams, logits.shape[-1]), dim=-1)
                    )
                    for val, index in zip(values[0], indices[0]):
                        if val == -torch.inf:
                            continue
                        new = torch.cat((tokens, index.reshape(1, 1)), dim=1)
                        new_mask = torch.cat(
                            (mask, torch.ones((1, 1), dtype=torch.bool, device=mask.device)), dim=1
                        )
                        stop = (
                            config.eos_token_id is not None and int(index) == config.eos_token_id
                        ) or any(bool(fn(new, logits)) for fn in stopping_criteria)
                        candidates.append((new, new_mask, score + float(val), stop))
                beams = sorted(
                    candidates,
                    key=lambda b: (
                        b[2] / max(1, b[0].shape[1] - prompt_len) ** config.length_penalty
                    ),
                    reverse=True,
                )[: config.num_beams]
                if all(b[3] for b in beams):
                    break
            outputs.append(beams[0][0][0])
        filler = (
            config.pad_token_id
            if config.pad_token_id is not None
            else (config.eos_token_id if config.eos_token_id is not None else 0)
        )
        return torch.nn.utils.rnn.pad_sequence(outputs, batch_first=True, padding_value=filler)
