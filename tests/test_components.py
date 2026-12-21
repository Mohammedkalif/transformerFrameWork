import math

import pytest
import torch
from torch import nn

from kalif_transformers import (
    ALiBiPositionBias,
    BlockConfig,
    ComponentSpec,
    CrossEntropy,
    GEGLU,
    GenerationConfig,
    Generator,
    GroupedQueryAttention,
    LearnedPositionEncoding,
    MultiHeadAttention,
    MultiQueryAttention,
    PatchEmbedding,
    RMSNorm,
    RotaryPositionEncoding,
    SinusoidalPositionEncoding,
    StackConfig,
    SwiGLU,
    Transformer,
    TransformerConfig,
    pool_sequence,
    registry,
)


def language_model(position, attention="multihead", **kwargs):
    return Transformer(
        TransformerConfig(
            decoder=StackConfig(
                d_model=24,
                n_heads=3,
                n_layers=2,
                dropout=0,
                block=BlockConfig(attention=ComponentSpec(attention, kwargs)),
            ),
            tgt_vocab_size=17,
            tgt_position=position,
            max_seq_len=32,
            head="projection",
            loss="cross_entropy",
        )
    ).eval()


@pytest.mark.parametrize("position", ["rotary", "rope", "alibi"])
def test_stack_position_matches_explicit_attention_configuration(position):
    torch.manual_seed(2)
    convenient = language_model(position, "grouped_query", n_kv_heads=1)
    manual = language_model(None, "grouped_query", n_kv_heads=1, position_encoding=position)
    manual.load_state_dict(convenient.state_dict())
    tokens = torch.randint(0, 17, (2, 7))
    torch.testing.assert_close(convenient(tokens).logits, manual(tokens).logits)
    assert convenient.config.decoder.block.attention.kwargs == {"n_kv_heads": 1}


def test_encoder_decoder_positions_and_left_padded_generation():
    shared_stack = StackConfig(
        d_model=16, n_heads=4, blocks=[BlockConfig(), BlockConfig(n_heads=2)]
    )
    model = Transformer(
        TransformerConfig(
            encoder=shared_stack,
            decoder=shared_stack,
            src_vocab_size=13,
            tgt_vocab_size=13,
            share_embeddings=True,
            tie_weights=True,
            src_position="alibi",
            tgt_position="rope",
            head="projection",
            initializer="normal",
        )
    )
    assert model.encoder.blocks[1].attention.alibi is not None
    assert model.decoder.blocks[0].attention.rotary is not None
    assert model.decoder.blocks[0].cross_attention.rotary is None
    assert model.head.weight is model.src_embedding.weight is model.tgt_embedding.weight
    generate = Generator(model).generate
    settings = GenerationConfig(max_new_tokens=3, decoder_start_token_id=1)
    padded = torch.tensor([[0, 0, 1, 2], [1, 2, 3, 4]])
    result = generate(padded, padding_mask=padded.ne(0), config=settings)
    assert torch.equal(result[:1], generate(padded[:1, 2:], config=settings))


@pytest.mark.parametrize("position", [None, "sinusoidal", "learned", "rotary", "alibi"])
@pytest.mark.parametrize("attention", ["multihead", "grouped_query", "multi_query"])
def test_position_cache_padding_and_serialization(position, attention, tmp_path):
    torch.manual_seed(7)
    model = language_model(position, attention)
    tokens = torch.randint(0, 17, (2, 6))
    valid = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 0, 1, 1, 1]], dtype=torch.bool)
    ids = (valid.long().cumsum(-1) - 1).clamp_min(0)
    full = model(tokens, padding_mask=valid, position_ids=ids, return_attentions=True)
    first = model(tokens[:, :4], padding_mask=valid[:, :4], position_ids=ids[:, :4], use_cache=True)
    tail = model(
        tokens[:, 4:],
        padding_mask=valid,
        position_ids=ids[:, 4:],
        past_key_values=first.past_key_values,
        use_cache=True,
    )
    torch.testing.assert_close(tail.logits, full.logits[:, 4:], atol=1e-6, rtol=1e-5)
    assert tail.decoder_output.past_key_values is tail.past_key_values
    assert tail.encoder_output is None
    assert tail.past_key_values[0].self_attention.key.shape[1] == (
        3 if attention == "multihead" else 1
    )
    generator = Generator(model)
    cached = generator.generate(
        tokens, padding_mask=valid, config=GenerationConfig(max_new_tokens=3)
    )
    uncached = generator.generate(
        tokens, padding_mask=valid, config=GenerationConfig(max_new_tokens=3, use_cache=False)
    )
    assert torch.equal(cached, uncached)
    # Padded batch generation agrees with individually unpadded prompts.
    for i in range(2):
        individual = generator.generate(
            tokens[i : i + 1, valid[i]], config=GenerationConfig(max_new_tokens=3)
        )
        assert torch.equal(cached[i, -3:], individual[0, -3:])
    model.save_pretrained(tmp_path)
    restored = Transformer.from_pretrained(tmp_path)
    torch.testing.assert_close(restored(tokens).logits, model(tokens).logits)


@pytest.mark.parametrize("cls", [SinusoidalPositionEncoding, LearnedPositionEncoding])
def test_absolute_positions_offsets_and_bounds(cls):
    encoding = cls(7, max_seq_len=12)
    x = torch.zeros(2, 5, 7)
    ids = torch.arange(3, 8).expand(2, -1)
    torch.testing.assert_close(encoding(x, offset=3), encoding(x, position_ids=ids))
    if cls is LearnedPositionEncoding:
        encoding(x).sum().backward()
        assert encoding.embedding.weight.grad[:5].abs().sum() > 0
    with pytest.raises(ValueError, match="max_seq_len"):
        encoding(x, offset=8)
    with pytest.raises(ValueError, match="position_ids"):
        encoding(x, position_ids=ids.float())
    with pytest.raises(ValueError, match="floating"):
        encoding(torch.zeros(2, 5, 8))


def test_rotary_known_rotation_and_relative_invariance():
    rotary = RotaryPositionEncoding(2)
    x = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    ids = torch.tensor([[0, 1]])
    expected = torch.tensor([[[[1.0, 0.0], [-math.sin(1), math.cos(1)]]]])
    torch.testing.assert_close(rotary(x, ids), expected)
    q, k = torch.randn(2, 3, 4, 2), torch.randn(2, 3, 4, 2)
    pos = torch.arange(4).expand(2, -1)
    score = rotary(q, pos) @ rotary(k, pos).transpose(-2, -1)
    shifted = rotary(q, pos + 7) @ rotary(k, pos + 7).transpose(-2, -1)
    torch.testing.assert_close(score, shifted)
    torch.testing.assert_close(rotary(q, pos).square().sum(-1), q.square().sum(-1))


def test_alibi_known_slopes_and_distances():
    bias = ALiBiPositionBias(3)
    torch.testing.assert_close(bias.slopes, torch.tensor([1 / 16, 1 / 256, 1 / 4]))
    out = bias(torch.tensor([[2]]), torch.tensor([[0, 1, 2]]))
    torch.testing.assert_close(out[0, :, 0], -bias.slopes[:, None] * torch.tensor([2, 1, 0]))


@pytest.mark.parametrize("position", [None, "rotary", "alibi"])
def test_attention_paths_and_fully_masked_gradients(position):
    attention = MultiHeadAttention(24, 3, position_encoding=position).eval()
    x = torch.randn(2, 4, 24, requires_grad=True)
    mask = torch.ones(2, 4, 4, dtype=torch.bool)
    mask[:, 0] = False
    actual = attention(x, mask=mask, causal=True, return_weights=True)
    fused = attention(x, mask=mask, causal=True)
    torch.testing.assert_close(actual.hidden, fused.hidden, atol=1e-6, rtol=1e-5)
    assert not actual.weights[:, :, 0].any()
    (actual.hidden.square().sum() + fused.hidden.square().sum()).backward()
    assert torch.isfinite(x.grad).all()


def test_grouped_query_matches_repeated_reference():
    grouped = GroupedQueryAttention(16, 4, n_kv_heads=2).eval()
    reference = MultiHeadAttention(16, 4).eval()
    with torch.no_grad():
        reference.q_proj.load_state_dict(grouped.q_proj.state_dict())
        reference.out_proj.load_state_dict(grouped.out_proj.state_dict())
        for name in ("k_proj", "v_proj"):
            src, dst = getattr(grouped, name), getattr(reference, name)
            dst.weight.copy_(src.weight.reshape(2, 4, 16).repeat_interleave(2, 0).reshape(16, 16))
            dst.bias.copy_(src.bias.reshape(2, 4).repeat_interleave(2, 0).reshape(16))
    x = torch.randn(2, 5, 16)
    torch.testing.assert_close(grouped(x, causal=True).hidden, reference(x, causal=True).hidden)


def test_cross_attention_uses_memory_and_its_component():
    model = Transformer(
        TransformerConfig(
            encoder=StackConfig(d_model=16, n_heads=2, n_layers=1, dropout=0),
            decoder=StackConfig(
                d_model=24,
                n_heads=3,
                n_layers=1,
                dropout=0,
                block=BlockConfig(cross_attention="multi_query"),
            ),
            src_vocab_size=17,
            tgt_vocab_size=17,
            head="projection",
        )
    ).eval()
    assert isinstance(model.decoder.blocks[0].cross_attention, MultiQueryAttention)
    src, tgt = torch.randint(0, 17, (2, 6)), torch.randint(0, 17, (2, 3))
    first = model(src, decoder_inputs=tgt)
    second = model((src + 1) % 17, decoder_inputs=tgt)
    assert not torch.allclose(first.logits, second.logits)
    assert first.decoder_output is not None and first.encoder_output is not None
    first.logits.square().mean().backward()
    assert model.src_embedding.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("feedforward", ["mlp", "swiglu", "geglu"])
@pytest.mark.parametrize("normalization", ["layernorm", "rmsnorm", "identity"])
@pytest.mark.parametrize("norm_style", ["pre", "post"])
def test_component_combinations_train(feedforward, normalization, norm_style):
    model = Transformer(
        TransformerConfig(
            encoder=StackConfig(
                d_model=12,
                n_heads=3,
                n_layers=1,
                dropout=0,
                block=BlockConfig(
                    feedforward=feedforward, normalization=normalization, norm_style=norm_style
                ),
                final_norm=normalization,
            ),
            src_vocab_size=7,
            head="projection",
            num_classes=2,
            pooling="max",
            loss="cross_entropy",
        )
    )
    out = model(torch.randint(0, 7, (2, 4)), targets=torch.tensor([0, 1]))
    out.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_rmsnorm_reference_and_mixed_precision():
    norm = RMSNorm(8)
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(2, 3, 8).to(dtype).requires_grad_()
        actual = norm(x)
        expected = (x.float() / torch.sqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).to(
            dtype
        )
        torch.testing.assert_close(actual, expected)
        assert actual.dtype == dtype
        actual.sum().backward()
        assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize(
    "cls,activation", [(SwiGLU, nn.functional.silu), (GEGLU, nn.functional.gelu)]
)
def test_gated_feedforward_formula(cls, activation):
    module = cls(8, 20)
    x = torch.randn(2, 3, 8)
    expected = module.down_proj(activation(module.gate_proj(x)) * module.up_proj(x))
    torch.testing.assert_close(module(x), expected)


@pytest.mark.parametrize("pooling", ["first", "last", "mean", "max"])
def test_pooling_padding_and_empty_rows(pooling):
    x = torch.tensor(
        [[[99.0, 99.0], [1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]]
    )
    mask = torch.tensor([[False, True, True], [False, False, False]])
    result = pool_sequence(x, mask, pooling)
    expected = {"first": [1.0, 2.0], "last": [3.0, 4.0], "mean": [2.0, 3.0], "max": [3.0, 4.0]}[
        pooling
    ]
    torch.testing.assert_close(result, torch.tensor([expected, [0.0, 0.0]]))


def test_patch_and_continuous_embeddings():
    vision = Transformer(
        TransformerConfig(
            encoder=StackConfig(d_model=12, n_heads=3, n_layers=1),
            src_embedding=ComponentSpec("patch", {"patch_size": 4, "in_channels": 3}),
            src_position="learned",
            max_seq_len=16,
            head="projection",
            num_classes=5,
        )
    )
    images = torch.randn(2, 3, 16, 16, requires_grad=True)
    out = vision(images)
    assert out.logits.shape == (2, 5)
    out.logits.sum().backward()
    assert images.grad is not None
    with pytest.raises(ValueError, match="multiples"):
        vision(torch.randn(2, 3, 15, 16))
    embedding = registry.build("embedding", ComponentSpec("linear", {"input_dim": 5}), d_model=12)
    assert embedding(torch.randn(2, 3, 5)).shape == (2, 3, 12)


def test_ignored_loss_is_differentiable_zero():
    logits = torch.randn(2, 4, 7, requires_grad=True)
    loss = CrossEntropy()(logits, torch.full((2, 4), -100))
    assert loss.item() == 0
    loss.backward()
    assert not logits.grad.any()


@pytest.mark.parametrize(
    "kwargs", [dict(n_heads=0), dict(n_kv_heads=2), dict(dropout=1), dict(position_encoding="bad")]
)
def test_invalid_attention_options(kwargs):
    with pytest.raises(ValueError):
        MultiHeadAttention(**(dict(d_model=24, n_heads=3) | kwargs))


def test_invalid_rotary_and_patch_dimensions():
    with pytest.raises(ValueError, match="even"):
        MultiHeadAttention(15, 3, position_encoding="rotary")
    with pytest.raises(ValueError, match="positive"):
        PatchEmbedding(8, patch_size=0)
