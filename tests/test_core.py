import pytest
import torch
from torch import nn
from kalif_transformers import (
    BlockConfig,
    BlockOutput,
    ComponentSpec,
    Encoder,
    GenerationConfig,
    Generator,
    MultiHeadAttention,
    Shared,
    StackConfig,
    Transformer,
    TransformerBlock,
    TransformerConfig,
    causal_mask,
    load_config,
    registry,
)


def tiny_stack(**kwargs):
    return StackConfig(**({"d_model": 16, "n_heads": 4, "n_layers": 2, "dropout": 0.0} | kwargs))


def lm(**kwargs):
    cfg = dict(
        decoder=tiny_stack(),
        tgt_vocab_size=23,
        max_seq_len=64,
        head="projection",
        loss="cross_entropy",
    )
    cfg.update(kwargs)
    return Transformer(TransformerConfig(**cfg))


def test_attention_matches_pytorch():
    a = MultiHeadAttention(16, 4).eval()
    ref = nn.MultiheadAttention(16, 4, batch_first=True).eval()
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]))
        ref.in_proj_bias.copy_(torch.cat([a.q_proj.bias, a.k_proj.bias, a.v_proj.bias]))
        ref.out_proj.load_state_dict(a.out_proj.state_dict())
    x = torch.randn(2, 5, 16)
    mask = causal_mask(5, 5)
    y, w = ref(x, x, x, attn_mask=~mask, average_attn_weights=False)
    actual = a(x, mask=mask, return_weights=True)
    torch.testing.assert_close(actual.hidden, y)
    torch.testing.assert_close(actual.weights, w)
    torch.testing.assert_close(a(x, mask=mask).hidden, y)


def test_causal_and_padding():
    m = lm().eval()
    x = torch.randint(0, 23, (2, 6))
    altered = x.clone()
    altered[:, 3:] = (altered[:, 3:] + 1) % 23
    torch.testing.assert_close(m(x).logits[:, :3], m(altered).logits[:, :3])
    pad = torch.tensor([[1, 1, 0, 1, 1, 1], [1, 1, 1, 1, 0, 0]], dtype=torch.bool)
    changed = x.clone()
    changed[~pad] = (changed[~pad] + 1) % 23
    out = m(x, padding_mask=pad, return_attentions=True)
    torch.testing.assert_close(out.logits[pad], m(changed, padding_mask=pad).logits[pad])
    assert (out.attentions[0].masked_select(~pad[:, None, None, :]) == 0).all()
    all_masked = m(x, padding_mask=torch.zeros_like(pad), return_attentions=True)
    assert torch.isfinite(all_masked.logits).all()
    assert not all_masked.attentions[0].any()


def test_additive_mask():
    a = MultiHeadAttention(8, 2).eval()
    x = torch.randn(2, 4, 8)
    mask = causal_mask(4, 4)
    additive = torch.zeros(4, 4).masked_fill(~mask, float("-inf"))
    torch.testing.assert_close(a(x, mask=mask).hidden, a(x, mask=additive).hidden)


def test_architectures_and_gradients():
    src = torch.randint(0, 31, (2, 7))
    tgt = torch.randint(0, 23, (2, 4))
    enc = Transformer(
        TransformerConfig(
            encoder=tiny_stack(),
            src_vocab_size=31,
            head="projection",
            num_classes=3,
            loss="cross_entropy",
        )
    )
    out = enc(src, targets=torch.tensor([0, 1]), return_hidden_states=True)
    assert out.logits.shape == (2, 3) and len(out.hidden_states) == 3
    out.loss.backward()
    assert enc.src_embedding.weight.grad is not None
    dec = lm()
    assert dec(tgt).logits.shape == (2, 4, 23)
    cfg = TransformerConfig(
        encoder=tiny_stack(),
        decoder=StackConfig(d_model=24, n_heads=3, n_layers=1, dropout=0),
        src_vocab_size=31,
        tgt_vocab_size=23,
        head="projection",
        loss="cross_entropy",
    )
    m = Transformer(cfg)
    out = m(src, decoder_inputs=tgt, targets=tgt, return_attentions=True)
    assert out.logits.shape == (2, 4, 23) and out.cross_attentions[0].shape == (2, 3, 4, 7)
    out.loss.backward()
    assert m.encoder.blocks[0].attention.q_proj.weight.grad is not None


def test_cross_attention_mask_and_cache():
    cfg = TransformerConfig(
        encoder=tiny_stack(),
        decoder=StackConfig(d_model=24, n_heads=3, n_layers=1, dropout=0),
        src_vocab_size=31,
        tgt_vocab_size=23,
        head="projection",
    )
    m = Transformer(cfg).eval()
    src = torch.randint(0, 31, (2, 6))
    tgt = torch.randint(0, 23, (2, 5))
    mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 0, 1, 1, 1, 0]], dtype=torch.bool)
    out = m(src, padding_mask=mask, decoder_inputs=tgt, return_attentions=True)
    assert (out.cross_attentions[0].masked_select(~mask[:, None, None, :]) == 0).all()
    enc = m.encode(src, padding_mask=mask)
    first = m(encoder_output=enc, padding_mask=mask, decoder_inputs=tgt[:, :3], use_cache=True)
    second = m(
        encoder_output=enc,
        padding_mask=mask,
        decoder_inputs=tgt[:, 3:],
        past_key_values=first.past_key_values,
        use_cache=True,
    )
    torch.testing.assert_close(second.logits, out.logits[:, 3:], atol=1e-6, rtol=1e-5)
    assert second.past_key_values[0].cross_attention.key.shape[-2] == 6


def test_decoder_cache_and_generation():
    m = lm().eval()
    x = torch.randint(0, 23, (2, 5))
    full = m(x).logits
    first = m(x[:, :3], use_cache=True)
    tail = m(x[:, 3:], past_key_values=first.past_key_values, use_cache=True)
    torch.testing.assert_close(tail.logits, full[:, 3:], atol=1e-6, rtol=1e-5)
    g = Generator(m)
    pad = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]], dtype=torch.bool)
    a = g.generate(x, padding_mask=pad, config=GenerationConfig(max_new_tokens=4))
    b = g.generate(x, padding_mask=pad, config=GenerationConfig(max_new_tokens=4, use_cache=False))
    assert torch.equal(a, b)
    assert torch.equal(
        torch.cat(
            list(g.stream(x, padding_mask=pad, config=GenerationConfig(max_new_tokens=4))), 1
        ),
        a[:, 5:],
    )
    assert g.generate(x, config=GenerationConfig(strategy="beam", max_new_tokens=2)).shape == (2, 7)
    assert g.generate(
        x, config=GenerationConfig(strategy="sampling", top_k=3, top_p=0.8, max_new_tokens=2)
    ).shape == (2, 7)
    assert g.generate(
        x, config=GenerationConfig(max_new_tokens=5), stopping_criteria=[lambda seq, logits: True]
    ).shape == (2, 6)


def test_seq2seq_generation():
    m = Transformer(
        TransformerConfig(
            encoder=tiny_stack(),
            decoder=tiny_stack(),
            src_vocab_size=23,
            tgt_vocab_size=23,
            head="projection",
        )
    ).eval()
    x = torch.randint(0, 23, (2, 5))
    g = Generator(m)
    a = g.generate(x, config=GenerationConfig(max_new_tokens=3, decoder_start_token_id=1))
    b = g.generate(
        x, config=GenerationConfig(max_new_tokens=3, decoder_start_token_id=1, use_cache=False)
    )
    assert torch.equal(a, b) and a.shape == (2, 4)


class CustomBlock(TransformerBlock):
    def __init__(self, d_model):
        super().__init__()
        self.layer = nn.Linear(d_model, d_model)

    def forward(self, x, **kwargs):
        return BlockOutput(x + self.layer(x))


class CustomFFN(nn.Module):
    def __init__(self, d_model, scale=2):
        super().__init__()
        self.layer = nn.Linear(d_model, d_model)
        self.scale = scale

    def forward(self, x):
        return self.layer(x) * self.scale


def test_custom_modules_and_heterogeneous_blocks():
    registry.register("feedforward", "test_ffn", CustomFFN, replace=True)
    block = BlockConfig(
        n_heads=2, norm_style="post", feedforward=ComponentSpec("test_ffn", {"scale": 3})
    )
    cfg = StackConfig(
        d_model=16,
        n_heads=4,
        blocks=[block, CustomBlock(16), BlockConfig(n_heads=8, feedforward=CustomFFN(16))],
    )
    m = Transformer(
        TransformerConfig(
            encoder=cfg,
            src_embedding=nn.Linear(5, 16),
            src_position=None,
            head="projection",
            output_dim=2,
            loss="mse",
        )
    )
    x = torch.randn(2, 7, 5)
    out = m(x, targets=torch.randn(2, 7, 2))
    out.loss.backward()
    assert out.logits.shape == (2, 7, 2)
    assert m.encoder.blocks[0].attention.n_heads == 2 and m.encoder.blocks[2].attention.n_heads == 8
    assert m.encoder.blocks[0].feedforward.scale == 3
    assert not m.encoder.supports_cache


def test_weight_sharing_and_freeze():
    shared = CustomFFN(16)
    cfg = StackConfig(
        d_model=16, n_heads=4, n_layers=2, block=BlockConfig(feedforward=Shared(shared))
    )
    m = Transformer(
        TransformerConfig(decoder=cfg, tgt_vocab_size=23, head="projection", tie_weights=True)
    )
    assert m.decoder.blocks[0].feedforward is m.decoder.blocks[1].feedforward is shared
    assert m.tgt_embedding.weight is m.head.weight
    m.freeze("decoder")
    assert not shared.layer.weight.requires_grad
    m.unfreeze("decoder")
    assert shared.layer.weight.requires_grad
    assert sum(m.summary(print_output=False)["modules"].values()) == m.count_parameters()
    cfg2 = StackConfig(d_model=16, n_heads=4, n_layers=2, block=BlockConfig(feedforward=shared))
    m2 = Transformer(TransformerConfig(encoder=cfg2, src_embedding=None))
    assert m2.encoder.blocks[0].feedforward is not m2.encoder.blocks[1].feedforward


def test_serialization(tmp_path):
    m = lm(tie_weights=True).eval()
    m.freeze("decoder.blocks.0")
    x = torch.randint(0, 23, (2, 4))
    m.save_pretrained(tmp_path)
    n = Transformer.from_pretrained(tmp_path)
    torch.testing.assert_close(m(x).logits, n(x).logits)
    assert (
        n.head.weight is n.tgt_embedding.weight
        and not n.decoder.blocks[0].attention.q_proj.weight.requires_grad
    )
    assert load_config(tmp_path / "config.json") == m.config


def test_serialization_direct_module(tmp_path):
    m = Transformer(
        TransformerConfig(encoder=tiny_stack(), src_embedding=nn.Linear(4, 16), src_position=None)
    ).eval()
    x = torch.randn(2, 3, 4)
    m.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="config explicitly"):
        Transformer.from_pretrained(tmp_path)
    n = Transformer.from_pretrained(tmp_path, config=m.config)
    torch.testing.assert_close(m(x).logits, n(x).logits)


def test_invalid_config_and_odd_dimension():
    with pytest.raises(ValueError):
        Transformer(TransformerConfig())
    with pytest.raises(ValueError, match="divisible"):
        Encoder(d_model=15, n_heads=4)
    m = Transformer(
        TransformerConfig(encoder=StackConfig(d_model=15, n_heads=3), src_embedding=None)
    )
    assert m(torch.randn(2, 4, 15)).logits.shape == (2, 4, 15)
    with pytest.raises(ValueError, match="padding mask"):
        m(torch.randn(2, 4, 15), padding_mask=torch.ones(2, 4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_forward_backward():
    m = lm().cuda()
    x = torch.randint(0, 23, (2, 4), device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        loss = m(x, targets=x).loss
    loss.backward()
    assert torch.isfinite(loss)


def test_custom_pooling_loss_initializer():
    class Pool(nn.Module):
        def forward(self, x, *, padding_mask=None):
            return x[:, 0]

    registry.register("pooling", "test_pool", Pool, replace=True)

    def init(p):
        if p.ndim >= 2:
            nn.init.constant_(p, 0.01)

    registry.register("initializer", "test_init", init, replace=True)
    m = Transformer(
        TransformerConfig(
            encoder=tiny_stack(),
            src_embedding=None,
            head="projection",
            num_classes=2,
            pooling="test_pool",
            loss=lambda x, y: (x - y).square().mean(),
            initializer="test_init",
        )
    )
    x = torch.randn(2, 4, 16)
    y = torch.randn(2, 2)
    out = m(x, targets=y)
    assert out.logits.shape == (2, 2) and out.loss.ndim == 0
    assert torch.all(m.head.weight == 0.01)


def test_eos_and_backbone():
    m = lm().eval()
    with torch.no_grad():
        m.head.proj.weight.zero_()
        m.head.proj.bias.zero_()
        m.head.proj.bias[2] = 10
    x = torch.randint(0, 23, (2, 5))
    y = Generator(m).generate(x, config=GenerationConfig(max_new_tokens=10, eos_token_id=2))
    assert y.shape == (2, 6) and (y[:, -1] == 2).all()
    backbone = Transformer(
        TransformerConfig(encoder=tiny_stack(), src_embedding=None, src_position=None)
    )
    out = backbone(inputs_embeds=torch.randn(2, 5, 16))
    assert out.logits is out.last_hidden_state
