"""Architecture, component ownership and extensibility regressions."""

import pytest
import torch
from torch import nn

from caliphflow import (
    Attention,
    AttentionOutput,
    Block,
    BlockConfig,
    BlockOutput,
    ComponentSpec,
    Decoder,
    Encoder,
    GenerationConfig,
    Generator,
    MultiHeadAttention,
    ProjectionHead,
    Shared,
    StackConfig,
    Transformer,
    TransformerBlock,
    TransformerConfig,
    load_config,
    registry,
)


def stack(**kwargs):
    return StackConfig(d_model=8, n_heads=2, n_layers=1, **kwargs)


def decoder(**kwargs):
    return TransformerConfig(decoder=stack(), tgt_vocab_size=11, **kwargs)


def test_recorded_architecture_is_independent(tmp_path):
    spec = ComponentSpec("multihead", {"dropout": 0.0})
    block = BlockConfig(n_heads=2, attention=spec)
    config = TransformerConfig(
        decoder=stack(blocks=[block]), tgt_vocab_size=11, tgt_position="rotary", head="projection"
    )
    model = Transformer(config).eval()
    tokens = torch.tensor([[1, 5, 3]])
    expected = model(tokens).logits
    for view in (config, model.config, model.get_config()):
        view.tgt_position = "alibi"
        view.decoder.blocks[0].attention.kwargs["dropout"] = 0.9
        view.decoder.blocks[0].n_heads = 4
        view.decoder.blocks.append(BlockConfig())
        view.decoder.d_model = 16
    model.decoder.config.blocks[0].n_heads = 4
    model.save_pretrained(tmp_path)
    saved = load_config(tmp_path / "config.json")
    assert saved.tgt_position == "rotary"
    assert saved.decoder.d_model == 8 and len(saved.decoder.blocks) == 1
    assert saved.decoder.blocks[0].n_heads == 2
    assert saved.decoder.blocks[0].attention.kwargs == {"dropout": 0.0}
    restored = Transformer.from_pretrained(tmp_path)
    torch.testing.assert_close(expected, restored(tokens).logits)


def test_nested_kwargs_snapshot_and_factory_mutation():
    def factory(options, d_model):
        options["widths"].append(42)
        return nn.Linear(d_model, d_model)

    registry.register("feedforward", "snapshot_test", factory, replace=True)
    options = {"widths": [1, 2]}
    spec = ComponentSpec("snapshot_test", {"options": options})
    config = decoder()
    config.decoder.block.feedforward = spec
    model = Transformer(config)
    assert options == {"widths": [1, 2]}
    options["widths"].clear()
    assert model.get_config().decoder.block.feedforward.kwargs["options"] == {"widths": [1, 2]}


@pytest.mark.parametrize("stack_class", [Encoder, Decoder])
def test_standalone_stack_snapshots(stack_class):
    def factory(options, d_model):
        options["widths"].append(d_model)
        return nn.Linear(d_model, d_model)

    registry.register("feedforward", "standalone_snapshot", factory, replace=True)
    options = {"widths": [1]}
    cfg = stack(
        blocks=[BlockConfig(feedforward=ComponentSpec("standalone_snapshot", {"options": options}))]
    )
    model = stack_class(cfg).eval()
    assert options["widths"] == [1]
    x = torch.randn(2, 3, 8)
    before = model(x).last_hidden_state
    for view in (cfg, model.config):
        view.d_model = 16
        view.blocks[0].feedforward.kwargs["options"]["widths"].clear()
        view.blocks.clear()
    assert model.config.blocks[0].feedforward.kwargs["options"]["widths"] == [1]
    torch.testing.assert_close(model(x).last_hidden_state, before)


class RecordingBlock(TransformerBlock):
    def __init__(self, n_heads, dropout, d_ff, norm_style):
        super().__init__()
        self.settings = n_heads, dropout, d_ff, norm_style

    def forward(self, x, **kwargs):
        return BlockOutput(x)


def test_custom_block_precedence_and_defaults():
    registry.register("block", "recording_test", RecordingBlock, replace=True)
    blocks = [
        BlockConfig(block=RecordingBlock, n_heads=4, dropout=0.4, d_ff=17, norm_style="post"),
        BlockConfig(block=RecordingBlock, dropout=0.0),
        BlockConfig(
            block=ComponentSpec("recording_test", {"n_heads": 1, "dropout": 0.2}),
            n_heads=4,
            dropout=0.6,
        ),
        BlockConfig(block=RecordingBlock),
        BlockConfig(n_heads=4, dropout=0.3),
    ]
    layers = Encoder(stack(blocks=blocks, dropout=0.1)).blocks
    assert [b.settings for b in layers[:4]] == [
        (4, 0.4, 17, "post"),
        (2, 0.0, 32, "pre"),
        (1, 0.2, 32, "pre"),
        (2, 0.1, 32, "pre"),
    ]
    assert layers[4].attention.n_heads == 4 and layers[4].dropout.p == 0.3


def test_explicit_settings_survive_delegating_block_factory():
    def delegate(**kwargs):
        return Block(**kwargs)

    registry.register("block", "delegate_test", delegate, replace=True)
    spec = ComponentSpec("delegate_test", {"n_heads": 1, "dropout": 0.0})
    block = BlockConfig(block=spec, n_heads=4, dropout=0.6)
    layer = Encoder(stack(block=block)).blocks[0]
    assert layer.attention.n_heads == 1 and layer.dropout.p == 0.0
    assert block.n_heads == 4 and block.dropout == 0.6


@pytest.mark.parametrize("pooling", ["first", "mean", "max", "last"])
def test_pooled_head_requires_complete_sequence(pooling):
    model = Transformer(decoder(head="projection", num_classes=2, pooling=pooling)).eval()
    x = torch.tensor([[1, 2, 0]])
    assert model(x, padding_mask=x.ne(0)).logits.shape == (1, 2)
    with pytest.raises(ValueError, match="head.*cache"):
        model(x, padding_mask=x.ne(0), use_cache=True)
    prefix = model.decode(x[:, :2], use_cache=True)
    with pytest.raises(ValueError, match="head.*cache"):
        model(x[:, 2:], padding_mask=x.ne(0), past_key_values=prefix.past_key_values)


class TokenHead(nn.Module):
    supports_cache = True

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(8, 11)

    def forward(self, x, *, padding_mask=None):
        return self.layer(x)


@pytest.mark.parametrize("head", ["projection", TokenHead])
def test_cache_capable_token_heads(head):
    model = Transformer(decoder(head=head)).eval()
    tokens = torch.tensor([[1, 2, 3]])
    assert model(tokens, use_cache=True).past_key_values
    gen = Generator(model)
    cached = gen.generate(tokens, config=GenerationConfig(max_new_tokens=3))
    uncached = gen.generate(tokens, config=GenerationConfig(max_new_tokens=3, use_cache=False))
    assert torch.equal(cached, uncached)


def test_restore_owns_injected_modules_and_shared_dependencies(tmp_path):
    embedding, head, shared = nn.Linear(3, 8), TokenHead(), nn.Linear(8, 8)
    config = TransformerConfig(
        encoder=stack(blocks=[BlockConfig(feedforward=Shared(shared))] * 2),
        src_embedding=embedding,
        head=head,
        loss=nn.MSELoss(),
    )
    model = Transformer(config).eval()
    assert model.src_embedding is embedding and model.head is head
    assert model.encoder.blocks[0].feedforward is shared
    x = torch.randn(2, 3, 3)
    before = model(x).logits
    model.save_pretrained(tmp_path)
    restored = Transformer.from_pretrained(tmp_path, config=config)
    assert restored.src_embedding is not embedding and restored.head is not head
    assert restored.loss_fn is not model.loss_fn
    first, second = restored.encoder.blocks
    assert first.feedforward is second.feedforward and first.feedforward is not shared
    torch.testing.assert_close(before, restored(x).logits)
    with torch.no_grad():
        for old, new in zip(model.parameters(), restored.parameters(), strict=True):
            assert old.data_ptr() != new.data_ptr()
            new.add_(1)
    torch.testing.assert_close(before, model(x).logits)


def test_restore_preserves_embedding_and_projection_ties(tmp_path):
    emb = nn.Embedding(11, 8)
    config = TransformerConfig(
        encoder=stack(),
        decoder=stack(),
        src_embedding=emb,
        tgt_embedding=Shared(emb),
        share_embeddings=True,
        head=ProjectionHead(8, output_dim=11),
        tie_weights=True,
    )
    model = Transformer(config)
    assert model.src_embedding is model.tgt_embedding is emb
    model.save_pretrained(tmp_path)
    copy = Transformer.from_pretrained(tmp_path, config=model.get_config())
    assert copy.src_embedding is copy.tgt_embedding
    assert copy.src_embedding.weight is copy.head.weight
    assert copy.head.weight.data_ptr() != emb.weight.data_ptr()


def test_restore_nested_modules_and_buffers(tmp_path):
    class Pool(nn.Module):
        def forward(self, x, *, padding_mask=None):
            return x[:, 0]

    class Position(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("bias", torch.ones(8))

        def forward(self, x, **kwargs):
            return x + self.bias

    config = decoder(
        head=ComponentSpec("projection", {"pooling": Pool(), "output_dim": 2}),
        tgt_position=Position(),
    )
    model = Transformer(config)
    model.save_pretrained(tmp_path)
    restored = Transformer.from_pretrained(tmp_path, config=config)
    assert restored.head.pooling is not model.head.pooling
    assert restored.tgt_position.bias.data_ptr() != model.tgt_position.bias.data_ptr()


@pytest.mark.parametrize("raises", [True, False])
def test_reject_noncopyable_components_before_loading(tmp_path, raises):
    class Noncopyable(nn.Linear):
        def __deepcopy__(self, memo):
            if raises:
                raise RuntimeError("cannot clone")
            return self

    config = TransformerConfig(encoder=stack(), src_embedding=Noncopyable(3, 8))
    Transformer(config).save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="independent"):
        Transformer.from_pretrained(tmp_path, config=config)


@pytest.mark.parametrize(
    "src,tgt",
    [
        (None, "token"),
        ("token", None),
        ("token", "linear"),
        (nn.Embedding(11, 8), nn.Embedding(11, 8)),
        ("token", ComponentSpec("token", {"padding_idx": 0})),
    ],
)
def test_contradictory_shared_embeddings(src, tgt):
    with pytest.raises(ValueError, match="embedding"):
        Transformer(
            TransformerConfig(
                encoder=stack(),
                decoder=stack(),
                src_vocab_size=11,
                tgt_vocab_size=11,
                src_embedding=src,
                tgt_embedding=tgt,
                share_embeddings=True,
            )
        )


def test_equivalent_embedding_specs():
    model = Transformer(
        TransformerConfig(
            encoder=stack(),
            decoder=stack(),
            src_vocab_size=11,
            tgt_vocab_size=11,
            src_embedding="token",
            tgt_embedding=ComponentSpec("token"),
            share_embeddings=True,
        )
    )
    assert model.src_embedding is model.tgt_embedding


def test_loss_functions_and_explicit_factories():
    with pytest.raises(ValueError, match="logits.*targets.*register"):
        Transformer(decoder(loss=lambda: nn.MSELoss()))
    registry.register("loss", "mse_factory_test", lambda: nn.MSELoss(), replace=True)
    for loss in (
        nn.MSELoss,
        nn.MSELoss(),
        nn.functional.mse_loss,
        "mse_factory_test",
        ComponentSpec("mse_factory_test"),
    ):
        model = Transformer(decoder(loss=loss))
        targets = torch.randn(1, 2, 8)
        out = model(torch.tensor([[1, 2]]), targets=targets)
        torch.testing.assert_close(out.loss, nn.functional.mse_loss(out.logits, targets))


class LegacyParallelBlock(Block):
    def forward(self, x, *, mask, memory, memory_mask, cache, use_cache, return_attentions):
        hidden = self.norm1(x)
        return BlockOutput(x + self.attention(hidden, mask=mask).hidden + self.feedforward(hidden))


class PositionedBlock(TransformerBlock):
    supports_position_ids = True

    def forward(self, x, *, position_ids=None, **kwargs):
        self.ids = position_ids
        return BlockOutput(x)


class PlainAttention(Attention):
    def forward(self, x, *, mask, causal, cache, use_cache, return_weights):
        return AttentionOutput(x)


class PositionedAttention(Attention):
    supports_position_ids = True

    def forward(self, x, *, position_ids=None, **kwargs):
        self.ids = position_ids
        return AttentionOutput(x)


def test_position_ids_follow_custom_forward_contracts():
    model = Encoder(
        stack(
            blocks=[
                BlockConfig(block=LegacyParallelBlock),
                PositionedBlock,
                BlockConfig(attention=PlainAttention),
                BlockConfig(attention=PositionedAttention),
            ]
        )
    )
    ids = torch.tensor([[1, 5, 9]])
    assert not model.blocks[0].supports_position_ids
    assert model(torch.randn(1, 3, 8), position_ids=ids).last_hidden_state.shape == (1, 3, 8)
    assert model.blocks[1].ids is ids
    assert model.blocks[3].attention.ids is ids


def test_legacy_attention_override_does_not_inherit_incompatible_flag():
    class LegacyAttention(MultiHeadAttention):
        def forward(self, x, *, mask, causal, cache, use_cache, return_weights):
            return AttentionOutput(x)

    model = Encoder(stack(block=BlockConfig(attention=LegacyAttention)))
    assert not model.blocks[0].attention.supports_position_ids
    x = torch.randn(1, 3, 8)
    assert model(x, position_ids=torch.tensor([[0, 2, 3]])).last_hidden_state.shape == x.shape


def test_custom_token_head_without_cache_opt_in_recomputes_prefixes():
    class UncachedHead(TokenHead):
        supports_cache = False

    model = Transformer(decoder(head=UncachedHead))
    tokens = torch.tensor([[1, 2]])
    with pytest.raises(ValueError, match="supports_cache"):
        model(tokens, use_cache=True)
    assert Generator(model).generate(tokens, config=GenerationConfig(max_new_tokens=2)).shape == (
        1,
        4,
    )


def test_invalid_explicit_position_capability():
    class Invalid(PlainAttention):
        supports_position_ids = True

    with pytest.raises(ValueError, match="position_ids"):
        Encoder(stack(block=BlockConfig(attention=Invalid)))


@pytest.mark.parametrize("position", ["rotary", "alibi"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_relative_positions_with_nonconsecutive_cached_ids(position, device):
    model = Transformer(decoder(head="projection", tgt_position=position)).to(device).eval()
    x = torch.tensor([[1, 2, 3, 4]], device=device)
    ids = torch.tensor([[0, 1, 4, 6]], device=device)
    full = model(x, position_ids=ids).logits
    prefix = model(x[:, :2], position_ids=ids[:, :2], use_cache=True)
    tail = model(x[:, 2:], position_ids=ids[:, 2:], past_key_values=prefix.past_key_values)
    torch.testing.assert_close(tail.logits, full[:, 2:], atol=1e-5, rtol=1e-4)
