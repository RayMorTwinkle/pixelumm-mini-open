"""Offline regression tests for the pixel, packed-sequence, loss and sampling contracts."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from pixelmini.attention import build_visibility_mask
from pixelmini.config import ModelConfig
from pixelmini.flow import euler_sample, sample_mean_token_weights, velocity_loss
from pixelmini.generate import sample_image
from pixelmini.model import MiniPixelUMM
from pixelmini.patchify import patchify, unpatchify
from pixelmini.rope3d import NativeRoPE3D
from pixelmini.sequence import SeqBuilder, gen_spans, pack_samples
from pixelmini.toy import ToyTokenizer, toy_pair
from pixelmini.train import EMA, ce_loss, flow_loss, forward_sample


@pytest.mark.parametrize("p", [1, 2, 4])
def test_rectangular_patch_order_and_backward(p):
    image = torch.arange(2 * 3 * 8 * 12.).reshape(2, 3, 8, 12).transpose(-2, -1)
    image.requires_grad_(True)
    patches = patchify(image, p)
    torch.testing.assert_close(patches[0, 1], image[0, :, :p, p:2*p].reshape(-1))
    restored = unpatchify(patches, 12, 8, p)
    assert torch.equal(restored, image)
    restored.sum().backward()
    assert image.grad.eq(1).all()


def test_geometry_validation():
    builder = SeqBuilder(ToyTokenizer(), 4)
    one = torch.zeros(1, 48)
    six = torch.zeros(6, 48)
    with pytest.raises(ValueError, match="requires"):
        builder.build_i2t(one, "?", "!", (2, 3))
    for noisy, clean in ((one, six), (six, one), (six, six[:, :4])):
        with pytest.raises(ValueError, match="requires"):
            builder.build_t2i(noisy, clean, 0.2, "blue", (2, 3))
    with pytest.raises(ValueError):
        unpatchify(six[None], 9, 12, 4)
    with pytest.raises(ValueError):
        unpatchify(six[:, :17][None], 8, 12, 4)
    with pytest.raises(ValueError):
        patchify(torch.zeros(1, 3, 4, 4), 0)
    with pytest.raises(ValueError):
        NativeRoPE3D(12)


def test_axis_rotations_preserve_individual_norms_and_reverse_gradients():
    x = torch.randn(2, 3, 7, 16, requires_grad=True)
    pos = torch.randint(0, 100, (2, 7, 3))
    rope = NativeRoPE3D(16)
    y = rope.apply(x, pos)
    reconstructed = rope.apply(y, -pos)
    torch.testing.assert_close(reconstructed, x)
    for before, after in zip(x.split((8, 4, 4), -1), y.split((8, 4, 4), -1)):
        torch.testing.assert_close(before.norm(dim=-1), after.norm(dim=-1))
    grad, = torch.autograd.grad(y.square().sum(), x)
    torch.testing.assert_close(grad, 2 * x)


@pytest.mark.parametrize("legacy", [False, True])
def test_backbone_rotates_the_q_seen_by_sdpa(legacy):
    config = replace(ModelConfig.toy(), legacy_rope=legacy)
    model = MiniPixelUMM(config)
    embeds = torch.randn(1, 4, config.hidden_size)
    route = torch.tensor([[False, False, True, True]])
    pos = torch.tensor([[[1, 0, 0], [2, 0, 0], [3, 1, 2], [3, 0, 1]]])
    observed = []

    def intercept(q, k, v, attn_mask):
        observed.append(q)
        return torch.zeros_like(q)

    exp = model.blocks[0]
    normed = torch.where(route[..., None], exp.g.norm1(embeds), exp.u.norm1(embeds))
    q = torch.where(route[..., None], exp.g.q(normed), exp.u.q(normed)).reshape(1, 4, 2, 16)
    q = torch.where(route[..., None, None], exp.g.q_norm(q), exp.u.q_norm(q)).transpose(1, 2)
    cos, sin = model.rope.cos_sin(pos)
    # Direct scalar-pair reference, independent of the rotation helper.
    expected = q.clone()
    start = 0
    for width in ((16,) if legacy else (8, 4, 4)):
        mid, end = start + width // 2, start + width
        a, b = q[..., start:mid], q[..., mid:end]
        expected[..., start:mid] = a * cos[:, None, :, start:mid] - b * sin[:, None, :, start:mid]
        expected[..., mid:end] = b * cos[:, None, :, mid:end] + a * sin[:, None, :, mid:end]
        start = end
    with patch.object(F, "scaled_dot_product_attention", side_effect=intercept):
        model(embeds, route, pos, torch.eye(4, dtype=torch.bool))
    torch.testing.assert_close(observed[0], expected)


def test_low_precision_flow_keeps_gradient_and_rejects_broadcasted_target():
    pred = torch.zeros(1, 1, 1, dtype=torch.bfloat16, requires_grad=True)
    clean = torch.full_like(pred, 2 ** -10)
    loss = velocity_loss(pred, clean, torch.ones_like(pred), torch.tensor([1/16]))
    assert loss.dtype == torch.float32
    assert loss.item() == 2 ** -12
    loss.backward()
    assert pred.grad.item() == -0.5
    with pytest.raises(ValueError):
        velocity_loss(pred.expand(1, 3, 1), clean, clean, torch.ones(1))
    weights = sample_mean_token_weights(torch.tensor([2, 1]), 3)
    torch.testing.assert_close(weights, torch.tensor([.5, .5, 1.]))


def test_nested_packing_respects_visibility_and_ce_boundaries():
    _, _, pair = toy_pair()
    packed = pack_samples([pair, pair])
    assert packed.sample_ids.unique().tolist() == [0, 1, 2, 3]
    cross = packed.sample_ids[:, None] != packed.sample_ids[None, :]
    mask = build_visibility_mask(packed.sample_ids, packed.block_ids, packed.kinds)
    assert not mask[cross].any()
    model = MiniPixelUMM(ModelConfig.toy())
    hidden, _ = forward_sample(model, packed)
    ce_original = ce_loss(model, hidden, packed)
    start = torch.ones_like(packed.is_gen)
    start[1:] = packed.sample_ids[1:] != packed.sample_ids[:-1]
    targets = packed.ce_target.clone()
    targets[start] = 7
    torch.testing.assert_close(ce_loss(model, hidden, replace(packed, ce_target=targets)), ce_original)


def test_checkpointed_joint_backward_and_conv_spans():
    _, _, packed = toy_pair()
    model = MiniPixelUMM(replace(ModelConfig.toy(), conv_out_head=True))
    model.grad_ckpt = True
    with torch.no_grad():
        model.img_out.weight.normal_(std=.01)
    hidden, _ = forward_sample(model, packed)
    spans = gen_spans(packed)
    assert [s[1:] for s in spans] == [(2, 3)]
    with pytest.raises(ValueError, match="cover"):
        model.patch_pred(hidden[0], packed.is_gen, [(0, 1, 2)])
    (ce_loss(model, hidden, packed) + flow_loss(model, hidden, packed)).backward()
    for parameter in (model.blocks[0].u.q.weight, model.blocks[0].g.q.weight,
                      model.img_conv.weight):
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_bf16_input_projection_and_flow():
    _, _, packed = toy_pair()
    model = MiniPixelUMM(ModelConfig.toy()).to(torch.bfloat16)
    hidden, _ = forward_sample(model, packed)
    assert hidden.dtype == torch.bfloat16
    assert flow_loss(model, hidden, packed).isfinite()


def test_cfg_counts_and_seeded_euler_solution():
    builder, grid, _ = toy_pair()
    model = MiniPixelUMM(ModelConfig.toy()).eval()
    for scale, expected in ((0., 3), (3., 6)):
        with patch.object(model, "forward", wraps=model.forward) as forward:
            patches = sample_image(model, builder, "tile", grid, steps=3, cfg=scale)
        assert forward.call_count == expected
        # The initial head predicts x0 = 0, so final Euler update reaches zero.
        torch.testing.assert_close(patches, torch.zeros_like(patches), atol=1e-6, rtol=0)
    solution = euler_sample(lambda z, t: torch.full_like(z, 0.5), 4, 5, steps=3)
    torch.testing.assert_close(solution, torch.full((4, 5), 0.5))


def test_qwen_weight_mapping_and_ema_copy():
    config = ModelConfig.toy()
    source = MiniPixelUMM(config)
    exp = source.blocks[0].u
    layer = SimpleNamespace(
        input_layernorm=exp.norm1, post_attention_layernorm=exp.norm2,
        self_attn=SimpleNamespace(q_proj=exp.q, k_proj=exp.k, v_proj=exp.v, o_proj=exp.o,
                                  q_norm=exp.q_norm, k_norm=exp.k_norm),
        mlp=SimpleNamespace(gate_proj=exp.gate, up_proj=exp.up, down_proj=exp.down))
    hf = SimpleNamespace(model=SimpleNamespace(embed_tokens=source.embed, layers=[layer],
                                               norm=source.final_norm_u))
    model = MiniPixelUMM(config)
    model.init_from_qwen3(hf)
    for route in (model.blocks[0].u, model.blocks[0].g):
        for key, weight in exp.state_dict().items():
            assert torch.equal(weight, route.state_dict()[key])
    ema = EMA(model, .5)
    with torch.no_grad():
        model.embed.weight.add_(1)
    ema.update(model)
    backup = ema.copy_to(model)
    torch.testing.assert_close(backup["embed.weight"] - model.embed.weight, torch.full_like(model.embed.weight, .5))


def test_toy_tokenizer_roundtrip():
    tokenizer = ToyTokenizer()
    text = "<|im_start|>assistant\n蓝色<|im_end|>"
    encoded = tokenizer.encode(text)
    assert tokenizer.decode(encoded, skip_special_tokens=False) == text
    assert tokenizer.decode(encoded) == "assistant\n蓝色"
