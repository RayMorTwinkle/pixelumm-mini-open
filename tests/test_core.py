"""Unit tests for Mini-PixelUMM pipeline correctness."""
import torch

from pixelmini.attention import TEXT, VISUAL, build_visibility_mask
from pixelmini.config import ModelConfig
from pixelmini.flow import corrupt, time_shift, velocity_loss
from pixelmini.model import MiniPixelUMM
from pixelmini.patchify import patchify, unpatchify
from pixelmini.rope3d import NativeRoPE3D


def test_patchify_roundtrip():
    x = torch.randn(2, 3, 64, 64)
    p = patchify(x, 16)
    assert p.shape == (2, 16, 16 * 16 * 3)
    assert torch.equal(unpatchify(p, 64, 64, 16), x)


def test_visibility_mask():
    # sample0: text block0 (3 toks), visual block1 (2), text block2 (2)
    # sample1: text block3 (2) — must not see sample0
    sample = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 1])
    blocks = torch.tensor([0, 0, 0, 1, 1, 2, 2, 3, 3])
    kinds = torch.tensor([TEXT, TEXT, TEXT, VISUAL, VISUAL, TEXT, TEXT, TEXT, TEXT])
    m = build_visibility_mask(sample, blocks, kinds)
    # text causal inside block0
    assert not m[0, 1] and m[1, 0] and m[2, 0]
    # visual bidirectional: patch3 sees patch4
    assert m[3, 4] and m[4, 3]
    # later blocks see earlier blocks
    assert m[3, 0] and m[5, 4] and m[6, 3]
    # earlier blocks cannot see later blocks (context can't see gen target)
    assert not m[0, 3] and not m[1, 4] and not m[3, 6]
    # sample isolation
    assert not m[7, 0] and not m[8, 6] and not m[0, 7]


def test_rope_axes():
    rope = NativeRoPE3D(head_dim=64)
    pos = torch.tensor([[5, 0, 0], [5, 2, 3]], dtype=torch.long)
    cos, sin = rope.cos_sin(pos)
    assert cos.shape == (2, 64)
    # text-like token (h=w=0): h/w dims have cos=1, sin=0 (identity)
    d_t = 32
    assert torch.allclose(cos[0, d_t:], torch.ones(32))
    assert torch.allclose(sin[0, d_t:], torch.zeros(32))
    # different h changes h-slice but not t-slice
    pos2 = torch.tensor([[5, 0, 0], [5, 1, 0]], dtype=torch.long)
    c2, _ = rope.cos_sin(pos2)
    assert torch.allclose(c2[0, :d_t], c2[1, :d_t])
    assert not torch.allclose(c2[0, d_t:], c2[1, d_t:])


def test_velocity_loss_zero_at_perfect_pred():
    x = torch.randn(1, 8, 48)
    t = torch.tensor([0.4])
    z, _ = corrupt(x, t)
    assert velocity_loss(x, x, z, t).item() < 1e-10
    # t clamped at 0.05 — large t is fine
    assert velocity_loss(x, x, z, torch.tensor([0.01])).item() < 1e-8


def test_time_shift():
    t = torch.tensor([0.5])
    # official table: short edge <=256 -> shift 1.0, no change
    assert abs(time_shift(t, 128, 128).item() - 0.5) < 1e-6
    assert abs(time_shift(t, 256, 256).item() - 0.5) < 1e-6
    # 512^2 -> shift 2.0, pushes t toward noise (up)
    assert time_shift(t, 512, 512).item() > 0.5


def test_model_forward_shapes():
    c = ModelConfig.smoke()
    m = MiniPixelUMM(c)
    S = 40
    ids = torch.randint(0, c.vocab_size, (1, 20))
    ids = torch.cat([ids, torch.full((1, 20), -1)], dim=1)
    pv = torch.randn(1, S, c.patch_dim)
    is_gen = (ids < 0)
    pos = torch.zeros(1, S, 3, dtype=torch.long)
    pos[0, :, 0] = torch.arange(S)
    sample_ids = torch.zeros(S, dtype=torch.long)
    blocks = torch.cat([torch.zeros(20, dtype=torch.long),
                        torch.ones(20, dtype=torch.long)])
    kinds = torch.cat([torch.zeros(20), torch.ones(20)]).long()

    embeds = torch.zeros(1, S, c.hidden_size)
    is_text = ids >= 0
    embeds[is_text] = m.embed_text(ids[is_text])
    embeds[~is_text & is_gen] = m.embed_noisy_patches(pv[~is_text & is_gen])

    keep = build_visibility_mask(sample_ids, blocks, kinds)[None]
    h = m(embeds, is_gen, pos, keep)
    assert h.shape == (1, S, c.hidden_size)

    logits = m.text_logits(h[0], is_text[0])
    assert logits.shape == (20, c.vocab_size)
    pred = m.patch_pred(h[0], is_gen[0])
    assert pred.shape == (20, c.patch_dim)


def test_zero_init_output_head():
    m = MiniPixelUMM(ModelConfig.smoke())
    assert m.img_out.weight.abs().sum() == 0


def test_pack_samples_isolation():
    """Two packed sub-samples must not attend across the boundary, and
    gen_target rows must align with is_gen positions."""
    import os
    from pixelmini.toy import ToyTokenizer

    _check_packing(ToyTokenizer())
    local_dir = os.environ.get("PIXELMINI_TEST_QWEN_DIR")
    if local_dir:
        from transformers import AutoTokenizer
        _check_packing(AutoTokenizer.from_pretrained(local_dir, local_files_only=True))


def _check_packing(tok):
    from pixelmini.sequence import SeqBuilder, pack_samples

    b = SeqBuilder(tok, 16)
    n = 4  # 2x2 grid
    patches = torch.randn(n, 16 * 16 * 3)
    i2t = b.build_i2t(patches, "q?", "a", (2, 2))
    t2i = b.build_t2i(patches, patches, 0.7, "cap", (2, 2))
    packed = pack_samples([i2t, t2i])

    L1 = i2t.token_ids.shape[0]
    assert packed.sample_ids.shape[0] == L1 + t2i.token_ids.shape[0]
    assert (packed.sample_ids[:L1] == 0).all() and (packed.sample_ids[L1:] == 1).all()
    # gen rows align with is_gen positions
    assert packed.gen_target.shape[0] == int(packed.is_gen.sum())
    assert packed.gen_t.shape[0] == int(packed.is_gen.sum())
    m = build_visibility_mask(packed.sample_ids, packed.block_ids, packed.kinds)
    assert not m[:L1, L1:].any() and not m[L1:, :L1].any()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all tests passed")
