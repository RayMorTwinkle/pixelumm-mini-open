"""Offline, single-process probes used unchanged on both source trees."""
import argparse
import copy
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch


SEED = 1126
WARMUP = 5
WINDOWS = 5
FORWARDS = 25


class Tokenizer:
    """Deterministic IDs for synthetic sequence tests, with distinct prompts."""
    def encode(self, text, add_special_tokens=False):
        return [4 + sum(word.encode()) % 55 for word in text.split()]

    def convert_tokens_to_ids(self, text):
        return {"<|vision_start|>": 1, "<|vision_end|>": 2, "<|im_end|>": 3}[text]


def rotation_oracle(x, pos):
    """Independent fp64 complex multiplication inside each axial subspace."""
    d = x.shape[-1]
    slices = x.double().split([d // 2, d // 4, d // 4], dim=-1)
    out = []
    for index, (part, base) in enumerate(zip(slices, [1e6, 1e4, 1e4])):
        real, imag = part.chunk(2, dim=-1)
        frequency = base ** (-torch.arange(real.size(-1), dtype=torch.double) / real.size(-1))
        angle = pos[:, None, :, index, None] * frequency
        phase = torch.polar(torch.ones_like(angle), angle)
        rotated = torch.complex(real, imag) * phase
        out.append(torch.cat((rotated.real, rotated.imag), dim=-1))
    return torch.cat(out, dim=-1)


def geometry():
    from pixelmini.rope3d import NativeRoPE3D
    from pixelmini.patchify import images_to_patches, unpatchify, patchify, patches_to_images
    from pixelmini.sequence import SeqBuilder

    # Transpose to exercise a non-contiguous, non-square image.
    image = torch.linspace(0, 1, 2 * 3 * 24 * 16).reshape(2, 3, 24, 16).transpose(-1, -2)
    encoded = patchify(image, 4)
    restored = unpatchify(encoded, 16, 24, 4)
    display = patches_to_images(images_to_patches(image, 4), 16, 24, 4)
    builder = SeqBuilder(Tokenizer(), 4)
    single = encoded[0, :1]
    try:
        builder.build_t2i(single, single, 0.5, "tile", (2, 3))
        grid_result = "accepted"
    except (ValueError, AssertionError, RuntimeError) as exc:
        grid_result = type(exc).__name__
    x = torch.randn(1, 2, 6, 16, requires_grad=True)
    pos = torch.tensor([[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [3, 1, 2], [11, 2, 1]]])
    actual = NativeRoPE3D(16).apply(x, pos)
    expected = rotation_oracle(x, pos)
    vector = torch.randn_like(x)
    grad, = torch.autograd.grad((actual * vector).sum(), x)
    target_grad, = torch.autograd.grad((expected * vector).sum(), x)
    return {
        "image_shape": list(image.shape), "patch_shape": list(encoded.shape),
        "patch_roundtrip_max_abs": (image - restored).abs().max().item(),
        "normalized_roundtrip_max_abs": (image - display).abs().max().item(),
        "one_patch_claims_2x3": grid_result,
        "rope_output_max_abs": (actual - expected).abs().max().item(),
        "rope_gradient_max_abs": (grad - target_grad).abs().max().item(),
        "rope_norm_max_abs": (actual.norm(dim=-1) - x.norm(dim=-1)).abs().max().item(),
    }


def flow_probes():
    from pixelmini.flow import velocity_loss

    # A representable small prediction error, bf16 z close to one.
    pred = torch.zeros(1, 1, 1, dtype=torch.bfloat16, requires_grad=True)
    clean = torch.full_like(pred, 1 / 1024)
    noise = torch.ones_like(pred)
    t = torch.tensor([0.0625], dtype=torch.bfloat16)
    loss = velocity_loss(pred, clean, noise, t)
    loss.backward()
    # Broadcast denominator control already fixed on backup1126.
    grads = []
    for batch in (1, 4):
        scalar = torch.tensor(2.0, requires_grad=True)
        estimate = scalar.expand(batch, 3, 2)
        zero = torch.zeros_like(estimate)
        shared = velocity_loss(estimate, zero, zero, torch.ones(batch), torch.ones(3))
        shared.backward()
        grads.append(scalar.grad.item())
    oracle = ((pred.detach().double() - clean.double()) / t.double()).square().mean()
    return {
        "bf16_loss": loss.item(), "fp64_reference_loss": oracle.item(),
        "bf16_grad": pred.grad.item(),
        "fp64_reference_grad": (2 * (pred.detach().double() - clean.double()) / (t.double() ** 2)).item(),
        "shared_weight_parameter_gradient_b1_b4": grads,
    }


def make_model():
    from pixelmini.config import ModelConfig
    from pixelmini.model import MiniPixelUMM

    return MiniPixelUMM(ModelConfig(vocab_size=64, hidden_size=64, num_layers=2,
                                    num_heads=4, num_kv_heads=2, intermediate_size=128,
                                    head_dim=16, patch_size=4))


def routing(checkpoint, record):
    from pixelmini.generate import sample_image
    from pixelmini.sequence import SeqBuilder, pack_samples
    from pixelmini.train import ce_loss, flow_loss, forward_sample

    model = make_model()
    # A trained pixel head would have nonzero weights. Seed a synthetic head
    # so the generation loss exercises parameters behind the default zero head.
    with torch.no_grad():
        model.img_out.weight.normal_(std=0.01)
    b = SeqBuilder(Tokenizer(), 4)
    x = torch.rand(6, 48) * 2 - 1
    i2t = b.build_i2t(x, "which color", "green", (2, 3))
    t2i = b.build_t2i(x * 0.4, x, 0.6, "green tile", (2, 3))
    packed = pack_samples([i2t, t2i])
    nested = pack_samples([packed, i2t])
    flat = pack_samples([i2t, t2i, i2t])
    from pixelmini.attention import build_visibility_mask
    def visibility(sample):
        return build_visibility_mask(sample.sample_ids, sample.block_ids, sample.kinds)
    accidental = (visibility(nested) & ~visibility(flat)).sum()

    hid, mask = forward_sample(model, packed)
    boundary = i2t.token_ids.numel()
    solo, _ = forward_sample(model, i2t)
    cross_keys = mask[0, :boundary, boundary:].sum() + mask[0, boundary:, :boundary].sum()
    loop_mask = torch.zeros_like(mask[0])
    for i in range(len(loop_mask)):
        for j in range(len(loop_mask)):
            same = packed.sample_ids[i] == packed.sample_ids[j]
            previous = packed.block_ids[j] < packed.block_ids[i]
            within = packed.block_ids[j] == packed.block_ids[i] and (packed.kinds[i] == 1 or j <= i)
            loop_mask[i, j] = same and (previous or within)
    (ce_loss(model, hid, packed) + flow_loss(model, hid, packed)).backward()
    gnorm = {k: getattr(model.blocks[0], k).q.weight.grad.norm().item() for k in ["u", "g"]}

    # Capture the actual Q seen by SDPA and recompute its two-expert input.
    # No oracle calls implementation RoPE helpers.
    pos = packed.pos[None]
    embeds = torch.randn(1, pos.size(1), model.c.hidden_size)
    gen = packed.is_gen[None]
    block = model.blocks[0]
    with torch.no_grad():
        norm = torch.where(gen[..., None], block.g.norm1(embeds), block.u.norm1(embeds))
        q = torch.where(gen[..., None], block.g.q(norm), block.u.q(norm)).reshape(1, -1, 4, 16)
        q = torch.where(gen[..., None, None], block.g.q_norm(q), block.u.q_norm(q)).transpose(1, 2)
        q_ref = rotation_oracle(q, pos)
        captured = []
        sdpa = torch.nn.functional.scaled_dot_product_attention

        def recording(q_in, *args, **kwargs):
            captured.append(q_in.detach().clone())
            return sdpa(q_in, *args, **kwargs)

        with patch.object(torch.nn.functional, "scaled_dot_product_attention", recording):
            model(embeds, gen, pos, mask)
    # Kept entirely inside the temporary comparison directory.
    checkpoint_error = replay_digest = None
    if checkpoint:
        if record:
            with torch.no_grad():
                original_hidden = model(embeds, gen, pos, mask)
            torch.save({"weights": model.state_dict(), "embeds": embeds, "gen": gen,
                        "pos": pos, "keep": mask, "hidden": original_hidden}, checkpoint)
        fixture = torch.load(checkpoint, weights_only=True, map_location="cpu")
        replay = copy.deepcopy(model)
        replay.load_state_dict(fixture["weights"], strict=True)
        with torch.no_grad():
            replay_hidden = replay(fixture["embeds"], fixture["gen"], fixture["pos"], fixture["keep"])
        checkpoint_error = (replay_hidden - fixture["hidden"]).abs().max().item()
        replay_digest = hashlib.sha256(replay_hidden.contiguous().numpy().tobytes()).hexdigest()
    calls = []
    handle = model.register_forward_hook(lambda *_: calls.append(1))
    try:
        sampled = sample_image(model.eval(), b, "blue tile", (2, 3), steps=4, seed=SEED, cfg=2.5)
    finally:
        handle.remove()
    return {
        "packed_hidden_shape": list(hid.shape), "cross_sample_visible_pairs": int(cross_keys),
        "visibility_oracle_disagreements": int((mask[0] != loop_mask).sum()),
        "nested_extra_visible_pairs": int(accidental), "legacy_hidden_sha256": replay_digest,
        "old_checkpoint_hidden_max_abs": checkpoint_error,
        "isolated_vs_packed_prefix_max_abs": (solo - hid[:, :boundary]).abs().max().item(),
        "first_block_q_grad_norm": gnorm, "sdpa_q_oracle_max_abs": (captured[0] - q_ref).abs().max().item(),
        "cfg_steps": 4, "cfg_scale": 2.5, "cfg_backbone_calls": len(calls),
        "cfg_output_shape": list(sampled.shape), "cfg_output_all_finite": bool(sampled.isfinite().all()),
    }


@torch.inference_mode()
def throughput():
    from pixelmini.attention import build_visibility_mask

    model = make_model().eval()
    n = 96
    x = torch.randn(1, n, 64)
    gen = (torch.arange(n) >= n // 2)[None]
    pos = torch.zeros(1, n, 3, dtype=torch.long)
    pos[0, :48, 0] = torch.arange(48)
    pos[0, 48:, 0] = 48
    pos[0, 48:, 1] = torch.arange(48) // 8
    pos[0, 48:, 2] = torch.arange(48) % 8
    keep = build_visibility_mask(torch.zeros(n, dtype=torch.long), gen[0].long(), gen[0].long())
    for _ in range(WARMUP):
        model(x, gen, pos, keep)
    durations = []
    for _ in range(WINDOWS):
        start = time.perf_counter_ns()
        for _ in range(FORWARDS):
            model(x, gen, pos, keep)
        durations.append((time.perf_counter_ns() - start) / 1e9)
    return {"batch": 1, "tokens": n, "generation_tokens": 48, "warmups": WARMUP,
            "forwards_per_window": FORWARDS, "window_seconds": durations,
            "tokens_per_second": [n * FORWARDS / d for d in durations]}


@torch.inference_mode()
def guided_sampling():
    from pixelmini.generate import sample_image
    from pixelmini.sequence import SeqBuilder

    model = make_model().eval()
    model.img_out.weight.normal_(std=0.01)
    builder = SeqBuilder(Tokenizer(), 4)

    def sample():
        return sample_image(model, builder, "blue tile", (2, 3), steps=4, seed=SEED, cfg=2.5)

    for _ in range(2):
        sample()
    elapsed = []
    for _ in range(WINDOWS):
        start = time.perf_counter_ns()
        for _ in range(3):
            sample()
        elapsed.append((time.perf_counter_ns() - start) / 1e9)
    return {"warmups": 2, "images_per_window": 3, "window_seconds": elapsed,
            "milliseconds_per_image": [t * 1000 / 3 for t in elapsed]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Root containing pixelmini/")
    parser.add_argument("--checkpoint", type=Path, help="Temporary synthetic baseline replay fixture")
    parser.add_argument("--record-checkpoint", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    cpu = platform.machine()
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    result = {
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "device": "cpu", "cpu": cpu, "os": platform.platform(),
                        "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
                        "dtype": "float32 (bf16 only in cancellation probe)", "seed": SEED},
        "geometry": geometry(), "flow": flow_probes(), "routing": routing(args.checkpoint, args.record_checkpoint), "throughput": throughput(),
        "guided_sampling": guided_sampling(),
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
