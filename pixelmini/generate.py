"""Greedy text decoding and image sampling for smoke evaluation."""
import torch

from .attention import TEXT
from .sequence import Sample, gen_spans
from .train import forward_sample


@torch.no_grad()
def greedy_answer(model, builder, patches, grid_hw, question,
                  max_new: int = 48, device="cpu") -> str:
    """Run the I2T prefix then greedily decode until <|im_end|>."""
    s = builder.build_i2t(patches, question, None, grid_hw)  # decode mode
    ids = s.token_ids.tolist()
    blocks = s.block_ids.tolist()
    kinds = s.kinds.tolist()
    pos = s.pos.tolist()
    pv = [row for row in s.patch_vals]
    t_cur = pos[-1][0] + 1
    cur_blk = blocks[-1]
    prompt_len = len(ids)
    pad_row = torch.zeros(s.patch_vals.shape[-1])

    for _ in range(max_new):
        sample = Sample(
            token_ids=torch.tensor(ids),
            patch_vals=torch.stack(pv),
            is_gen=torch.zeros(len(ids), dtype=torch.bool),
            block_ids=torch.tensor(blocks),
            kinds=torch.tensor(kinds),
            pos=torch.tensor(pos),
            ce_target=torch.full((len(ids),), -100),
        )
        hidden, _ = forward_sample(model, sample)
        last = torch.zeros(hidden.shape[1], dtype=torch.bool, device=hidden.device)
        last[-1] = True
        logits = model.text_logits(hidden[0], last)[0]
        nxt = int(logits.argmax())
        ids.append(nxt)
        blocks.append(cur_blk)
        kinds.append(TEXT)
        pos.append((t_cur, 0, 0))
        pv.append(pad_row)
        t_cur += 1
        if nxt == builder.im_end:
            break
    return builder.tok.decode(ids[prompt_len:], skip_special_tokens=True)


@torch.no_grad()
def sample_image(model, builder, caption: str, grid_hw, steps: int = 30,
                 seed: int = 0, device="cpu", cfg: float = 0.0,
                 cfg_caption: str = "") -> torch.Tensor:
    """Euler-integrate the flow from pure noise -> image patches.

    cfg > 1 enables classifier-free guidance (official default 3.5):
    v = v_uncond + cfg * (v_cond - v_uncond), uncond = empty caption.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    gh, gw = grid_hw
    n = gh * gw
    pd = model.c.patch_dim
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, pd, generator=g)

    ts = torch.linspace(1.0, 0.05, steps)

    def _v(zt, t, cap):
        s = builder.build_t2i(zt, torch.zeros_like(zt), t, cap, grid_hw)
        hidden, _ = forward_sample(model, s)
        x_hat = model.patch_pred(hidden[0], s.is_gen.to(hidden.device),
                                 gen_spans(s))
        return (zt - x_hat.cpu()) / max(t, 0.05)

    for i, t in enumerate(ts):
        t = float(t)
        v = _v(z, t, caption)
        if cfg > 1.0:
            uncond = _v(z, t, cfg_caption)
            v = uncond + cfg * (v - uncond)
        dt = float(ts[i + 1] - t) if i + 1 < steps else (0.0 - t)
        z = z + v * dt
    return z
