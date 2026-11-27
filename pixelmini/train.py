"""Training loop for smoke tests (B=1 sequences, AdamW, clip 0.2)."""
import math
import time

import torch
import torch.nn.functional as F

from .attention import build_visibility_mask
from .flow import (corrupt, sample_mean_token_weights, sample_t, time_shift,
                   velocity_loss)
from .sequence import Sample, gen_spans


def forward_sample(model, sample: Sample):
    """Run one packed sample (B=1). Returns (hidden, keep_mask)."""
    dev = next(model.parameters()).device
    ids = sample.token_ids[None].to(dev)
    pv = sample.patch_vals[None].to(device=dev, dtype=model.img_und_proj.weight.dtype)
    is_gen = sample.is_gen[None].to(dev)
    pos = sample.pos[None].to(dev)

    S = ids.shape[1]
    embeds = torch.zeros(1, S, model.c.hidden_size, device=dev,
                         dtype=next(model.parameters()).dtype)
    is_text = ids >= 0
    embeds[is_text] = model.embed_text(ids[is_text])
    is_vis = ~is_text
    clean = is_vis & ~is_gen
    noisy = is_vis & is_gen
    if clean.any():
        embeds[clean] = model.embed_clean_patches(pv[clean]).to(embeds.dtype)
    if noisy.any():
        embeds[noisy] = model.embed_noisy_patches(pv[noisy]).to(embeds.dtype)

    sid = sample.sample_ids
    if sid is None:
        sid = torch.zeros(S, dtype=torch.long)
    keep = build_visibility_mask(
        sid.to(dev),
        sample.block_ids.to(dev), sample.kinds.to(dev))[None]
    hidden = model(embeds, is_gen, pos, keep)
    return hidden, keep


def ce_loss(model, hidden, sample: Sample) -> torch.Tensor | None:
    dev = hidden.device
    tgt = sample.ce_target.to(dev)
    # An answer token is predicted by its predecessor in the same sub-sample.
    loss_pos = tgt[1:] != -100
    if sample.sample_ids is not None:
        sid = sample.sample_ids.to(dev)
        loss_pos = loss_pos & (sid[:-1] == sid[1:])
    if not loss_pos.any():
        return None
    pred_pos = torch.nonzero(loss_pos).squeeze(-1)
    mask = torch.zeros(hidden.shape[1], dtype=torch.bool, device=dev)
    mask[pred_pos] = True
    logits = model.text_logits(hidden[0], mask)          # (M, V)
    targets = tgt[pred_pos + 1]
    return F.cross_entropy(logits.float(), targets)


def flow_loss(model, hidden, sample: Sample) -> torch.Tensor | None:
    if sample.gen_target is None:
        return None
    dev = hidden.device
    x = sample.gen_target.to(dev)[None]                  # (1,M,D) clean
    gen_pos = sample.is_gen.to(dev)
    z_t = sample.patch_vals[sample.is_gen].to(dev)[None] # (1,M,D) noisy
    t = sample.gen_t.to(dev)[None]                       # (1,M) per-token
    x_hat = model.patch_pred(hidden[0], gen_pos,
                             gen_spans(sample))[None]    # (1,M,D)
    # official 'sample' reduction: each packed sub-sample contributes its own
    # mean (weight 1/N_i per token); single-sample -> plain mean
    if sample.sample_ids is not None:
        sid_gen = sample.sample_ids.to(dev)[gen_pos]
        counts = torch.zeros(int(sample.sample_ids.max()) + 1, device=dev)
        counts.scatter_add_(0, sid_gen, torch.ones_like(sid_gen, dtype=torch.float))
        w = 1.0 / counts[sid_gen]
    else:
        w = None
    return velocity_loss(x_hat, x, z_t, t, w)


def make_t2i_sample(builder, patches_clean, caption, grid_hw, image_size, dev,
                    cfg_drop_prob: float = 0.1):
    """Corrupt clean patches at a shifted random t, build T2I sample.

    Official: logit-normal t -> resolution-table shift; 10% of samples drop
    the text condition (empty caption) for classifier-free guidance.
    """
    t = time_shift(sample_t(1, dev), image_size, image_size)
    z, _ = corrupt(patches_clean[None].to(dev), t)
    if torch.rand(()) < cfg_drop_prob:
        caption = ""
    return builder.build_t2i(z[0].cpu(), patches_clean, float(t), caption, grid_hw)


class EMA:
    """Exponential moving average of weights (JiT uses 0.9999/0.9996;
    short smoke runs need a faster decay like 0.99 to see an effect)."""

    def __init__(self, model, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone()
                       for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach(),
                                                 alpha=1 - self.decay)

    @torch.no_grad()
    def copy_to(self, model):
        """Load shadow weights into model; returns backup state dict."""
        backup = {k: v.detach().clone()
                  for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        return backup


def train(model, samples, steps: int, lr: float, log_every: int = 10,
          grad_clip: float = 0.2, loss_weights=(1.0, 1.0), device="mps",
          seed: int = 0, ema_decay: float = 0.0):
    """samples: iterable of callables -> Sample (built on the fly)."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                            eps=1e-8, weight_decay=0.0)
    ema = EMA(model, ema_decay) if ema_decay > 0 else None
    hist = {"ce": [], "flow": [], "total": [], "t": []}
    t0 = time.time()
    for step in range(1, steps + 1):
        s = samples[step % len(samples)]()
        hidden, _ = forward_sample(model, s)
        lc = ce_loss(model, hidden, s)
        lf = flow_loss(model, hidden, s)
        loss = 0.0
        if lc is not None:
            loss = loss + loss_weights[0] * lc
        if lf is not None:
            loss = loss + loss_weights[1] * lf
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        if ema is not None:
            ema.update(model)
        hist["ce"].append(float(lc.detach()) if lc is not None else math.nan)
        hist["flow"].append(float(lf.detach()) if lf is not None else math.nan)
        hist["total"].append(float(loss.detach()))
        if step % log_every == 0 or step == 1:
            el = time.time() - t0
            # mean over recent window so alternating-sample runs show both losses
            rce = [v for v in hist["ce"][-log_every:] if not math.isnan(v)]
            rflow = [v for v in hist["flow"][-log_every:] if not math.isnan(v)]
            ce_s = f"{sum(rce) / len(rce):.4f}" if rce else "nan"
            flow_s = f"{sum(rflow) / len(rflow):.4f}" if rflow else "nan"
            print(f"step {step:>4}  total={hist['total'][-1]:.4f}  "
                  f"ce={ce_s}  flow={flow_s}  "
                  f"gnorm={gn:.2f}  {el/step:.2f}s/it")
    if ema is not None:
        hist["ema"] = ema.shadow
    return hist
