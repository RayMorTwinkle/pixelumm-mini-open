"""Pixel-space flow matching (PixelUMM Sec.2.3, following JiT).

x-prediction head: corrupt clean x to z_t = (1-t)x + t*eps, predict x_hat,
loss on velocity v = (z_t - x_hat) / max(t, 0.05) vs v* = (z_t - x) / max(t, 0.05).
No explicit timestep conditioning — the net infers noise level from z_t.
"""
import torch

T_MIN = 0.05


def resolution_shift(H: int, W: int) -> float:
    """Official PixelUMM table (time_schedule.py): short edge <=256 -> 1.0,
    <=640 -> 2.0, <=960 -> 3.0. At 256^2 and below there is NO shift."""
    short = min(int(H), int(W))
    if short <= 256:
        return 1.0
    if short <= 640:
        return 2.0
    if short <= 960:
        return 3.0
    raise ValueError(f"short edge {short} > 960 unsupported")


def time_shift(t: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """s*t / (1 + (s-1)t) with s from resolution_shift (official formula)."""
    s = resolution_shift(H, W)
    return s * t / (1.0 + (s - 1.0) * t)


def sample_t(batch: int, device, logit_mean: float = 0.0,
             logit_std: float = 1.0) -> torch.Tensor:
    """Official PixelUMM/JiT: logit-normal noise time t = sigmoid(N(mean,std)).
    -inf raw maps to t=0 (clean-image conditional samples)."""
    raw = torch.randn(batch, device=device)
    t = torch.sigmoid(raw * logit_std + logit_mean)
    return torch.where(torch.isneginf(raw), torch.zeros_like(t), t)


def corrupt(x: torch.Tensor, t: torch.Tensor):
    """x: (B,N,D); t: (B,) -> z_t, eps."""
    eps = torch.randn_like(x)
    tb = t[:, None, None]
    return (1.0 - tb) * x + tb * eps, eps


def velocity_loss(x_hat: torch.Tensor, x: torch.Tensor, z_t: torch.Tensor,
                  t: torch.Tensor,
                  token_weights: torch.Tensor | None = None) -> torch.Tensor:
    """x_hat/x/z_t: (B,N,D); t: (B,) shared or (B,N) per-token.

    Per-token squared velocity error, then weighted mean. Official
    'sample' reduction = token_weights of 1/N_i per sub-sample so every
    packed image contributes its own mean (loss_reduction.py).
    """
    if x_hat.shape != x.shape or z_t.shape != x.shape or x.ndim != 3:
        raise ValueError("x_hat, x and z_t must have the same (B,N,D) shape")
    if t.shape not in (x.shape[:1], x.shape[:2]):
        raise ValueError("t must have shape (B,) or (B,N)")
    # The noised term cancels algebraically. Subtracting two rounded
    # velocities instead can erase a representable error and its gradient.
    dtype = torch.promote_types(torch.float32, torch.promote_types(x_hat.dtype, x.dtype))
    scale = t.to(dtype).clamp_min(T_MIN)
    if scale.ndim == 1:
        scale = scale[:, None]
    residual = (x_hat.to(dtype) - x.to(dtype)) / scale[..., None]
    sq = residual.square().mean(dim=-1)
    if token_weights is None:
        return sq.mean()
    w = token_weights.float()
    while w.ndim < sq.ndim:
        w = w[None]
    # Shared token weights must count once for every batch row.
    w = w.expand_as(sq)
    return (sq * w).sum() / w.sum().clamp_min(1e-8)


def sample_mean_token_weights(group_lens: torch.Tensor,
                              output_size: int) -> torch.Tensor:
    """Expand per-group 1/N weights to token weights (official
    loss_reduction.sample_mean_token_weights)."""
    w = torch.reciprocal(group_lens.float())
    return torch.repeat_interleave(w, group_lens, output_size=output_size)


def F_mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).pow(2).mean()


@torch.no_grad()
def euler_sample(x_hat_fn, n_tokens: int, patch_dim: int, steps: int = 30,
                 device="cpu", seed: int = 0) -> torch.Tensor:
    """Integrate z from t=1 -> 0 with Euler on velocity.

    x_hat_fn(z, t_scalar) -> predicted clean patches (N, patch_dim).
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    g = torch.Generator(device=device).manual_seed(seed)
    z = torch.randn(n_tokens, patch_dim, generator=g, device=device)
    ts = torch.linspace(1.0, T_MIN, steps, device=device)
    for i in range(steps):
        t = ts[i]
        x_hat = x_hat_fn(z, float(t))
        v = (z - x_hat) / max(float(t), T_MIN)
        dt = ts[i + 1] - t if i + 1 < steps else (0.0 - t)
        z = z + v * dt
    return z
