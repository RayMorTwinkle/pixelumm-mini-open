"""Native 3-axis RoPE for temporal, row and column coordinates."""
import torch


def _axis_cos_sin(pos: torch.Tensor, dim: int, theta: float):
    freq = torch.arange(0, dim, 2, device=pos.device, dtype=torch.float32) / dim
    inv = 1.0 / (theta ** freq)
    phase = pos.float()[..., None] * inv
    phase = torch.cat((phase, phase), dim=-1)
    return phase.cos(), phase.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    real, imag = x.chunk(2, dim=-1)
    return torch.cat((-imag, real), dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                 legacy: bool = False) -> torch.Tensor:
    """Rotate the real/imaginary pairs within each axis. Tables broadcast over heads."""
    if legacy:
        rotated = _rotate_half(x)
    else:
        spatial = x.size(-1) // 4
        axes = x.split((2 * spatial, spatial, spatial), dim=-1)
        rotated = torch.cat([_rotate_half(axis) for axis in axes], dim=-1)
    return x * cos + rotated * sin


class NativeRoPE3D:
    """Applies 3-axis rotary to q/k of shape (B, heads, S, head_dim)."""

    def __init__(self, head_dim: int, theta_t: float = 1e6, theta_hw: float = 1e4,
                 legacy: bool = False):
        if head_dim <= 0 or head_dim % 8:
            raise ValueError("head_dim must be a positive multiple of 8 for 3-axis RoPE")
        self.d_t = head_dim // 2
        self.d_h = self.d_w = head_dim // 4
        self.theta_t = theta_t
        self.theta_hw = theta_hw
        self.legacy = legacy

    def cos_sin(self, pos: torch.Tensor):
        """Return concatenated axis tables, each of shape (..., head_dim)."""
        ct, st = _axis_cos_sin(pos[..., 0], self.d_t, self.theta_t)
        ch, sh = _axis_cos_sin(pos[..., 1], self.d_h, self.theta_hw)
        cw, sw = _axis_cos_sin(pos[..., 2], self.d_w, self.theta_hw)
        return torch.cat((ct, ch, cw), dim=-1), torch.cat((st, sh, sw), dim=-1)

    def apply(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """x: (B, heads, S, head_dim); pos: (B, S, 3)."""
        cos, sin = self.cos_sin(pos)
        return apply_rotary(x, cos[:, None].to(x.dtype), sin[:, None].to(x.dtype),
                            legacy=self.legacy)
