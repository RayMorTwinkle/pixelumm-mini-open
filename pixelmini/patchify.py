"""Non-overlapping pixel patches in row-major grid order (channels first per patch)."""
import torch


def _grid_size(height: int, width: int, p: int) -> tuple[int, int]:
    if min(height, width, p) < 1 or height % p or width % p:
        raise ValueError(f"image {height}x{width} must tile exactly with positive patch size {p}")
    return height // p, width // p


def patchify(images: torch.Tensor, p: int = 16) -> torch.Tensor:
    """(B,C,H,W) -> (B,H/p * W/p,C*p*p). Supports strided images."""
    if images.ndim != 4:
        raise ValueError("images must have shape (B,C,H,W)")
    b, c, height, width = images.shape
    h, w = _grid_size(height, width, p)
    x = images.reshape(b, c, h, p, w, p)
    return x.permute(0, 2, 4, 1, 3, 5).reshape(b, h * w, c * p * p)


def unpatchify(patches: torch.Tensor, H: int, W: int, p: int = 16) -> torch.Tensor:
    """(B,N,C*p*p) -> (B,C,H,W). Inverse of patchify."""
    if patches.ndim != 3:
        raise ValueError("patches must have shape (B,N,C*p*p)")
    b, n, d = patches.shape
    h, w = _grid_size(H, W, p)
    if n != h * w or d == 0 or d % (p * p):
        raise ValueError(f"patch tensor {tuple(patches.shape)} does not fit a {h}x{w} grid at p={p}")
    c = d // (p * p)
    x = patches.reshape(b, h, w, c, p, p)
    return x.permute(0, 3, 1, 4, 2, 5).reshape(b, c, H, W)


def images_to_patches(images: torch.Tensor, p: int = 16) -> torch.Tensor:
    """(B,3,H,W) float [0,1] -> (B,N,p*p*3) normalised to [-1,1]."""
    return patchify(images * 2.0 - 1.0, p)


def patches_to_images(patches: torch.Tensor, H: int, W: int, p: int = 16) -> torch.Tensor:
    """(B,N,p*p*3) in [-1,1] -> (B,3,H,W) float [0,1], clamped."""
    img = unpatchify(patches, H, W, p)
    return ((img + 1.0) / 2.0).clamp(0, 1)
