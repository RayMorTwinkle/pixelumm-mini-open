"""Generalised causal attention mask (PixelUMM Fig.5, image-only subset).

Rules:
  - tokens see only their own packed sample;
  - a token in block i sees every token in blocks j < i;
  - inside a block: text blocks are causal (j <= i), visual blocks are
    bidirectional (any j);
  - the generation target is always the last (visual) block of a sample, so
    preceding clean context can never attend into it.
"""
import torch

TEXT, VISUAL = 0, 1


def build_visibility_mask(sample_ids: torch.Tensor,
                          block_ids: torch.Tensor,
                          kinds: torch.Tensor) -> torch.Tensor:
    """Return boolean keep-mask (S, S): True = query row i may attend key j.

    sample_ids, block_ids: (S,) ints, block_ids strictly increasing within a
    sample. kinds: (S,) TEXT or VISUAL.
    """
    S = sample_ids.shape[0]
    same_sample = sample_ids[:, None] == sample_ids[None, :]
    bi = block_ids[:, None]
    bj = block_ids[None, :]
    earlier_block = bj < bi
    same_block = bj == bi
    idx = torch.arange(S, device=sample_ids.device)
    causal_in_block = idx[None, :] <= idx[:, None]
    is_text_block = (kinds[:, None] == TEXT)
    within = same_block & (is_text_block & causal_in_block | ~is_text_block)
    return same_sample & (earlier_block | within)


def additive_mask(keep: torch.Tensor) -> torch.Tensor:
    """bool keep-mask (S,S) -> additive float mask for SDPA (0 / -inf)."""
    neg = torch.finfo(torch.float32).min
    return torch.zeros_like(keep, dtype=torch.float32).masked_fill(~keep, neg)
