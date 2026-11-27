"""ChatML sequence construction (PixelUMM Sec.2.2, Fig.4, image-only).

Builds packed samples: token ids / pixel-patch embeddings + per-token
metadata (route, block id, kind, 3-axis position, loss targets).

Block layout:
  I2T: [system text] [user pre-text] [clean patches=VISUAL] [question text]
       [assistant answer text=loss]
  T2I: [system text] [user prompt text incl. assistant header +
       <|vision_start|>] [noisy patches=VISUAL, generation target, last]
"""
from dataclasses import dataclass

import torch

from .attention import TEXT, VISUAL

SYSTEM = "You are a helpful assistant."


@dataclass
class Sample:
    token_ids: torch.Tensor        # (S,) long; -1 on visual positions
    patch_vals: torch.Tensor       # (S, patch_dim) float; 0 on text
    is_gen: torch.Tensor           # (S,) bool — generation route
    block_ids: torch.Tensor        # (S,)
    kinds: torch.Tensor            # (S,) TEXT/VISUAL
    pos: torch.Tensor              # (S,3)
    ce_target: torch.Tensor        # (S,) long; -100 = no loss
    sample_ids: torch.Tensor | None = None   # (S,) which packed sub-sample
    gen_target: torch.Tensor | None = None   # (M, patch_dim) clean pixels,
                                             # rows aligned with is_gen positions
    gen_t: torch.Tensor | None = None        # (M,) per-position corruption level


def pack_samples(samples: list["Sample"]) -> Sample:
    """Concatenate sub-samples into one packed row.

    block_ids/pos restart per sub-sample — sample_ids is what separates them
    in the visibility mask. gen_target rows align with is_gen positions in
    sequence order.
    """
    if not samples:
        raise ValueError("pack_samples requires at least one sample")
    sid = []
    next_id = 0
    for sample in samples:
        if sample.sample_ids is None:
            sid.append(torch.full_like(sample.token_ids, next_id))
            next_id += 1
        else:
            # Repacking a packed row must preserve its attention boundaries.
            labels, inverse = sample.sample_ids.unique(return_inverse=True)
            sid.append(inverse + next_id)
            next_id += labels.numel()
    gt = [s.gen_target for s in samples if s.gen_target is not None]
    gt_t = [s.gen_t for s in samples if s.gen_t is not None]
    return Sample(
        token_ids=torch.cat([s.token_ids for s in samples]),
        patch_vals=torch.cat([s.patch_vals for s in samples]),
        is_gen=torch.cat([s.is_gen for s in samples]),
        block_ids=torch.cat([s.block_ids for s in samples]),
        kinds=torch.cat([s.kinds for s in samples]),
        pos=torch.cat([s.pos for s in samples]),
        ce_target=torch.cat([s.ce_target for s in samples]),
        sample_ids=torch.cat(sid),
        gen_target=torch.cat(gt) if gt else None,
        gen_t=torch.cat(gt_t) if gt_t else None,
    )


class SeqBuilder:
    def __init__(self, tokenizer, patch_size: int = 16):
        self.tok = tokenizer
        self.p = patch_size
        self.vs = tokenizer.convert_tokens_to_ids("<|vision_start|>")
        self.ve = tokenizer.convert_tokens_to_ids("<|vision_end|>")
        self.im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")

    def _check_patches(self, patches: torch.Tensor, grid_hw: tuple[int, int]):
        gh, gw = grid_hw
        expected = (gh * gw, 3 * self.p ** 2)
        if min(gh, gw, self.p) < 1 or patches.shape != expected:
            raise ValueError(f"grid {gh}x{gw} at patch size {self.p} requires {expected}, got {tuple(patches.shape)}")

    def _enc(self, s: str) -> list[int]:
        return self.tok.encode(s, add_special_tokens=False)

    def _sys_user_prefix(self) -> list[int]:
        return self._enc(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n")

    def build_i2t(self, patches: torch.Tensor, question: str, answer: str | None,
                  grid_hw: tuple[int, int]) -> Sample:
        self._check_patches(patches, grid_hw)
        ids: list[int] = []
        blocks, kinds, pos = [], [], []
        ce = []
        t_cur = 0
        blk = 0

        def add_text(text_ids, loss: bool):
            nonlocal t_cur, blk
            for tid in text_ids:
                ids.append(tid)
                blocks.append(blk)
                kinds.append(TEXT)
                pos.append((t_cur, 0, 0))
                ce.append(tid if loss else -100)
                t_cur += 1
            blk += 1

        # block0: system+user pre-text (no loss)
        add_text(self._sys_user_prefix() + [self.vs], loss=False)
        b0_len = len(ids)
        # block1: clean patches (visual, bidirectional)
        gh, gw = grid_hw
        for i in range(gh):
            for j in range(gw):
                ids.append(-1)
                blocks.append(blk)
                kinds.append(VISUAL)
                pos.append((t_cur, i, j))
                ce.append(-100)
        t_cur += 1
        blk += 1
        # block2: vision_end + question + im_end + assistant header
        add_text([self.ve] + self._enc(f"{question}<|im_end|>\n<|im_start|>assistant\n"), loss=False)
        # block3: answer + im_end (loss); skip entirely when answer=None (decode mode)
        if answer is not None:
            add_text(self._enc(answer) + [self.im_end], loss=True)

        n_img = gh * gw
        patch_vals = torch.zeros(len(ids), patches.shape[-1])
        # image tokens sit right after the first block
        patch_vals[b0_len:b0_len + n_img] = patches

        return Sample(
            token_ids=torch.tensor(ids, dtype=torch.long),
            patch_vals=patch_vals,
            is_gen=torch.zeros(len(ids), dtype=torch.bool),
            block_ids=torch.tensor(blocks),
            kinds=torch.tensor(kinds),
            pos=torch.tensor(pos),
            ce_target=torch.tensor(ce, dtype=torch.long),
        )

    def build_t2i(self, noisy_patches: torch.Tensor, clean_patches: torch.Tensor,
                  t: float, caption: str, grid_hw: tuple[int, int]) -> Sample:
        """noisy_patches/clean_patches: (N, patch_dim). t scalar in (0,1]."""
        self._check_patches(noisy_patches, grid_hw)
        self._check_patches(clean_patches, grid_hw)
        prompt = ("Generate a high-quality image based on the following description: "
                  f"{caption}")
        ids: list[int] = []
        blocks, kinds, pos, ce = [], [], [], []
        t_cur = 0
        blk = 0

        # block0: system + user prompt + im_end + assistant header + vision_start
        prefix = (self._sys_user_prefix() + self._enc(f"{prompt}<|im_end|>\n")
                  + self._enc("<|im_start|>assistant\n") + [self.vs])
        for tid in prefix:
            ids.append(tid)
            blocks.append(blk)
            kinds.append(TEXT)
            pos.append((t_cur, 0, 0))
            ce.append(-100)
            t_cur += 1
        blk += 1

        # block1: noisy target patches (generation route, last block)
        gh, gw = grid_hw
        n_img = gh * gw
        for i in range(gh):
            for j in range(gw):
                ids.append(-1)
                blocks.append(blk)
                kinds.append(VISUAL)
                pos.append((t_cur, i, j))
                ce.append(-100)
        t_cur += 1

        patch_vals = torch.zeros(len(ids), noisy_patches.shape[-1])
        b0_len = len(prefix)
        patch_vals[b0_len:b0_len + n_img] = noisy_patches

        is_gen = torch.zeros(len(ids), dtype=torch.bool)
        is_gen[b0_len:b0_len + n_img] = True

        return Sample(
            token_ids=torch.tensor(ids, dtype=torch.long),
            patch_vals=patch_vals,
            is_gen=is_gen,
            block_ids=torch.tensor(blocks),
            kinds=torch.tensor(kinds),
            pos=torch.tensor(pos),
            ce_target=torch.tensor(ce, dtype=torch.long),
            gen_target=clean_patches,
            gen_t=torch.full((n_img,), float(t)),
        )


def gen_spans(sample: Sample) -> list[tuple[int, int, int]]:
    """Contiguous is_gen runs -> (start_idx, gh, gw) for the conv out-head."""
    spans = []
    is_gen = sample.is_gen
    pos = sample.pos
    i, n = 0, is_gen.shape[0]
    while i < n:
        if not is_gen[i]:
            i += 1
            continue
        j = i
        while j < n and is_gen[j]:
            j += 1
        hw = pos[i:j, 1:]
        spans.append((i, int(hw[:, 0].max()) + 1, int(hw[:, 1].max()) + 1))
        i = j
    return spans


def collate_single(sample: Sample):
    """Add batch dim B=1."""
    return {k: (v[None] if isinstance(v, torch.Tensor) else v)
            for k, v in vars(sample).items()}
