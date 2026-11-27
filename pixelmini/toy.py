"""Offline fixtures for exercising the two image/text routes without model files."""
import re

import torch

from .config import ModelConfig
from .patchify import images_to_patches
from .sequence import SeqBuilder, pack_samples


class ToyTokenizer:
    """UTF-8 bytes occupy IDs 0..255. Four ChatML markers have their own IDs."""

    special_ids = {token: 256 + i for i, token in enumerate(
        ("<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>"))}
    marker = re.compile("(" + "|".join(map(re.escape, special_ids)) + ")")

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.special_ids[token]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        for word in self.marker.split(text):
            if word in self.special_ids:
                ids.append(self.special_ids[word])
            else:
                ids.extend(word.encode("utf-8"))
        return ids

    def decode(self, ids, skip_special_tokens=True) -> str:
        markers = {idx: token.encode() for token, idx in self.special_ids.items()}
        parts = [bytes((idx,)) if idx < 256 else markers[idx] for idx in ids
                 if idx < 256 or not skip_special_tokens]
        return b"".join(parts).decode("utf-8", errors="replace")


def toy_pair(seed: int = 1126):
    """An 8x12 RGB stripe pattern and its two complementary supervision tasks."""
    c = ModelConfig.toy()
    stripes = torch.arange(12) // 4
    image = torch.nn.functional.one_hot(stripes, 3).T.float()[None, :, None, :].expand(1, 3, 8, 12)
    clean = images_to_patches(image, c.patch_size)[0]
    rng = torch.Generator().manual_seed(seed)
    noisy = 0.5 * (clean + torch.randn(clean.shape, generator=rng))
    builder = SeqBuilder(ToyTokenizer(), c.patch_size)
    grid = (2, 3)
    i2t = builder.build_i2t(clean, "颜色？", "红绿蓝", grid)
    t2i = builder.build_t2i(noisy, clean, 0.5, "红绿蓝竖条纹", grid)
    return builder, grid, pack_samples([i2t, t2i])
