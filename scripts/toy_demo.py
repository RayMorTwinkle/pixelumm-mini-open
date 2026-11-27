"""运行无下载的像素／文本双路优化与采样检查。"""
import argparse
import json
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pixelmini.config import ModelConfig
from pixelmini.generate import greedy_answer, sample_image
from pixelmini.model import MiniPixelUMM
from pixelmini.patchify import patches_to_images
from pixelmini.toy import toy_pair
from pixelmini.train import ce_loss, flow_loss, forward_sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--seed", type=int, default=1126)
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("当前 PyTorch 无法使用 MPS，请选 --device cpu")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    config = ModelConfig.toy()
    model = MiniPixelUMM(config).to(args.device)
    builder, grid, packed = toy_pair(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    history = []
    # The zero-initialized pixel head opens the gradient path into the
    # generation expert after the first optimizer step.
    for _ in range(2):
        hidden, keep = forward_sample(model, packed)
        ce = ce_loss(model, hidden, packed)
        flow = flow_loss(model, hidden, packed)
        optimizer.zero_grad(set_to_none=True)
        (ce + flow).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        history.append(dict(ce=ce.item(), flow=flow.item(), grad_norm=norm.item()))
        optimizer.step()

    cross_sample = packed.sample_ids[:, None] != packed.sample_ids[None, :]
    if keep[0].cpu()[cross_sample].any():
        raise RuntimeError("packed 样本之间出现可见连接")

    model.eval()
    generated = sample_image(model, builder, "红绿蓝竖条纹", grid, steps=3, cfg=2.0, seed=args.seed)
    image = patches_to_images(generated[None], 8, 12, config.patch_size)
    answer = greedy_answer(model, builder, packed.gen_target, grid, "颜色？", max_new=3)
    if image.shape != (1, 3, 8, 12) or not torch.isfinite(image).all():
        raise RuntimeError("输出图像的形状或数值无效")
    print(json.dumps({"device": args.device, "seed": args.seed, "parameters": sum(
        p.numel() for p in model.parameters()), "packed_length": len(packed.token_ids),
        "steps": history, "image_shape": list(image.shape), "decoded_text": answer,
        "scope": "随机初始化、合成图像；仅验证计算路径"}, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
