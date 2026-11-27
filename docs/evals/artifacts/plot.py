"""Render the paired CPU timing windows in the report (optional matplotlib)."""
import argparse
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    folder = Path(__file__).resolve().parent
    parser.add_argument("--data", type=Path, default=folder)
    parser.add_argument("--out", type=Path, default=folder.parent / "cpu-windows.png")
    parser.add_argument("--font", type=Path, help="A font containing Simplified Chinese glyphs")
    args = parser.parse_args()
    font = FontProperties(fname=args.font) if args.font else FontProperties(
        family=["PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", "sans-serif"])
    stages = ["baseline", "refactor"]
    raw = [json.loads((args.data / (stage + ".json")).read_text())["probe_runs"] for stage in stages]
    colors = ["#926b48", "#176980"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), dpi=160)
    fig.set_facecolor("#faf9f6")
    fig.subplots_adjust(left=.09, right=.975, top=.70, bottom=.22, wspace=.39)
    fig.text(.035, .90, "同一颗 CPU 上的两种开销", fontproperties=font, fontsize=21, color="#212f36")
    fig.text(.035, .80, "每个点代表一个计时窗，竖线为中位数。两端按 A–B–B–A 顺序运行。",
             fontproperties=font, fontsize=11, color="#506068")
    panels = [("throughput", "tokens_per_second", "单次混合主干前向", "千 token / 秒", 1_000),
              ("guided_sampling", "milliseconds_per_image", "完整四步 CFG 玩具采样", "毫秒 / 张", 1)]
    for ax, (field, metric, title, unit, scale) in zip(axes, panels):
        ax.set_facecolor("#faf9f6")
        for row, runs in enumerate(raw):
            values = [x / scale for run in runs for x in run[field][metric]]
            ranked = sorted(values)
            offsets = [((i % 4) - 1.5) * .055 for i in range(len(ranked))]
            ax.scatter(ranked, [1 - row + y for y in offsets], s=34, color=colors[row],
                       edgecolors="#faf9f6", linewidths=.5, zorder=2)
            median = statistics.median(ranked)
            ax.vlines(median, 1 - row - .17, 1 - row + .17, color="#233840", lw=2.2, zorder=3)
        ax.set_title(title, loc="left", fontproperties=font, fontsize=14, pad=12, color="#233840")
        ax.set_xlabel(unit, fontproperties=font, color="#506068")
        ax.set_yticks([1, 0], ["基线", "重构"], fontproperties=font)
        ax.set_ylim(-.50, 1.5)
        ax.grid(axis="x", color="#d9deda", linewidth=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=5, labelcolor="#506068")
    fig.savefig(args.out, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
