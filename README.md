<div align="center">

# ✳️ PixelUMM Mini

### 让像素和文字，在同一个 Transformer 里相遇。

看懂一张图，也试着画出一张图：一份可以亲手拆开、运行和验证的 PyTorch 多模态研究复现。

[![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-4C9B83?style=for-the-badge)](LICENSE)
[![在线体验](https://img.shields.io/badge/GitHub_Pages-在线体验-5B69D6?style=for-the-badge&logo=github&logoColor=white)](https://raymortwinkle.github.io/pixelumm-mini-open/)
[![中文宣传片](https://img.shields.io/badge/中文宣传片-点击观看-E58965?style=for-the-badge&logo=youtube&logoColor=white)](https://raymortwinkle.github.io/pixelumm-mini-open/media/promo.mp4)
[![Star](https://img.shields.io/badge/喜欢这个项目-给个_Star-F2B84B?style=for-the-badge&logo=github&logoColor=white)](https://github.com/RayMorTwinkle/pixelumm-mini-open)

**[✨ 在线交互体验站](https://raymortwinkle.github.io/pixelumm-mini-open/) · [🎬 观看中文宣传片](https://raymortwinkle.github.io/pixelumm-mini-open/media/promo.mp4) · [🚀 3 分钟上手](#quickstart) · [📊 实测对比](#evaluation) · [🏗️ 核心架构](#architecture)**

</div>

<div align="center">

<a href="https://raymortwinkle.github.io/pixelumm-mini-open/media/promo.mp4"><img src="docs/media/showcase-1.png" alt="PixelUMM Mini 中文宣传片封面：像素也能读写" width="100%"></a>

**▶ 点击封面观看中文宣传片** · [进入在线交互体验站 ↗](https://raymortwinkle.github.io/pixelumm-mini-open/)

<video controls playsinline preload="metadata" poster="docs/media/poster.jpg" src="https://raymortwinkle.github.io/pixelumm-mini-open/media/promo.mp4">
  <track kind="captions" srclang="zh-CN" label="简体中文" src="docs/media/promo.zh-CN.vtt">
  您的浏览器不支持视频播放，请使用下方链接观看。
</video>

<sub>如果 GitHub 页面没有显示播放器，可直接<a href="https://raymortwinkle.github.io/pixelumm-mini-open/media/promo.mp4">打开视频</a>，或在<a href="https://raymortwinkle.github.io/pixelumm-mini-open/#film">展示站</a>观看。</sub>

</div>

<table>
  <tr>
    <td align="center"><img src="docs/media/showcase-2.png" alt="宣传片中展示注意力可见性矩阵的画面" width="100%"><br><b>👀 谁能看见谁？</b><br>把注意力掩码的边界摊开来看</td>
    <td align="center"><img src="docs/media/showcase-3.png" alt="宣传片中介绍本地复现的画面" width="100%"><br><b>🧪 从验证开始</b><br>亲手检查形状、可见性和梯度</td>
  </tr>
</table>

## 💡 为什么做它？

一张图片进入语言模型之后，像素究竟去了哪里？如果同一个模型既要回答关于图片的问题，又要根据文字生成图片，两条路又是怎样汇合的？

PixelUMM Mini 把这些问题变成可以动手追踪的代码：将 RGB 图像切成块，让干净图块、含噪图块和文字进入同一个 decoder-only Transformer，分别走向理解和生成。🔍 打开[交互实验台](https://raymortwinkle.github.io/pixelumm-mini-open/)，先看一眼它们如何流动。

## ✨ 核心亮点

- 🖼️ **一套骨干，两条路径**：干净图块参与看图回答，含噪图块参与像素预测；图文在共享注意力中相遇。
- 🧭 **双专家分工**：文字与干净图块走理解专家，含噪图块走生成专家，再按位置选择对应结果。
- 🧩 **位置和边界看得见**：时间、行、列分别参与旋转位置编码；打包样本用掩码隔开，避免跨样本相互可见。
- 🧪 **能跑，也能查**：玩具脚本完成联合更新、CFG 采样与贪心文本解码；[探针和原始数据](docs/evals/artifacts/comparison.json)让关键改动可以复核。
- 🔌 **留好完整尺寸接口**：提供 `ModelConfig.qwen3_0p6b()` 和 `init_from_qwen3(hf_model)`，可接入自行取得的 Qwen3-0.6B 参数。

> **先说清楚：**默认演示使用随机初始化的微型模型、字节词表和合成条纹，只验证计算路径。它不是已经训练好的图像生成或问答模型；输出的语义质量需要另行训练和评测。

<a name="architecture"></a>
## 🏗️ 工作原理

一张图先切成 RGB 块，再和文字一起组成序列。不同位置选用不同专家，经过同一次带掩码的共享注意力，最后分别预测回答词元或干净像素。

```mermaid
flowchart LR
    T[文字词元] --> E[词嵌入]
    C[干净 RGB 图块] --> U[理解侧投影]
    N[含噪 RGB 图块] --> G[生成侧投影]
    E --> Q[双专家 Q / K / V]
    U --> Q
    G --> Q
    Q --> R[时间 / 行 / 列位置旋转]
    R --> A[共享自注意力 + 可见性掩码]
    A --> F[按位置选择专家输出与前馈参数]
    F --> L[回答词元 · 交叉熵]
    F --> P[干净像素预测 · 速度损失]
```

<details>
<summary><b>🔎 想再往里看一层？</b></summary>

- 同一样本内，后面的块可以看前面的块；文本块内部因果，视觉块内部双向。样本编号阻断跨样本连接，嵌套打包也保留边界。
- 当前实现先计算两套投影与前馈结果，再按位置选择；所有位置共享一次带可见性掩码的 SDPA。
- 新训练默认使用轴内旋转配对。完整、未标记的旧式 state_dict 在默认严格加载时自动恢复旧布局；`ModelConfig.legacy_rope` 可显式覆盖选择。
- 速度损失将干净像素残差除以 `max(t, 0.05)`，减法和除法至少以 FP32 计算。

从代码出发：[图像切块](pixelmini/patchify.py) · [序列与掩码](pixelmini/sequence.py) · [注意力](pixelmini/attention.py) · [三轴旋转](pixelmini/rope3d.py) · [训练](pixelmini/train.py) · [采样](pixelmini/generate.py)

</details>

<a name="evaluation"></a>
## 📊 实测改善 · Before vs After

同一套探针，对照重构前后的实现。下面是报告中最值得一看的几处变化：

| 同条件探针 | Before · 基线 | After · 重构 |
|:--|--:|--:|
| 实际进入注意力的 Q 相对 FP64 参考最大绝对误差 | 4.481025 | **2.52 × 10⁻⁷** |
| BF16 微小残差的预测梯度（参考值 −0.5） | 0 | **−0.5** |
| 嵌套打包多出的跨样本可见位置对 | 556 | **0** |
| 四步 CFG 采样的骨干前向次数 | 12 | **8** |
| 四步 CFG 采样中位耗时（单线程 CPU） | 10.090 ms/张 | **6.850 ms/张** |
| 仅给 1 行 patch，却声明 2 × 3 网格 | 接受并广播 | **抛出 ValueError** |

<details>
<summary><b>📏 测量条件与适用范围</b></summary>

测试在 Apple M1 Max CPU、macOS 15.3.1、Python 3.13.12、PyTorch 2.11.0 上进行；固定种子和单线程设置。性能实验使用随机权重、两层微型 MoT 和合成输入。采样时延是每版十个计时窗口的中位数，包含构序、条件与空条件前向以及 Euler 更新；四步 CFG 的前向次数由真实采样入口的钩子计数。

混合主干前向吞吐中位数分别为 95,884 和 95,215 token/秒，两组计时分布重叠，不能据此宣称主干吞吐提升。结果也不代表图像质量、问答准确率、长训稳定性、CUDA 性能或预训练规模表现。合法矩形图像切块后还原的最大绝对误差在两端均为 0。

查看[完整评测报告](docs/evals/refactor-1126-report.md)、[原始对比数据](docs/evals/artifacts/comparison.json)和[统一探针](docs/evals/artifacts/probe.py)。

</details>

<a name="quickstart"></a>
## 🚀 3 分钟本地跑起来

准备好 Python 与 Git，在终端中执行：

```bash
git clone https://github.com/RayMorTwinkle/pixelumm-mini-open.git
cd pixelumm-mini-open
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/toy_demo.py --device cpu
```

脚本会用同一张 **8 × 12 合成条纹图**构建两条样本，完成两次优化器更新，然后执行采样和文本解码。终端输出 JSON，包含损失、梯度范数、生成图像形状和解码文本。随机输出可能出现替换字符或换行，这属于演示的预期边界。

依赖安装时间取决于网络和本机环境；上述激活命令适用于 macOS / Linux。支持 MPS 的 Apple Silicon 也可将最后一行换成 `python scripts/toy_demo.py --device mps`。想进一步验证？在仓库根目录运行 `python -m pytest -q`。

## 📚 延伸阅读 & 许可

- ✨ [在线交互体验站](https://raymortwinkle.github.io/pixelumm-mini-open/) · 🎬 [中文宣传片](https://raymortwinkle.github.io/pixelumm-mini-open/media/promo.mp4)
- 📊 [重构评测报告](docs/evals/refactor-1126-report.md) · [CPU 演示输出](docs/evals/artifacts/toy-cpu.json) · [MPS 演示输出](docs/evals/artifacts/toy-mps.json)
- 📖 [PixelUMM 论文](https://arxiv.org/abs/2609.38597) · [作者实现](https://github.com/nv-tlabs/PixelUMM) · [Qwen3-0.6B 模型卡](https://huggingface.co/Qwen/Qwen3-0.6B)
- 👋 [Ray 的个人主页](https://raymor.top) · [MIT 软件许可](LICENSE) · [署名及媒体使用范围](NOTICE.md)

代码、测试、展示站代码和文档采用 MIT 许可；宣传影片与配套媒体另行授权，代码许可不授予对 Ray 声线的复用权。外部权重和词表请遵循各自的发布条款。

<div align="center">

如果这份小小的复现帮你看清了多模态模型的一块拼图，欢迎点一颗 ⭐ Star，陪它被更多人发现。

</div>
