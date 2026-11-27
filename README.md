# PixelUMM Mini · 从像素到共享注意力

一张 RGB 图像有两种用法。看图回答时，干净图块给语言模型提供上下文。文字生图时，模型读取描述与含噪图块，逐步估计干净像素。这份 PyTorch 研究复现用同一个 decoder-only Transformer 跑通两条路径。默认演示只用合成条纹、字节词表与随机初始化的微型配置。

[中文交互实验台](docs/index.html) · [中文短片](docs/media/promo.mp4) · [对照评测](docs/evals/refactor-1126-report.md)

## 跑一次联合更新

在仓库根目录创建 Python 环境。下方命令会安装依赖，之后的玩具训练、解码与采样可以离线执行。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/toy_demo.py --device cpu
python -m pytest -q
```

在支持 MPS 的 Apple Silicon 上也可运行 `python scripts/toy_demo.py --device mps`。脚本用同一张 8×12 的条纹图构建两条样本，做两次优化器更新，再用 CFG 采样并执行贪心文本解码。JSON 会输出两种损失、梯度范数、生成图像形状和解码文本。字节词表可能把随机输出解码为替换字符；模型语义质量需要另外训练与评测。此次固定种子的实际解码是三个换行，不能据此声称模型已经学会描述图像。[CPU 输出](docs/evals/artifacts/toy-cpu.json) · [MPS 输出](docs/evals/artifacts/toy-mps.json)

## 这次修复了什么

| 同条件探针 | 备份 | 重构 |
|---|---:|---:|
| 真实注意力入口 Q 对 FP64 分轴旋转的最大绝对误差 | 4.4810 | 2.52 × 10⁻⁷ |
| BF16 微小残差对预测值的梯度，解析值 −0.5 | 0 | −0.5 |
| 嵌套打包比直接打包多出的可见位置对 | 556 | 0 |
| 四步 CFG 玩具采样的骨干前向次数 | 12 | 8 |
| 仅给一个 patch，却声明 2×3 网格 | 广播填满 | 抛出 ValueError |
| 合法矩形图像切块后还原的最大绝对误差 | 0 | 0 |

运行使用相同的安全源码导出流程、探针、设备、种子和线程设置。Q 误差取自 SDPA 的实际输入；CFG 次数来自前向钩子。合法图像在两端都能正确还原。独立参考和故意构造的错配网格，才暴露出旋转配对与广播问题。基线已经修过 batch 共享权重的分母，两端都保留该行为。[条件、分散度与三类面试视角](docs/evals/refactor-1126-report.md) · [原始比较数据](docs/evals/artifacts/comparison.json)

## 一次前向里发生什么

```mermaid
flowchart LR
  T[文字词元] --> E[词嵌入]
  C[干净 RGB 块] --> U[理解侧线性投影]
  N[含噪 RGB 块] --> G[生成侧线性投影]
  E --> B[双专家 Q/K/V]
  U --> B
  G --> B
  B --> R[时间 / 行 / 列旋转]
  R --> S[共享自注意力]
  S --> F[按位置选择专家输出与前馈参数]
  F --> L[回答词元交叉熵]
  F --> X[干净像素预测与速度损失]
```

- **哪些位置互相看见？** 同一样本内，后面的块能看前面的块；文本块内部因果，视觉块内部双向。打包时用样本编号阻断跨样本连接，重新打包已经打包过的样本也保留边界。
- **专家怎样选择？** 文本和干净块走理解专家，含噪块走生成专家。当前实现先算两套投影与前馈结果，再按位置选择；所有位置共享一次带可见性掩码的 SDPA。
- **怎样旋转？** 每个头把一半通道分给时间，行和列各占四分之一。轴内将实部、虚部配对。新版状态字典记录旋转布局。默认严格加载未标记的完整旧权重会自动恢复整头旋转；新训练默认使用轴内配对。显式设置 ModelConfig.legacy_rope 可覆盖自动选择。
- **速度损失怎么求？** 把两条速度中共有的含噪输入消去，算出 `(x_hat − x) / max(t, 0.05)`，再做平方和规定的平均。减法与除法在至少 FP32 中计算。
- **完整尺寸怎么接？** `ModelConfig.qwen3_0p6b()` 对应 Qwen3-0.6B 尺寸。通过 `init_from_qwen3(hf_model)` 可把已取得的模型参数复制给两个专家。完整配置与随机微型评测共享骨干代码。

## 从哪一处代码开始读

| 想回答的问题 | 入口 |
|---|---|
| 一个非方形张量切成了哪些块？ | [patchify.py](pixelmini/patchify.py) |
| 一个查询能看到哪个位置？ | [sequence.py](pixelmini/sequence.py)、[attention.py](pixelmini/attention.py) |
| 哪一对通道绕同一根轴旋转？ | [rope3d.py](pixelmini/rope3d.py)、[model.py](pixelmini/model.py) |
| CE 和 flow 各自监督哪一行？ | [train.py](pixelmini/train.py)、[flow.py](pixelmini/flow.py) |
| 生成一张图要用几次骨干？ | [generate.py](pixelmini/generate.py) |
| 如何复核一个修改前的失败？ | [统一探针](docs/evals/artifacts/probe.py)、[原始基线](docs/evals/artifacts/baseline.json)、[重构实测](docs/evals/artifacts/refactor.json) |

研究对象来自 PixelUMM 的图像理解与生成子集；外部权重与参考实现由各作者发布。[PixelUMM 论文](https://arxiv.org/abs/2609.38597) · [作者实现](https://github.com/nv-tlabs/PixelUMM) · [Qwen3 模型卡](https://huggingface.co/Qwen/Qwen3-0.6B)

## 打开展示站，或重建对照

```bash
python -m http.server 8000 --directory docs
# 浏览器访问 http://127.0.0.1:8000/
```

```bash
python docs/evals/artifacts/compare.py --out /tmp/pixelumm-replay
```

配对脚本将指定模块复制到临时目录，用反向补丁重建基线，再把每个文件与原始快照的 SHA-256 核对。结果写入指定输出目录。公开仓有独立 Git 历史，复测使用随仓补丁与指纹。

本地实测环境为 Apple M1 Max、Python 3.13.12、PyTorch 2.11.0。实验描述的是合成样本的张量、梯度和计算开销。生成质量、长训稳定性及 CUDA 性能需要另行测量。[MIT 软件许可](LICENSE) · [署名及媒体使用范围](NOTICE.md)
