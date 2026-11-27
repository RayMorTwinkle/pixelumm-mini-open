# 方法出处与素材

RayMorTwinkle 的 Python 实现、测试、展示站代码和文档采用 MIT 许可。页面中的行星示意由数学曲面、光照和像素纹理程序绘制。docs/media 下的宣传影片与配套媒体仅作项目展示，另行授权；代码许可不授予对 Ray 声线的复用权。

本项目复现 PixelUMM 的图像理解与生成路径。论文作者提出了像素线性投影、共享注意力和按任务选择参数的组合。项目按自己的实验规模实现这些机制。[论文](https://arxiv.org/abs/2609.38597) · [作者仓库](https://github.com/nv-tlabs/PixelUMM)

完整尺寸的配置保留 Qwen3-0.6B 权重映射接口。使用者如自行提供外部权重或词表，应遵循其发布条款。[Qwen3-0.6B 模型卡](https://huggingface.co/Qwen/Qwen3-0.6B)

干净像素预测可参阅 JiT 的工作。[JiT 论文](https://arxiv.org/abs/2511.13720)
