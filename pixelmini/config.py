"""Configuration for Mini-PixelUMM.

Faithful to PixelUMM (arXiv:2609.38597) where applicable, parameterised so the
same code drives a tiny smoke-test model on 16GB and the full Qwen3-0.6B MoT
on a cloud GPU.
"""
from dataclasses import dataclass


@dataclass
class ModelConfig:
    # backbone (defaults = Qwen3-0.6B)
    vocab_size: int = 151936
    hidden_size: int = 1024
    num_layers: int = 28
    num_heads: int = 16
    num_kv_heads: int = 8
    intermediate_size: int = 3072
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True

    # pixel interface (paper: p=16)
    patch_size: int = 16
    # F3: conv output head over the patch grid (removes grid artifacts);
    # applied as a residual 3x3 conv on gen-visual hidden states
    conv_out_head: bool = False

    # native 3-axis RoPE (paper: theta_T=1e6, theta_H=theta_W=1e4)
    rope_theta_t: float = 1e6
    rope_theta_hw: float = 1e4
    # None: axis-wise for fresh models; restore the layout encoded by a checkpoint.
    # True/False explicitly force full-head/axis-wise rotation, respectively.
    legacy_rope: bool | None = None

    @property
    def patch_dim(self) -> int:
        return self.patch_size * self.patch_size * 3

    @classmethod
    def qwen3_0p6b(cls) -> "ModelConfig":
        return cls()

    @classmethod
    def toy(cls) -> "ModelConfig":
        """Offline byte-tokenizer fixture for exercising both routes."""
        return cls(vocab_size=260, hidden_size=32, num_layers=1,
                   num_heads=2, num_kv_heads=1, intermediate_size=64,
                   head_dim=16, patch_size=4)

    @classmethod
    def smoke(cls) -> "ModelConfig":
        """Tiny config for pipeline validation on a 16GB machine."""
        return cls(
            hidden_size=512,
            num_layers=6,
            num_heads=8,
            num_kv_heads=4,
            intermediate_size=1408,
            head_dim=64,
        )


@dataclass
class TrainConfig:
    image_size: int = 128          # smoke: 128^2; cloud: 256^2
    lr: float = 1e-4
    weight_decay: float = 0.0
    grad_clip: float = 0.2
    warmup_steps: int = 200
    max_steps: int = 300
    batch_tokens: int = 4096       # informational; smoke uses B=1 sequences
    log_every: int = 10
    device: str = "mps"
    dtype: str = "float32"         # fp32 on MPS for stability; bf16 on CUDA
    seed: int = 0
