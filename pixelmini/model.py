"""Mini-PixelUMM: encoder-free MoT backbone (PixelUMM Sec.2.1, image-only).

One decoder-only Transformer where every block carries two expert parameter
sets (understanding 'u' / generation 'g') but all tokens share a single
self-attention computation. Per PixelUMM: no vision encoder, no VAE, no
discrete tokenizer, no timestep conditioning — pixels connect to the
backbone through single linear layers only.

Init strategy mirrors the paper: both experts start from the same
pretrained LLM weights (Qwen3), then specialise during training.

NOTE: for clarity each expert is computed on all tokens then selected by the
route mask (2x FFN/QKV flops). A cloud training pass should switch to
grouped matmuls per route — correctness first.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint
from .config import ModelConfig
from .rope3d import NativeRoPE3D, apply_rotary


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class Expert(nn.Module):
    """One route's block params: norms, QKV/O with QK-norm, gated MLP."""

    def __init__(self, c: ModelConfig):
        super().__init__()
        d, inter = c.hidden_size, c.intermediate_size
        self.norm1 = RMSNorm(d, c.rms_norm_eps)
        self.q = nn.Linear(d, c.num_heads * c.head_dim, bias=False)
        self.k = nn.Linear(d, c.num_kv_heads * c.head_dim, bias=False)
        self.v = nn.Linear(d, c.num_kv_heads * c.head_dim, bias=False)
        self.o = nn.Linear(c.num_heads * c.head_dim, d, bias=False)
        self.q_norm = RMSNorm(c.head_dim, c.rms_norm_eps)
        self.k_norm = RMSNorm(c.head_dim, c.rms_norm_eps)
        self.norm2 = RMSNorm(d, c.rms_norm_eps)
        self.gate = nn.Linear(d, inter, bias=False)
        self.up = nn.Linear(d, inter, bias=False)
        self.down = nn.Linear(inter, d, bias=False)


def _pick(is_gen: torch.Tensor, g_out: torch.Tensor, u_out: torch.Tensor) -> torch.Tensor:
    """is_gen: (B,S,1) bool -> elementwise select between expert outputs."""
    return torch.where(is_gen, g_out, u_out)


class MoTBlock(nn.Module):
    def __init__(self, c: ModelConfig, rope: NativeRoPE3D | None = None):
        super().__init__()
        self.u = Expert(c)
        self.g = Expert(c)
        self.c = c
        self.rope = rope or NativeRoPE3D(c.head_dim, c.rope_theta_t, c.rope_theta_hw,
                                         legacy=bool(c.legacy_rope))

    def forward(self, x, is_gen, cos, sin, keep_mask):
        c = self.c
        B, S, _ = x.shape
        g = is_gen[..., None]                      # (B,S,1) bool

        # --- shared self-attention, route-specific params ---
        xn = _pick(g, self.g.norm1(x), self.u.norm1(x))
        q = _pick(g, self.g.q(xn), self.u.q(xn))
        k = _pick(g, self.g.k(xn), self.u.k(xn))
        v = _pick(g, self.g.v(xn), self.u.v(xn))
        q = q.view(B, S, c.num_heads, c.head_dim)
        k = k.view(B, S, c.num_kv_heads, c.head_dim)
        v = v.view(B, S, c.num_kv_heads, c.head_dim)
        q = _pick(g[..., None], self.g.q_norm(q), self.u.q_norm(q))
        k = _pick(g[..., None], self.g.k_norm(k), self.u.k_norm(k))

        cos, sin = cos[:, :, None, :], sin[:, :, None, :]
        q = apply_rotary(q, cos, sin, self.rope.legacy).transpose(1, 2)
        k = apply_rotary(k, cos, sin, self.rope.legacy).transpose(1, 2)
        v = v.transpose(1, 2)
        if c.num_kv_heads != c.num_heads:
            rep = c.num_heads // c.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=keep_mask)
        a = a.transpose(1, 2).reshape(B, S, c.num_heads * c.head_dim)
        x = x + _pick(g, self.g.o(a), self.u.o(a))

        # --- route-specific FFN ---
        xm = _pick(g, self.g.norm2(x), self.u.norm2(x))
        mu = self.u.down(F.silu(self.u.gate(xm)) * self.u.up(xm))
        mg = self.g.down(F.silu(self.g.gate(xm)) * self.g.up(xm))
        x = x + _pick(g, mg, mu)
        return x


class MiniPixelUMM(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab_size, c.hidden_size)
        self.rope = NativeRoPE3D(c.head_dim, c.rope_theta_t, c.rope_theta_hw,
                                 legacy=bool(c.legacy_rope))
        self.blocks = nn.ModuleList([MoTBlock(c, self.rope) for _ in range(c.num_layers)])
        # Tensor-valued so plain dicts, weights-only saves and EMA preserve the layout.
        self.register_buffer("_rope_layout_version", torch.tensor(float(not self.rope.legacy)))

        self.final_norm_u = RMSNorm(c.hidden_size, c.rms_norm_eps)

        # pixel interface (single linear layers, Eq.1/2 of the paper)
        self.img_und_proj = nn.Linear(c.patch_dim, c.hidden_size)
        self.img_gen_proj = nn.Linear(c.patch_dim, c.hidden_size)
        self.img_out_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        # F3 ablation: optional 3x3 conv over the patch grid (residual,
        # zero-init so identity at start) before the linear head
        self.img_conv = None
        if c.conv_out_head:
            self.img_conv = nn.Conv2d(c.hidden_size, c.hidden_size, 3,
                                      padding=1)
            nn.init.zeros_(self.img_conv.weight)
            nn.init.zeros_(self.img_conv.bias)
        self.img_out = nn.Linear(c.hidden_size, c.patch_dim)
        nn.init.zeros_(self.img_out.weight)
        nn.init.zeros_(self.img_out.bias)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        key = prefix + "_rope_layout_version"
        marker = state_dict.get(key)
        if marker is None:
            # Only an unversioned *full* checkpoint is evidence of the original
            # layout. Loading a partial set of parameters leaves the layout alone.
            expected = self.state_dict().keys()
            full = all(prefix + k in state_dict for k in expected if k != "_rope_layout_version")
            legacy = True if full else self.rope.legacy
        elif (isinstance(marker, torch.Tensor) and marker.ndim == 0
              and marker.item() in (0., 1.)):
            legacy = marker.item() == 0.
        else:
            error_msgs.append(f"{key} must encode full-head (0) or axis-wise (1) RoPE")
            return
        if self.c.legacy_rope is not None:
            legacy = self.c.legacy_rope
        # load_state_dict gives this hook a shallow copy of the incoming dict.
        # Insert the resolved marker for strict loading and subsequent re-saves.
        ref = state_dict.get(prefix + "embed.weight", self.embed.weight)
        state_dict[key] = ref.new_tensor(float(not legacy), dtype=torch.float32)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)
        self.rope.legacy = legacy

    def __setstate__(self, state):
        super().__setstate__(state)
        if "_rope_layout_version" not in self._buffers:
            # Trusted historical whole-module pickles predate the persistent marker.
            self.register_buffer("_rope_layout_version", self.embed.weight.new_zeros(()))
            self.rope.legacy = True
            for block in self.blocks:
                block.rope = self.rope

    # ---- embedding helpers ----
    def embed_text(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embed(ids)

    def embed_clean_patches(self, patches: torch.Tensor) -> torch.Tensor:
        return self.img_und_proj(patches)

    def embed_noisy_patches(self, patches: torch.Tensor) -> torch.Tensor:
        return self.img_gen_proj(patches)

    # ---- core ----
    def forward(self, embeds, is_gen, pos, keep_mask):
        """embeds (B,S,d); is_gen (B,S) bool; pos (B,S,3); keep (B,S,S) bool
        or (S,S). Returns hidden states (B,S,d)."""
        cos, sin = self.rope.cos_sin(pos)
        cos, sin = cos.to(embeds.dtype), sin.to(embeds.dtype)
        if keep_mask.dim() == 2:
            keep_mask = keep_mask[None]
        attn = keep_mask[:, None].bool()  # SDPA boolean keep-mask, (B,1,S,S)
        x = embeds
        for blk in self.blocks:
            if getattr(self, "grad_ckpt", False) and self.training:
                x = checkpoint(
                    blk, x, is_gen, cos, sin, attn, use_reentrant=False)
            else:
                x = blk(x, is_gen, cos, sin, attn)
        return x

    def text_logits(self, hidden: torch.Tensor, und_mask: torch.Tensor) -> torch.Tensor:
        """Logits over vocab for positions where und_mask is True."""
        h = self.final_norm_u(hidden[und_mask])
        return F.linear(h, self.embed.weight)

    def patch_pred(self, hidden: torch.Tensor, gen_mask: torch.Tensor,
                   spans: list | None = None) -> torch.Tensor:
        """Pixel predictions (M, patch_dim) for positions where gen_mask.

        spans (optional): contiguous gen runs [(start, gh, gw)] in sequence
        order; required for the conv out-head so hidden states can be laid
        out on their image grid. M must equal sum(gh*gw).
        """
        h = self.img_out_norm(hidden[gen_mask])
        if self.img_conv is not None and spans is not None:
            if sum(gh * gw for _, gh, gw in spans) != h.shape[0]:
                raise ValueError("conv-head grids must cover every selected patch exactly once")
        if self.img_conv is not None and spans:
            segs, off = [], 0
            for _, gh, gw in spans:
                m = gh * gw
                seg = h[off:off + m].view(gh, gw, -1).permute(2, 0, 1)[None]
                seg = seg + self.img_conv(seg)
                segs.append(seg[0].permute(1, 2, 0).reshape(m, -1))
                off += m
            h = torch.cat(segs, 0)
        return self.img_out(h)

    # ---- weight init ----
    @torch.no_grad()
    def init_from_qwen3(self, hf_model) -> int:
        """Copy Qwen3 weights into both experts. Returns #tensors copied."""
        src = hf_model.model if hasattr(hf_model, "model") else hf_model
        n = 0

        def cp(dst, src_t):
            nonlocal n
            dst.copy_(src_t.to(dst.dtype))
            n += 1

        cp(self.embed.weight, src.embed_tokens.weight)
        for i, blk in enumerate(self.blocks):
            layer = src.layers[i]
            for exp in (blk.u, blk.g):
                cp(exp.norm1.weight, layer.input_layernorm.weight)
                cp(exp.norm2.weight, layer.post_attention_layernorm.weight)
                cp(exp.q.weight, layer.self_attn.q_proj.weight)
                cp(exp.k.weight, layer.self_attn.k_proj.weight)
                cp(exp.v.weight, layer.self_attn.v_proj.weight)
                cp(exp.o.weight, layer.self_attn.o_proj.weight)
                cp(exp.q_norm.weight, layer.self_attn.q_norm.weight)
                cp(exp.k_norm.weight, layer.self_attn.k_norm.weight)
                cp(exp.gate.weight, layer.mlp.gate_proj.weight)
                cp(exp.up.weight, layer.mlp.up_proj.weight)
                cp(exp.down.weight, layer.mlp.down_proj.weight)
        cp(self.final_norm_u.weight, src.norm.weight)
        cp(self.img_out_norm.weight, src.norm.weight)
        return n
