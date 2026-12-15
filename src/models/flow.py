"""Time-only DiT / LightningDiT velocity network; no labels/text/CFG.
Supports:
- arch='dit': original DiT-style Transformer (independent blocks, adaLN-Zero, fixed 2D positions)
- arch='lightning_dit': 2D RoPE + QK-Norm + SwiGLU + RMSNorm + U-ViT long skips + adaLN-Zero
Original implementation of published equations; see REFERENCES.md.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .common import RMSNorm, TimeEmbedding, apply_rope, build_2d_rope, zero


def positions(grid, dim):
    if dim % 4:
        raise ValueError('Position dimension must be divisible by four')
    y, x = torch.meshgrid(torch.arange(grid).float(), torch.arange(grid).float(), indexing='ij')
    f = torch.exp(-math.log(10000) * torch.arange(dim // 4).float() / (dim // 4))
    a = x.flatten()[:, None] * f
    b = y.flatten()[:, None] * f
    return torch.cat((a.sin(), a.cos(), b.sin(), b.cos()), dim=1)[None]


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        if dim % heads:
            raise ValueError('dim must divide heads')
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.proj(y.transpose(1, 2).reshape(b, n, d))


class ModulatedBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio):
        super().__init__()
        self.n1 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.n2 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.attn = Attention(dim, heads)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(approximate='tanh'),
            nn.Linear(dim * mlp_ratio, dim),
        )
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, t):
        s1, b1, g1, s2, b2, g2 = self.mod(t).chunk(6, dim=1)
        h = self.n1(x) * (1 + s1[:, None]) + b1[:, None]
        x = x + g1[:, None] * self.attn(h)
        h = self.n2(x) * (1 + s2[:, None]) + b2[:, None]
        return x + g2[:, None] * self.mlp(h)


class LightningBlock(nn.Module):
    """LightningDiT block: RMSNorm + QK-Norm + 2D RoPE + SwiGLU + adaLN-Zero."""
    def __init__(self, dim, heads, mlp_ratio, dropout=0.0):
        super().__init__()
        if dim % heads:
            raise ValueError('dim must divide heads')
        self.heads = heads
        self.head_dim = dim // heads
        self.n1 = RMSNorm(dim, elementwise_affine=False)
        self.n2 = RMSNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, dim * 3)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim)
        hidden = max(64, int(round(dim * mlp_ratio * 2 / 3 / 64)) * 64)
        self.w12 = nn.Linear(dim, hidden * 2)
        self.w3 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, t, rope_cos, rope_sin):
        s1, b1, g1, s2, b2, g2 = self.mod(t).chunk(6, dim=1)
        h = self.n1(x) * (1 + s1[:, None]) + b1[:, None]
        b, n, d = h.shape
        q, k, v = self.qkv(h).view(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, k, rope_cos, rope_sin)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        x = x + g1[:, None] * self.drop(self.proj(y.transpose(1, 2).reshape(b, n, d)))
        h = self.n2(x) * (1 + s2[:, None]) + b2[:, None]
        u, v_ff = self.w12(h).chunk(2, dim=-1)
        return x + g2[:, None] * self.drop(self.w3(F.silu(u) * v_ff))


class FlowTransformer(nn.Module):
    def __init__(self, dim=512, depth=10, heads=8, patch_size=2, mlp_ratio=4,
                 arch='dit', use_long_skip=False, dropout=0.0):
        super().__init__()
        if type(depth) is not int or depth <= 0:
            raise ValueError('Flow depth must be a positive integer')
        if type(patch_size) is not int or patch_size <= 0 or 16 % patch_size:
            raise ValueError('Flow patch_size must be a positive integer that divides the latent grid')
        if arch not in ('dit', 'lightning_dit'):
            raise ValueError(f'Unknown Flow arch: {arch}')
        self.arch = arch
        self.patch = patch_size
        self.grid = 16 // patch_size
        self.use_long_skip = bool(use_long_skip) and arch == 'lightning_dit'
        self.embed = nn.Conv2d(16, dim, patch_size, stride=patch_size)
        self.register_buffer('position', positions(self.grid, dim))
        self.time = TimeEmbedding(dim, scale=1000.0)
        if arch == 'dit':
            self.blocks = nn.ModuleList([ModulatedBlock(dim, heads, mlp_ratio) for _ in range(depth)])
            self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        else:
            if (dim // heads) % 4 != 0:
                raise ValueError('lightning_dit requires head_dim (dim // heads) divisible by 4 for 2D RoPE')
            rope_cos, rope_sin = build_2d_rope(self.grid, dim // heads)
            self.register_buffer('rope_cos', rope_cos)
            self.register_buffer('rope_sin', rope_sin)
            self.blocks = nn.ModuleList([LightningBlock(dim, heads, mlp_ratio, dropout=dropout) for _ in range(depth)])
            self.skip_projs = nn.ModuleList([
                nn.Linear(2 * dim, dim) for _ in range(depth // 2)
            ]) if self.use_long_skip else None
            self.norm = RMSNorm(dim, elementwise_affine=False)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.out = nn.Linear(dim, 16 * patch_size ** 2)
        self.initialize()

    def initialize(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.embed.weight.flatten(1))
        nn.init.zeros_(self.embed.bias)
        for m in (self.time.net[0], self.time.net[2]):
            nn.init.normal_(m.weight, std=0.02)
        for block in self.blocks:
            zero(block.mod[-1])
        zero(self.final_mod[-1])
        zero(self.out)

    def forward(self, x, t):
        h = self.embed(x).flatten(2).transpose(1, 2) + self.position
        te = self.time(t)
        if self.arch == 'dit':
            for block in self.blocks:
                h = block(h, te)
        else:
            half = len(self.blocks) // 2
            skips = []
            for idx, block in enumerate(self.blocks):
                if self.use_long_skip and idx >= len(self.blocks) - half:
                    h = self.skip_projs[idx - (len(self.blocks) - half)](torch.cat((h, skips.pop()), dim=-1))
                h = block(h, te, self.rope_cos, self.rope_sin)
                if self.use_long_skip and idx < half:
                    skips.append(h)
        scale, shift = self.final_mod(te).chunk(2, dim=1)
        h = self.norm(h) * (1 + scale[:, None]) + shift[:, None]
        p, g = self.patch, self.grid
        y = self.out(h).view(x.shape[0], g, g, 16, p, p)
        return y.permute(0, 3, 1, 4, 2, 5).reshape(x.shape[0], 16, 16, 16)
