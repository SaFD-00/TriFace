"""Original small blocks implementing standard residual/attention equations.
Design sources: DDPM/ADM, EDM/EDM2, DiT/LightningDiT; see REFERENCES.md. No source weights are used.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

INV_SQRT2 = 2.0 ** -0.5


def norm(c):
    return nn.GroupNorm(math.gcd(32, c), c, eps=1e-6)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6, elementwise_affine=True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = y.to(dtype=x.dtype)
        return y * self.weight if self.weight is not None else y


def zero(module):
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


def time_features(t, dim=256):
    freq = torch.exp(-math.log(10000) * torch.arange(dim // 2, device=t.device).float() / (dim // 2))
    phase = t.float()[:, None] * freq[None]
    return torch.cat((phase.cos(), phase.sin()), dim=1)


class TimeEmbedding(nn.Module):
    def __init__(self, dim, input_dim=256, scale=1.0):
        super().__init__()
        self.input_dim, self.scale = input_dim, scale
        self.net = nn.Sequential(nn.Linear(input_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        return self.net(time_features(t * self.scale, self.input_dim))


def build_2d_rope(grid, head_dim, base=10000.0):
    """Precompute 2D Rotary Position Embedding cos/sin tables of shape (1, 1, grid*grid, head_dim)."""
    if head_dim % 4 != 0:
        raise ValueError('2D RoPE requires head_dim divisible by 4')
    half = head_dim // 2
    quarter = head_dim // 4
    inv_freq = 1.0 / (base ** (torch.arange(0, quarter, dtype=torch.float32) / quarter))
    y, x = torch.meshgrid(torch.arange(grid, dtype=torch.float32),
                          torch.arange(grid, dtype=torch.float32), indexing='ij')
    wy = y.flatten()[:, None] * inv_freq[None]
    wx = x.flatten()[:, None] * inv_freq[None]
    # Duplicate each frequency for the paired cos/sin rotation convention.
    ang = torch.cat((wy, wy, wx, wx), dim=1)
    assert ang.shape == (grid * grid, head_dim)
    return ang.cos()[None, None], ang.sin()[None, None]


def _rotate_half(x):
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    # Rotate within the y-half and x-half independently.
    q = d // 2
    y1, y2 = x1[..., :q], x1[..., q:]
    z1, z2 = x2[..., :q], x2[..., q:]
    return torch.cat((-y2, y1, -z2, z1), dim=-1)


def apply_rope(q, k, cos, sin):
    cos = cos.to(dtype=q.dtype)
    sin = sin.to(dtype=q.dtype)
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class Residual(nn.Module):
    def __init__(self, ci, co, time_dim=None, dropout=0.0, zero_last=False,
                 skip_scale=False, resample=None):
        super().__init__()
        if resample not in (None, 'up', 'down'):
            raise ValueError(f'Unknown resample mode: {resample}')
        self.resample = resample
        self.skip_scale = INV_SQRT2 if skip_scale else 1.0
        self.n1, self.n2 = norm(ci), norm(co)
        self.c1, self.c2 = nn.Conv2d(ci, co, 3, padding=1), nn.Conv2d(co, co, 3, padding=1)
        self.skip = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()
        self.drop = nn.Dropout(dropout)
        self.time = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, 2 * co)) if time_dim else None
        if zero_last:
            zero(self.c2)

    def _resample(self, x):
        if self.resample == 'up':
            return F.interpolate(x, scale_factor=2, mode='nearest')
        if self.resample == 'down':
            return F.avg_pool2d(x, kernel_size=2, stride=2)
        return x

    def forward(self, x, t=None):
        h = F.silu(self.n1(x))
        if self.resample is not None:
            h = self._resample(h)
            x = self._resample(x)
        h = self.c1(h)
        h = self.n2(h)
        if self.time is not None:
            if t is None:
                raise ValueError('Missing timestep embedding')
            scale, shift = self.time(t).chunk(2, dim=1)
            h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        out = self.skip(x) + self.c2(self.drop(F.silu(h)))
        return out


class SpatialAttention(nn.Module):
    def __init__(self, c, heads=8, zero_out=True, qk_norm=False, skip_scale=False):
        super().__init__()
        if c % heads:
            raise ValueError('Channels must be divisible by heads')
        self.heads = heads
        self.skip_scale = INV_SQRT2 if skip_scale else 1.0
        self.norm, self.qkv = norm(c), nn.Conv2d(c, 3 * c, 1)
        self.q_norm = RMSNorm(c // heads) if qk_norm else None
        self.k_norm = RMSNorm(c // heads) if qk_norm else None
        self.out = nn.Conv2d(c, c, 1)
        if zero_out:
            zero(self.out)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w)
        q, k, v = qkv.permute(1, 0, 2, 4, 3).unbind(0)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        out = x + self.out(y.transpose(-1, -2).reshape(b, c, h, w))
        return out
