"""Unconditional epsilon U-Net. Residual scale/shift time conditioning.
Supports:
- arch='unet': original level-wise U-Net
- arch='edm_unet': ADM/EDM2-enhanced U-Net with QK-Norm attention, 1/sqrt(2) skip scaling,
  and ResBlock up/downsampling (strictly epsilon prediction).
"""
import torch
from torch import nn
from .common import INV_SQRT2, Residual, SpatialAttention, TimeEmbedding, norm, zero


class Stage(nn.Module):
    def __init__(self, ci, co, n, td, attention, heads, dropout, *, qk_norm=False, skip_scale=False):
        super().__init__()
        self.blocks = nn.ModuleList([
            Residual(ci if i == 0 else co, co, td, dropout, True, skip_scale=skip_scale)
            for i in range(n)
        ])
        self.attn = nn.ModuleList([
            SpatialAttention(co, heads, qk_norm=qk_norm, skip_scale=skip_scale) if attention else nn.Identity()
            for _ in range(n)
        ])

    def forward(self, x, t):
        for rb, attn in zip(self.blocks, self.attn):
            x = attn(rb(x, t))
        return x


class UNet(nn.Module):
    def __init__(self, channels=(160, 320, 480), blocks=2, heads=8,
                 attention_resolutions=(8, 4), dropout=0.0, arch='unet'):
        super().__init__()
        if type(blocks) is not int or blocks <= 0:
            raise ValueError('Diffusion blocks must be a positive integer')
        if arch not in ('unet', 'edm_unet'):
            raise ValueError(f'Unknown Diffusion arch: {arch}')
        self.arch = arch
        edm = arch == 'edm_unet'
        self.skip_scale = INV_SQRT2 if edm else 1.0
        self.time = TimeEmbedding(channels[0] * 4)
        td = channels[0] * 4
        self.stem = nn.Conv2d(16, channels[0], 3, padding=1)
        self.down = nn.ModuleList()
        self.downsample = nn.ModuleList()
        ch = channels[0]
        for i, c in enumerate(channels):
            self.down.append(Stage(
                ch, c, blocks, td, 16 // 2 ** i in attention_resolutions,
                heads, dropout, qk_norm=edm, skip_scale=edm,
            ))
            if i < len(channels) - 1:
                if edm:
                    self.downsample.append(Residual(c, c, td, dropout, True, skip_scale=True, resample='down'))
                else:
                    self.downsample.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
            else:
                self.downsample.append(nn.Identity())
            ch = c
        self.mid1 = Residual(ch, ch, td, dropout, True, skip_scale=edm)
        self.midattn = SpatialAttention(ch, heads, qk_norm=edm, skip_scale=edm)
        self.mid2 = Residual(ch, ch, td, dropout, True, skip_scale=edm)
        self.up = nn.ModuleList()
        self.upsample = nn.ModuleList()
        for i in reversed(range(len(channels))):
            c = channels[i]
            self.up.append(Stage(
                ch + c, c, blocks + 1, td, 16 // 2 ** i in attention_resolutions,
                heads, dropout, qk_norm=edm, skip_scale=edm,
            ))
            if i > 0:
                if edm:
                    self.upsample.append(Residual(c, c, td, dropout, True, skip_scale=True, resample='up'))
                else:
                    self.upsample.append(nn.Sequential(
                        nn.Upsample(scale_factor=2, mode='nearest'),
                        nn.Conv2d(c, c, 3, padding=1),
                    ))
            else:
                self.upsample.append(nn.Identity())
            ch = c
        self.output = nn.Sequential(norm(ch), nn.SiLU(), zero(nn.Conv2d(ch, 16, 3, padding=1)))

    def forward(self, x, t):
        te = self.time(t)
        h = self.stem(x)
        skips = []
        for stage, down in zip(self.down, self.downsample):
            h = stage(h, te)
            skips.append(h)
            h = down(h, te) if isinstance(down, Residual) else down(h)
        h = self.mid2(self.midattn(self.mid1(h, te)), te)
        for stage, up in zip(self.up, self.upsample):
            skip = skips.pop()
            if h.shape[-2:] != skip.shape[-2:]:
                raise RuntimeError('U-Net skip shape mismatch')
            if self.skip_scale != 1.0:
                skip = skip * self.skip_scale
            h = stage(torch.cat((h, skip), dim=1), te)
            h = up(h, te) if isinstance(up, Residual) else up(h)
        return self.output(h)
