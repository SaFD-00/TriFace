"""Diagonal-Gaussian beta-VAE operating on normalized FLUX AE latents.
There are NO encoder-to-decoder skip connections; prior samples need no image.
Supports:
- arch='spatial': original spatial latent VAE (4x4 or 8x8)
- arch='global_style': asymmetric 1D global-z VAE with StyleGAN-style mapping MLP + AdaGN Conv/Attn decoder
- arch='global_transformer': asymmetric 1D global-z VAE with Style mapping MLP + DiT 1-pass Transformer decoder
"""
import torch
from torch import nn
from torch.nn import functional as F
from .common import RMSNorm, Residual, SpatialAttention, apply_rope, build_2d_rope, norm, zero


class StyleMappingMLP(nn.Module):
    """Maps isotropic Gaussian z ~ N(0, I) to an expressive intermediate style code w inside D_theta(z)."""
    def __init__(self, z_dim, style_dim, depth=4):
        super().__init__()
        self.in_proj = nn.Linear(z_dim, style_dim)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                RMSNorm(style_dim),
                nn.Linear(style_dim, style_dim * 2),
                nn.SiLU(),
                zero(nn.Linear(style_dim * 2, style_dim)),
            )
            for _ in range(depth)
        ])
        self.out_norm = RMSNorm(style_dim)

    def forward(self, z):
        w = self.in_proj(z)
        for block in self.blocks:
            w = w + block(w)
        return self.out_norm(w)


class _GlobalEncoder(nn.Module):
    """Compact Conv+Attention encoder producing a 1D diagonal Gaussian posterior over 16x16x16 latents."""
    def __init__(self, enc_channels=(128, 256, 384), blocks=2, heads=8, z_dim=256, dropout=0.0):
        super().__init__()
        if len(enc_channels) != 3:
            raise ValueError('Global VAE enc_channels must have three levels: 16 -> 8 -> 4')
        self.stem = nn.Conv2d(16, enc_channels[0], 3, padding=1)
        self.stages = nn.ModuleList()
        for i, c in enumerate(enc_channels):
            layers = [Residual(c, c, dropout=dropout, skip_scale=True) for _ in range(blocks)]
            if i >= 1:
                layers.append(SpatialAttention(c, heads, qk_norm=True, skip_scale=True))
            if i < len(enc_channels) - 1:
                layers.append(nn.Conv2d(c, enc_channels[i + 1], 3, stride=2, padding=1))
            self.stages.append(nn.Sequential(*layers))
        self.head_norm = norm(enc_channels[-1])
        self.head_drop = nn.Dropout(dropout)
        # Flattening 4x4 spatial grid preserves exact FFHQ landmark positions into 1D global z.
        self.posterior = nn.Linear(enc_channels[-1] * 16, 2 * z_dim)
        nn.init.normal_(self.posterior.weight, std=0.01)
        nn.init.zeros_(self.posterior.bias)

    def forward(self, x):
        h = self.stem(x)
        for stage in self.stages:
            h = stage(h)
        h = self.head_drop(F.silu(self.head_norm(h)).flatten(1))
        mu, lv = self.posterior(h).float().chunk(2, dim=1)
        return mu, lv.clamp(-12.0, 8.0)


class _SwiGLUDecoderBlock(nn.Module):
    """Single-pass DiT-style Transformer block conditioned on style code w via AdaLN-Zero."""
    def __init__(self, dim, heads, mlp_ratio=4):
        super().__init__()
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
        self.mod = nn.Sequential(nn.SiLU(), zero(nn.Linear(dim, 6 * dim)))

    def forward(self, x, w, rope_cos, rope_sin):
        s1, b1, g1, s2, b2, g2 = self.mod(w).chunk(6, dim=1)
        h = self.n1(x) * (1 + s1[:, None]) + b1[:, None]
        b, n, d = h.shape
        q, k, v = self.qkv(h).view(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, k, rope_cos, rope_sin)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        x = x + g1[:, None] * self.proj(y.transpose(1, 2).reshape(b, n, d))
        h = self.n2(x) * (1 + s2[:, None]) + b2[:, None]
        u, v_ff = self.w12(h).chunk(2, dim=-1)
        return x + g2[:, None] * self.w3(F.silu(u) * v_ff)


class LatentVAE(nn.Module):
    def __init__(
        self,
        channels=(160, 320, 640),
        z_channels=32,
        blocks=2,
        heads=8,
        z_resolution=4,
        arch='spatial',
        z_dim=256,
        style_dim=512,
        map_layers=4,
        enc_channels=None,
        dec_channels=None,
        dec_blocks=3,
        dec_dim=512,
        dec_depth=10,
        mlp_ratio=4,
        dropout=0.0,
    ):
        super().__init__()
        self.arch = arch
        if arch == 'spatial':
            if len(channels) != 3:
                raise ValueError('Three levels: 16 -> 8 -> 4')
            if type(z_channels) is not int or z_channels <= 0:
                raise ValueError('VAE z_channels must be a positive integer')
            if type(blocks) is not int or blocks <= 0:
                raise ValueError('VAE blocks must be a positive integer')
            if type(z_resolution) is not int or z_resolution not in (4, 8):
                raise ValueError('VAE latent resolution must be 4 or 8')
            self.z_shape = (z_channels, z_resolution, z_resolution)
            self.stem = nn.Conv2d(16, channels[0], 3, padding=1)
            self.enc = nn.ModuleList()
            for i, c in enumerate(channels):
                self.enc.append(nn.Sequential(*[Residual(c, c) for _ in range(blocks)]))
                if i < len(channels) - 1:
                    stride = 1 if i == 1 and z_resolution == 8 else 2
                    self.enc.append(nn.Conv2d(c, channels[i + 1], 3, stride=stride, padding=1))
            self.enc_attn = SpatialAttention(channels[-1], heads)
            self.posterior = nn.Sequential(norm(channels[-1]), nn.SiLU(), nn.Conv2d(channels[-1], 2 * z_channels, 1))
            self.z_in = nn.Conv2d(z_channels, channels[-1], 3, padding=1)
            self.dec_attn = SpatialAttention(channels[-1], heads)
            self.dec = nn.ModuleList()
            for i in reversed(range(len(channels))):
                c = channels[i]
                self.dec.append(nn.Sequential(*[Residual(c, c) for _ in range(blocks)]))
                if i > 0:
                    upsample = nn.Identity() if i == 2 and z_resolution == 8 else nn.Upsample(scale_factor=2, mode='nearest')
                    self.dec.append(nn.Sequential(upsample, nn.Conv2d(c, channels[i - 1], 3, padding=1)))
            self.output = nn.Sequential(norm(channels[0]), nn.SiLU(), nn.Conv2d(channels[0], 16, 3, padding=1))
            nn.init.normal_(self.posterior[-1].weight, std=0.01)
            nn.init.zeros_(self.posterior[-1].bias)
        elif arch == 'global_style':
            ec = tuple(enc_channels) if enc_channels is not None else (128, 224, 320)
            dc = tuple(dec_channels) if dec_channels is not None else (512, 384, 256)
            if len(dc) != 3:
                raise ValueError('global_style dec_channels must have three levels: 4 -> 8 -> 16')
            self.z_shape = (z_dim,)
            self.encoder = _GlobalEncoder(ec, blocks=blocks, heads=heads, z_dim=z_dim, dropout=dropout)
            self.mapping = StyleMappingMLP(z_dim, style_dim, depth=map_layers)
            self.const_4x4 = nn.Parameter(torch.randn(1, dc[0], 4, 4) * 0.02)
            self.z_seed = nn.Linear(style_dim, dc[0] * 16)
            self.dec_stages = nn.ModuleList()
            self.dec_attns = nn.ModuleList()
            self.dec_ups = nn.ModuleList()
            for i, c in enumerate(dc):
                self.dec_stages.append(nn.ModuleList([
                    Residual(c, c, time_dim=style_dim, dropout=dropout, zero_last=True, skip_scale=True)
                    for _ in range(dec_blocks)
                ]))
                self.dec_attns.append(SpatialAttention(c, heads, zero_out=True, qk_norm=True, skip_scale=True))
                if i < len(dc) - 1:
                    self.dec_ups.append(Residual(c, dc[i + 1], time_dim=style_dim, dropout=dropout, zero_last=False,
                                                 skip_scale=True, resample='up'))
                else:
                    self.dec_ups.append(None)
            self.output = nn.Sequential(norm(dc[-1]), nn.SiLU(), nn.Conv2d(dc[-1], 16, 3, padding=1))
        elif arch == 'global_transformer':
            ec = tuple(enc_channels) if enc_channels is not None else (128, 192, 256)
            if dec_dim % heads or (dec_dim // heads) % 4:
                raise ValueError('global_transformer requires dec_dim divisible by heads and head_dim by 4')
            self.z_shape = (z_dim,)
            self.encoder = _GlobalEncoder(ec, blocks=blocks, heads=heads, z_dim=z_dim, dropout=dropout)
            self.mapping = StyleMappingMLP(z_dim, dec_dim, depth=map_layers)
            self.query_tokens = nn.Parameter(torch.randn(1, 256, dec_dim) * 0.02)
            self.z_spatial_seed = nn.Linear(dec_dim, 64 * (dec_dim // 4))
            self.z_seed_up = nn.ConvTranspose2d(dec_dim // 4, dec_dim, kernel_size=2, stride=2)
            rope_cos, rope_sin = build_2d_rope(16, dec_dim // heads)
            self.register_buffer('rope_cos', rope_cos)
            self.register_buffer('rope_sin', rope_sin)
            self.dec_blocks = nn.ModuleList([
                _SwiGLUDecoderBlock(dec_dim, heads, mlp_ratio=mlp_ratio) for _ in range(dec_depth)
            ])
            self.final_norm = RMSNorm(dec_dim, elementwise_affine=False)
            self.final_mod = nn.Sequential(nn.SiLU(), zero(nn.Linear(dec_dim, 2 * dec_dim)))
            self.out_proj = nn.Linear(dec_dim, 16)
        else:
            raise ValueError(f'Unknown VAE arch: {arch}')

    def encode(self, x):
        if self.arch == 'spatial':
            h = self.stem(x)
            for layer in self.enc:
                h = layer(h)
            mu, lv = self.posterior(self.enc_attn(h)).float().chunk(2, dim=1)
            return mu, lv.clamp(-12.0, 8.0)
        return self.encoder(x)

    def decode(self, z):
        if self.arch == 'spatial':
            h = self.dec_attn(self.z_in(z))
            for layer in self.dec:
                h = layer(h)
            return self.output(h)
        if self.arch == 'global_style':
            w = self.mapping(z)
            b = z.shape[0]
            h = self.const_4x4.expand(b, -1, -1, -1) + self.z_seed(w).view(b, -1, 4, 4)
            for res_blocks, attn, up in zip(self.dec_stages, self.dec_attns, self.dec_ups):
                for rb in res_blocks:
                    h = rb(h, w)
                h = attn(h)
                if up is not None:
                    h = up(h, w)
            return self.output(h)
        # global_transformer
        w = self.mapping(z)
        b = z.shape[0]
        seed_map = self.z_spatial_seed(w).view(b, -1, 8, 8)
        seed_tokens = self.z_seed_up(seed_map).flatten(2).transpose(1, 2)
        h = self.query_tokens.expand(b, -1, -1) + seed_tokens
        for block in self.dec_blocks:
            h = block(h, w, self.rope_cos, self.rope_sin)
        scale, shift = self.final_mod(w).chunk(2, dim=1)
        h = self.final_norm(h) * (1 + scale[:, None]) + shift[:, None]
        return self.out_proj(h).transpose(1, 2).reshape(b, 16, 16, 16)

    def forward(self, x):
        mu, lv = self.encode(x)
        z = mu + (0.5 * lv).exp() * torch.randn_like(mu)
        return self.decode(z), mu, lv


def vae_loss(x, recon, mu, logvar, beta):
    """(sum squared error + beta * sum KL)/4096, averaged over examples.
    Scaling BOTH terms by the same constant preserves handout beta semantics.
    """
    x, recon, mu, logvar = [v.float() for v in (x, recon, mu, logvar)]
    d = x[0].numel()
    rec = (recon - x).square().flatten(1).sum(1).mean() / d
    kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp())).flatten(1).sum(1).mean()
    loss = rec + beta * kl / d
    return loss, {
        'reconstruction_mse': rec.detach(),
        'kl_sum': kl.detach(),
        'kl_per_input_element': (kl / d).detach(),
        'beta': beta,
        'posterior_mu_rms': mu.square().mean().sqrt().detach(),
        'posterior_std_mean': (logvar * 0.5).exp().mean().detach(),
    }
