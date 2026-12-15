"""Unit tests for TriFace architectures, schedules, objectives, and 50-NFE solvers."""
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from src.config import CAPS, build_model, load_config, validate_config
from src.models.vae import vae_loss
from src.objectives import DiffusionSchedule, Objective, flow_times
from src.sampling import generate_latents, initial_noise
from src.training import lr_at

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('arch,extra', [
    ('global_style', dict(z_dim=256, style_dim=512, map_layers=4, enc_channels=[128, 192, 256],
                          dec_channels=[480, 352, 224], blocks=2, dec_blocks=3, heads=8)),
    ('global_transformer', dict(z_dim=256, map_layers=4, enc_channels=[128, 192, 256],
                                dec_dim=448, dec_depth=9, blocks=2, heads=8, mlp_ratio=4)),
])
def test_global_vae_architectures_respect_cap_and_shapes(arch, extra):
    cfg = load_config(ROOT / 'configs/vae.yaml')
    cfg['model'].update(arch=arch, **extra)
    audit = validate_config(cfg, 'final_preflight')
    assert audit['parameters'] <= CAPS['vae']
    assert audit['nfe'] == 1

    small = deepcopy(cfg)
    if arch == 'global_style':
        small['model'].update(z_dim=16, style_dim=64, map_layers=2,
                              enc_channels=[32, 32, 64], dec_channels=[64, 32, 32], blocks=1, dec_blocks=1, heads=4)
    else:
        small['model'].update(z_dim=16, map_layers=2,
                              enc_channels=[32, 32, 64], dec_dim=64, dec_depth=2, blocks=1, heads=4, mlp_ratio=2)
    model = build_model(small)
    x = torch.randn(2, 16, 16, 16)
    recon, mu, lv = model(x)
    assert recon.shape == x.shape
    assert mu.shape == lv.shape == (2, 16)
    loss, parts = vae_loss(x, recon, mu, lv, beta=0.35)
    assert torch.isfinite(loss)
    loss.backward()
    noise = initial_noise(model, small, [0, 1], 42, 'cpu')
    assert noise.shape == (2, 16)
    lat, nfe = generate_latents(model, noise, small)
    assert lat.shape == x.shape and nfe == 1


def test_lightning_dit_respects_cap_zero_init_and_independent_blocks():
    cfg = load_config(ROOT / 'configs/flow.yaml')
    cfg['model'].update(arch='lightning_dit', dim=480, depth=11, heads=8, patch_size=1,
                        mlp_ratio=4, use_long_skip=True)
    audit = validate_config(cfg, 'final_preflight')
    assert audit['parameters'] <= CAPS['flow']
    assert audit['nfe'] == 50

    small = deepcopy(cfg)
    small['model'].update(dim=64, depth=4, heads=4, mlp_ratio=2)
    model = build_model(small)
    # Zero-initialized output gives zero velocity at initialization.
    x = torch.randn(2, 16, 16, 16)
    t = torch.rand(2)
    y = model(x, t)
    assert y.shape == x.shape
    torch.testing.assert_close(y, torch.zeros_like(y))
    # Independent block weights.
    assert not torch.equal(model.blocks[0].qkv.weight, model.blocks[1].qkv.weight)


def test_edm_unet_respects_cap_and_shifted_cosine():
    cfg = load_config(ROOT / 'configs/diffusion.yaml')
    cfg['model'].update(arch='edm_unet', channels=[176, 352, 480], blocks=2, heads=8,
                        attention_resolutions=[16, 8, 4], dropout=0.05)
    cfg['diffusion'].update(schedule='shifted_cosine', logsnr_shift=-1.0, loss_weighting='soft_min_snr')
    audit = validate_config(cfg, 'final_preflight')
    assert audit['parameters'] <= CAPS['diffusion']
    assert audit['nfe'] == 50

    small = deepcopy(cfg)
    small['model'].update(channels=[32, 64, 64], blocks=1, heads=4)
    model = build_model(small)
    obj = Objective(small, 'cpu')
    loss, parts = obj(model, torch.randn(2, 16, 16, 16), step=1)
    assert torch.isfinite(loss) and torch.isfinite(parts['epsilon_mse'])
    loss.backward()


@pytest.mark.parametrize('sampler,steps,spacing', [
    ('midpoint', 25, 'quadratic_noise'),
    ('midpoint', 25, 'cosine_grid'),
    ('ab2', 50, 'quadratic_noise'),
    ('ab2', 50, 'shift_s2'),
    ('ab3', 50, 'quadratic_noise'),
    ('ab3', 50, 'cosine_grid'),
])
def test_flow_solvers_exact_on_polynomial_field(sampler, steps, spacing):
    cfg = load_config(ROOT / 'configs/flow.yaml')
    cfg['sampling'].update(sampler=sampler, steps=steps, spacing=spacing)
    validate_config(cfg, 'sample')
    # Linear velocity v(t) = 2*t => x(0) - x(1) = integral_1^0 2t dt = -1.
    out, nfe = generate_latents(lambda x, t: 2.0 * t[:, None, None, None] * torch.ones_like(x),
                                torch.zeros(2, 16, 16, 16), cfg)
    assert nfe == 50
    torch.testing.assert_close(out, -torch.ones_like(out), atol=2e-3, rtol=1e-3)


@pytest.mark.parametrize('sampler,spacing', [
    ('ddim', 'karras'),
    ('dpmpp2m_karras', 'karras'),
    ('dpmpp2m_karras', 'power_ddim_085'),
    ('unipc', 'linspace'),
])
def test_diffusion_solvers_50_nfe(sampler, spacing):
    cfg = load_config(ROOT / 'configs/diffusion.yaml')
    cfg['diffusion'].update(schedule='shifted_cosine', logsnr_shift=-0.5)
    cfg['sampling'].update(sampler=sampler, steps=50, spacing=spacing)
    validate_config(cfg, 'sample')
    out, nfe = generate_latents(lambda x, t: torch.zeros_like(x), torch.randn(2, 16, 16, 16), cfg)
    assert nfe == 50 and torch.isfinite(out).all()


def test_wsd_lr_schedule_and_mode_flow_times():
    opts = {'lr': 2e-4, 'warmup_steps': 100, 'lr_schedule': 'wsd', 'steps': 1000, 'min_lr_ratio': 0.1}
    assert lr_at(50, opts) == pytest.approx(1e-4)
    assert lr_at(500, opts) == pytest.approx(2e-4)
    assert lr_at(800, opts) == pytest.approx(2e-4)
    assert lr_at(1000, opts) == pytest.approx(2e-5)
    t = flow_times(256, 'cpu', {'time_distribution': 'mode', 'mode_scale': 1.29})
    assert t.shape == (256,) and ((t > 0) & (t < 1)).all()
