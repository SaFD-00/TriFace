"""Exercise sampling metadata with the real generators and a synthetic image decoder."""
import json
from pathlib import Path

import pytest
import torch

from scripts import sample
from src.autoencoder import ae_identity
from src.config import build_model, load_config
from src.data import CACHE_VERSION
from src.evaluation import image_set_manifest_path
from src.runtime import sha256
from src.sampling import effective_sampling, expected_nfe, flow_time_grid, generate_latents


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def diffusion_checkpoint(tmp_path):
    cfg = load_config(ROOT / 'configs/dev_diffusion.yaml')
    cfg['model'].update(channels=[16, 16], blocks=1, heads=4, attention_resolutions=[8])
    cfg['sampling']['steps'] = 2
    return write_checkpoint(tmp_path / 'final.pt', cfg, train_count=58000)


@pytest.fixture
def legacy_flow_checkpoint(tmp_path):
    cfg = load_config(ROOT / 'configs/submission/flow.yaml')
    cfg['model'].update(dim=32, depth=1, heads=4)
    cfg['sampling']['spacing'] = 'leading'
    return write_checkpoint(tmp_path / 'final.pt', cfg, train_count=60000)


def write_checkpoint(path, cfg, train_count):
    model = build_model(cfg)
    torch.save({
        'config': cfg,
        'cache_version': CACHE_VERSION,
        'ae_identity': ae_identity(cfg['ae']),
        'normalizer': {'mean': torch.zeros(16), 'std': torch.ones(16)},
        'model': model.state_dict(),
        'selected_weights': 'ema',
        'train_count': train_count,
        'cache_fingerprint': 'a' * 64,
        'run_id': 'test',
        'step': 1,
    }, path)
    return path


@pytest.mark.parametrize(('sampler', 'override', 'used'), [
    ('ddim', 'leading', 'leading'),
    ('ddim', 'linspace', 'linspace'),
    ('dpmpp2m', 'linspace', 'linspace'),
    ('dpmpp2m', None, 'linspace'),
])
def test_generation_manifest_records_actual_spacing(
    tmp_path, monkeypatch, diffusion_checkpoint, sampler, override, used,
):
    class SyntheticDecoder:
        def __init__(self, cfg, device, expected_identity):
            assert expected_identity == ae_identity(cfg['ae'])

        def decode(self, latents):
            return latents.new_zeros((len(latents), 3, 128, 128))

    monkeypatch.setattr(sample, 'FrozenFluxAE', SyntheticDecoder)
    target = tmp_path / 'images'
    argv = ['--checkpoint', str(diffusion_checkpoint), '--purpose', 'dev', '--count', '3',
            '--device', 'cpu', '--sampler', sampler, '--steps', '2', '--batch-size', '2',
            '--seed', '66', '--out', str(target)]
    if override is not None:
        argv += ['--spacing', override]
    sample.main(argv)
    manifest = json.loads(image_set_manifest_path(target).read_text())
    assert manifest['sampling']['spacing'] == used
    assert manifest['sampling']['sampler'] == sampler
    assert manifest['actual_nfe'] == manifest['expected_nfe'] == 2
    assert manifest['seed'] == 66
    assert manifest['precision_used'] == 'torch.float32'
    assert manifest['generation_seconds'] > 0
    assert manifest['complete'] and len(manifest['image_sha256']) == 3


@pytest.mark.parametrize(('family', 'overrides'), [
    ('diffusion', {'sampler': 'dpmpp2m', 'spacing': 'leading'}),
    ('flow', {'spacing': 'leading'}),
    ('vae', {'spacing': 'linspace'}),
])
def test_explicit_inapplicable_spacing_is_rejected(family, overrides):
    cfg = load_config(ROOT / f'configs/{family}.yaml')
    with pytest.raises(ValueError, match='spacing'):
        effective_sampling(cfg, overrides)


def test_flow_quadratic_noise_spacing_keeps_fifty_heun_calls():
    cfg = load_config(ROOT / 'configs/submission/flow.yaml', stage='final_preflight')
    assert cfg['sampling']['spacing'] == 'quadratic_noise'
    calls = []

    def velocity(x, t):
        calls.append(t[0].item())
        return torch.ones_like(x)

    grid = flow_time_grid(25, 'quadratic_noise', 'cpu')
    expected = [t.item() for pair in zip(grid[:-1], grid[1:]) for t in pair]
    assert grid[0] == 1 and grid[-1] == 0 and grid[1] > 0.96
    latent, nfe = generate_latents(velocity, torch.zeros(2, 16, 16, 16), cfg)
    assert nfe == 50 and calls == expected
    torch.testing.assert_close(latent, -torch.ones_like(latent))


def test_submission_flow_euler_override_uses_uniform_grid():
    preset = ROOT / 'configs/submission/flow.yaml'
    overrides = ('sampling.sampler=euler', 'sampling.steps=50')
    cfg = load_config(preset, overrides, stage='final_preflight')
    original = load_config(preset)
    assert cfg['sampling'] == effective_sampling(original, {'sampler': 'euler', 'steps': 50})
    assert cfg['sampling']['spacing'] == 'leading'
    assert expected_nfe(cfg) == 50
    with pytest.raises(ValueError, match='spacing'):
        effective_sampling(original, {'sampler': 'euler', 'spacing': 'quadratic_noise'})
    with pytest.raises(ValueError, match='spacing'):
        load_config(preset, (*overrides, 'sampling.spacing=quadratic_noise'))


@pytest.mark.parametrize('spacing', ['quadratic_noise', 'leading'])
def test_replay_flow_manifest_after_checkpoint_moves(tmp_path, monkeypatch, legacy_flow_checkpoint, spacing):
    class SyntheticDecoder:
        def __init__(self, cfg, device, expected_identity):
            assert expected_identity == ae_identity(cfg['ae'])

        def decode(self, latents):
            return torch.nn.functional.interpolate(latents[:, :3].tanh(), scale_factor=8, mode='nearest')

    monkeypatch.setattr(sample, 'FrozenFluxAE', SyntheticDecoder)
    original = tmp_path / 'original'
    sample.main(['--checkpoint', str(legacy_flow_checkpoint), '--device', 'cpu', '--out', str(original),
                 '--purpose', 'qualitative', '--seed', '66', '--steps', '2', '--batch-size', '7',
                 *(['--spacing', spacing] if spacing == 'quadratic_noise' else [])])
    receipt = image_set_manifest_path(original).rename(tmp_path / 'portable.json')
    original.rename(tmp_path / 'archived-images')
    checkpoint = legacy_flow_checkpoint.rename(tmp_path / 'portable.pt')
    replayed = tmp_path / 'replayed'
    sample.main(['--checkpoint', str(checkpoint), '--device', 'cpu', '--out', str(replayed),
                 '--generation-manifest', str(receipt), '--count', '20'])

    manifest = json.loads(receipt.read_text())
    replay = json.loads(image_set_manifest_path(replayed).read_text())
    assert replay['checkpoint'] != manifest['checkpoint']
    assert replay['sampling']['spacing'] == spacing
    assert replay['expected_nfe'] == replay['actual_nfe'] == 4
    for key in ('checkpoint_sha256', 'sampling', 'purpose', 'count', 'seed', 'image_sha256'):
        assert replay[key] == manifest[key]


@pytest.mark.parametrize(('change', 'extra', 'error'), [
    ({'complete': False}, [], 'complete'),
    ({'checkpoint_sha256': '0' * 64}, [], 'Checkpoint SHA-256'),
    ({'model': 'diffusion', 'sampling': {'sampler': 'ddim', 'steps': 4, 'spacing': 'leading'}},
     [], 'Checkpoint model'),
    ({'sampling': {'weights': 'raw'}}, [], 'recorded weight selection'),
    ({'actual_nfe': 2}, [], 'NFE'),
    ({}, ['--purpose', 'fid'], 'purpose conflicts'),
    ({}, ['--count', '1'], 'count conflicts'),
    ({}, ['--seed', '67'], 'seed conflicts'),
    ({}, ['--sampler', 'euler'], 'sampler conflicts'),
    ({}, ['--steps', '5'], 'steps conflicts'),
    ({}, ['--spacing', 'leading'], 'spacing conflicts'),
    ({}, ['--batch-size', '3'], 'batch-size conflicts'),
])
def test_invalid_replay_is_rejected_before_model_allocation(
    tmp_path, monkeypatch, legacy_flow_checkpoint, change, extra, error,
):
    def fail_if_allocated(cfg):
        pytest.fail('Allocated a model before validating the replay inputs')

    monkeypatch.setattr('src.inference.build_model', fail_if_allocated)
    sampling = {'sampler': 'heun', 'steps': 2, 'spacing': 'quadratic_noise', 'batch_size': 7, 'weights': 'ema'}
    manifest = {'complete': True, 'purpose': 'qualitative', 'model': 'flow', 'count': 20,
                'seed': 66, 'checkpoint_sha256': sha256(legacy_flow_checkpoint),
                'expected_nfe': 4, 'actual_nfe': 4, **change}
    manifest['sampling'] = {**sampling, **change.get('sampling', {})}
    receipt = tmp_path / 'generation.json'
    receipt.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=error):
        sample.main(['--checkpoint', str(legacy_flow_checkpoint), '--device', 'cpu',
                     '--generation-manifest', str(receipt), *extra])
