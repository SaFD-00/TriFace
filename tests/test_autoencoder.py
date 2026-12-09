from hashlib import sha256
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from src import autoencoder


@pytest.fixture
def flux_payload(tmp_path, monkeypatch):
    root = tmp_path / 'flux'
    root.mkdir()
    config = {'latent_channels': 16}
    weights = b'fixture safetensors payload'
    (root / 'config.json').write_text(json.dumps(config))
    (root / 'diffusion_pytorch_model.safetensors').write_bytes(weights)
    (root / 'diffusion_pytorch_model.bin').write_bytes(b'unrelated weights')
    identity = dict(
        autoencoder._FLUX_IDENTITY,
        config_sha256=sha256((root / 'config.json').read_bytes()).hexdigest(),
        weights_sha256=sha256(weights).hexdigest(),
    )
    monkeypatch.setattr(autoencoder, '_FLUX_IDENTITY', identity)
    options = {
        'model_id': identity['model_id'], 'revision': identity['revision'],
        'local_path': str(root), 'posterior': 'mode', 'use_slicing': False,
    }

    def from_config(actual):
        assert actual == config
        return torch.nn.Linear(1, 1)

    def load(actual):
        assert actual == weights
        return {'weight': torch.ones(1, 1), 'bias': torch.zeros(1)}

    monkeypatch.setitem(sys.modules, 'diffusers', SimpleNamespace(
        AutoencoderKL=SimpleNamespace(from_config=from_config),
    ))
    monkeypatch.setitem(sys.modules, 'safetensors.torch', SimpleNamespace(load=load))
    return root, identity, options


@pytest.mark.parametrize('key,value', [('model_id', 'another/vae'), ('revision', 'main')])
def test_local_path_cannot_override_pinned_ae_identity(flux_payload, key, value):
    _, _, options = flux_payload
    with pytest.raises(ValueError, match='pinned revision'):
        autoencoder.FrozenFluxAE({'ae': dict(options, **{key: value})}, 'cpu')


@pytest.mark.parametrize('filename', ['config.json', 'diffusion_pytorch_model.safetensors'])
def test_ae_rejects_changed_local_payload(flux_payload, filename):
    root, identity, options = flux_payload
    (root / filename).write_bytes(b'changed bytes')
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        autoencoder.FrozenFluxAE({'ae': options}, 'cpu', expected_identity=identity)


def test_ae_rejects_foreign_checkpoint_identity_before_reading(flux_payload):
    root, identity, options = flux_payload
    (root / 'config.json').unlink()
    with pytest.raises(ValueError, match='identity differs'):
        autoencoder.FrozenFluxAE(
            {'ae': options}, 'cpu', expected_identity=dict(identity, weights_sha256='0' * 64),
        )


def test_ae_relocation_preserves_identity(flux_payload, tmp_path):
    root, identity, options = flux_payload
    relocated = root.rename(tmp_path / 'relocated')
    ae = autoencoder.FrozenFluxAE(
        {'ae': dict(options, local_path=str(relocated))}, 'cpu', expected_identity=identity,
    )
    assert ae.identity == identity
    assert ae.resolved_revision == identity['revision']
    assert torch.equal(ae.model.weight, torch.ones(1, 1))
    assert not ae.model.training and not any(p.requires_grad for p in ae.model.parameters())


def test_hub_resolves_only_the_pinned_payload_files(flux_payload, monkeypatch):
    root, identity, options = flux_payload
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(root / kwargs['filename'])

    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(hf_hub_download=download))
    ae = autoencoder.FrozenFluxAE({'ae': dict(options, local_path=None)}, 'cpu', expected_identity=identity)
    assert ae.identity == identity
    assert calls == [
        {'repo_id': identity['model_id'], 'revision': identity['revision'], 'filename': filename}
        for filename in ('config.json', 'diffusion_pytorch_model.safetensors')
    ]
