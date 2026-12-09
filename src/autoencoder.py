"""TriFace's frozen FLUX image autoencoder from the course handout."""

from hashlib import sha256
import json
from pathlib import Path

import torch


# The two files at the pinned handout revision. See docs/DATA_PREPARATION.md.
_FLUX_IDENTITY = {
    'model_id': 'diffusers/FLUX.1-vae',
    'revision': 'c7628b9ba6c70ff093547d67f5ea12f52ed8ae10',
    'config_sha256': 'bc1e208f414a315365fbecf426838f43b87c9d5c051219e0968a56e2644b2998',
    'weights_sha256': 'f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3',
}
_CONFIG_FILENAME = 'config.json'
_WEIGHTS_FILENAME = 'diffusion_pytorch_model.safetensors'


def ae_identity(options):
    """Return the portable identity required by the configured FLUX source."""
    if any(options.get(key) != _FLUX_IDENTITY[key] for key in ('model_id', 'revision')):
        raise ValueError('Use the assignment-linked diffusers/FLUX.1-vae at the pinned revision')
    return _FLUX_IDENTITY.copy()


def _verified_payload(options, identity, filename, digest_key):
    if options['local_path']:
        path = Path(options['local_path']) / filename
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(
            repo_id=identity['model_id'], filename=filename, revision=identity['revision'],
        ))
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != identity[digest_key]:
        raise ValueError(f'FLUX AE SHA-256 mismatch for {path}; use the two files at the pinned revision')
    return payload


class FrozenFluxAE:
    def __init__(self, cfg, device, expected_identity=None):
        options = cfg['ae']
        self.identity = ae_identity(options)
        if expected_identity is not None and expected_identity != self.identity:
            raise ValueError('FLUX AE identity differs from the input cache or checkpoint')
        self.posterior = options['posterior']
        if self.posterior != 'mode':
            raise ValueError('This cache implementation uses deterministic posterior mode')

        config = _verified_payload(options, self.identity, _CONFIG_FILENAME, 'config_sha256')
        weights = _verified_payload(options, self.identity, _WEIGHTS_FILENAME, 'weights_sha256')

        from diffusers import AutoencoderKL
        from safetensors.torch import load

        # Parse the same bytes that were hashed, with no directory-based weight lookup.
        model = AutoencoderKL.from_config(json.loads(config)).to(dtype=torch.float32)
        model.load_state_dict(load(weights), strict=True)
        self.model = model.to(device).eval().requires_grad_(False)
        if options['use_slicing']:
            self.model.enable_slicing()
        self.resolved_revision = self.identity['revision']

    @torch.no_grad()
    def encode(self, images):
        with torch.autocast(device_type=images.device.type, enabled=False):
            h = self.model.encode(images.float()).latent_dist.mode()
        if h.shape[1:] != (16, 16, 16):
            raise ValueError(f'Unexpected FLUX latent {h.shape}')
        return h

    @torch.no_grad()
    def decode(self, h):
        # Raw mode h goes directly to the decoder in its native coordinates.
        with torch.autocast(device_type=h.device.type, enabled=False):
            image = self.model.decode(h.float()).sample
        if image.shape[1:] != (3, 128, 128):
            raise ValueError(f'Unexpected image {image.shape}')
        return image
