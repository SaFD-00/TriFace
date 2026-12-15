"""Fixed index split, train-only statistics and reversible raw-latent normalization."""
from pathlib import Path
import hashlib, json, operator, re
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from .runtime import sha256 as file_sha256

CACHE_VERSION = 1
_SHA256 = re.compile(r'^[0-9a-f]{64}$')


def ffhq_training_sha256(files):
    """Bind training IDs to image bytes, independently of the dataset location."""
    digest = hashlib.sha256(b'TriFace FFHQ training v1\n')
    for idx in range(60000):
        digest.update(f'{idx:05d}:'.encode('ascii'))
        digest.update(bytes.fromhex(file_sha256(files[idx])))
    return digest.hexdigest()


def load_cache_manifest(folder):
    """Validate the versioned manifest. CachedLatents also checks file contents."""
    return _parse_cache_manifest((Path(folder) / 'manifest.json').read_bytes())


def _parse_cache_manifest(contents):
    meta = json.loads(contents)
    if meta.get('cache_version') != CACHE_VERSION:
        raise ValueError('Unsupported or legacy cache version; rebuild the cache')
    if meta.get('complete') is not True:
        raise RuntimeError('Incomplete cache')
    if type(meta.get('cache_flips')) is not bool:
        raise ValueError('Invalid cache flip setting')
    if meta.get('shape') != [60000, 16, 16, 16] or meta.get('storage_dtype') != 'float16' or meta.get('latent_convention') != 'raw_posterior_mode':
        raise ValueError('Unsupported cache format')
    if not isinstance(meta.get('ffhq_training_sha256'), str) or not _SHA256.fullmatch(meta['ffhq_training_sha256']):
        raise ValueError('Invalid FFHQ training fingerprint')
    identity = meta.get('ae_identity')
    if (not isinstance(identity, dict) or identity.get('model_id') != 'diffusers/FLUX.1-vae'
            or not isinstance(identity.get('revision'), str) or not identity['revision']
            or any(not isinstance(identity.get(k), str) or not _SHA256.fullmatch(identity[k]) for k in ('config_sha256', 'weights_sha256'))):
        raise ValueError('Invalid frozen AE identity')
    names = {'raw.npy', 'stats.pt'} | ({'flipped.npy'} if meta['cache_flips'] else set())
    files = meta.get('file_sha256')
    if (not isinstance(files, dict) or set(files) != names
            or any(not isinstance(v, str) or not _SHA256.fullmatch(v) for v in files.values())):
        raise ValueError('Invalid cache file digests')
    for key in ('train_ids', 'val_ids'):
        ids = meta.get(key)
        if not isinstance(ids, list) or any(type(i) is not int for i in ids):
            raise ValueError(f'Invalid cache {key}')
    if type(meta.get('validation_count')) is not int or type(meta.get('split_seed')) is not int:
        raise ValueError('Invalid cache split settings')
    train, val = split_training(meta['validation_count'], meta['split_seed'])
    if meta['train_ids'] != train.tolist() or meta['val_ids'] != val.tolist():
        raise ValueError('Cache IDs do not match the declared training split')
    return meta


def discover_ffhq(root):
    files = {}
    for path in Path(root).rglob('*.png'):
        if re.fullmatch(r'\d{5}', path.stem):
            idx = int(path.stem)
            if idx in files:
                raise ValueError(f'Duplicate FFHQ index {idx}: {files[idx]}, {path}')
            files[idx] = path
    if set(files) != set(range(70000)):
        missing = sorted(set(range(70000)) - set(files))[:10]
        raise ValueError(f'Require exactly numeric IDs 00000..69999; missing examples={missing}, found={len(files)}')
    return files


def split_training(validation_count, seed):
    if not 0 <= validation_count < 60000:
        raise ValueError('Invalid validation_count')
    order = np.random.default_rng(seed).permutation(60000)
    return np.sort(order[validation_count:]), np.sort(order[:validation_count])


def load_rgb(path):
    with Image.open(path) as im:
        if im.size != (128, 128):
            raise ValueError(f'Expected 128x128 thumbnail, not {im.size}: {path}')
        arr = np.asarray(im.convert('RGB'), dtype=np.float32) / 127.5 - 1
    return torch.from_numpy(arr.copy()).permute(2, 0, 1)


class TrainImages(Dataset):
    def __init__(self, root):
        self.files = discover_ffhq(root)

    def __len__(self):
        return 60000  # Never loads IDs 60000..69999.

    def __getitem__(self, i):
        i = operator.index(i)
        if not 0 <= i < len(self):
            raise IndexError('Training image index outside 00000..59999')
        return load_rgb(self.files[i]), i


class LatentNormalizer:
    def __init__(self, stats, device='cpu'):
        self.mean = torch.as_tensor(stats['mean'], dtype=torch.float32, device=device).view(1, 16, 1, 1)
        self.std = torch.as_tensor(stats['std'], dtype=torch.float32, device=device).view(1, 16, 1, 1)
        if not torch.isfinite(self.mean).all() or not torch.isfinite(self.std).all() or (self.std <= 0).any():
            raise ValueError('Invalid latent statistics')

    def normalize(self, h):
        return (h.float() - self.mean) / self.std

    def denormalize(self, x):
        return x.float() * self.std + self.mean


class CachedLatents:
    """Memory map on CPU; GPU-resident float16 tensor (<1 GB total) on CUDA to eliminate PCIe/mmap latency.
    Training samples are drawn with replacement using a checkpointed CPU RNG.
    """
    def __init__(self, folder, device='cpu', preload_gpu=True):
        root = Path(folder)
        contents = (root / 'manifest.json').read_bytes()
        self.fingerprint = hashlib.sha256(contents).hexdigest()
        self.meta = _parse_cache_manifest(contents)
        for name, digest in self.meta['file_sha256'].items():
            if file_sha256(root / name) != digest:
                raise ValueError(f'Cache file digest mismatch: {name}')
        self.raw = np.load(root / 'raw.npy', mmap_mode='r')
        if self.raw.shape != (60000, 16, 16, 16) or self.raw.dtype != np.float16:
            raise ValueError(f'Invalid raw cache shape or dtype: {self.raw.shape}, {self.raw.dtype}')
        self.flip = np.load(root / 'flipped.npy', mmap_mode='r') if self.meta['cache_flips'] else None
        if self.flip is not None and (self.flip.shape != self.raw.shape or self.flip.dtype != np.float16):
            raise ValueError(f'Invalid flip cache shape or dtype: {self.flip.shape}, {self.flip.dtype}')
        self.stats = torch.load(root / 'stats.pt', map_location='cpu', weights_only=True)
        if not isinstance(self.stats, dict):
            raise ValueError('Invalid cache statistics')
        self.device = torch.device(device)
        self.normalizer = LatentNormalizer(self.stats, self.device)
        self.train_ids = np.asarray(self.meta['train_ids'], dtype=np.int64)
        self.val_ids = np.asarray(self.meta['val_ids'], dtype=np.int64)
        if self.stats.get('train_count') != len(self.train_ids):
            raise ValueError('Cache statistics count does not match the fitting split')
        if self.stats.get('elements_per_channel') != len(self.train_ids) * 256:
            raise ValueError('Cache statistics element count does not match the fitting split')
        self.raw_gpu = None
        self.flip_gpu = None
        if preload_gpu and self.device.type == 'cuda':
            self.raw_gpu = torch.from_numpy(np.array(self.raw, copy=True)).to(self.device)
            if self.flip is not None:
                self.flip_gpu = torch.from_numpy(np.array(self.flip, copy=True)).to(self.device)

    def batch(self, ids, flip_flags=None):
        ids = np.asarray(ids)
        if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or np.any((ids < 0) | (ids >= 60000)):
            raise ValueError('Cache batch IDs must be training-population IDs 00000..59999')
        if self.raw_gpu is not None:
            idx = torch.as_tensor(ids, dtype=torch.long, device=self.device)
            h = self.raw_gpu.index_select(0, idx).float()
            if flip_flags is not None and np.any(flip_flags):
                if self.flip_gpu is None:
                    raise RuntimeError('Flip cache unavailable')
                mask = torch.as_tensor(flip_flags, dtype=torch.bool, device=self.device)
                h = torch.where(mask[:, None, None, None], self.flip_gpu.index_select(0, idx).float(), h)
            return self.normalizer.normalize(h)
        h = np.array(self.raw[ids], dtype=np.float32, copy=True)
        if flip_flags is not None and np.any(flip_flags):
            if self.flip is None:
                raise RuntimeError('Flip cache unavailable')
            h[flip_flags] = self.flip[ids[flip_flags]]
        # Normalize each training batch with the statistics used to denormalize samples.
        return self.normalizer.normalize(torch.from_numpy(h).to(self.device))

    def random_batch(self, n, generator):
        ids = self.train_ids[torch.randint(len(self.train_ids), (n,), generator=generator).numpy()]
        flags = (torch.rand(n, generator=generator).numpy() < 0.5) if self.flip is not None else None
        return self.batch(ids, flags)
