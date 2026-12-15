import contextlib, copy, hashlib, importlib.metadata, json, os, platform, random, subprocess, tempfile
from pathlib import Path
import numpy as np
import torch


def json_save(value, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding='utf-8')


def atomic_json_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, default=str)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def source_revision():
    root = Path(__file__).resolve().parent.parent

    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], stderr=subprocess.DEVNULL, text=True, timeout=5).strip()

    try:
        if Path(git('rev-parse', '--show-toplevel')).resolve() != root:
            return {'git_commit': None, 'git_dirty': None}
        return {'git_commit': git('rev-parse', 'HEAD'), 'git_dirty': bool(git('status', '--porcelain'))}
    except (OSError, subprocess.SubprocessError):
        return {'git_commit': None, 'git_dirty': None}


def stream_sha256(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(block)
    return digest.hexdigest()


def sha256(path):
    with open(path, 'rb') as f:
        return stream_sha256(f)


def seed_torch(seed, device):
    device = get_device(device)
    # torch.manual_seed also seeds all CUDA generators, including unrelated GPUs.
    torch.random.default_generator.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.init()
        torch.cuda.default_generators[device.index].manual_seed(seed)


def seed_all(seed, device=None):
    random.seed(seed)
    np.random.seed(seed)
    seed_torch(seed, device or 'cpu')
    # Same-environment reproducibility, not a cross-hardware bitwise guarantee.
    torch.backends.cudnn.benchmark = False


def get_device(name):
    device = torch.device(name)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. CPU smoke tests: --set device=cpu. Do not silently train full runs on CPU.')
        index = torch.cuda.current_device() if device.index is None else device.index
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError(f'CUDA device index out of range: {index}')
        return torch.device('cuda', index)
    return device


def precision_dtype(device, setting):
    if setting not in ('auto', 'bf16', 'fp16', 'fp32'):
        raise ValueError(setting)
    device = get_device(device)
    if device.type != 'cuda' or setting == 'fp32':
        return None
    if setting in ('auto', 'bf16'):
        with torch.cuda.device(device):
            supported = torch.cuda.is_bf16_supported()
        if setting == 'auto':
            return torch.bfloat16 if supported else torch.float16
        if not supported:
            raise RuntimeError('BF16 unsupported on selected device; use auto or fp16')
    return {'bf16': torch.bfloat16, 'fp16': torch.float16}[setting]


def amp_context(device, dtype):
    return torch.autocast(device_type=device.type, dtype=dtype) if dtype else contextlib.nullcontext()


def environment(device=None):
    device = get_device(device or 'cpu')
    versions = {}
    for key in ['torch', 'numpy', 'diffusers', 'clean-fid', 'Pillow', 'tensorboard']:
        try:
            versions[key] = importlib.metadata.version(key)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = 'not installed'
    return {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'versions': versions,
        'cuda_available': torch.cuda.is_available(),
        'device': str(device),
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'gpu_capability': list(torch.cuda.get_device_capability(device)) if device.type == 'cuda' else None,
    }


def rng_state(device):
    device = get_device(device)
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
    }


def restore_rng(s, device):
    device = get_device(device)
    if (s['cuda'] is None) != (device.type != 'cuda'):
        raise ValueError('RNG state does not match the selected device type')
    random.setstate(s['python'])
    np.random.set_state(s['numpy'])
    torch.set_rng_state(s['torch'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(s['cuda'], device)


def atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temp)
    os.replace(temp, path)


class EMA:
    def __init__(self, model, decay, warmup=True):
        raw = getattr(model, '_orig_mod', model)
        self.model = copy.deepcopy(raw).eval().requires_grad_(False)
        self.decay, self.warmup = decay, warmup
        self._ema_params = list(self.model.parameters())
        self._param_names = [name for name, _ in self.model.named_parameters()]
        self._ema_buffers = list(self.model.buffers())
        self._buffer_names = [name for name, _ in self.model.named_buffers()]

    @torch.no_grad()
    def update(self, model, step):
        raw = getattr(model, '_orig_mod', model)
        d = min(self.decay, (1 + step) / (10 + step)) if self.warmup else self.decay
        src_p = dict(raw.named_parameters())
        src_list = [src_p[name].detach() for name in self._param_names]
        if self._ema_params:
            torch._foreach_lerp_(self._ema_params, src_list, 1.0 - d)
        src_b = dict(raw.named_buffers())
        for name, b in zip(self._buffer_names, self._ema_buffers):
            b.copy_(src_b[name])
