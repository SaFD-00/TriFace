"""Run sealed development plans through the existing TriFace CLI entry points."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import torch
import yaml

from .config import CAPS, read_yaml
from .data import CACHE_VERSION
from .evaluation import DEV_FID_STATUSES, image_set_manifest_path, validate_image_set
from .experiments import eval_key, load_plan, selected_gpu, verify_bindings
from .runtime import atomic_json_save, sha256, stream_sha256
from .sampling import effective_sampling, records_spacing

_ROOT = Path(__file__).resolve().parents[1]
_DEV = Path('artifacts/dev')
_EXPERIMENTS = _DEV / 'experiments'
GPU_LOCK = _EXPERIMENTS / '.gpu.lock'
_ACTIVE = {'train': 'TRAINING', 'sample': 'SAMPLING', 'fid': 'EVALUATING'}
_FAILED = {'FAILED', 'INTERRUPTED'}
_PRECISION = {'bf16': 'torch.bfloat16', 'fp16': 'torch.float16', 'fp32': 'torch.float32'}


def _token(value, label):
    if type(value) is not str or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', value):
        raise ValueError(f'Invalid {label}: {value!r}')
    return value


def _digest(value, label):
    if type(value) is not str or not re.fullmatch(r'[a-f0-9]{64}', value):
        raise ValueError(f'Invalid {label} SHA-256')
    return value


def _number(value, label, minimum=0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError(f'Invalid {label}')
    return value


def _safe_path(root, value, boundary):
    path = Path(value)
    if path.is_absolute() or '..' in path.parts or not path.is_relative_to(boundary):
        raise ValueError(f'Path outside {boundary}: {path}')
    absolute = root / path
    if absolute.resolve() != absolute:
        raise ValueError(f'Symlink in experiment path: {path}')
    return absolute


def _json(path):
    try:
        document = json.loads(path.read_text(encoding='utf-8'))
    except ValueError as exc:
        raise ValueError(f'Invalid JSON artifact: {path}') from exc
    if not isinstance(document, dict):
        raise ValueError(f'Expected an object in {path}')
    return document


def _new_json(path, document):
    """Publish a whole file atomically and keep any existing immutable artifact."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix='.publish-', dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        atomic_json_save(document, temporary)
        os.link(temporary, path)
    _sync_directory(path.parent)


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@dataclass(frozen=True)
class _Run:
    root: Path
    path: Path
    plan: dict

    @property
    def plan_id(self):
        return self.plan.get('plan_digest')

    def at(self, *parts):
        return _safe_path(self.root, self.path.parent.joinpath(*parts), _EXPERIMENTS)

    def relative(self, path):
        return str(path.relative_to(self.root))

    def trials(self, selection):
        if selection == 'all':
            return self.plan['trials']
        _token(selection, 'trial')
        for trial in self.plan['trials']:
            if trial['id'] == selection:
                return [trial]
        raise ValueError(f'Unknown trial: {selection}')


def _open_run(plan_path, root):
    root = Path(root).resolve()
    path = Path(plan_path)
    if path.is_absolute():
        path = path.relative_to(root)
    _safe_path(root, path, _EXPERIMENTS)
    plan = load_plan(path, root=root, verify=False)
    if plan.get('purpose', plan.get('suite', {}).get('purpose')) != 'dev':
        raise ValueError('The experiment runner only accepts internal development plans')
    if plan['status'] == 'SEALED':
        suite = _token(plan.get('suite_id', plan['suite']['suite_id']), 'suite')
        plan_id = _digest(plan['plan_digest'], 'plan')
        if path != _EXPERIMENTS / suite / plan_id / 'plan.json':
            raise ValueError('Sealed plan must remain at its reserved plan path')
    return _Run(root, path, plan)


def _state(run, trial):
    path = run.at('state', _token(trial['id'], 'trial') + '.json')
    if path.is_file():
        state = _json(path)
        if (state.get('plan_id') != run.plan_id or state.get('trial_id') != trial['id']
                or state.get('schema_version') != 1):
            raise ValueError(f'Invalid trial state: {path}')
        return state
    status = 'BLOCKED' if run.plan['status'] == 'BLOCKED' else 'PLANNED'
    return {'schema_version': 1, 'plan_id': run.plan_id, 'trial_id': trial['id'],
            'status': status, 'training': None, 'evaluations': [], 'active': None, 'failure': None}


def _save_state(run, state):
    path = run.at('state', state['trial_id'] + '.json')
    atomic_json_save(state, path)
    _sync_directory(path.parent)


def get_state(plan_path, trial='all', *, root=_ROOT):
    run = _open_run(plan_path, root)
    states = {item['id']: _state(run, item) for item in run.trials(trial)}
    return states if trial == 'all' else states[trial]


class GpuBusy(RuntimeError):
    """Another compute process occupies the selected GPU."""


@contextmanager
def gpu_lease(root):
    """Hold the single lease shared by the GPU pool: one TriFace GPU job at a time."""
    path = _safe_path(Path(root).resolve(), GPU_LOCK, _EXPERIMENTS)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('GPU lease held by another runner or child process') from exc
        yield fd
    finally:
        # A launched child inherits this open file description. Do not unlock it explicitly.
        os.close(fd)


def _process_token(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rpartition(') ')[2].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    if fields[0] in ('Z', 'X'):
        return None
    return {'pid': pid, 'start_ticks': fields[19],
            'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}


def _alive(token):
    return token is not None and _process_token(token['pid']) == token


def busy_gpus():
    """Return {GPU UUID: [PID, ...]} for every active compute process on the host."""
    cmd = ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits']
    output = subprocess.check_output(cmd, text=True, timeout=30)
    busy = {}
    for line in output.splitlines():
        if line.startswith('No running processes') or not line.strip():
            continue
        columns = [value.strip() for value in line.split(',')]
        if len(columns) != 2 or not columns[1].isdigit():
            raise RuntimeError('Unable to establish GPU compute occupancy')
        busy.setdefault(columns[0], []).append(int(columns[1]))
    return busy


def _check_gpu_idle(uuid):
    if type(uuid) is not str or not re.fullmatch(r'GPU-[a-fA-F0-9-]+', uuid):
        raise ValueError('The plan has no valid physical GPU UUID')
    active = busy_gpus().get(uuid)
    if active:
        raise GpuBusy(f'{uuid} has an active compute process (PID {active[0]})')


def _reference(run):
    ref = _safe_path(run.root, run.plan['suite']['evaluation']['reference'], Path('artifacts'))
    sidecar = ref.with_name('validation_reference.json')
    _safe_path(run.root, run.relative(sidecar), Path('artifacts'))
    digest = sha256(ref)
    if (ref.name != 'validation_clean_fid.npz' or digest != run.plan['bindings']['reference_sha256']
            or sha256(sidecar) != run.plan['bindings']['reference_sidecar_sha256']):
        raise ValueError('Internal reference or sidecar differs from the sealed plan')
    document = _json(sidecar)
    if (document.get('kind') != 'internal_validation_only' or document.get('not_course_reference') is not True
            or document.get('reference_stats_sha256') != digest
            or document.get('cache_fingerprint') != run.plan['bindings']['cache_fingerprint']):
        raise ValueError('Only the verified internal reference is supported')
    return ref, sidecar


def _matches_environment(recorded, plan):
    if not isinstance(recorded, dict) or recorded.get('device') != 'cuda:0':
        return False
    capability = plan.get('compute_capability')
    if capability and recorded.get('gpu_capability') != [int(n) for n in capability.split('.')]:
        return False
    for actual, expected in (('gpu', 'gpu_name'), ('python', 'python')):
        if expected in plan and recorded.get(actual) != plan[expected]:
            return False
    versions = recorded.get('versions', {})
    return all(versions.get(key) == value for key, value in plan.get('versions', {}).items()
               if key in ('torch', 'numpy', 'diffusers', 'clean-fid', 'Pillow', 'tensorboard'))


def _bound(run, *, check_deadline=True):
    if run.plan['status'] != 'SEALED':
        raise ValueError(f"Plan is blocked: {run.plan.get('blocked_reasons', [])}")
    verify_bindings(run.plan, root=run.root, check_deadline=check_deadline)
    _reference(run)


def _budget(run, trial, stage, fraction):
    budget = run.plan['budget']
    receipt = _safe_path(run.root, run.plan['budget_path'], Path('artifacts'))
    if sha256(receipt) != budget['receipt_sha256']:
        raise ValueError('Budget receipt differs from the sealed plan')
    measurement = _json(receipt)
    estimate = next(row for row in budget['trial_estimates'] if row['trial'] == trial['id'])
    field = {'train': 'train_seconds', 'sample': 'sample_seconds_per_set', 'fid': 'fid_seconds_per_set'}[stage]
    next_hours = _number(estimate[field], 'estimated stage seconds') * fraction / 3600
    available = _number(budget['dev_available_hours'], 'verified dev budget')
    deadline = datetime.fromisoformat(budget['deadline_utc'].replace('Z', '+00:00'))
    measured = datetime.fromisoformat(measurement['measured_at_utc'].replace('Z', '+00:00'))
    now = datetime.now(timezone.utc)
    remaining = min((deadline-now).total_seconds()/3600,
                    measurement['available_hours'] - (now-measured).total_seconds()/3600)
    remaining_dev = max(0., remaining * (1-measurement['reserve_fraction']) - measurement['overhead_hours'])
    remaining_dev *= 1-measurement['final_fraction']
    consumed = 0.
    for branch in ('attempts', 'eval'):
        for path in run.at(branch).glob('*/*/*.intent.json'):
            intent = _json(_safe_path(run.root, run.relative(path), _EXPERIMENTS))
            result_path = path.with_name(path.name.removesuffix('.intent.json') + '.exit.json')
            _safe_path(run.root, run.relative(result_path), _EXPERIMENTS)
            # A crashed launch without an exit record retains its conservative charge.
            seconds = (_json(result_path)['elapsed_seconds'] if result_path.is_file()
                       else intent['estimated_hours'] * 3600)
            consumed += _number(seconds, 'elapsed dispatch seconds') / 3600
    if next_hours <= 0 or consumed + next_hours > available or next_hours > remaining_dev:
        raise RuntimeError('Development budget exhausted before this stage')
    return next_hours


class _ChildError(RuntimeError):
    def __init__(self, stage, returncode):
        self.returncode = returncode
        super().__init__(f'{stage} CLI exited with status {returncode}')


def _dispatch(run, trial, state, stage, args, directory, lease, *, fraction=1.):
    _bound(run)
    estimated_hours = _budget(run, trial, stage, fraction)
    uuid = selected_gpu(run.plan['bindings']['environment'])
    _check_gpu_idle(uuid)
    script = _safe_path(run.root, Path('scripts') / args[0], Path('scripts'))
    argv = [sys.executable, str(script), *args[1:]]
    serial = sum(1 for _ in directory.glob(f'{stage}-*.intent.json')) + 1
    base = directory / f'{stage}-{serial:04d}'
    intent_path = base.with_suffix('.intent.json')
    stdout_path = base.with_suffix('.stdout.log')
    stderr_path = base.with_suffix('.stderr.log')
    exit_path = base.with_suffix('.exit.json')
    intent = {'stage': stage, 'argv': argv, 'cwd': str(run.root), 'gpu_uuid': uuid,
              'estimated_hours': estimated_hours, 'driver': _process_token(os.getpid()),
              'stdout': run.relative(stdout_path), 'stderr': run.relative(stderr_path)}
    _new_json(intent_path, intent)
    state.update(status=_ACTIVE[stage], failure=None,
                 active={'stage': stage, 'intent_path': run.relative(intent_path),
                         'exit_path': run.relative(exit_path), 'driver': intent['driver'], 'child': None})
    _save_state(run, state)
    cast = {**os.environ, 'CUDA_VISIBLE_DEVICES': uuid, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}
    start = time.monotonic()
    with stdout_path.open('xb') as stdout, stderr_path.open('xb') as stderr:
        process = subprocess.Popen(argv, cwd=run.root, env=cast, stdout=stdout, stderr=stderr, pass_fds=(lease,))
        state['active']['child'] = _process_token(process.pid)
        _save_state(run, state)
        # Leave durable intent and the child-held lease intact if the driver is interrupted here.
        returncode = process.wait()
    _new_json(exit_path, {'returncode': returncode, 'elapsed_seconds': time.monotonic() - start})
    if returncode:
        raise _ChildError(stage, returncode)


def _training_config(run, trial, training):
    attempt = _token(training['attempt'], 'attempt')
    path = run.at('attempts', trial['id'], attempt, 'resolved.yaml')
    expected = deepcopy(trial['config'])
    expected.update(run_name=_token(training['run_name'], 'run name'), device='cuda:0')
    if (sha256(path) != training['resolved_config_sha256'] or read_yaml(path) != expected):
        raise ValueError('Training attempt configuration differs from sealed trial')
    record = _json(run.at('attempts', trial['id'], attempt, 'attempt.json'))
    if (record.get('plan_id') != run.plan_id or record.get('trial_id') != trial['id']
            or record.get('train_key') != trial['train_key'] or record.get('run_name') != training['run_name']
            or record.get('resolved_config_sha256') != training['resolved_config_sha256']):
        raise ValueError('Training attempt lineage differs from sealed trial')
    return expected, path


def _training_paths(run, cfg):
    name = cfg['model']['name']
    if name not in CAPS:
        raise ValueError('Invalid development model')
    run_name = _token(cfg['run_name'], 'run name')
    ckdir = _safe_path(run.root, _DEV / 'checkpoints' / name / run_name, _DEV / 'checkpoints')
    logdir = _safe_path(run.root, _DEV / 'logs' / name / run_name, _DEV / 'logs')
    return ckdir, logdir


def _training_file(run, directory, name):
    return _safe_path(run.root, run.relative(directory / name), _DEV)


def _weights_equal(first, second):
    return (isinstance(first, dict) and isinstance(second, dict) and first and first.keys() == second.keys()
            and all(torch.is_tensor(x) and torch.is_tensor(second[k]) and x.dtype == second[k].dtype
                    and torch.equal(x, second[k]) for k, x in first.items()))


def _normalizer_equal(actual, expected):
    return (isinstance(actual, dict) and {'mean', 'std'} <= actual.keys()
            and _weights_equal({key: actual[key] for key in ('mean', 'std')},
                               {key: expected[key] for key in ('mean', 'std')}))


def _checkpoint(path, *, resumable=False):
    # Resumable files include NumPy's MT19937 RNG array. Use the limited weights loader for verification.
    with path.open('rb') as stream:
        if resumable:
            numpy_core = getattr(np, '_core', None) or np.core
            allowed = [numpy_core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))]
            with torch.serialization.safe_globals(allowed):
                payload = torch.load(stream, map_location='cpu', weights_only=True)
        else:
            payload = torch.load(stream, map_location='cpu', weights_only=True)
        stream.seek(0)
        digest = stream_sha256(stream)
    if not isinstance(payload, dict):
        raise ValueError('Invalid trusted local checkpoint payload')
    return payload, digest


def _verify_training(run, trial, training, *, interruption=False):
    cfg, _ = _training_config(run, trial, training)
    ckdir, logdir = _training_paths(run, cfg)
    run_path = _training_file(run, logdir, 'run.json')
    run_record = _json(run_path)
    bindings = run.plan['bindings']
    cache = _safe_path(run.root, cfg['data']['cache_dir'], Path('artifacts'))
    manifest_path = _safe_path(run.root, run.relative(cache / 'manifest.json'), Path('artifacts'))
    stats_path = _safe_path(run.root, run.relative(cache / 'stats.pt'), Path('artifacts'))
    manifest = _json(manifest_path)
    if sha256(manifest_path) != bindings['cache_fingerprint'] or sha256(stats_path) != manifest.get('file_sha256', {}).get('stats.pt'):
        raise ValueError('Training cache differs from the sealed trial')
    stats = torch.load(stats_path, map_location='cpu', weights_only=True)
    expected = {'config': cfg, 'cache_version': CACHE_VERSION, 'cache_fingerprint': bindings['cache_fingerprint'],
                'ae_identity': bindings['ae_identity'], 'ffhq_training_sha256': manifest['ffhq_training_sha256'],
                'parameters': trial['audit']['parameters']}
    run_id = _token(run_record.get('run_id'), 'training run ID')
    expected['run_id'] = run_id
    if any(run_record.get(key) != value for key, value in expected.items()):
        raise ValueError('Training record differs from sealed trial')
    precision = _PRECISION[trial.get('resolved_precision', bindings['resolved_precision'])]
    horizon = cfg['training']['steps']
    segments = run_record.get('segments')
    environment = bindings['environment']
    if (run_record.get('precision_used') != precision or not _matches_environment(run_record.get('environment'), environment)
            or not isinstance(segments, list) or not segments
            or any(item.get('configured_steps') != horizon or item.get('precision_used') != precision
                   or item.get('git_commit') != bindings['source']['git_commit'] or item.get('git_dirty') is not False
                   or not _matches_environment(item.get('environment'), environment) for item in segments)):
        raise ValueError('Training source, device, precision or horizon differs from sealed trial')

    last_path = _training_file(run, ckdir, 'last.pt')
    final_path = _training_file(run, ckdir, 'final.pt')
    summary_path = _training_file(run, logdir, 'summary.json')
    last, last_digest = _checkpoint(last_path, resumable=True)
    last_step = last.get('step')
    if (type(last_step) is not int or not 0 < last_step <= horizon
            or any(last.get(key) != value for key, value in expected.items())
            or last.get('train_count') != 58000 or not _normalizer_equal(last.get('normalizer'), stats)
            or not {'optimizer', 'scaler', 'rng', 'data_rng', 'model', 'ema'} <= last.keys()
            or not isinstance(last.get('segments'), list) or not last['segments']
            or segments[:len(last['segments'])] != last['segments']):
        raise ValueError('Resumable checkpoint does not match the sealed training attempt')
    if interruption:
        if final_path.exists() or summary_path.exists() or last_step >= horizon:
            raise ValueError('Interrupted resume requires nonterminal last.pt and no final publication')
        return {'checkpoint_path': run.relative(last_path), 'checkpoint_sha256': last_digest, 'step': last_step}

    final, final_digest = _checkpoint(final_path)
    summary = _json(summary_path)
    if (last_step != horizon or last['segments'] != segments or final.get('segments') != segments
            or final.get('step') != horizon or final.get('train_count') != 58000
            or final.get('selected_weights') != 'ema' or 'optimizer' in final
            or any(final.get(key) != value for key, value in expected.items())
            or not _weights_equal(final.get('model'), last['ema'])
            or not _normalizer_equal(final.get('normalizer'), stats)
            or summary.get('run_id') != run_id or summary.get('step') != horizon
            or summary.get('model') != cfg['model']['name'] or summary.get('parameters') != expected['parameters']
            or summary.get('status') != 'training_finished' or summary.get('last_checkpoint_sha256') != last_digest
            or summary.get('final_checkpoint_sha256') != final_digest):
        raise ValueError('Final EMA checkpoint or summary differs from verified training evidence')
    peak = final.get('peak_gpu_bytes')
    if peak is not None and (type(peak) is not int or peak < 0):
        raise ValueError('Invalid training GPU memory measurement')
    return {'plan_path': str(run.path), 'trial_id': trial['id'], 'config': cfg, 'train_key': trial['train_key'],
            'checkpoint_path': run.relative(final_path), 'checkpoint_sha256': final_digest,
            'last_checkpoint_sha256': last_digest, 'summary_sha256': sha256(summary_path),
            'run_record_sha256': sha256(run_path), 'step': horizon, 'run_id': run_id,
            'parameters': expected['parameters'], 'training_seconds': _number(summary.get('elapsed_seconds'), 'training elapsed seconds'),
            'peak_gpu_bytes': peak, 'precision_used': precision}


def verify_parent(parent_plan_path, trial_id, *, root=_ROOT):
    run = _open_run(parent_plan_path, root)
    if run.plan['suite']['strategy'] != 'explicit':
        raise ValueError('Sampler parents must name an explicit training plan')
    _bound(run, check_deadline=False)
    trial = run.trials(trial_id)[0]
    state = _state(run, trial)
    training = state.get('training')
    if not training or not training.get('checkpoint'):
        raise ValueError('Parent trial has no verified completed training result')
    verified = _training_descriptor(run, trial, state)
    if training['reused']:
        return {**verified, 'origin_trial_id': verified['trial_id'], 'trial_id': trial_id}
    return verified


def _new_attempt(directory):
    directory.mkdir(parents=True, exist_ok=True)
    numbers = [int(path.name[1:]) for path in directory.iterdir() if re.fullmatch(r'a\d{4,}', path.name)]
    return max(numbers, default=0) + 1


def _reserve_training(run, trial):
    key = _digest(trial['train_key'], 'training identity')
    base = run.at('attempts', trial['id'])
    sequence = _new_attempt(base)
    while True:
        attempt = f'a{sequence:04d}'
        run_name = f"exp_{run.plan['suite_id']}_{key[:12]}_{attempt}"
        cfg = {**trial['config'], 'run_name': run_name, 'device': 'cuda:0'}
        if not any(path.exists() for path in _training_paths(run, cfg)):
            break
        sequence += 1
    folder = run.at('attempts', trial['id'], attempt)
    folder.mkdir(exist_ok=False)
    config_path = folder / 'resolved.yaml'
    with config_path.open('x', encoding='utf-8') as stream:
        yaml.safe_dump(cfg, stream, sort_keys=True, allow_unicode=True)
        stream.flush()
        os.fsync(stream.fileno())
    digest = sha256(config_path)
    _new_json(folder / 'attempt.json', {'schema_version': 1, 'plan_id': run.plan_id,
              'trial_id': trial['id'], 'train_key': key, 'run_name': run_name,
              'resolved_config_sha256': digest})
    return {'attempt': attempt, 'run_name': run_name, 'resolved_config_sha256': digest,
            'checkpoint': None, 'reused': False}


def _mark_failed(run, state, stage, error, evaluation=None, *, interrupted=False):
    status = 'INTERRUPTED' if interrupted else 'FAILED'
    if evaluation is not None:
        evaluation['status'] = status
    failure = {'stage': stage, 'reason': str(error), 'status': status, 'gpu_busy': isinstance(error, GpuBusy),
               'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
               'eval_key': evaluation['eval_key'] if evaluation is not None else None}
    if state['active'] is not None:
        intent = _safe_path(run.root, state['active']['intent_path'], run.path.parent)
        path = intent.with_name(intent.name.removesuffix('.intent.json') + '.failure.json')
        if not path.exists():
            _new_json(path, failure)
    state.update(status=status, active=None, failure=failure)
    _save_state(run, state)


def run_train(run, trial, state, lease, *, resume=False):
    if trial['parent'] is not None:
        raise ValueError('Sampler-only trials cannot train')
    training = state['training'] if resume else _reserve_training(run, trial)
    state['training'] = training
    try:
        _, config_path = _training_config(run, trial, training)
        argv = ['train.py', '--config', str(config_path)]
        fraction = 1.
        if resume:
            last = _verify_training(run, trial, training, interruption=True)
            argv += ['--resume', str(_safe_path(run.root, last['checkpoint_path'], _DEV / 'checkpoints'))]
            horizon = trial['config']['training']['steps']
            fraction = (horizon - last['step']) / horizon
        _dispatch(run, trial, state, 'train', argv, config_path.parent, lease, fraction=fraction)
        descriptor = _verify_training(run, trial, training)
    except Exception as exc:
        _mark_failed(run, state, 'train', exc,
                     interrupted=isinstance(exc, _ChildError) and exc.returncode in (130, -2, -15, -9))
        raise
    training['checkpoint'] = descriptor
    state.update(status='TRAINED', active=None, failure=None)
    _save_state(run, state)


def _training_descriptor(run, trial, state):
    training = state['training']
    parent = trial['parent']
    if parent is not None:
        if parent['train_key'] != trial['train_key']:
            raise ValueError('Sampler parent training identity differs from the plan')
        actual = verify_parent(parent['plan_path'], parent['trial_id'], root=run.root)
        if parent != actual or (training is not None and training.get('checkpoint') != actual):
            raise ValueError('Verified sampler parent checkpoint changed')
        return parent
    descriptor = training['checkpoint']
    if training['reused']:
        origin = run.trials(descriptor['trial_id'])[0]
        origin_training = _state(run, origin)['training']
        if (origin['train_key'] != trial['train_key'] or not origin_training or origin_training['reused']
                or origin_training['checkpoint'] != descriptor):
            raise ValueError('Reused training evidence does not match its originating trial')
    else:
        origin, origin_training = trial, training
    if descriptor != _verify_training(run, origin, origin_training):
        raise ValueError('Verified training artifact changed')
    return descriptor


def _eval_rows(run, trial, checkpoint):
    rows = []
    for evaluation in trial['evals']:
        key = eval_key(checkpoint['checkpoint_sha256'], evaluation['effective_sampling'],
                       evaluation['seed'], evaluation['count'], run.plan['bindings'], evaluation['evaluator_settings'])
        if evaluation.get('eval_key') not in (None, key):
            raise ValueError('Checkpoint-bound evaluation identity differs from the sealed plan')
        rows.append({**evaluation, 'eval_key': key, 'status': 'PLANNED',
                     'sample_attempt': None, 'fid_attempt': None, 'result_path': None,
                     'generation_manifest_sha256': None, 'result_sha256': None})
    return rows


def _initialize_evals(run, trial, state, checkpoint):
    expected = _eval_rows(run, trial, checkpoint)
    if not state['evaluations']:
        state['evaluations'] = expected
        _save_state(run, state)
        return
    identity_keys = ('seed', 'count', 'effective_sampling', 'evaluator_settings', 'eval_key')
    if (len(state['evaluations']) != len(expected)
            or any(actual.get(key) != planned[key]
                   for actual, planned in zip(state['evaluations'], expected) for key in identity_keys)):
        raise ValueError('Recorded evaluation identity differs from the sealed trial')


def _eval_path(run, evaluation, *parts):
    return run.at('eval', _digest(evaluation['eval_key'], 'evaluation identity'), *parts)


def _reserved_eval_attempt(run, evaluation):
    root = _eval_path(run, evaluation)
    attempt = f'a{_new_attempt(root):04d}'
    _eval_path(run, evaluation, attempt).mkdir(exist_ok=False)
    return attempt


def _image_path(run, evaluation):
    return _eval_path(run, evaluation, _token(evaluation['sample_attempt'], 'sample attempt'), 'images')


def _fid_path(run, evaluation):
    return _eval_path(run, evaluation, _token(evaluation['fid_attempt'], 'FID attempt'), 'fid.json')


def _verify_images(run, trial, checkpoint, evaluation):
    folder = _image_path(run, evaluation)
    manifest_path = image_set_manifest_path(folder)
    manifest_digest = sha256(_safe_path(run.root, run.relative(manifest_path), _EXPERIMENTS))
    if evaluation.get('generation_manifest_sha256') not in (None, manifest_digest):
        raise ValueError('Previously verified generation manifest changed')
    if sha256(_safe_path(run.root, checkpoint['checkpoint_path'], _DEV / 'checkpoints')) != checkpoint['checkpoint_sha256']:
        raise ValueError('Generation checkpoint changed')
    count = evaluation['count']
    files, manifest = validate_image_set(folder, count)
    family = trial['config']['model']['name']
    actual_knobs = ('sampler', 'steps', 'batch_size', 'weights')
    requested = evaluation['effective_sampling']
    if records_spacing(requested['sampler'], requested.get('spacing')):
        actual_knobs += ('spacing',)
    overrides = {key: requested[key] for key in actual_knobs}
    expected = {'purpose': 'dev', 'model': family, 'seed': evaluation['seed'],
                'sampling': effective_sampling(checkpoint['config'], overrides),
                'checkpoint': str(run.root / checkpoint['checkpoint_path']),
                'checkpoint_sha256': checkpoint['checkpoint_sha256'], 'checkpoint_step': checkpoint['step'],
                'run_id': checkpoint['run_id'], 'train_count': 58000, 'output': str(folder),
                'cache_fingerprint': run.plan['bindings']['cache_fingerprint'], 'ae_identity': run.plan['bindings']['ae_identity'],
                'expected_nfe': trial['audit']['nfe'], 'actual_nfe': trial['audit']['nfe'],
                'precision_used': checkpoint['precision_used']}
    if (manifest is None or any(manifest.get(key) != value for key, value in expected.items())
            or type(manifest.get('expected_nfe')) is not int or type(manifest.get('actual_nfe')) is not int
            or type(manifest.get('seed')) is not int
            or not _matches_environment(manifest.get('environment'), run.plan['bindings']['environment'])
            or [path.name for path in files] != [f'{index:05d}.png' for index in range(count)]
            or sha256(manifest_path) != manifest_digest):
        raise ValueError('Image manifest differs from dispatched generation settings or provenance')
    _number(manifest.get('generation_seconds'), 'generation elapsed seconds', minimum=1e-12)
    return manifest, manifest_digest


def _verified_result(run, trial, checkpoint, evaluation):
    manifest, manifest_digest = _verify_images(run, trial, checkpoint, evaluation)
    folder = _image_path(run, evaluation)
    receipt_path = _fid_path(run, evaluation)
    ref, ref_sidecar = _reference(run)
    receipt_digest = sha256(receipt_path)
    receipt = _json(receipt_path)
    settings = evaluation['evaluator_settings']
    fid_status = receipt.get('status')
    expected = {'purpose': 'dev', 'model': trial['config']['model']['name'],
                'mode': 'clean', 'feature_network': 'standard_inception_v3',
                'evaluator_settings': {key: settings[key] for key in ('device', 'workers', 'batch_size')},
                'generated_count': evaluation['count'], 'generated_path': str(folder),
                'generation_manifest_path': str(image_set_manifest_path(folder)), 'generation_manifest_sha256': manifest_digest,
                'checkpoint_sha256': checkpoint['checkpoint_sha256'],
                'cache_fingerprint': run.plan['bindings']['cache_fingerprint'], 'reference_stats_path': str(ref),
                'reference_stats_sha256': run.plan['bindings']['reference_sha256'], 'dev_reference_path': str(ref_sidecar),
                'dev_reference_sha256': run.plan['bindings']['reference_sidecar_sha256']}
    if (fid_status not in DEV_FID_STATUSES
            or any(receipt.get(key) != value for key, value in expected.items())
            or type(receipt.get('generated_count')) is not int
            or not _matches_environment(receipt.get('environment'), run.plan['bindings']['environment'])
            or any(key.startswith('evaluator_') and key != 'evaluator_settings' for key in receipt)
            or sha256(receipt_path) != receipt_digest):
        raise ValueError('Local development FID receipt differs from verified evaluation provenance')
    score = _number(receipt.get('fid'), 'local development FID')
    return {'schema_version': 1, 'plan_id': run.plan_id, 'eval_key': evaluation['eval_key'], 'status': 'COMPLETED',
            'purpose': 'dev', 'tag': run.plan['tag'], 'model': expected['model'], 'train_key': checkpoint['train_key'],
            'checkpoint': checkpoint, 'checkpoint_sha256': checkpoint['checkpoint_sha256'],
            'cache_fingerprint': expected['cache_fingerprint'], 'reference_sha256': expected['reference_stats_sha256'],
            'reference_sidecar_sha256': expected['dev_reference_sha256'], 'source': run.plan['bindings']['source'],
            'environment': run.plan['bindings']['environment'], 'fid': score, 'fid_status': fid_status,
            'seed': evaluation['seed'], 'count': evaluation['count'], 'effective_sampling': manifest['sampling'],
            'evaluator_settings': settings, 'actual_nfe': manifest['actual_nfe'], 'precision_used': manifest['precision_used'],
            'generation_seconds': manifest['generation_seconds'], 'training_seconds': checkpoint['training_seconds'],
            'parameters': checkpoint['parameters'], 'updates': checkpoint['step'], 'peak_gpu_bytes': checkpoint['peak_gpu_bytes'],
            'sample_attempt': evaluation['sample_attempt'], 'fid_attempt': evaluation['fid_attempt'],
            'images_path': run.relative(folder), 'generation_manifest_sha256': manifest_digest,
            'fid_receipt_path': run.relative(receipt_path), 'fid_receipt_sha256': receipt_digest}


def _completed_result(run, trial, checkpoint, evaluation):
    path = _eval_path(run, evaluation, 'result.json')
    if evaluation.get('result_sha256') not in (None, sha256(path)):
        raise ValueError('Immutable result bytes changed')
    recorded = _json(path)
    for key in ('sample_attempt', 'fid_attempt'):
        value = recorded.get(key)
        if evaluation[key] not in (None, value):
            raise ValueError('Evaluation attempt differs from immutable result')
        evaluation[key] = _token(value, key)
    if sha256(_fid_path(run, evaluation)) != recorded.get('fid_receipt_sha256'):
        raise ValueError('Previously verified FID receipt changed')
    fresh = _verified_result(run, trial, checkpoint, evaluation)
    if recorded != fresh:
        raise ValueError('Evaluation result differs from verified artifacts')
    return recorded, path


def verify_artifact(plan_path, trial_id, key=None, *, root=_ROOT):
    """Return a completed result only after checking its complete evidence chain."""
    run = _open_run(plan_path, root)
    _bound(run, check_deadline=False)
    trial = run.trials(trial_id)[0]
    state = _state(run, trial)
    if not any(row['status'] == 'COMPLETED' for row in state['evaluations']):
        if key is not None:
            raise ValueError('No completed evaluation with that identity')
        return []
    checkpoint = _training_descriptor(run, trial, state)
    _initialize_evals_for_read(run, trial, state, checkpoint)
    if key is None:
        return [_completed_result(run, trial, checkpoint, row)[0]
                for row in state['evaluations'] if row['status'] == 'COMPLETED']
    for evaluation in state['evaluations']:
        if evaluation['eval_key'] == key and evaluation['status'] == 'COMPLETED':
            return _completed_result(run, trial, checkpoint, evaluation)[0]
    raise ValueError('No completed evaluation with that identity')


def _initialize_evals_for_read(run, trial, state, checkpoint):
    if not state['evaluations']:
        raise ValueError('No completed evaluation')
    _initialize_evals(run, trial, state, checkpoint)


def _finish_eval(run, state, evaluation, result_path):
    evaluation.update(status='COMPLETED', result_path=run.relative(result_path), result_sha256=sha256(result_path))
    all_done = all(row['status'] == 'COMPLETED' for row in state['evaluations'])
    state.update(status='COMPLETED' if all_done else 'TRAINED', active=None, failure=None)
    _save_state(run, state)


def run_eval(run, trial, state, checkpoint, evaluation, lease):
    result_path = _eval_path(run, evaluation, 'result.json')
    if result_path.is_file():
        _completed_result(run, trial, checkpoint, evaluation)
        if evaluation['status'] != 'COMPLETED':
            _finish_eval(run, state, evaluation, result_path)
        return
    if evaluation['status'] == 'COMPLETED':
        raise ValueError('Previously verified evaluation result is missing')

    if evaluation['status'] != 'SAMPLED':
        evaluation['sample_attempt'] = _reserved_eval_attempt(run, evaluation)
        evaluation['fid_attempt'] = evaluation['sample_attempt']
        folder = _image_path(run, evaluation)
        sampling = evaluation['effective_sampling']
        arguments = ['sample.py', '--checkpoint', str(run.root / checkpoint['checkpoint_path']),
                     '--purpose', 'dev', '--out', str(folder), '--device', 'cuda:0',
                     '--count', str(evaluation['count']), '--seed', str(evaluation['seed']),
                     '--batch-size', str(sampling['batch_size']), '--sampler', sampling['sampler'],
                     '--steps', str(sampling['steps'])]
        if records_spacing(sampling['sampler'], sampling.get('spacing')):
            arguments += ['--spacing', sampling['spacing']]
        evaluation['status'] = 'SAMPLING'
        try:
            _dispatch(run, trial, state, 'sample', arguments, folder.parent, lease)
            _, manifest_digest = _verify_images(run, trial, checkpoint, evaluation)
        except Exception as exc:
            _mark_failed(run, state, 'sample', exc, evaluation)
            raise
        evaluation.update(status='SAMPLED', generation_manifest_sha256=manifest_digest)
        state.update(status='SAMPLED', active=None, failure=None)
        _save_state(run, state)

    try:
        _verify_images(run, trial, checkpoint, evaluation)
        path = _fid_path(run, evaluation)
        folder = _image_path(run, evaluation)
        ref, _ = _reference(run)
        settings = evaluation['evaluator_settings']
        arguments = ['evaluate_fid.py', '--generated', str(folder), '--stats', str(ref), '--dev',
                     '--device', settings['device'], '--workers', str(settings['workers']),
                     '--batch-size', str(settings['batch_size']), '--out', str(path)]
        evaluation['status'] = 'EVALUATING'
        _dispatch(run, trial, state, 'fid', arguments, path.parent, lease)
        result = _verified_result(run, trial, checkpoint, evaluation)
        _new_json(result_path, result)
    except Exception as exc:
        _mark_failed(run, state, 'fid', exc, evaluation)
        raise
    _finish_eval(run, state, evaluation, result_path)


def _require_idle(state):
    if state['active'] is not None or state['status'] in _ACTIVE.values():
        raise RuntimeError('Trial has an unreconciled running attempt; use reconcile after its processes exit')


def _reusable_training(run, trial):
    for candidate in run.plan['trials']:
        if candidate['id'] == trial['id'] or candidate['train_key'] != trial['train_key'] or candidate['parent'] is not None:
            continue
        state = _state(run, candidate)
        if state['training'] and state['training']['checkpoint'] and not state['training']['reused']:
            return _training_descriptor(run, candidate, state)
    return None


def _run_trial(run, trial, state, lease, *, resume=False):
    _require_idle(state)
    if not resume and (state['training'] is None or state['training']['checkpoint'] is None):
        checkpoint = (_training_descriptor(run, trial, state) if trial['parent'] is not None
                      else _reusable_training(run, trial))
        if checkpoint is not None:
            state.update(training={'checkpoint': checkpoint, 'reused': True}, status='TRAINED', failure=None)
            _save_state(run, state)
    if trial['parent'] is None and (state['training'] is None or state['training']['checkpoint'] is None):
        run_train(run, trial, state, lease, resume=resume)
    checkpoint = _training_descriptor(run, trial, state)
    _initialize_evals(run, trial, state, checkpoint)
    for evaluation in state['evaluations']:
        run_eval(run, trial, state, checkpoint, evaluation, lease)
    return state


def execute_plan(plan_path, trial='all', *, root=_ROOT, dry_run=False):
    run = _open_run(plan_path, root)
    trials = run.trials(trial)
    if dry_run:
        reasons = []
        try:
            _bound(run)
            for item in trials:
                state = _state(run, item)
                if state['status'] == 'COMPLETED':
                    continue
                if state['active'] or state['status'] in _FAILED:
                    reasons.append(f"{item['id']} requires resume, retry or reconcile")
                    continue
                training = state['training']
                stage = ('train' if item['parent'] is None and not (training and training['checkpoint'])
                         and _reusable_training(run, item) is None else 'sample')
                if state['status'] == 'SAMPLED':
                    stage = 'fid'
                _budget(run, item, stage, 1.)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            reasons.append(str(exc))
        return {'dry_run': True, 'plan_status': 'BLOCKED' if reasons else run.plan['status'], 'blocked_reasons': reasons,
                'budget': run.plan.get('budget'), 'trials': [item['id'] for item in trials]}
    _bound(run, check_deadline=False)
    with gpu_lease(run.root) as lease:
        states = {}
        for item in trials:
            state = _state(run, item)
            if state['status'] in _FAILED:
                raise RuntimeError('Use resume or retry for a failed or interrupted attempt')
            states[item['id']] = _run_trial(run, item, state, lease)
    return states if trial == 'all' else states[trial]


def resume_attempt(plan_path, trial, *, root=_ROOT):
    run = _open_run(plan_path, root)
    item = run.trials(_token(trial, 'trial'))[0]
    _bound(run)
    with gpu_lease(run.root) as lease:
        state = _state(run, item)
        _require_idle(state)
        if (state['status'] not in _FAILED or state['failure']['stage'] != 'train'
                or not state['training'] or state['training']['checkpoint'] is not None or item['parent'] is not None):
            raise ValueError('Only a failed or interrupted training attempt can resume from its last.pt')
        return _run_trial(run, item, state, lease, resume=True)


def retry_attempt(plan_path, trial, *, root=_ROOT):
    run = _open_run(plan_path, root)
    item = run.trials(_token(trial, 'trial'))[0]
    _bound(run)
    with gpu_lease(run.root) as lease:
        state = _state(run, item)
        _require_idle(state)
        if state['status'] not in _FAILED:
            raise ValueError('Only a failed or interrupted attempt can retry')
        failure = state['failure']
        if failure['stage'] != 'train':
            checkpoint = _training_descriptor(run, item, state)
            _initialize_evals_for_read(run, item, state, checkpoint)
            evaluation = next(row for row in state['evaluations'] if row['eval_key'] == failure['eval_key'])
            if failure['stage'] == 'fid':
                _verify_images(run, item, checkpoint, evaluation)
                evaluation.update(status='SAMPLED', fid_attempt=_reserved_eval_attempt(run, evaluation))
            else:
                evaluation.update(status='PLANNED', sample_attempt=None, fid_attempt=None, generation_manifest_sha256=None)
        return _run_trial(run, item, state, lease)


def reconcile_attempt(plan_path, trial, *, root=_ROOT):
    run = _open_run(plan_path, root)
    item = run.trials(_token(trial, 'trial'))[0]
    _bound(run, check_deadline=False)
    with gpu_lease(run.root):
        state = _state(run, item)
        active = state['active']
        if active is None:
            _require_idle(state)
            return state
        if _alive(active['driver']) or _alive(active['child']):
            raise RuntimeError('Recorded experiment process is still active')
        stage = active['stage']
        if state['status'] != _ACTIVE[stage]:
            raise ValueError('Attempt stage and state are inconsistent')
        intent_path = _safe_path(run.root, active['intent_path'], run.path.parent)
        exit_path = _safe_path(run.root, active['exit_path'], run.path.parent)
        if _json(intent_path).get('stage') != stage:
            raise ValueError('Attempt intent differs from recorded stage')
        evaluation = None if stage == 'train' else next(
            row for row in state['evaluations'] if row['status'] == _ACTIVE[stage])
        try:
            if exit_path.is_file() and _json(exit_path)['returncode'] != 0:
                raise RuntimeError('Recorded CLI exit was unsuccessful')
            if stage == 'train':
                state['training']['checkpoint'] = _verify_training(run, item, state['training'])
                state.update(status='TRAINED', active=None, failure=None)
                _save_state(run, state)
            else:
                checkpoint = _training_descriptor(run, item, state)
                _initialize_evals_for_read(run, item, state, checkpoint)
                if stage == 'sample':
                    _, manifest_digest = _verify_images(run, item, checkpoint, evaluation)
                    evaluation.update(status='SAMPLED', generation_manifest_sha256=manifest_digest)
                    state.update(status='SAMPLED', active=None, failure=None)
                    _save_state(run, state)
                else:
                    result_path = _eval_path(run, evaluation, 'result.json')
                    if result_path.is_file():
                        _completed_result(run, item, checkpoint, evaluation)
                    else:
                        result = _verified_result(run, item, checkpoint, evaluation)
                        _new_json(result_path, result)
                    _finish_eval(run, state, evaluation, result_path)
        except Exception as exc:
            _mark_failed(run, state, stage, exc, evaluation, interrupted=True)
        return state
