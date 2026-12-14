"""Immutable, dev-only experiment plans. Planning never starts training or sampling."""
from copy import deepcopy
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import yaml

from .config import apply_overrides, load_config, read_yaml, validate_config
from .runtime import sha256, source_revision

SCHEMA_VERSION = 1
_ID = re.compile(r'^[A-Za-z][A-Za-z0-9_-]{0,39}$')
_DIGEST = re.compile(r'^[0-9a-f]{64}$')
_ROOT = Path(__file__).resolve().parents[1]


def _canonical(value):
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError('Canonical data must be finite')
        return value
    if type(value) in (tuple, list):
        return [_canonical(v) for v in value]
    if type(value) is dict and all(type(k) is str for k in value):
        return {k: _canonical(v) for k, v in value.items()}
    raise ValueError(f'Unsupported canonical value: {type(value).__name__}')


def canonical_digest(value):
    import hashlib
    content = json.dumps(_canonical(value), ensure_ascii=False, sort_keys=True,
                         separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(content).hexdigest()


def path_guard(root, path, *, within=None, exists=False):
    """Resolve a repo-relative path, including existing symlink ancestors, and contain it."""
    root = Path(root).resolve()
    path = Path(path)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Expected a repository-relative path without traversal: {path}')
    resolved = (root / path).resolve(strict=exists)
    lexical_boundary = root / within if within is not None else root
    boundary = lexical_boundary.resolve()
    if boundary != lexical_boundary or not boundary.is_relative_to(root) or not resolved.is_relative_to(boundary):
        raise ValueError(f'Path escapes permitted directory: {path}')
    return resolved


def _keys(obj, allowed, required=()):
    if type(obj) is not dict or any(type(k) is not str for k in obj):
        raise ValueError('Expected a mapping with string keys')
    unknown, missing = set(obj) - set(allowed), set(required) - set(obj)
    if unknown or missing:
        raise ValueError(f'Unexpected keys {sorted(unknown)} or missing keys {sorted(missing)}')


def _component(value, label):
    if type(value) is not str or not _ID.fullmatch(value):
        raise ValueError(f'Invalid {label}: {value!r}')
    return value


def _positive_int(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def load_suite(path):
    suite = deepcopy(path) if isinstance(path, dict) else read_yaml(path)
    _keys(suite, {'schema_version', 'suite_id', 'purpose', 'strategy', 'max_train_trials',
                  'training_seeds', 'evaluation', 'fixed', 'trials', 'parent_plan', 'parents', 'tag',
                  'comparison', 'target_training_seconds'},
          {'schema_version', 'suite_id', 'purpose', 'strategy', 'max_train_trials', 'evaluation', 'trials'})
    if type(suite['schema_version']) is not int or suite['schema_version'] != 1:
        raise ValueError('Unsupported suite schema')
    _component(suite['suite_id'], 'suite ID')
    if suite['purpose'] != 'dev' or suite['strategy'] not in ('explicit', 'sampler_only'):
        raise ValueError('Only explicit dev or sampler-only dev suites are supported')
    if 'comparison' in suite or 'target_training_seconds' in suite:
        if suite['strategy'] != 'explicit' or suite.get('comparison', 'updates') not in ('updates', 'wall_clock'):
            raise ValueError('Training comparison must be updates or wall_clock')
        if suite.get('comparison') == 'wall_clock':
            _finite_positive(suite.get('target_training_seconds'), 'target_training_seconds')
        elif 'target_training_seconds' in suite:
            raise ValueError('target_training_seconds requires a wall_clock comparison')
    tag = suite.get('tag', 'quality')
    if tag not in ('quality', 'smoke'):
        raise ValueError('Suite tag must be quality or smoke')
    _positive_int(suite['max_train_trials'], 'max_train_trials', 0)
    ev = suite['evaluation']
    _keys(ev, {'count', 'seeds', 'weights', 'batch_size', 'backend', 'reference', 'fid_batch_size', 'fid_workers'},
          {'count', 'seeds', 'weights', 'batch_size', 'backend', 'reference', 'fid_batch_size', 'fid_workers'})
    count = _positive_int(ev['count'], 'evaluation.count', 2)
    if (tag == 'quality' and count != 2000) or (tag == 'smoke' and count >= 2000):
        raise ValueError('Quality evaluation requires 2000 images; smoke requires 2–1999')
    if ev['weights'] != 'ema' or ev['backend'] != 'local_clean_fid':
        raise ValueError('Dev experiments require EMA and local clean-fid')
    for key in ('batch_size', 'fid_batch_size'):
        _positive_int(ev[key], f'evaluation.{key}')
    _positive_int(ev['fid_workers'], 'evaluation.fid_workers', 0)
    if type(ev['reference']) is not str or not ev['reference']:
        raise ValueError('Invalid reference path')
    seeds = ev['seeds']
    if (type(seeds) is not list or not seeds or any(type(seed) is not int for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('Evaluation seeds must be a nonempty unique list')
    from .sampling import validate_seed_range
    for seed in seeds:
        validate_seed_range(seed, count)
    trials = suite['trials']
    if type(trials) is not list or not trials:
        raise ValueError('Suite requires explicit nonempty trials')
    seen = set()
    for trial in trials:
        allowed = {'id', 'base', 'overrides', 'sampling'} if suite['strategy'] == 'explicit' else {'id', 'parent', 'sampling'}
        required = {'id', 'base', 'sampling'} if suite['strategy'] == 'explicit' else {'id', 'parent', 'sampling'}
        _keys(trial, allowed, required)
        ident = _component(trial['id'], 'trial ID')
        if ident == 'all':
            raise ValueError('Trial ID all is reserved for selecting every trial')
        if ident in seen:
            raise ValueError('Duplicate trial ID')
        seen.add(ident)
        _keys(trial['sampling'], {'sampler', 'steps', 'spacing'}, {'sampler', 'steps'})
        if suite['strategy'] == 'explicit':
            if type(trial['base']) is not str or not trial['base']:
                raise ValueError('Invalid base preset')
            _keys(trial.get('overrides', {}), trial.get('overrides', {}))
        else:
            _component(trial['parent'], 'parent alias')
    if suite['strategy'] == 'explicit':
        if 'parent_plan' in suite or 'parents' in suite:
            raise ValueError('Training suite cannot specify sampler parents')
        if len(trials) > suite['max_train_trials']:
            raise ValueError('Training trial limit exceeded')
        train_seeds = suite.get('training_seeds')
        if type(train_seeds) is not list or len(train_seeds) != 1 or type(train_seeds[0]) is not int or not 0 <= train_seeds[0] < 2**32:
            raise ValueError('Phase 1 requires exactly one explicit training seed')
        _keys(suite.get('fixed', {}), suite.get('fixed', {}))
    else:
        if suite['max_train_trials'] != 0 or 'fixed' in suite or 'training_seeds' in suite:
            raise ValueError('Sampler-only suite must not declare training')
        _keys(suite.get('parents'), {'vae', 'diffusion', 'flow'})
        for alias, ident in suite['parents'].items():
            _component(ident, 'parent trial ID')
        if any(t['parent'] not in suite['parents'] for t in trials):
            raise ValueError('Sampler trial has unknown parent alias')
        if suite.get('parent_plan') is not None and type(suite['parent_plan']) is not str:
            raise ValueError('Invalid parent plan path')
    return suite


def _safe_override_keys(overrides):
    # Paths, split, model identity, source/device and sampling are not train knobs.
    for key in overrides:
        if type(key) is not str or not (key.startswith(('training.', 'model.', 'vae.', 'diffusion.', 'flow.')) and key != 'model.name'):
            raise ValueError(f'Override not permitted in a dev recipe: {key}')


def resolve_trial(suite, trial, root=_ROOT, parent=None):
    from .sampling import effective_sampling
    if suite['strategy'] == 'explicit':
        base = path_guard(root, trial['base'], within='configs', exists=True)
        cfg = load_config(base, root=Path(root).resolve())
        fixed, overrides = suite.get('fixed', {}), trial.get('overrides', {})
        _safe_override_keys(fixed); _safe_override_keys(overrides)
        if set(fixed) & set(overrides):
            raise ValueError('Trial overrides a fixed suite field')
        cfg = apply_overrides(cfg, {**fixed, **overrides, 'seed': suite['training_seeds'][0]})
    else:
        if not isinstance(parent, dict) or not isinstance(parent.get('config'), dict):
            raise ValueError('Verified parent configuration required')
        cfg = deepcopy(parent['config'])
    requested = {**trial['sampling'], 'batch_size': suite['evaluation']['batch_size'], 'weights': 'ema'}
    cfg['sampling'] = effective_sampling(cfg, requested)
    audit = validate_config(cfg, 'dev_plan')
    if cfg['device'] not in ('cuda', 'cuda:0'):
        raise ValueError('Dev runner requires the single visible GPU (cuda:0)')
    for key in ('root', 'cache_dir'):
        path_guard(root, cfg['data'][key], within='artifacts')
    if not cfg['ae']['local_path']:
        raise ValueError('A pinned local AE path is required; no downloads')
    path_guard(root, cfg['ae']['local_path'], within='artifacts')
    return cfg, audit


def train_key(cfg, bindings):
    family = cfg['model']['name']
    data = {key: cfg['data'][key] for key in ('validation_count', 'split_seed', 'cache_flips')}
    return canonical_digest({'schema': 1, 'source': bindings['source'], 'environment': bindings['environment'],
        'device': 'cuda:0', 'resolved_precision': bindings['resolved_precision'], 'model': cfg['model'],
        'objective': cfg[family], 'training': cfg['training'], 'training_seed': cfg['seed'],
        'cache_fingerprint': bindings['cache_fingerprint'], 'data_semantics': data})


def eval_key(checkpoint_sha256, sampling, seed, count, bindings, evaluator_settings):
    if type(checkpoint_sha256) is not str or not _DIGEST.fullmatch(checkpoint_sha256):
        raise ValueError('Evaluation requires an actual checkpoint SHA-256')
    from .sampling import records_spacing
    sampling = deepcopy(sampling)
    sampling.pop('seed', None)
    sampling.pop('qualitative_seed', None)
    if not records_spacing(sampling.get('sampler'), sampling.get('spacing')):
        sampling['spacing'] = None
    return canonical_digest({'schema': 1, 'source': bindings['source'], 'environment': bindings['environment'],
        'checkpoint_sha256': checkpoint_sha256, 'sampling': sampling, 'seed': seed, 'count': count,
        'cache_fingerprint': bindings['cache_fingerprint'], 'reference_sha256': bindings['reference_sha256'],
        'reference_sidecar_sha256': bindings['reference_sidecar_sha256'], 'evaluator_settings': evaluator_settings})


def experiment_environment():
    """Read the interchangeable GPU pool without initializing CUDA or allocating a model.

    The pool holds every physical GPU with the visible GPU's name, driver and compute capability.
    Dispatch intents record which member ran each stage.
    """
    import torch
    cmd = ['nvidia-smi', '--query-gpu=index,uuid,name,driver_version,compute_cap', '--format=csv,noheader,nounits']
    rows = subprocess.check_output(cmd, text=True, timeout=30).strip().splitlines()
    devices = [list(map(str.strip, row.split(','))) for row in rows]
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    selected = [v for v in devices if len(v) == 5 and v[1] == visible]
    if len(devices) == 1 and visible in (None, '0'):
        selected = devices
    if len(selected) != 1 or len(selected[0]) != 5:
        raise ValueError('Set CUDA_VISIBLE_DEVICES to one physical GPU UUID')
    gpu = selected[0]
    pool = [{'index': int(v[0]), 'uuid': v[1]} for v in devices if len(v) == 5 and v[2:] == gpu[2:]]
    versions = {}
    for package in ('torch', 'numpy', 'diffusers', 'clean-fid', 'Pillow', 'tensorboard', 'PyYAML', 'safetensors', 'filelock'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            raise ValueError(f'Required package missing: {package}') from None
    inception = Path('/tmp/inception-2015-12-05.pt')
    if not inception.is_file():
        raise ValueError('Local clean-fid Inception weights missing; no download is permitted')
    return {'python': sys.version.split()[0], 'versions': versions, 'torch_cuda': torch.version.cuda,
            'clean_fid_inception_sha256': sha256(inception),
            'gpu_pool': pool, 'gpu_name': gpu[2], 'driver': gpu[3], 'compute_capability': gpu[4]}


def selected_gpu(environment):
    """Return the UUID of the pooled GPU exposed to this process."""
    pool = [gpu['uuid'] for gpu in environment['gpu_pool']]
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible in pool:
        return visible
    if len(pool) == 1 and visible in (None, '0'):
        return pool[0]
    raise ValueError('Set CUDA_VISIBLE_DEVICES to one GPU UUID from the sealed pool')


def _precision(cfg, env):
    setting = cfg['precision']
    capability = tuple(int(x) for x in env['compute_capability'].split('.'))
    if setting == 'auto':
        return 'bf16' if capability >= (8, 0) else 'fp16'
    if setting == 'bf16' and capability < (8, 0):
        raise ValueError('BF16 unsupported on the selected GPU')
    return setting


def _capture_bindings(cfg, evaluation, root):
    from .autoencoder import ae_identity
    from .data import CachedLatents, load_cache_manifest
    source = source_revision()
    if not source.get('git_commit') or source.get('git_dirty') is not False:
        raise ValueError('A known clean Git source revision is required')
    env = experiment_environment()
    cache_dir = path_guard(root, cfg['data']['cache_dir'], within='artifacts', exists=True)
    manifest_file = cache_dir / 'manifest.json'
    if manifest_file.is_symlink() or not manifest_file.is_file():
        raise ValueError('Cache manifest must be a regular file')
    manifest = load_cache_manifest(cache_dir)
    for name in manifest['file_sha256']:
        item = cache_dir / name
        if item.is_symlink() or not item.is_file() or not item.resolve().is_relative_to(cache_dir):
            raise ValueError(f'Cache file escapes its directory: {name}')
    cache = CachedLatents(cache_dir)
    if (cache.meta['validation_count'] != 2000 or cache.meta['split_seed'] != 271828
            or cache.meta['cache_flips'] != cfg['data']['cache_flips']):
        raise ValueError('Cache does not match the fixed internal split and augmentation')
    identity = ae_identity(cfg['ae'])
    if cache.meta['ae_identity'] != identity:
        raise ValueError('Cache AE identity differs from pinned AE')
    ae = path_guard(root, cfg['ae']['local_path'], within='artifacts', exists=True)
    for name, key in [('config.json', 'config_sha256'), ('diffusion_pytorch_model.safetensors', 'weights_sha256')]:
        file = ae / name
        if file.is_symlink() or not file.is_file() or not file.resolve().is_relative_to(ae):
            raise ValueError(f'AE file escapes its directory: {name}')
        if sha256(file) != identity[key]:
            raise ValueError(f'Pinned AE file mismatch: {name}')
    ref = path_guard(root, evaluation['reference'], within='artifacts', exists=True)
    if ref != cache_dir / 'validation_clean_fid.npz':
        raise ValueError('Reference must be the cache internal validation statistics')
    sidecar = ref.with_name('validation_reference.json')
    if sidecar.is_symlink() or not sidecar.is_file():
        raise ValueError('Missing internal reference sidecar')
    reference = json.loads(sidecar.read_text(encoding='utf-8'))
    ref_sha = sha256(ref)
    if (reference.get('kind') != 'internal_validation_only' or reference.get('not_course_reference') is not True
            or reference.get('cache_fingerprint') != cache.fingerprint
            or reference.get('reference_stats_sha256') != ref_sha
            or reference.get('ids') != cache.meta['val_ids'] or reference.get('count') != 2000
            or reference.get('ffhq_training_sha256') != cache.meta['ffhq_training_sha256']):
        raise ValueError('Internal reference does not match the verified cache')
    return {'source': source, 'environment': env, 'resolved_precision': _precision(cfg, env),
            'cache_fingerprint': cache.fingerprint, 'ae_identity': identity,
            'reference_sha256': ref_sha, 'reference_sidecar_sha256': sha256(sidecar)}


def _finite_positive(value, key, allow_zero=False):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
        raise ValueError(f'Invalid benchmark measurement: {key}')
    return float(value)


def _timestamp(value):
    if type(value) is not str:
        raise ValueError('Budget timestamps must be ISO 8601 UTC')
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.utcoffset() is None or parsed.utcoffset().total_seconds() != 0:
        raise ValueError('Budget timestamps must be UTC')
    return parsed


def _budget(path, suite, trials, captured, now=None, *, check_total=True, check_deadline=True):
    doc = json.loads(Path(path).read_text(encoding='utf-8'))
    fields = {'schema_version','kind','deadline_utc','measured_at_utc','available_hours','reserve_fraction',
              'overhead_hours','final_fraction','updates_per_second','evaluation_seconds_per_image',
              'fid_seconds_per_set','environment_sha256','cache_fingerprint'}
    _keys(doc, fields, fields)
    if type(doc['schema_version']) is not int or doc['schema_version'] != 1:
        raise ValueError('Unsupported budget schema')
    expected_kind = 'smoke' if suite.get('tag') == 'smoke' else 'dev_benchmark'
    if doc['kind'] != expected_kind:
        raise ValueError('Budget receipt kind does not match suite tag')
    if doc['reserve_fraction'] != 0.2 or doc['final_fraction'] != 0.75:
        raise ValueError('Budget must reserve 20% and assign 75% of training budget to final')
    if doc['environment_sha256'] != canonical_digest(captured['environment']) or doc['cache_fingerprint'] != captured['cache_fingerprint']:
        raise ValueError('Benchmark does not match current environment and cache')
    now = now or datetime.now(timezone.utc)
    measured, deadline = _timestamp(doc['measured_at_utc']), _timestamp(doc['deadline_utc'])
    if deadline > datetime(2026, 12, 16, 14, 59, tzinfo=timezone.utc):
        raise ValueError('Budget deadline exceeds the course deadline')
    if measured > now or deadline <= measured or (check_deadline and deadline <= now):
        raise ValueError('Budget measurement is in future or deadline passed')
    measured_available = min(_finite_positive(doc['available_hours'], 'available_hours'), (deadline-measured).total_seconds()/3600)
    elapsed = (now-measured).total_seconds()/3600
    available_now = min(max(0., measured_available-elapsed), (deadline-now).total_seconds()/3600)
    overhead = _finite_positive(doc['overhead_hours'], 'overhead_hours', True)
    usable = max(0., measured_available * .8 - overhead) * .25
    usable_now = max(0., available_now * .8 - overhead) * .25
    if expected_kind == 'smoke':
        usable = min(usable, 2.0)
        usable_now = min(usable_now, 2.0)
    families = {t['config']['model']['name'] for t in trials}
    _keys(doc['updates_per_second'], {'vae','diffusion','flow'}, families if suite['strategy'] == 'explicit' else set())
    _keys(doc['evaluation_seconds_per_image'], {'vae','diffusion','flow'}, families)
    fid = _finite_positive(doc['fid_seconds_per_set'], 'fid_seconds_per_set')
    estimates = []
    for trial in trials:
        family = trial['config']['model']['name']
        train_seconds = (trial['config']['training']['steps'] / _finite_positive(doc['updates_per_second'][family], family)
                         if suite['strategy'] == 'explicit' else 0.)
        sample = suite['evaluation']['count'] * _finite_positive(doc['evaluation_seconds_per_image'][family], family)
        total = train_seconds + len(suite['evaluation']['seeds']) * (sample + fid)
        estimates.append({'trial': trial['id'], 'train_seconds': train_seconds,
                          'sample_seconds_per_set': sample, 'fid_seconds_per_set': fid,
                          'estimated_hours': total/3600})
    total = sum(e['estimated_hours'] for e in estimates)
    if check_total and total > usable_now:
        raise ValueError(f'Budget exceeded: {total:.3f} estimated hours > {usable_now:.3f} remaining dev hours')
    return {'receipt_sha256': sha256(path), 'estimated_hours': total, 'dev_available_hours': usable,
            'trial_estimates': estimates, 'deadline_utc': doc['deadline_utc']}


def _suite_file(root, path):
    resolved = path_guard(root, path, exists=True)
    directories = ('configs/experiments', 'artifacts/dev/experiments/suites')
    if not any(resolved.is_relative_to(path_guard(root, d, within=d)) for d in directories):
        raise ValueError('Suite must be in configs/experiments or artifacts/dev/experiments/suites')
    return resolved


def _parent_verifier(bindings):
    verifier = bindings.get('parent_verifier')
    if verifier is None:
        try:
            from .experiment_runner import verify_parent as verifier
        except ImportError as error:
            raise ValueError('Verified sampler-parent integration is unavailable') from error
    if not callable(verifier):
        raise ValueError('Invalid parent verifier')
    return verifier


def _read_parent(suite, trial, root, verifier):
    plan_path = suite.get('parent_plan')
    if not plan_path:
        raise ValueError('Sampler suite requires a sealed parent plan')
    path_guard(root, plan_path, within='artifacts/dev/experiments', exists=True)
    ident = suite['parents'][trial['parent']]
    parent = verifier(plan_path, ident, root=Path(root).resolve())
    required = {'config', 'train_key', 'checkpoint_path', 'checkpoint_sha256', 'step', 'run_id', 'plan_path', 'trial_id'}
    if type(parent) is not dict or not required.issubset(parent):
        raise ValueError('Parent verifier returned an incomplete descriptor')
    if (parent['plan_path'] != plan_path or parent['trial_id'] != ident
            or type(parent['config']) is not dict or parent['config'].get('model', {}).get('name') != trial['parent']
            or not all(type(parent[k]) is str and _DIGEST.fullmatch(parent[k]) for k in ('train_key','checkpoint_sha256'))
            or type(parent['step']) is not int or parent['step'] < 1
            or type(parent['run_id']) is not str or not parent['run_id']):
        raise ValueError('Parent descriptor has invalid identity or family')
    checkpoint = path_guard(root, parent['checkpoint_path'], within='artifacts/dev/checkpoints', exists=True)
    if not checkpoint.is_file() or sha256(checkpoint) != parent['checkpoint_sha256']:
        raise ValueError('Parent checkpoint bytes differ from verified descriptor')
    return deepcopy(parent)


def make_plan(suite, stage='dev_plan', bindings=None):
    """Build a non-executing draft; absent operational evidence yields BLOCKED.

    bindings requires root, suite_path and budget_path; sampler suites additionally
    require the runner's verified parent integration. No input is trusted merely
    because a JSON or YAML file declares it verified.
    """
    if stage != 'dev_plan':
        raise ValueError('Only dev plans are supported')
    suite = load_suite(suite)
    bindings = dict(bindings or {})
    root = Path(bindings.get('root', _ROOT)).resolve()
    _keys(bindings, {'root', 'suite_path', 'budget_path', 'parent_verifier'}, {'suite_path'})
    suite_path = str(Path(bindings['suite_path']))
    budget_path = str(Path(bindings['budget_path'])) if bindings.get('budget_path') else None
    suite_file = _suite_file(root, suite_path)
    if load_suite(suite_file) != suite:
        raise ValueError('Suite differs from the file being bound')
    path_guard(root, suite['evaluation']['reference'], within='artifacts')
    budget_file = path_guard(root, budget_path, within='artifacts/dev') if budget_path else None
    blocked = []
    trials = []
    verifier = None
    if suite['strategy'] == 'sampler_only':
        try:
            verifier = _parent_verifier(bindings)
        except (ValueError, OSError) as error:
            blocked.append(str(error))
    for trial in suite['trials']:
        parent = None
        if suite['strategy'] == 'sampler_only':
            if verifier is None:
                trials.append({'id': trial['id'], 'parent': None, 'config': None, 'audit': None,
                               'train_key': None, 'resolved_precision': None, 'evals': []})
                continue
            try:
                parent = _read_parent(suite, trial, root, verifier)
            except (ValueError, OSError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
                blocked.append(f"{trial['id']}: {error}")
                trials.append({'id': trial['id'], 'parent': None, 'config': None, 'audit': None,
                               'train_key': None, 'resolved_precision': None, 'evals': []})
                continue
        cfg, audit = resolve_trial(suite, trial, root, parent)
        ev = suite['evaluation']
        settings = {'mode': 'clean', 'backend': ev['backend'], 'batch_size': ev['fid_batch_size'],
                    'workers': ev['fid_workers'], 'device': 'cuda:0'}
        evaluations = [{'seed': seed, 'count': ev['count'], 'effective_sampling': deepcopy(cfg['sampling']),
                        'evaluator_settings': settings, 'eval_key': None} for seed in ev['seeds']]
        trials.append({'id': trial['id'], 'parent': parent, 'config': cfg, 'audit': audit,
                       'train_key': None, 'resolved_precision': None, 'evals': evaluations})
    captured = None
    configs = [t['config'] for t in trials if t['config'] is not None]
    if configs:
        try:
            captured = _capture_bindings(configs[0], suite['evaluation'], root)
            for cfg in configs[1:]:
                if (cfg['data']['cache_dir'] != configs[0]['data']['cache_dir'] or cfg['ae'] != configs[0]['ae']):
                    raise ValueError('All trials must share a verified cache and AE')
            for trial in trials:
                if trial['config'] is None:
                    continue
                b = {**captured, 'resolved_precision': _precision(trial['config'], captured['environment'])}
                trial['resolved_precision'] = b['resolved_precision']
                trial['train_key'] = train_key(trial['config'], b)
                if trial['parent'] and trial['train_key'] != trial['parent']['train_key']:
                    raise ValueError(f"{trial['id']}: parent train identity does not match current source/environment")
        except (OSError, ValueError, KeyError, subprocess.SubprocessError, RuntimeError) as error:
            blocked.append(f'Bindings: {error}')
            captured = None
    if not configs:
        blocked.append('No resolved trials to bind')
    budget = None
    if captured and len(configs) == len(trials):
        try:
            if budget_file is None:
                raise ValueError('A measured budget receipt is required')
            budget = _budget(budget_file, suite, trials, captured)
        except (OSError, ValueError, KeyError, OverflowError) as error:
            blocked.append(f'Budget: {error}')
    else:
        blocked.append('Budget not verifiable until trial bindings are available')
    return {'schema_version': 1, 'status': 'BLOCKED' if blocked else 'READY',
            'blocked_reasons': blocked, 'suite_id': suite['suite_id'], 'purpose': 'dev',
            'strategy': suite['strategy'], 'tag': suite.get('tag','quality'), 'suite': suite,
            'suite_path': str(Path(suite_path)), 'suite_sha256': sha256(suite_file),
            'budget_path': budget_path, 'bindings': captured, 'trials': trials, 'budget': budget}


def _plan_digest(plan):
    return canonical_digest({key: value for key, value in plan.items() if key != 'plan_digest'})


def _write_exclusive(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(contents)
        stream.flush()
        os.fsync(stream.fileno())


def seal_plan(plan, root=_ROOT, *, parent_verifier=None):
    """Publish a READY draft once; the plan digest is its directory name."""
    root = Path(root).resolve()
    if plan.get('status') != 'READY' or plan.get('blocked_reasons'):
        raise ValueError('Only a fully bound READY plan may be sealed')
    verify_bindings(plan, root=root, parent_verifier=parent_verifier, check_total_budget=True)
    sealed = deepcopy(plan)
    sealed['status'] = 'SEALED'
    sealed['plan_digest'] = _plan_digest(sealed)
    target = path_guard(root, f"artifacts/dev/experiments/{sealed['suite_id']}/{sealed['plan_digest']}", within='artifacts/dev/experiments')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(exist_ok=False)
    for trial in sealed['trials']:
        _write_exclusive(target / 'configs' / f"{trial['id']}.yaml",
                         yaml.safe_dump(trial['config'], sort_keys=True, allow_unicode=True))
    _write_exclusive(target / 'plan.json', json.dumps(sealed, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True) + '\n')
    return (target / 'plan.json').relative_to(root)


def verify_bindings(plan, root=_ROOT, *, parent_verifier=None, check_total_budget=False, check_deadline=True):
    """Revalidate source, full cache, reference, AE, environment, budget and parents."""
    root = Path(root).resolve()
    if plan.get('status') not in ('READY', 'SEALED') or plan.get('blocked_reasons'):
        raise ValueError('Plan is not executable')
    suite = load_suite(plan['suite'])
    if (plan['suite_id'] != suite['suite_id'] or plan['strategy'] != suite['strategy']
            or plan['purpose'] != suite['purpose'] or plan['tag'] != suite.get('tag', 'quality')):
        raise ValueError('Plan suite metadata mismatch')
    suite_file = _suite_file(root, plan['suite_path'])
    if sha256(suite_file) != plan['suite_sha256'] or load_suite(suite_file) != suite:
        raise ValueError('Suite changed after planning')
    if not plan['trials'] or len(plan['trials']) != len(suite['trials']):
        raise ValueError('Plan trial list mismatch')
    captured = _capture_bindings(plan['trials'][0]['config'], suite['evaluation'], root)
    if captured != plan['bindings']:
        raise ValueError('Source, environment, cache, reference or AE changed')
    verifier = _parent_verifier({'parent_verifier': parent_verifier}) if suite['strategy'] == 'sampler_only' else None
    for original, planned in zip(suite['trials'], plan['trials']):
        if original['id'] != planned['id']:
            raise ValueError('Trial identity mismatch')
        parent = _read_parent(suite, original, root, verifier) if verifier else None
        if parent != planned['parent']:
            raise ValueError('Verified parent changed')
        cfg, audit = resolve_trial(suite, original, root, parent)
        current = {**captured, 'resolved_precision': _precision(cfg, captured['environment'])}
        if (cfg != planned['config'] or audit != planned['audit']
                or planned['resolved_precision'] != current['resolved_precision']
                or train_key(cfg, current) != planned['train_key']):
            raise ValueError('Resolved trial or training identity changed')
        if parent and parent['train_key'] != planned['train_key']:
            raise ValueError('Parent training identity changed')
        ev = suite['evaluation']
        settings = {'mode': 'clean', 'backend': ev['backend'], 'batch_size': ev['fid_batch_size'],
                    'workers': ev['fid_workers'], 'device': 'cuda:0'}
        expected = [{'seed': seed, 'count': ev['count'], 'effective_sampling': cfg['sampling'],
                     'evaluator_settings': settings, 'eval_key': None} for seed in ev['seeds']]
        if planned['evals'] != expected:
            raise ValueError('Evaluation recipe changed')
    budget_path = path_guard(root, plan['budget_path'], within='artifacts/dev', exists=True)
    current_budget = _budget(budget_path, suite, plan['trials'], captured,
                             check_total=check_total_budget, check_deadline=check_deadline)
    if current_budget != plan['budget']:
        raise ValueError('Budget receipt or estimates changed')
    return True


def load_plan(path, root=_ROOT, *, verify=True, parent_verifier=None):
    root = Path(root).resolve()
    target = path_guard(root, path, within='artifacts/dev/experiments', exists=True)
    if target.name != 'plan.json':
        raise ValueError('Expected a plan.json path')
    plan = json.loads(target.read_text(encoding='utf-8'))
    if (plan.get('schema_version') != 1 or plan.get('status') != 'SEALED'
            or plan.get('plan_digest') != _plan_digest(plan) or target.parent.name != plan.get('plan_digest')):
        raise ValueError('Invalid or modified sealed plan')
    if target.parent.parent.name != plan.get('suite_id'):
        raise ValueError('Plan path does not match suite')
    for trial in plan['trials']:
        config_file = target.parent / 'configs' / f"{_component(trial['id'], 'trial ID')}.yaml"
        if config_file.is_symlink() or read_yaml(config_file) != trial['config']:
            raise ValueError('Resolved configuration file changed')
    if verify:
        verify_bindings(plan, root=root, parent_verifier=parent_verifier)
    return plan
