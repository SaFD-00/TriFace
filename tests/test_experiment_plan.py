import copy
import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from src import experiments as ex
from src.config import load_config

ROOT = Path(__file__).resolve().parents[1]
REAL_CAPTURE = ex._capture_bindings


def test_environment_binds_the_pool_of_matching_gpus(monkeypatch):
    out = ('0, GPU-first, GPU A, 580, 12.0\n1, GPU-second, GPU A, 580, 12.0\n'
           '2, GPU-other, GPU B, 580, 12.0\n')
    monkeypatch.setattr(ex.subprocess, 'check_output', lambda *args, **kwargs: out)
    monkeypatch.setattr(ex.importlib.metadata, 'version', lambda package: 'test')
    monkeypatch.setattr(ex.Path, 'is_file', lambda path: True)
    monkeypatch.setattr(ex, 'sha256', lambda path: 'a' * 64)
    environments = []
    for mask in ('GPU-first', 'GPU-second'):
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
        environments.append(ex.experiment_environment())
        assert ex.selected_gpu(environments[-1]) == mask
    assert environments[0] == environments[1]
    assert environments[0]['gpu_pool'] == [{'index': 0, 'uuid': 'GPU-first'}, {'index': 1, 'uuid': 'GPU-second'}]
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-other')
    with pytest.raises(ValueError, match='from the sealed pool'):
        ex.selected_gpu(environments[0])


@pytest.mark.parametrize('mask', [None, '0', '1', 'GPU-first,GPU-second', 'GPU-missing'])
def test_multi_gpu_host_requires_one_physical_uuid(monkeypatch, mask):
    out = '0, GPU-first, GPU A, 580, 12.0\n1, GPU-second, GPU A, 580, 12.0\n'
    monkeypatch.setattr(ex.subprocess, 'check_output', lambda *args, **kwargs: out)
    if mask is None:
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    else:
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
    with pytest.raises(ValueError, match='one physical GPU UUID'):
        ex.experiment_environment()


@pytest.fixture
def context(tmp_path, monkeypatch):
    shutil.copytree(ROOT / 'configs', tmp_path / 'configs')
    (tmp_path / 'artifacts/dev').mkdir(parents=True)
    env = {'gpu_pool': [{'index': 0, 'uuid': 'GPU-example'}], 'compute_capability': '12.0', 'versions': {'torch': 'test'}}
    binding = {'source': {'git_commit': 'a' * 40, 'git_dirty': False}, 'environment': env,
               'resolved_precision': 'bf16', 'cache_fingerprint': 'b' * 64, 'ae_identity': {'weights_sha256': 'c' * 64},
               'reference_sha256': 'd' * 64, 'reference_sidecar_sha256': 'e' * 64}
    monkeypatch.setattr(ex, '_capture_bindings', lambda cfg, evaluation, root: copy.deepcopy(binding))
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)

    class CourseClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(ex, 'datetime', CourseClock)
    receipt = {'schema_version': 1, 'kind': 'dev_benchmark',
               'deadline_utc': (now + timedelta(days=8)).isoformat(),
               'measured_at_utc': (now - timedelta(seconds=10)).isoformat(),
               'available_hours': 100, 'reserve_fraction': .2, 'overhead_hours': 1,
               'final_fraction': .75, 'updates_per_second': {'vae': 100, 'diffusion': 100, 'flow': 100},
               'evaluation_seconds_per_image': {'vae': .001, 'diffusion': .001, 'flow': .001},
               'fid_seconds_per_set': 1, 'environment_sha256': ex.canonical_digest(env),
               'cache_fingerprint': 'b' * 64}
    path = tmp_path / 'artifacts/dev/benchmark.json'
    path.write_text(json.dumps(receipt))
    return tmp_path, binding, receipt


def _make(root, suite_path='configs/experiments/core.yaml', budget='artifacts/dev/benchmark.json', **extra):
    suite = ex.load_suite(root / suite_path)
    return ex.make_plan(suite, bindings={'root': root, 'suite_path': suite_path, 'budget_path': budget, **extra})


def test_core_seven_exact_and_immutable(context):
    root, _, _ = context
    first = _make(root)
    second = _make(root)
    assert first == second
    assert first['status'] == 'READY'
    assert [t['id'] for t in first['trials']] == ['V00', 'V01', 'V02', 'D00', 'D01', 'F00', 'F01']
    for trial in first['trials']:
        cfg = trial['config']
        assert cfg['data']['validation_count'] == 2000
        assert cfg['training']['steps'] == 20000
        assert cfg['training']['keep_every'] == cfg['training']['save_every'] == 5000
        assert trial['audit']['nfe'] <= 50
        assert trial['evals'][0]['count'] == 2000 and trial['evals'][0]['eval_key'] is None
        if cfg['model']['name'] == 'vae':
            assert cfg['vae']['kl_warmup_steps'] == 5000
    path = ex.seal_plan(first, root)
    loaded = ex.load_plan(path, root)
    assert loaded['plan_digest'] == path.parent.name
    with pytest.raises(FileExistsError):
        ex.seal_plan(first, root)
    cfg = root / path.parent / 'configs/V00.yaml'
    cfg.write_text(cfg.read_text().replace('20000', '20001'))
    with pytest.raises(ValueError, match='configuration file changed'):
        ex.load_plan(path, root, verify=False)


def test_blocked_and_budget_provenance(context, monkeypatch):
    root, binding, receipt = context
    assert _make(root, budget=None)['status'] == 'BLOCKED'
    monkeypatch.setattr(ex, '_capture_bindings', lambda *a: (_ for _ in ()).throw(ValueError('cache missing')))
    plan = _make(root)
    assert plan['status'] == 'BLOCKED' and any('cache missing' in x for x in plan['blocked_reasons'])
    with pytest.raises(ValueError, match='fully bound'):
        ex.seal_plan(plan, root)
    monkeypatch.setattr(ex, '_capture_bindings', lambda *a: copy.deepcopy(binding))
    receipt['cache_fingerprint'] = 'f' * 64
    (root / 'artifacts/dev/benchmark.json').write_text(json.dumps(receipt))
    assert _make(root)['status'] == 'BLOCKED'


def test_canonical_digest_and_eval_identity(context):
    root, binding, _ = context
    assert ex.canonical_digest({'z': (1, 2), 'a': True}) == ex.canonical_digest({'a': True, 'z': [1, 2]})
    with pytest.raises(ValueError):
        ex.canonical_digest({'bad': float('nan')})
    plan = _make(root)
    trial = plan['trials'][3]
    evaluation = trial['evals'][0]
    sampling = evaluation['effective_sampling']
    def key(s=sampling, seed=1, checkpoint='a' * 64):
        return ex.eval_key(checkpoint, s, seed, 2000, binding, evaluation['evaluator_settings'])
    assert key() != key(seed=2)
    assert key() != key(checkpoint='f' * 64)
    assert key() != key(s={**sampling, 'batch_size': sampling['batch_size'] + 1})
    assert key() == key(s={**sampling, 'seed': 99, 'qualitative_seed': 98})
    assert plan['trials'][0]['train_key'] != plan['trials'][1]['train_key']


def test_eval_key_separates_time_grids_and_preserves_v1_identities():
    bindings = dict.fromkeys(('source', 'environment', 'cache_fingerprint', 'reference_sha256',
                              'reference_sidecar_sha256'), 'test')

    def key(sampler, steps, spacing):
        sampling = {'sampler': sampler, 'steps': steps, 'spacing': spacing, 'weights': 'ema', 'batch_size': 16}
        return ex.eval_key('e' * 64, sampling, 714159, 2000, bindings, {'mode': 'clean'})

    heun = {name: key('heun', 25, name)
            for name in ('leading', 'quadratic_noise', 'power_heun_150', 'power_heun_250')}
    ddim = {name: key('ddim', 50, name) for name in ('leading', 'power_ddim_085', 'power_ddim_115')}
    # Stored v1 evaluation records depend on these exact identities.
    assert heun['leading'] == '672ad67a5b1b6ce3c3c3b2aafee03af8974b60b0dfb6edaab411366b0bea1300'
    assert heun['quadratic_noise'] == 'b5a54456d1586f68b25f1df12a1cdfa0b29e5b6ef252f9dbfc66cd7c18882a3b'
    assert ddim['leading'] == 'd93bfdf43c93d76bbb8d377ea6684fad3d6f4794015c03d7afdfceec5bf47fb6'
    assert len({*heun.values(), *ddim.values()}) == 7


def test_suite_schema_and_safe_paths(context):
    root, _, _ = context
    suite = ex.load_suite(root / 'configs/experiments/core.yaml')
    cases = []
    value = copy.deepcopy(suite); value['trials'][1]['id'] = 'V00'; cases.append(value)
    value = copy.deepcopy(suite); value['typo'] = 1; cases.append(value)
    value = copy.deepcopy(suite); value['evaluation']['count'] = 1999; cases.append(value)
    value = copy.deepcopy(suite); value['training_seeds'] = [True]; cases.append(value)
    for value in cases:
        with pytest.raises(ValueError): ex.load_suite(value)
    with pytest.raises(ValueError): ex.path_guard(root, '../submissions/fid')
    (root / 'artifacts/dev/escape').symlink_to(root / 'configs', target_is_directory=True)
    with pytest.raises(ValueError): ex.path_guard(root, 'artifacts/dev/escape/a', within='artifacts/dev')
    bad = root / 'configs/experiments/bad.yaml'
    bad.write_text('suite_id: first\nsuite_id: second\n')
    with pytest.raises(ValueError, match='Duplicate'): ex.load_suite(bad)


def test_mutations_fail_revalidation(context, monkeypatch):
    root, binding, _ = context
    plan = _make(root)
    sealed = ex.seal_plan(plan, root)
    binding['reference_sha256'] = '1' * 64
    with pytest.raises(ValueError, match='changed'):
        ex.load_plan(sealed, root)
    binding['reference_sha256'] = 'd' * 64
    budget = root / 'artifacts/dev/benchmark.json'
    doc = json.loads(budget.read_text()); doc['fid_seconds_per_set'] = 2
    budget.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='Budget receipt or estimates changed'):
        ex.load_plan(sealed, root)


def test_sampler_requires_verified_parent(context):
    root, _, _ = context
    path = 'configs/experiments/samplers.yaml'
    plan = _make(root, path)
    assert plan['status'] == 'BLOCKED'
    assert all(t['train_key'] is None for t in plan['trials'])
    assert plan['suite']['trials'][-1]['sampling']['steps'] == 24


def test_sampler_verified_parent_reuses_train_identity(context):
    root, _, _ = context
    core = _make(root)
    parent_results = {trial['id']: trial for trial in core['trials']}
    parent_path = 'artifacts/dev/experiments/core/parent/plan.json'
    (root / parent_path).parent.mkdir(parents=True)
    (root / parent_path).write_text('{}')
    suite = ex.load_suite(root / 'configs/experiments/samplers.yaml')
    suite['parent_plan'] = parent_path
    suite_path = 'artifacts/dev/experiments/suites/samplers.yaml'
    (root / suite_path).parent.mkdir(parents=True)
    (root / suite_path).write_text(yaml.safe_dump(suite))
    for ident in ('D00', 'F00'):
        checkpoint = root / f'artifacts/dev/checkpoints/{ident}.pt'
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(ident.encode())

    def verified(plan_path, trial_id, *, root):
        trial = parent_results[trial_id]
        checkpoint = f'artifacts/dev/checkpoints/{trial_id}.pt'
        return {'plan_path': plan_path, 'trial_id': trial_id, 'config': trial['config'],
                'train_key': trial['train_key'], 'checkpoint_path': checkpoint,
                'checkpoint_sha256': ex.sha256(root / checkpoint), 'step': 20000, 'run_id': trial_id}

    plan = _make(root, suite_path, parent_verifier=verified)
    assert plan['status'] == 'READY'
    assert [t['train_key'] for t in plan['trials'][:4]] == [parent_results['D00']['train_key']] * 4
    assert all(t['parent']['checkpoint_sha256'] == plan['trials'][0]['parent']['checkpoint_sha256']
               for t in plan['trials'][:4])
    sealed = ex.seal_plan(plan, root, parent_verifier=verified)
    ex.load_plan(sealed, root, parent_verifier=verified)
    (root / plan['trials'][0]['parent']['checkpoint_path']).write_bytes(b'changed')
    with pytest.raises(ValueError, match='parent changed'):
        ex.load_plan(sealed, root, parent_verifier=verified)


def test_missing_budget_and_oversized_budget_block(context):
    root, _, receipt = context
    receipt['updates_per_second'] = dict.fromkeys(('vae', 'diffusion', 'flow'), 0.000001)
    (root / 'artifacts/dev/benchmark.json').write_text(json.dumps(receipt))
    plan = _make(root)
    assert plan['status'] == 'BLOCKED'
    assert any('Budget exceeded' in reason for reason in plan['blocked_reasons'])


def test_capture_checks_real_files_and_reference_binding(context, monkeypatch):
    from src import autoencoder, data
    root, _, _ = context
    cfg = _make(root)['trials'][0]['config']
    ev = ex.load_suite(root / 'configs/experiments/core.yaml')['evaluation']
    cache = root / cfg['data']['cache_dir']; cache.mkdir(parents=True)
    ae = root / cfg['ae']['local_path']; ae.mkdir(parents=True)
    for name, content in [('config.json', b'config'), ('diffusion_pytorch_model.safetensors', b'weights')]:
        (ae / name).write_bytes(content)
    identity = {'config_sha256': ex.sha256(ae / 'config.json'),
                'weights_sha256': ex.sha256(ae / 'diffusion_pytorch_model.safetensors')}
    (cache / 'manifest.json').write_bytes(b'manifest')
    (cache / 'raw.npy').write_bytes(b'raw')
    (cache / 'stats.pt').write_bytes(b'stats')
    files = {name: ex.sha256(cache / name) for name in ('raw.npy', 'stats.pt')}
    meta = {'validation_count': 2000, 'split_seed': 271828, 'cache_flips': True,
            'ae_identity': identity, 'val_ids': list(range(2000)), 'ffhq_training_sha256': 'f' * 64}
    fingerprint = ex.sha256(cache / 'manifest.json')
    reference = cache / 'validation_clean_fid.npz'; reference.write_bytes(b'reference')
    sidecar = {'kind': 'internal_validation_only', 'not_course_reference': True,
               'cache_fingerprint': fingerprint, 'reference_stats_sha256': ex.sha256(reference),
               'ids': meta['val_ids'], 'count': 2000, 'ffhq_training_sha256': 'f' * 64}
    (cache / 'validation_reference.json').write_text(json.dumps(sidecar))

    class FakeCache:
        def __init__(self, path):
            for name, digest in files.items():
                if ex.sha256(path / name) != digest: raise ValueError('cache digest mismatch')
            self.meta = meta
            self.fingerprint = fingerprint

    monkeypatch.setattr(ex, 'source_revision', lambda: {'git_commit': 'a' * 40, 'git_dirty': False})
    monkeypatch.setattr(ex, 'experiment_environment', lambda: {'compute_capability': '12.0'})
    monkeypatch.setattr(autoencoder, 'ae_identity', lambda options: identity)
    monkeypatch.setattr(data, 'CachedLatents', FakeCache)
    monkeypatch.setattr(data, 'load_cache_manifest', lambda path: {'file_sha256': files})
    monkeypatch.setattr(ex, '_capture_bindings', REAL_CAPTURE)
    result = ex._capture_bindings(cfg, ev, root)
    assert result['reference_sha256'] == ex.sha256(reference)
    (cache / 'raw.npy').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='cache digest mismatch'):
        ex._capture_bindings(cfg, ev, root)
    (cache / 'raw.npy').write_bytes(b'raw')
    (ae / 'config.json').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='AE file mismatch'):
        ex._capture_bindings(cfg, ev, root)
    (ae / 'config.json').write_bytes(b'config')
    reference.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='reference does not match'):
        ex._capture_bindings(cfg, ev, root)


@pytest.mark.parametrize('family,factor,values,parameters', [
    ('vae', ('vae', 'beta'), [0.5, 0.35, 0.2], [46_901_840] * 3),
    ('diffusion', ('model', 'attention_resolutions'), [[8, 4], [16, 8, 4]], [64_110_416, 64_627_216]),
    ('flow', ('flow', 'logit_mean'), [0.0, -0.5, 0.5], [48_248_384] * 3),
])
def test_improvement_suites_change_one_factor(family, factor, values, parameters):
    suite = ex.load_suite(ROOT / f'configs/experiments/tri_{family}.yaml')
    resolved = [ex.resolve_trial(suite, trial) for trial in suite['trials']]
    section, key = factor
    assert [cfg[section][key] for cfg, _ in resolved] == values
    assert [audit['parameters'] for _, audit in resolved] == parameters
    assert {audit['nfe'] for _, audit in resolved} == {1 if family == 'vae' else 50}
    for cfg, _ in resolved:
        assert cfg['data']['validation_count'] == 2000 and cfg['training']['steps'] == 20000
        cfg[section].pop(key)
        assert cfg == resolved[0][0]
    control = load_config(ROOT / f'configs/experiments/historical/spatial8_{family}.yaml')
    assert control[section][key] == values[0]
    assert control['sampling']['spacing'] == resolved[0][0]['sampling']['spacing']
