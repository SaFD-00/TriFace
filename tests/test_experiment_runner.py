"""Development lifecycle tests with real process/artifact boundaries and no GPU work."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch
import yaml

from src import experiment_analysis as analysis, experiment_queue as gpu_queue
from src import experiment_runner as runner, experiments as planner
from src.autoencoder import ae_identity
from src.config import load_config
from src.runtime import sha256

ROOT = Path(__file__).resolve().parents[1]
UUID = 'GPU-a1112222-3333-4444-5555-666677778888'
SECOND = 'GPU-b1112222-3333-4444-5555-666677778888'
SOURCE = {'git_commit': 'a' * 40, 'git_dirty': False}
FAKE_CLI = r'''
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

root = Path.cwd()
script = Path(__file__).name
stage = {'train.py': 'train', 'sample.py': 'sample', 'evaluate_fid.py':'fid'}[script]
control = json.loads((root / 'control.json').read_text()).get(stage)
with (root / 'calls.jsonl').open('a') as stream:
    stream.write(json.dumps({'stage': stage, 'argv': sys.argv[1:], 'gpu': os.environ.get('CUDA_VISIBLE_DEVICES')}) + '\n')
if control == 'missing':
    sys.exit(0)

def load_json(path):
    return json.loads(path.read_text())

def dump(path, doc):
    path.write_text(json.dumps(doc))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

parser = argparse.ArgumentParser()
if stage == 'train':
    import random
    import numpy as np
    import torch
    import yaml
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    model = cfg['model']['name']
    ckdir = root / 'artifacts/dev/checkpoints' / model / cfg['run_name']
    logs = root / 'artifacts/dev/logs' / model / cfg['run_name']
    ckdir.mkdir(parents=True, exist_ok=bool(args.resume))
    logs.mkdir(parents=True, exist_ok=bool(args.resume))
    cache = root / cfg['data']['cache_dir']
    meta = load_json(cache / 'manifest.json')
    stats = torch.load(cache / 'stats.pt', weights_only=True)
    env = {'device': 'cuda:0', 'gpu_capability': [12, 0]}
    source = {'git_commit': 'a' * 40, 'git_dirty': False}
    horizon = cfg['training']['steps']
    segment = {'environment': env, **source, 'precision_used': 'torch.bfloat16', 'configured_steps': horizon,
               'resume_from_step': None, 'resume_from_sha256': None}
    segments = []
    if args.resume:
        assert args.resume == ckdir / 'last.pt'
        last = torch.load(args.resume, weights_only=False)
        assert last['config'] == cfg
        segment.update(resume_from_step=last['step'], resume_from_sha256=sha(args.resume))
        segments = last['segments']
    segments.append(segment)
    record = {'config': cfg, 'ae_identity': meta['ae_identity'], 'cache_version': 1,
              'cache_fingerprint': sha(cache / 'manifest.json'), 'ffhq_training_sha256': meta['ffhq_training_sha256'],
              'run_id': 'mock-' + cfg['run_name'], 'parameters': 48248384, 'environment': env, 'segments': segments}
    dump(logs / 'run.json', {**record, 'precision_used': 'torch.bfloat16'})
    step = horizon // 2 if control in ('interrupt','bad_resume') else horizon
    state = {'weight': torch.tensor([1., 2., 3.])}
    payload = {**record, 'step': step, 'train_count': 58000, 'normalizer': stats,
               'peak_gpu_bytes': 12345, 'elapsed_seconds': 1.25, 'model': state}
    if control == 'bad_resume':
        payload['config'] = {**cfg, 'seed': cfg['seed'] + 1}
    last_path = ckdir / 'last.pt'
    torch.save({**payload, 'ema': state, 'optimizer': {}, 'scaler': {}, 'data_rng': torch.get_rng_state(),
                'rng': {'python': random.getstate(), 'numpy':np.random.get_state(), 'torch': torch.get_rng_state()}}, last_path)
    if control in ('interrupt','bad_resume'):
        sys.exit(130)
    if control == 'terminal_last':
        sys.exit(130)
    final = ckdir / 'final.pt'
    torch.save({**payload, 'selected_weights': 'ema'}, final)
    dump(ckdir / 'mock_payload.json', {**record, 'step': step, 'train_count': 58000})
    dump(logs / 'summary.json', {'status': 'training_finished', 'model': model, 'step': step,
         'parameters': record['parameters'], 'run_id': record['run_id'], 'elapsed_seconds': 1.3,
         'last_checkpoint_sha256': sha(last_path), 'final_checkpoint_sha256': sha(final)})
elif stage == 'sample':
    from PIL import Image
    for flag in ('checkpoint','out','purpose','device','sampler','spacing'):
        parser.add_argument('--' + flag)
    for flag in ('count','seed','batch-size','steps'):
        parser.add_argument('--' + flag, type=int)
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    payload = load_json(checkpoint.with_name('mock_payload.json'))
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=False)
    sampling = {**payload['config']['sampling'], 'sampler': args.sampler, 'steps': args.steps,
                'batch_size': args.batch_size}
    if args.spacing is not None:
        sampling['spacing'] = args.spacing
    if control == 'bad_spacing':
        sampling['spacing'] = 'quadratic_noise'
    nfe = args.steps * (2 if args.sampler == 'heun' else 1)
    hashes = {}
    for i in range(1 if control == 'partial' else args.count):
        file = folder / f'{i:05d}.png'
        Image.new('RGB',(128,128),(i,2,3)).save(file)
        hashes[file.name] = sha(file)
    manifest = {'complete': control != 'partial', 'purpose': args.purpose, 'model': payload['config']['model']['name'],
                'count': args.count, 'seed': args.seed, 'checkpoint': args.checkpoint, 'checkpoint_sha256':sha(checkpoint),
                'sampling': sampling, 'expected_nfe': nfe, 'actual_nfe': nfe + (1 if control == 'bad_nfe' else 0),
                'train_count': 58000, 'cache_fingerprint': payload['cache_fingerprint'], 'ae_identity': payload['ae_identity'],
                'run_id': payload['run_id'], 'checkpoint_step': payload['step'],
                'environment': {'device': args.device, 'gpu_capability': [12, 0]},
                'precision_used': 'torch.bfloat16', 'output': str(folder), 'image_sha256': hashes, 'generation_seconds': 0.25}
    if control == 'bad_seed':
        manifest['seed'] += 1
    dump(folder.with_name(folder.name + '.manifest.json'), manifest)
    if control == 'partial':
        sys.exit(1)
else:
    for flag in ('generated','stats','device','out'):
        parser.add_argument('--' + flag, required=True)
    for flag in ('workers','batch-size'):
        parser.add_argument('--' + flag, type=int, required=True)
    parser.add_argument('--dev', action='store_true')
    args = parser.parse_args()
    assert args.dev
    folder = Path(args.generated)
    sidecar = folder.with_name(folder.name + '.manifest.json')
    manifest = load_json(sidecar)
    ref = Path(args.stats).with_name('validation_reference.json')
    score = {'negative':-1., 'nan':float('nan'), 'inf':float('inf')}.get(control, 23.5)
    status = ('final_clean_fid_completed' if control == 'wrong_status' else 'dev_clean_fid_completed')
    receipt = {'status': status, 'fid': score, 'purpose': 'dev', 'mode': 'clean', 'feature_network': 'standard_inception_v3',
               'model': manifest['model'], 'generated_count': manifest['count'], 'generated_path': str(folder),
               'reference_stats_sha256': sha(Path(args.stats)), 'reference_stats_path': args.stats,
               'generation_manifest_sha256': sha(sidecar), 'generation_manifest_path': str(sidecar),
               'checkpoint_sha256': manifest['checkpoint_sha256'], 'cache_fingerprint': manifest['cache_fingerprint'],
               'dev_reference_path': str(ref), 'dev_reference_sha256': sha(ref),
               'environment': {'device': args.device, 'gpu_capability': [12, 0]},
               'evaluator_settings': {'device': args.device, 'workers': args.workers, 'batch_size': args.batch_size}}
    dump(Path(args.out), receipt)
    if control == 'nonzero':
        sys.exit(3)
'''


def _write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))


def _control(root, **settings):
    _write(root / 'control.json', settings)


def _calls(root):
    path = root / 'calls.jsonl'
    return [json.loads(row) for row in path.read_text().splitlines()] if path.exists() else []


def _save_plan(root, suite):
    suite_path = f"configs/experiments/{suite['suite_id']}.yaml"
    (root / suite_path).write_text(yaml.safe_dump(suite))
    draft = planner.make_plan(suite, bindings={'root': root, 'suite_path': suite_path,
                                               'budget_path': 'artifacts/dev/benchmark.json'})
    assert draft['status'] == 'READY', draft['blocked_reasons']
    return planner.seal_plan(draft, root)


@pytest.fixture
def case(tmp_path, monkeypatch):
    root = tmp_path
    shutil.copytree(ROOT / 'configs', root / 'configs')
    scripts = root / 'scripts'
    scripts.mkdir()
    for name in ('train.py', 'sample.py', 'evaluate_fid.py'):
        (scripts / name).write_text(FAKE_CLI)
    _control(root)
    cfg = load_config(root / 'configs/dev_flow.yaml', root=root)
    cache = root / cfg['data']['cache_dir']
    cache.mkdir(parents=True)
    stats = {'mean': torch.zeros(16), 'std': torch.ones(16), 'train_count': 58000, 'elements_per_channel': 58000 * 256}
    torch.save(stats, cache / 'stats.pt')
    manifest = cache / 'manifest.json'
    raw = cache / 'raw.npy'
    raw.write_bytes(b'toy dev array')
    identity = ae_identity(cfg['ae'])
    _write(manifest, {'ae_identity': identity, 'ffhq_training_sha256': 'f' * 64,
                      'file_sha256': {'stats.pt': sha256(cache / 'stats.pt'), 'raw.npy': sha256(raw)}})
    reference = cache / 'validation_clean_fid.npz'
    reference.write_bytes(b'fake dev statistics')
    sidecar = cache / 'validation_reference.json'
    _write(sidecar, {'kind': 'internal_validation_only', 'not_course_reference': True,
                     'reference_stats_sha256': sha256(reference), 'cache_fingerprint': sha256(manifest)})
    environment = {'gpu_pool': [{'index': 0, 'uuid': UUID}, {'index': 1, 'uuid': SECOND}],
                   'compute_capability': '12.0'}

    def capture(cfg, evaluation, root):
        metadata = json.loads(manifest.read_text())
        for name, digest in metadata['file_sha256'].items():
            if sha256(cache / name) != digest:
                raise ValueError('Cache file changed')
        return {'source': deepcopy(SOURCE), 'environment': environment, 'resolved_precision': 'bf16',
                'ae_identity': identity, 'cache_fingerprint': sha256(manifest), 'reference_sha256': sha256(reference),
                'reference_sidecar_sha256': sha256(sidecar)}

    monkeypatch.setattr(planner, '_capture_bindings', capture)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', UUID)
    monkeypatch.setattr(runner, 'busy_gpus', dict)
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)

    class CourseClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(planner, 'datetime', CourseClock)
    monkeypatch.setattr(runner, 'datetime', CourseClock)
    budget = {'schema_version': 1, 'kind':'smoke', 'deadline_utc': (now + timedelta(days=8)).isoformat(),
              'measured_at_utc': (now - timedelta(minutes=1)).isoformat(), 'available_hours': 100,
              'reserve_fraction': 0.2, 'overhead_hours': 1, 'final_fraction': 0.75,
              'updates_per_second': {'flow': 2}, 'evaluation_seconds_per_image': {'flow': 1},
              'fid_seconds_per_set': 1, 'environment_sha256': planner.canonical_digest(environment),
              'cache_fingerprint': sha256(manifest)}
    _write(root / 'artifacts/dev/benchmark.json', budget)
    suite = {'schema_version': 1, 'suite_id': 'smokeRunner', 'purpose': 'dev', 'strategy': 'explicit', 'tag': 'smoke',
             'max_train_trials': 1, 'training_seeds': [20261130],
             'evaluation': {'count': 2, 'seeds': [314159], 'weights':'ema', 'batch_size': 2,
                            'backend': 'local_clean_fid', 'reference': str(reference.relative_to(root)),
                            'fid_batch_size': 2, 'fid_workers': 0},
             'fixed': {'training.steps': 4, 'training.warmup_steps': 0, 'training.save_every': 2,
                       'training.keep_every': 2, 'training.validate_every':2},
             'trials': [{'id': 'F00', 'base': 'configs/dev_flow.yaml', 'sampling': {'sampler': 'heun', 'steps': 25}}]}
    return root, suite, _save_plan(root, suite)


def test_lifecycle_dry_run_and_completed_replay(case):
    root, _, path = case
    assert runner.get_state(path, 'F00', root=root)['status'] == 'PLANNED'
    assert runner.execute_plan(path, 'F00', root=root, dry_run=True)['trials'] == ['F00']
    assert not (root / path.parent / 'state').exists() and _calls(root) == []
    state = runner.execute_plan(path, 'F00', root=root)
    assert state['status'] == 'COMPLETED'
    calls = _calls(root)
    assert [(line['stage'], line['gpu']) for line in calls] == [(x, UUID) for x in ('train','sample','fid')]
    assert '--dev' in calls[-1]['argv'] and '--final-reference' not in calls[-1]['argv']
    result, = runner.verify_artifact(path, 'F00', root=root)
    assert result['fid'] == 23.5 and result['actual_nfe'] == 50 and result['updates'] == 4
    assert result['peak_gpu_bytes'] == 12345 and result['generation_seconds'] == 0.25
    assert result['checkpoint_sha256'] == state['training']['checkpoint']['checkpoint_sha256']
    result_path = root / state['evaluations'][0]['result_path']
    original = result_path.read_bytes(), result_path.stat().st_mtime_ns
    assert runner.execute_plan(path, 'F00', root=root) == state
    assert _calls(root) == calls
    assert (result_path.read_bytes(), result_path.stat().st_mtime_ns) == original


def test_zero_exit_without_artifact_fails_and_retries_in_new_attempt(case):
    root, _, path = case
    _control(root, train='missing')
    with pytest.raises(FileNotFoundError):
        runner.execute_plan(path, 'F00', root=root)
    state = runner.get_state(path, 'F00', root=root)
    previous = root / path.parent / 'attempts/F00/a0001'
    evidence = {file.name: file.read_bytes() for file in previous.iterdir()}
    assert state['status'] == 'FAILED' and state['failure']['stage'] == 'train'
    assert any(name.endswith('.failure.json') for name in evidence)
    with pytest.raises(RuntimeError, match='Use resume or retry'):
        runner.execute_plan(path, 'F00', root=root)
    _control(root)
    resumed = runner.retry_attempt(path, 'F00', root=root)
    assert resumed['training']['attempt'] == 'a0002' and resumed['status'] == 'COMPLETED'
    assert {file.name: file.read_bytes() for file in previous.iterdir()} == evidence


@pytest.mark.parametrize('failure',['interrupt','bad_resume','terminal_last'])
def test_resume_requires_matching_and_nonterminal_last(case, failure):
    root, _, path = case
    _control(root, train=failure)
    with pytest.raises(RuntimeError, match='status 130'):
        runner.execute_plan(path, 'F00', root=root)
    state = runner.get_state(path, 'F00', root=root)
    assert state['status'] == 'INTERRUPTED' and state['training']['attempt'] == 'a0001'
    _control(root)
    if failure == 'interrupt':
        resumed = runner.resume_attempt(path, 'F00', root=root)
        assert resumed['status'] == 'COMPLETED' and resumed['training']['attempt'] == state['training']['attempt']
        assert _calls(root)[1]['argv'][-2] == '--resume' and _calls(root)[1]['argv'][-1].endswith('last.pt')
    else:
        with pytest.raises(ValueError, match='checkpoint does not match|nonterminal'):
            runner.resume_attempt(path, 'F00', root=root)
        assert len(_calls(root)) == 1


def test_eval_retry_preserves_partial_sample_and_verified_images(case):
    root, _, path = case
    _control(root, sample='partial')
    with pytest.raises(RuntimeError, match='sample CLI'):
        runner.execute_plan(path, 'F00', root=root)
    state = runner.get_state(path, 'F00', root=root)
    ev = state['evaluations'][0]
    folder = root / path.parent / 'eval' / ev['eval_key']
    partial = folder / 'a0001/images/00000.png'
    partial_bytes = partial.read_bytes()
    _control(root, fid='nonzero')
    with pytest.raises(RuntimeError, match='fid CLI'):
        runner.retry_attempt(path, 'F00', root=root)
    failed = runner.get_state(path, 'F00', root=root)['evaluations'][0]
    assert failed['sample_attempt'] == failed['fid_attempt'] == 'a0002'
    original = (folder / 'a0002/fid.json').read_bytes()
    manifest = folder / 'a0002/images.manifest.json'
    valid_bytes = manifest.read_bytes()
    manifest.write_bytes(valid_bytes + b' ')
    with pytest.raises(ValueError, match='Previously verified generation manifest changed'):
        runner.retry_attempt(path, 'F00', root=root)
    manifest.write_bytes(valid_bytes)
    _control(root)
    final = runner.retry_attempt(path, 'F00', root=root)['evaluations'][0]
    assert final['status'] == 'COMPLETED' and final['sample_attempt'] == 'a0002' and final['fid_attempt'] == 'a0003'
    assert [row['stage'] for row in _calls(root)] == ['train', 'sample', 'sample', 'fid', 'fid']
    assert (folder / 'a0002/fid.json').read_bytes() == original and partial.read_bytes() == partial_bytes


def test_reconcile_requires_stopped_orphan_and_verifies_checkpoint(case, monkeypatch):
    root, _, path = case
    original = runner._verify_training
    monkeypatch.setattr(runner, '_verify_training', lambda *a, **kw: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        runner.execute_plan(path, 'F00', root=root)
    monkeypatch.setattr(runner, '_verify_training', original)
    state = runner.get_state(path, 'F00', root=root)
    assert state['status'] == 'TRAINING' and len(_calls(root)) == 1
    with pytest.raises(RuntimeError, match='unreconciled'):
        runner.execute_plan(path, 'F00', root=root)
    with pytest.raises(RuntimeError, match='still active'):
        runner.reconcile_attempt(path, 'F00', root=root)
    monkeypatch.setattr(runner, '_alive', lambda token: False)
    assert runner.reconcile_attempt(path, 'F00', root=root)['status'] == 'TRAINED'
    assert runner.execute_plan(path, 'F00', root=root)['status'] == 'COMPLETED'
    assert [row['stage'] for row in _calls(root)] == ['train','sample','fid']


def test_child_lease_survives_driver_release(case):
    root, _, path = case
    run = runner._open_run(path, root)
    script = 'import sys; sys.stdin.readline()'
    with runner.gpu_lease(run.root) as fd:
        process = subprocess.Popen([sys.executable, '-c', script], pass_fds=(fd,), stdin=subprocess.PIPE)
    try:
        with pytest.raises(RuntimeError, match='GPU lease held'):
            runner.execute_plan(path, 'F00', root=root)
        assert _calls(root) == []
    finally:
        process.communicate(b'quit\n', timeout=5)


def test_plan_moves_between_pooled_gpus_and_records_the_one_used(case, monkeypatch):
    root, _, path = case
    monkeypatch.setattr(runner, 'busy_gpus', lambda: {SECOND: [99]})
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', SECOND)
    with pytest.raises(runner.GpuBusy, match='PID 99'):
        runner.execute_plan(path, 'F00', root=root)
    assert _calls(root) == []
    assert runner.get_state(path, 'F00', root=root)['failure']['gpu_busy'] is True
    monkeypatch.setattr(runner, 'busy_gpus', lambda: {UUID: [77]})
    assert runner.retry_attempt(path, 'F00', root=root)['status'] == 'COMPLETED'
    assert {row['gpu'] for row in _calls(root)} == {SECOND}
    intents = [json.loads(file.read_text()) for file in (root / path.parent).rglob('*.intent.json')]
    assert len(intents) == 3 and {row['gpu_uuid'] for row in intents} == {SECOND}


def test_gpu_wait_requires_a_continuous_idle_period(monkeypatch):
    clock = [0.0]
    timeline = [{UUID: [1], SECOND: [2]}, {UUID: [1]}, {UUID: [1], SECOND: [3]}, {UUID: [1]}, {UUID: [1]}, {UUID: [1]}]
    monkeypatch.setattr(gpu_queue.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(gpu_queue.time, 'sleep', lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr(runner, 'busy_gpus', lambda: timeline[int(clock[0] // 10)])
    assert gpu_queue.wait_for_gpu([UUID, SECOND], settle=20, poll=10) == SECOND
    assert clock[0] == 50
    clock[0] = 10
    assert gpu_queue.wait_for_gpu([UUID, SECOND], settle=20, poll=10, preferred=SECOND) == SECOND
    assert clock[0] == 10


def _in_process_cli(monkeypatch, root):
    commands = {'run': runner.execute_plan, 'retry': runner.retry_attempt, 'resume': runner.resume_attempt,
                'reconcile': runner.reconcile_attempt}
    actions = []

    def dispatch(argv, *, cwd, stdout, env):
        actions.append(argv[2])
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', env['CUDA_VISIBLE_DEVICES'])
        try:
            commands[argv[2]](argv[4], argv[6], root=root)
        except (OSError, RuntimeError, ValueError):
            return subprocess.CompletedProcess(argv, 2)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(gpu_queue.subprocess, 'run', dispatch)
    monkeypatch.setattr(gpu_queue.time, 'sleep', lambda seconds: None)
    return actions


def test_queue_recovers_from_a_lost_gpu_and_an_interruption(case, monkeypatch):
    root, _, path = case
    actions = _in_process_cli(monkeypatch, root)
    _control(root, train='interrupt')
    occupied = iter([{}, {UUID: [5]}, {UUID: [5]}, {UUID: [5]}])
    monkeypatch.setattr(runner, 'busy_gpus', lambda: next(occupied, {}))
    original = runner.get_state

    def finish_interruption(*args, **kwargs):
        state = original(*args, **kwargs)
        if state['status'] == 'INTERRUPTED':
            _control(root)
        return state

    monkeypatch.setattr(runner, 'get_state', finish_interruption)
    assert gpu_queue.run_queue([path], root=root, settle=0, poll=0) == []
    assert actions == ['run', 'retry', 'resume']
    assert original(path, 'F00', root=root)['status'] == 'COMPLETED'


def test_queue_stops_after_repeated_failures_and_rejected_commands(case, monkeypatch):
    root, _, path = case
    actions = _in_process_cli(monkeypatch, root)
    _control(root, fid='nonzero')
    assert gpu_queue.run_queue([path], root=root, settle=0, poll=0) == [{'plan': str(path), 'trial': 'F00'}]
    assert actions == ['run', 'retry', 'retry']
    # A stale busy record must not keep a command that is rejected before dispatch in the loop.
    state = runner.get_state(path, 'F00', root=root)
    state['failure']['gpu_busy'] = True
    runner._save_state(runner._open_run(path, root), state)
    actions.clear()
    monkeypatch.setattr(runner, '_bound', lambda *a, **kw: (_ for _ in ()).throw(ValueError('source changed')))
    assert len(gpu_queue.run_queue([path], root=root, settle=0, poll=0)) == 1
    assert actions == ['retry'] * gpu_queue.MAX_FAILURES


def test_sampler_plan_reuses_exact_checkpoint_without_train(case):
    root, suite, path = case
    trained = runner.execute_plan(path, 'F00', root=root)['training']['checkpoint']
    samplers = {'schema_version': 1, 'suite_id':'samplerSmoke', 'purpose':'dev', 'strategy':'sampler_only',
                'tag':'smoke', 'max_train_trials':0, 'parent_plan':str(path), 'parents':{'flow':'F00'},
                'evaluation':suite['evaluation'], 'trials':[
                    {'id':'S00', 'parent':'flow','sampling':{'sampler':'heun','steps':25}},
                    {'id':'S01', 'parent':'flow','sampling':{'sampler':'euler','steps':50}}]}
    child = _save_plan(root, samplers)
    results = runner.execute_plan(child, root=root)
    assert [row['stage'] for row in _calls(root)].count('train') == 1
    assert all(state['training']['checkpoint'] == trained and state['training']['reused'] for state in results.values())
    keys = {state['evaluations'][0]['eval_key'] for state in results.values()}
    assert len(keys) == 2
    checkpoint = root / trained['checkpoint_path']
    checkpoint.write_bytes(checkpoint.read_bytes() + b'tampered')
    with pytest.raises(ValueError, match='checkpoint|evidence|provenance'):
        runner.execute_plan(child, root=root)
    assert [row['stage'] for row in _calls(root)].count('train') == 1


def test_sampler_plan_dispatches_and_reports_each_requested_heun_grid(case):
    root, suite, path = case
    runner.execute_plan(path, 'F00', root=root)
    names = ['quadratic_noise', 'power_heun_150', 'power_heun_250']
    grids = {'schema_version': 1, 'suite_id': 'gridSmoke', 'purpose': 'dev', 'strategy': 'sampler_only',
             'tag': 'smoke', 'max_train_trials': 0, 'parent_plan': str(path), 'parents': {'flow': 'F00'},
             'evaluation': suite['evaluation'], 'trials': [
                 {'id': f'SF{index:02d}', 'parent': 'flow',
                  'sampling': {'sampler': 'heun', 'steps': 25, 'spacing': name}}
                 for index, name in enumerate(names)]}
    child = _save_plan(root, grids)
    states = runner.execute_plan(child, root=root)
    calls = _calls(root)
    assert [call['stage'] for call in calls].count('train') == 1
    dispatched = [call['argv'] for call in calls if call['stage'] == 'sample'][1:]
    assert [argv[argv.index('--spacing') + 1] for argv in dispatched if '--spacing' in argv] == names
    assert len({state['evaluations'][0]['eval_key'] for state in states.values()}) == 3
    rows = analysis.collect_results(child, root)
    assert [(row['status'], row['spacing']) for row in rows] == [('COMPLETED', name) for name in names]
    assert len({row['group'] for row in rows}) == 1


@pytest.mark.parametrize('spacing', [None, 'power_heun_250'])
def test_manifest_from_another_time_grid_cannot_publish_result(case, spacing):
    root, suite, _ = case
    suite['suite_id'] = 'otherGrid'
    if spacing is not None:
        suite['trials'][0]['sampling']['spacing'] = spacing
    path = _save_plan(root, suite)
    _control(root, sample='bad_spacing')
    with pytest.raises(ValueError, match='Image manifest differs'):
        runner.execute_plan(path, 'F00', root=root)
    state = runner.get_state(path, 'F00', root=root)
    assert state['status'] == 'FAILED' and state['evaluations'][0]['result_path'] is None


def test_explicit_same_train_key_reuses_verified_origin(case):
    root, suite, _ = case
    suite.update(suite_id='sharedTraining', max_train_trials=2)
    suite['trials'].append({'id':'F01', 'base':'configs/dev_flow.yaml',
                            'sampling':{'sampler':'euler','steps':50}})
    path = _save_plan(root, suite)
    states = runner.execute_plan(path, root=root)
    first, second = (states[ident]['training'] for ident in ('F00','F01'))
    assert not first['reused'] and second['reused'] and first['checkpoint'] == second['checkpoint']
    assert [row['stage'] for row in _calls(root)] == ['train','sample','fid','sample','fid']
    alias = runner.verify_parent(path, 'F01', root=root)
    assert alias['trial_id'] == 'F01' and alias['origin_trial_id'] == 'F00'
    assert alias['checkpoint_sha256'] == first['checkpoint']['checkpoint_sha256']


@pytest.mark.parametrize('kind',['negative','nan','inf','wrong_status','bad_nfe','bad_seed'])
def test_invalid_evidence_cannot_publish_result(case, kind):
    root, _, path = case
    _control(root, **({'sample':kind} if kind.startswith('bad_') else {'fid':kind}))
    with pytest.raises(ValueError, match='FID|Image manifest'):
        runner.execute_plan(path, 'F00', root=root)
    state = runner.get_state(path, 'F00', root=root)
    assert state['status'] == 'FAILED' and state['evaluations'][0]['result_path'] is None


def test_tampered_receipt_images_cache_and_ref_are_rejected(case):
    root, _, path = case
    runner.execute_plan(path, 'F00', root=root)
    result, = runner.verify_artifact(path, 'F00', root=root)
    candidates = (root / result['fid_receipt_path'], root / result['images_path'] / '00000.png',
                  root / 'artifacts/ffhq_flux_dev/raw.npy', root / 'artifacts/ffhq_flux_dev/validation_clean_fid.npz')
    for candidate in candidates:
        data = candidate.read_bytes()
        candidate.write_bytes(data + b'changed')
        with pytest.raises(ValueError, match='[Cc]hanged|differs'):
            runner.verify_artifact(path, 'F00', root=root)
        candidate.write_bytes(data)
    assert runner.verify_artifact(path, 'F00', root=root) == [result]


def test_dry_run_reports_stale_bindings_without_state_mutation(case):
    root, _, path = case
    reference = root / 'artifacts/ffhq_flux_dev/validation_clean_fid.npz'
    reference.write_bytes(b'new unexpected stats')
    result = runner.execute_plan(path, root=root, dry_run=True)
    assert result['plan_status'] == 'BLOCKED' and result['blocked_reasons']
    assert not (root / path.parent / 'state').exists() and _calls(root) == []


def test_completed_result_can_be_checked_after_dispatch_deadline(case, monkeypatch):
    root, _, path = case
    completed = runner.execute_plan(path, 'F00', root=root)
    plan = planner.load_plan(path, root=root, verify=False)
    deadline = datetime.fromisoformat(plan['budget']['deadline_utc'])

    class ExpiredClock(datetime):
        @classmethod
        def now(cls, timezone=None):
            return deadline + timedelta(seconds=1)

    monkeypatch.setattr(planner, 'datetime', ExpiredClock)
    assert runner.execute_plan(path, root=root, dry_run=True)['plan_status'] == 'BLOCKED'
    assert runner.verify_artifact(path, 'F00', root=root)[0]['fid'] == 23.5
    assert runner.execute_plan(path, 'F00', root=root) == completed
    assert [row['stage'] for row in _calls(root)] == ['train','sample','fid']


def test_budget_gate_and_output_symlink_precede_subprocess(case, monkeypatch):
    root, _, path = case
    class NearDeadline(datetime):
        @classmethod
        def now(cls, tz):
            return cls.fromisoformat(planner.load_plan(path, root=root, verify=False)['budget']['deadline_utc'])
    with monkeypatch.context() as clock:
        clock.setattr(runner, 'datetime', NearDeadline)
        with pytest.raises(RuntimeError, match='budget exhausted'):
            runner.execute_plan(path, 'F00', root=root)
    assert _calls(root) == []
    official = root / 'submissions'
    official.mkdir()
    (root / 'artifacts/dev/checkpoints').symlink_to(official, target_is_directory=True)
    with pytest.raises(ValueError, match='Symlink'):
        runner.retry_attempt(path, 'F00', root=root)
    assert not any(official.iterdir()) and _calls(root) == []
