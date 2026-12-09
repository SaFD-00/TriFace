"""Measure GPU0 training, generation and clean-FID costs on the development split."""
try:
    from . import _bootstrap
except ImportError:
    import _bootstrap

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

from filelock import FileLock

from src.config import load_config, validate_config
from src.evaluation import DEV_FID_STATUSES, image_set_manifest_path, validate_image_set
from src.experiment_analysis import UpdateTiming
from src.experiments import canonical_digest, experiment_environment, path_guard
from src.runtime import environment, sha256, source_revision
from src.training import train


ROOT = Path(__file__).resolve().parents[1]
MODELS = ('vae', 'diffusion', 'flow')


def _write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def _run_cli(name, arguments, log, root):
    started = time.monotonic()
    with log.open('x', encoding='utf-8') as stream:
        subprocess.run([sys.executable, str(ROOT / 'scripts' / name), *arguments],
                       cwd=root, stdout=stream, stderr=subprocess.STDOUT, check=True)
    return time.monotonic() - started


def _pilot(cfg, measured, output, root):
    # Set both horizons before the first update, including the LR schedule for cosine.
    horizon = 50 + measured
    cfg['run_name'] = f"bench_{cfg['model']['name']}_{uuid4().hex[:12]}_{measured}"
    cfg['training'].update(steps=horizon, warmup_steps=50, save_every=horizon,
                           keep_every=horizon, validate_every=horizon + 1, log_every=50)
    if cfg['model']['name'] == 'vae':
        cfg['vae']['kl_warmup_steps'] = 50
    checked = validate_config(cfg, 'dev_plan')
    timing = UpdateTiming()
    started = time.monotonic()
    checkpoint = train(cfg, timing=timing)
    wall = time.monotonic() - started
    path = root / checkpoint
    family = cfg['model']['name']
    logs = root / 'artifacts/dev/logs' / family / cfg['run_name']
    summary = json.loads((logs / 'summary.json').read_text())
    run = json.loads((logs / 'run.json').read_text())
    checkpoint_sha = sha256(path)
    if (summary.get('status') != 'training_finished' or summary.get('step') != horizon
            or summary.get('final_checkpoint_sha256') != checkpoint_sha
            or summary.get('run_id') != run['run_id']):
        raise RuntimeError('Benchmark training artifacts failed verification')
    report = {**timing.report(), 'family': family, 'config': cfg, 'audit': checked,
              'wall_seconds': wall, 'training_run_id': run['run_id'],
              'cache_fingerprint': run['cache_fingerprint'], 'precision_used': run['precision_used'],
              'checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_sha}
    if report['measured_updates'] != measured:
        raise RuntimeError('Benchmark did not time every requested successful update')
    _write_json(output / f'{family}-{measured}-train.json', report)
    return report


def _eval_pilot(pilot, output, root, image_count):
    family = pilot['family']
    images = output / f'{family}-images'
    receipt = output / f'{family}-fid.json'
    cache_dir = path_guard(root, pilot['config']['data']['cache_dir'], within='artifacts', exists=True)
    reference = cache_dir / 'validation_clean_fid.npz'
    sample_wall = _run_cli('sample.py', [
        '--checkpoint', pilot['checkpoint'], '--purpose', 'dev', '--count', str(image_count),
        '--device', 'cuda:0', '--out', str(images),
    ], output / f'{family}-sample.log', root)
    _, manifest = validate_image_set(images, image_count)
    if (not manifest or manifest['purpose'] != 'dev'
            or manifest['checkpoint_sha256'] != pilot['checkpoint_sha256']
            or manifest['actual_nfe'] != pilot['audit']['nfe']):
        raise RuntimeError('Benchmark sample manifest failed verification')
    fid_wall = _run_cli('evaluate_fid.py', [
        '--generated', str(images), '--stats', str(reference), '--device', 'cuda:0', '--dev',
        '--out', str(receipt),
    ], output / f'{family}-fid.log', root)
    evaluated = json.loads(receipt.read_text())
    if (evaluated.get('status') not in DEV_FID_STATUSES
            or evaluated.get('generation_manifest_sha256') != sha256(image_set_manifest_path(images))
            or evaluated.get('reference_stats_sha256') != sha256(reference)
            or evaluated.get('generated_count') != image_count
            or not math.isfinite(evaluated['fid']) or evaluated['fid'] < 0):
        raise RuntimeError('Benchmark clean-FID receipt failed verification')
    result = {'count': image_count, 'sample_wall_seconds': sample_wall,
              'generation_seconds': manifest['generation_seconds'],
              'seconds_per_image': sample_wall / image_count, 'fid_wall_seconds': fid_wall,
              'feature_seconds': evaluated.get('feature_seconds'),
              'distance_seconds': evaluated.get('distance_seconds'), 'fid_receipt_sha256': sha256(receipt)}
    _write_json(output / f'{family}-evaluation.json', result)
    return result


def _gpu_available(gpu):
    result = subprocess.check_output([
        'nvidia-smi', '--id', gpu['gpu_uuid'], '--query-compute-apps=pid', '--format=csv,noheader',
    ], text=True, timeout=10)
    if result.strip():
        raise RuntimeError('Physical GPU 0 already has an active compute process')


def benchmark(configs, output, deadline, preparation_seconds, image_count, kind):
    if not math.isfinite(preparation_seconds) or preparation_seconds < 0:
        raise ValueError('Preparation seconds must be a finite nonnegative measurement')
    if deadline.utcoffset() is None or deadline <= datetime.now(timezone.utc):
        raise ValueError('Deadline must be a future timestamp with timezone')
    root = ROOT
    if Path.cwd().resolve() != root:
        raise ValueError('Run the benchmark from the TriFace repository root')
    target = path_guard(root, output, within='artifacts/dev')
    presets = [load_config(path) for path in configs]
    families = [cfg['model']['name'] for cfg in presets]
    if len(set(families)) != len(families):
        raise ValueError('Pass one config per benchmark model family')
    for cfg in presets:
        if cfg['device'] not in ('cuda', 'cuda:0'):
            raise ValueError('Benchmark requires physical GPU 0')
        cfg['device'] = 'cuda:0'
        validate_config(cfg, 'dev_plan')
    lock_dir = path_guard(root, 'artifacts/dev/experiments', within='artifacts/dev')
    lock_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(lock_dir / '.gpu0.lock', timeout=0):
        gpu = experiment_environment()
        _gpu_available(gpu)
        target.mkdir(parents=True, exist_ok=False)
        _write_json(target / 'environment.json', {
            'gpu': gpu, 'runtime': environment('cuda:0'), 'source': source_revision(),
            'disk_available_bytes': shutil.disk_usage(target).free,
            'preparation_seconds': preparation_seconds, 'expected_model_families': families,
        })
        rates = {}
        evaluation = {}
        fingerprints = set()
        for cfg in presets:
            family = cfg['model']['name']
            pilot = _pilot(cfg, 200, target, root)
            if not pilot['stable']:
                pilot = _pilot(cfg, 500, target, root)
            if not pilot['stable']:
                raise RuntimeError(f'{family} rate spread remains above 10%; budget was not sealed')
            rates[family] = pilot['slow_updates_per_second']
            fingerprints.add(pilot['cache_fingerprint'])
            evaluation[family] = _eval_pilot(pilot, target, root, image_count)
        if len(fingerprints) != 1:
            raise ValueError('Benchmark models must use the same verified cache')
        measured = datetime.now(timezone.utc)
        hours = (deadline - measured).total_seconds() / 3600
        if hours <= 0:
            raise ValueError('Deadline passed while benchmarking')
        receipt = {'schema_version': 1, 'kind': kind, 'deadline_utc': deadline.astimezone(timezone.utc).isoformat(),
                   'measured_at_utc': measured.isoformat(), 'available_hours': hours,
                   'reserve_fraction': 0.2, 'overhead_hours': preparation_seconds / 3600,
                   'final_fraction': 0.75, 'updates_per_second': rates,
                   'evaluation_seconds_per_image': {family: row['seconds_per_image'] for family, row in evaluation.items()},
                   'fid_seconds_per_set': max(row['fid_wall_seconds'] for row in evaluation.values()),
                   'environment_sha256': canonical_digest(gpu), 'cache_fingerprint': fingerprints.pop()}
        _write_json(target / 'benchmark.json', receipt)
    return target / 'benchmark.json'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, action='append',
                        help='Development preset, repeat once per family. Defaults to all three.')
    parser.add_argument('--out', type=Path, required=True, help='New evidence directory under artifacts/dev')
    parser.add_argument('--deadline', type=datetime.fromisoformat, required=True, help='ISO 8601 timestamp')
    parser.add_argument('--preparation-seconds', type=float, required=True, help='Measured input preparation overhead')
    parser.add_argument('--image-count', type=int, default=16)
    parser.add_argument('--kind', choices=('dev_benchmark', 'smoke'), default='dev_benchmark')
    args = parser.parse_args(argv)
    if not 2 <= args.image_count < 2000:
        parser.error('Benchmark clean-FID requires 2–1999 development images')
    configs = args.config or [ROOT / 'configs' / f'dev_{family}.yaml' for family in MODELS]
    print(benchmark(configs, args.out, args.deadline, args.preparation_seconds, args.image_count, args.kind))


if __name__ == '__main__':
    main()
