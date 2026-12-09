"""Evaluate final or development PNG sets with their bound FID reference."""

try:
    from . import _bootstrap
except ImportError:
    import _bootstrap

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time

import numpy as np
import torch
from src.config import CAPS
from src.evaluation import (
    DEV_FID_STATUS,
    FINAL_FID_STATUS,
    final_reference_record_sha256,
    image_set_manifest_path,
    validate_final_reference,
    validate_image_set,
)
from src.runtime import environment, get_device, sha256


_FINAL_COUNT = 10_000
_FEATURE_DIM = 2048


def _is_digest(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _validated_images(folder, purpose, expected_digest=None):
    manifest_path = image_set_manifest_path(folder)
    if not manifest_path.is_file():
        raise ValueError(f'{purpose} requires a complete generation manifest at {manifest_path}')
    digest = sha256(manifest_path)
    if expected_digest is not None and digest != expected_digest:
        raise ValueError('Generation manifest changed during evaluation')
    files, manifest = validate_image_set(folder, _FINAL_COUNT if purpose == 'fid' else None)
    if sha256(manifest_path) != digest:
        raise ValueError('Generation manifest changed while the images were validated')
    if (not manifest or manifest.get('complete') is not True or manifest.get('purpose') != purpose
            or manifest.get('model') not in tuple(CAPS) or not _is_digest(manifest.get('checkpoint_sha256'))):
        raise ValueError(f'Invalid {purpose} generation manifest')
    if purpose == 'fid' and manifest.get('train_count') != 60_000:
        raise ValueError('Final FID requires images from a checkpoint trained on all 60,000 training IDs')
    return files, manifest, digest


def _validate_dev_reference(path, manifest, stats_digest):
    reference = json.loads(path.read_text(encoding='utf-8'))
    cache_digest = manifest.get('cache_fingerprint')
    if (not isinstance(reference, dict) or reference.get('kind') != 'internal_validation_only'
            or reference.get('not_course_reference') is not True
            or not _is_digest(cache_digest) or reference.get('cache_fingerprint') != cache_digest
            or reference.get('reference_stats_sha256') != stats_digest):
        raise ValueError('Development reference does not match the generation cache and supplied statistics')


def _is_finite_array(array, shape):
    return array.shape == shape and array.dtype.kind in 'iuf' and np.isfinite(array).all()


def _local_result(files, stats, device, workers, batch_size):
    with stats.open('rb') as stream:
        reference = np.load(stream, allow_pickle=False)
        if not isinstance(reference, np.lib.npyio.NpzFile):
            raise ValueError('Local clean-fid requires a .npz with mu and sigma')
        with reference:
            if not {'mu', 'sigma'}.issubset(reference.files):
                raise ValueError('Local clean-fid requires a .npz with mu and sigma')
            mu_ref, sigma_ref = reference['mu'], reference['sigma']
    if (not _is_finite_array(mu_ref, (_FEATURE_DIM,))
            or not _is_finite_array(sigma_ref, (_FEATURE_DIM, _FEATURE_DIM))):
        raise ValueError('Reference statistics must contain finite 2048-d Inception mean and covariance')

    from cleanfid import fid

    device = get_device(device)
    (mu, sigma), feature_seconds = _clean_fid_statistics(files, device, workers, batch_size)
    started = time.monotonic()
    score = float(fid.frechet_distance(mu_ref, sigma_ref, mu, sigma))
    if not math.isfinite(score):
        raise ValueError('Local FID must be finite')
    return {
        'status': DEV_FID_STATUS,
        'fid': score,
        'mode': 'clean',
        'feature_network': 'standard_inception_v3',
        'evaluator_settings': {'device': str(device), 'workers': workers, 'batch_size': batch_size},
        'feature_seconds': feature_seconds,
        'distance_seconds': time.monotonic() - started,
        'environment': environment(device),
    }


def _clean_fid_statistics(files, device, workers, batch_size):
    if len(files) < 2:
        raise ValueError('FID requires at least two images to estimate covariance')
    if batch_size <= 0 or workers < 0:
        raise ValueError('FID requires a positive batch size and nonnegative worker count')
    from cleanfid import fid, features

    feature_model = features.build_feature_extractor('clean', device=device, use_dataparallel=False)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    started = time.monotonic()
    activations = np.asarray(fid.get_files_features(
        [str(file) for file in files], model=feature_model, num_workers=workers,
        batch_size=batch_size, device=device, mode='clean',
    ))
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    feature_seconds = time.monotonic() - started
    if not _is_finite_array(activations, (len(files), _FEATURE_DIM)):
        raise ValueError('FID features must be finite 2048-d vectors with one row per image')
    mu = activations.mean(axis=0, dtype=np.float64)
    sigma = np.cov(activations, rowvar=False)
    if not np.isfinite(mu).all() or not np.isfinite(sigma).all():
        raise ValueError('FID feature statistics must be finite')
    return (mu, sigma), feature_seconds


def _save_receipt(result, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f'.{output.name}.', dir=output.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        # Publish a complete receipt without replacing a competing evaluation's result.
        os.link(temporary, output)
    finally:
        Path(temporary).unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generated', type=Path, required=True)
    parser.add_argument('--stats', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--dev', action='store_true', help='Evaluate the internal validation reference')
    parser.add_argument('--final-reference', type=Path, help='Manifest of the fixed FFHQ test reference')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    final = args.final_reference is not None
    if args.final_reference and args.dev:
        parser.error('--final-reference cannot be combined with --dev')

    purpose = 'dev' if args.dev else 'fid'
    generated = args.generated.resolve()
    stats = args.stats.resolve(strict=True)
    files, manifest, manifest_digest = _validated_images(generated, purpose)
    model = manifest['model']
    metrics = Path('artifacts/dev/metrics' if args.dev else 'submissions/metrics')
    if final:
        filename = f'{model}_fid.json'
    else:
        filename = f'{generated.name}_{"dev_" if args.dev else ""}local_clean_fid.json'
    output = args.out if args.out is not None else metrics / filename
    if not final and output.name in {f'{name}_fid.json' for name in CAPS}:
        raise ValueError('Final FID receipt names require --final-reference')
    if output.resolve().is_relative_to(generated):
        raise ValueError('FID receipts must be outside the generated image directory')
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'FID receipt already exists: {output}')

    stats_digest = sha256(stats)
    inputs = {stats: stats_digest}
    binding = {
        'purpose': purpose,
        'model': model,
        'generated_count': len(files),
        'generated_path': str(generated),
        'reference_stats_sha256': stats_digest,
        'reference_stats_path': str(stats),
        'generation_manifest_sha256': manifest_digest,
        'generation_manifest_path': str(image_set_manifest_path(generated)),
        'checkpoint_sha256': manifest['checkpoint_sha256'],
    }
    if args.final_reference:
        reference_path = args.final_reference.resolve(strict=True)
        contents = reference_path.read_bytes()
        reference = json.loads(contents)
        validate_final_reference(reference, stats_digest)
        inputs[reference_path] = hashlib.sha256(contents).hexdigest()
        script = Path(__file__).resolve()
        inputs[script] = sha256(script)
        binding.update(
            reference_record_sha256=final_reference_record_sha256(reference), reference=reference,
            evaluator_path=str(script), evaluator_sha256=inputs[script],
        )
    if args.dev:
        reference = stats.with_name('validation_reference.json')
        inputs[reference] = sha256(reference)
        _validate_dev_reference(reference, manifest, stats_digest)
        binding.update(cache_fingerprint=manifest['cache_fingerprint'],
                       dev_reference_path=str(reference), dev_reference_sha256=inputs[reference])
    result = _local_result(files, stats, args.device, args.workers, args.batch_size)
    if args.final_reference:
        if result['environment']['versions']['clean-fid'] != reference.get('clean_fid_version'):
            raise ValueError('Final reference and generated images require the same clean-fid version')
        result['status'] = FINAL_FID_STATUS

    for path, digest in inputs.items():
        if sha256(path) != digest:
            raise ValueError(f'Evaluation input changed during evaluation: {path}')
    _validated_images(generated, purpose, expected_digest=manifest_digest)
    _save_receipt({**binding, **result}, output)
    print(f'{result["status"]} FID {result["fid"]}\nSaved {output}')


if __name__ == '__main__':
    main()
