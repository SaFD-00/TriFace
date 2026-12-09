"""Compute clean-fid statistics on the 10,000 FFHQ test thumbnails."""

try:
    from . import _bootstrap
except ImportError:
    import _bootstrap

import argparse
import hashlib
from pathlib import Path
import tempfile

import numpy as np

from scripts.evaluate_fid import _clean_fid_statistics
from src.data import discover_ffhq
from src.evaluation import FINAL_REFERENCE, validate_rgb8_thumbnail
from src.runtime import environment, get_device, json_save, sha256


def _images_digest(files):
    digest = hashlib.sha256(b'TriFace FFHQ test v1\n')
    for path in files:
        digest.update(path.name.encode('ascii'))
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ffhq-root', type=Path, default=Path('artifacts/inputs/ffhq/thumbnails128x128'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/inputs/ffhq_fid_reference'))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)

    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f'FID reference output already exists: {args.out}')
    image_root = args.ffhq_root.resolve(strict=True)
    output = args.out.resolve()
    if output.is_relative_to(image_root):
        raise ValueError('FID reference output must be outside the FFHQ image directory')
    index = discover_ffhq(image_root)
    files = [index[i] for i in range(FINAL_REFERENCE['first_id'], FINAL_REFERENCE['last_id'] + 1)]
    original_digest = _images_digest(files)
    for path in files:
        validate_rgb8_thumbnail(path)

    device = get_device(args.device)
    (mu, sigma), feature_seconds = _clean_fid_statistics(files, device, args.workers, args.batch_size)
    if _images_digest(files) != original_digest:
        raise ValueError('FFHQ test images changed during reference extraction')

    runtime = environment(device)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.fid-reference-', dir=output.parent) as temp:
        staged = Path(temp) / 'reference'
        staged.mkdir()
        stats = staged / 'statistics.npz'
        np.savez(stats, mu=mu, sigma=sigma)
        json_save({
            **FINAL_REFERENCE,
            'reference_images_sha256': original_digest,
            'reference_stats_sha256': sha256(stats),
            'clean_fid_version': runtime['versions']['clean-fid'],
            'feature_seconds': feature_seconds,
            'evaluator_settings': {'device': str(device), 'workers': args.workers, 'batch_size': args.batch_size},
            'environment': runtime,
        }, staged / 'reference.json')
        staged.rename(output)
    print(f'Saved FFHQ test reference to {output}')


if __name__ == '__main__':
    main()
