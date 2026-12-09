from pathlib import Path
import hashlib
import json
import re
from PIL import Image
from .runtime import sha256

PNG_SIGNATURE=b'\x89PNG\r\n\x1a\n'
FINAL_REFERENCE = {
    'kind': 'ffhq_thumbnails128x128_test',
    'first_id': 60_000,
    'last_id': 69_999,
    'count': 10_000,
    'mode': 'clean',
    'feature_network': 'standard_inception_v3',
}
FINAL_FID_STATUS = 'final_clean_fid_completed'
DEV_FID_STATUS = 'dev_clean_fid_completed'
DEV_FID_STATUSES = (DEV_FID_STATUS, 'local_clean_fid_crosscheck_not_course_script')

def image_set_manifest_path(folder):
    """Return the sidecar path without treating dots in the folder as suffixes."""
    folder=Path(folder)
    return folder.with_name(f'{folder.name}.manifest.json')

def _require_rgb8_png_header(path):
    with Path(path).open('rb') as f:header=f.read(29)
    if (len(header)!=29 or header[:8]!=PNG_SIGNATURE or header[8:12]!=b'\x00\x00\x00\r'
            or header[12:16]!=b'IHDR' or header[24]!=8 or header[25]!=2):
        raise ValueError(f'Image must be an 8-bit RGB PNG: {path}')

def validate_rgb8_thumbnail(path):
    _require_rgb8_png_header(path)
    with Image.open(path) as image:
        if image.size != (128, 128) or image.mode != 'RGB' or image.format != 'PNG':
            raise ValueError(f'Invalid 128x128 RGB PNG: {path}')
        image.load()

def validate_final_reference(record, stats_digest):
    if (not isinstance(record, dict)
            or any(type(record.get(key)) is not type(value) or record[key] != value
                   for key, value in FINAL_REFERENCE.items())
            or record.get('reference_stats_sha256') != stats_digest
            or not isinstance(record.get('reference_images_sha256'), str)
            or re.fullmatch('[0-9a-f]{64}', record['reference_images_sha256']) is None
            or not isinstance(record.get('clean_fid_version'), str)
            or record['clean_fid_version'] in ('', 'not installed')):
        raise ValueError('Final FID requires statistics bound to the exact FFHQ test IDs 60000..69999')

def final_reference_record_sha256(record):
    canonical = json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()

def validate_image_set(folder,expected=None,verify_hashes=True):
    folder=Path(folder);entries=list(folder.iterdir()) if folder.is_dir() else []
    unexpected=[p for p in entries if p.name!='.gitkeep' and (p.is_dir() or p.suffix!='.png')]
    if unexpected:raise ValueError(f'{folder}: unexpected image-set entries: {unexpected[:5]}')
    files=sorted(folder.glob('*.png'))
    if expected is not None and len(files)!=expected:raise ValueError(f'{folder}: expected {expected}, found {len(files)} PNGs')
    if not files:raise ValueError('No PNG images')
    manifest_path=image_set_manifest_path(folder)
    if manifest_path.is_symlink():raise ValueError('Image set manifest must be a regular file')
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if manifest is not None:
        if not isinstance(manifest,dict) or manifest.get('complete') is not True:
            raise ValueError('Generation incomplete')
        if type(manifest.get('count')) is not int or manifest['count']!=len(files):
            raise ValueError('Manifest count mismatch')
        hashes=manifest.get('image_sha256')
        if not isinstance(hashes,dict) or set(hashes)!={p.name for p in files}:raise ValueError('Image set changed')
    for f in files:
        if f.is_symlink():raise ValueError(f'Image set files must be regular files: {f}')
        validate_rgb8_thumbnail(f)
        if verify_hashes and manifest is not None and sha256(f)!=manifest['image_sha256'][f.name]:
            raise ValueError(f'Image changed after generation: {f}')
    return files,manifest
