import json
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from scripts import build_submission, evaluate_fid, make_fid_reference
from src.evaluation import DEV_FID_STATUS, FINAL_REFERENCE, image_set_manifest_path
from src.runtime import sha256


def _generated(tmp_path, purpose, count):
    folder = tmp_path / 'images with spaces {stats}'
    folder.mkdir()
    first = folder / '00000.png'
    Image.new('RGB', (128, 128)).save(first)
    digest = sha256(first)
    hashes = {first.name: digest}
    for index in range(1, count):
        file = folder / f'{index:05d}.png'
        file.hardlink_to(first)
        hashes[file.name] = digest
    manifest = image_set_manifest_path(folder)
    manifest.write_text(json.dumps({
        'complete': True, 'purpose': purpose, 'count': count, 'model': 'vae',
        'checkpoint_sha256': '1' * 64, 'cache_fingerprint': '2' * 64,
        'train_count': 60_000 if purpose == 'fid' else 58_000, 'image_sha256': hashes,
    }))
    return folder, manifest


@pytest.mark.parametrize(('target', 'message'), [
    ('stats', 'Evaluation input changed'),
    ('reference', 'Evaluation input changed'),
    ('manifest', 'Generation manifest changed'),
    ('image', 'Image changed after generation'),
])
def test_evaluate_fid_rejects_changed_input(tmp_path, monkeypatch, target, message):
    monkeypatch.setattr(evaluate_fid, '_FINAL_COUNT', 2)
    folder, manifest_path = _generated(tmp_path, 'fid', 2)
    stats = tmp_path / 'statistics.npz'
    stats.write_bytes(b'synthetic test statistics')
    reference = tmp_path / 'reference.json'
    reference.write_text(json.dumps({
        **FINAL_REFERENCE,
        'reference_stats_sha256': sha256(stats),
        'reference_images_sha256': 'a' * 64,
        'clean_fid_version': '0.1.35',
    }))
    targets = {
        'stats': stats,
        'reference': reference,
        'manifest': manifest_path,
        'image': folder / '00000.png',
    }

    def mutate_during_eval(*_args):
        with targets[target].open('ab') as stream:
            stream.write(b' ')
        return {
            'fid': 1.5, 'mode': 'clean', 'feature_network': 'standard_inception_v3',
            'environment': {'versions': {'clean-fid': '0.1.35'}},
        }

    monkeypatch.setattr(evaluate_fid, '_local_result', mutate_during_eval)
    output = tmp_path / 'receipt.json'
    argv = ['--generated', str(folder), '--stats', str(stats), '--final-reference', str(reference), '--out', str(output)]
    with pytest.raises(ValueError, match=message):
        evaluate_fid.main(argv)
    assert not output.exists()


def _dev_fixture(tmp_path, monkeypatch, bad_stats=False, bad_features=False, fid_value=1.5):
    monkeypatch.setattr(evaluate_fid, '_FEATURE_DIM', 2)
    folder, _ = _generated(tmp_path, 'dev', 2)
    stats = tmp_path / 'validation_clean_fid.npz'
    np.savez(stats, mu=np.array([np.nan if bad_stats else 0., 0.]), sigma=np.eye(2))
    reference = tmp_path / 'validation_reference.json'
    reference.write_text(json.dumps({
        'kind': 'internal_validation_only', 'not_course_reference': True,
        'cache_fingerprint': '2' * 64, 'reference_stats_sha256': sha256(stats),
    }))
    monkeypatch.setitem(sys.modules, 'cleanfid', SimpleNamespace(
        features=SimpleNamespace(build_feature_extractor=lambda *args, **kwargs: object()),
        fid=SimpleNamespace(
            get_files_features=lambda *args, **kwargs: np.array([[np.inf if bad_features else 0., 1.], [1., 0.]]),
            frechet_distance=lambda *args: fid_value,
        ),
    ))
    return ['--generated', str(folder), '--stats', str(stats), '--dev', '--device', 'cpu'], reference


def test_local_dev_writes_distinct_bound_receipt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    argv, reference = _dev_fixture(tmp_path, monkeypatch)
    evaluate_fid.main(argv)
    output = tmp_path / 'artifacts/dev/metrics/images with spaces {stats}_dev_local_clean_fid.json'
    record = json.loads(output.read_text())
    assert record['status'] == DEV_FID_STATUS and record['purpose'] == 'dev'
    assert record['fid'] == 1.5 and record['cache_fingerprint'] == '2' * 64
    assert record['dev_reference_sha256'] == sha256(reference)
    official = tmp_path / 'vae_fid.json'
    official.write_text('existing evidence')
    with pytest.raises(ValueError, match='require --final-reference'):
        evaluate_fid.main(argv + ['--out', str(official)])
    assert official.read_text() == 'existing evidence'


@pytest.mark.parametrize('key', ['cache_fingerprint', 'reference_stats_sha256'])
def test_local_dev_rejects_unbound_reference(tmp_path, monkeypatch, key):
    argv, reference = _dev_fixture(tmp_path, monkeypatch)
    record = json.loads(reference.read_text())
    record[key] = '0' * 64
    reference.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='does not match the generation cache'):
        evaluate_fid.main(argv)


@pytest.mark.parametrize(('settings', 'message'), [
    ({'bad_stats': True}, 'Reference statistics must contain finite'),
    ({'bad_features': True}, 'FID features must be finite'),
    ({'fid_value': np.inf}, 'Local FID must be finite'),
])
def test_local_clean_fid_rejects_nonfinite_inputs_and_output(tmp_path, monkeypatch, settings, message):
    argv, _ = _dev_fixture(tmp_path, monkeypatch, **settings)
    with pytest.raises(ValueError, match=message):
        evaluate_fid.main(argv)


def test_make_fid_reference_uses_test_ids_and_binds_written_statistics(tmp_path, monkeypatch):
    root = tmp_path / 'ffhq'
    root.mkdir()
    files = {i: root / f'{i:05}.png' for i in (59999, 60000, 60001)}
    for path in files.values():
        Image.new('RGB', (128, 128)).save(path)
    monkeypatch.setattr(make_fid_reference, 'discover_ffhq', lambda root: files)
    monkeypatch.setattr(make_fid_reference, 'FINAL_REFERENCE', {
        **FINAL_REFERENCE, 'last_id': 60001, 'count': 2,
    })

    def compute(paths, *_):
        assert paths == [files[60000], files[60001]]
        return (np.zeros(2), np.eye(2)), 1.0

    monkeypatch.setattr(make_fid_reference, '_clean_fid_statistics', compute)
    output = tmp_path / 'reference'
    argv = ['--ffhq-root', str(root), '--out', str(output), '--device', 'cpu']
    make_fid_reference.main(argv)
    record = json.loads((output / 'reference.json').read_text())
    assert record['first_id'] == 60000 and record['last_id'] == 60001 and record['count'] == 2
    assert record['reference_stats_sha256'] == sha256(output / 'statistics.npz')
    with pytest.raises(FileExistsError):
        make_fid_reference.main(argv)


def test_final_clean_fid_receipt_binds_the_test_reference_and_packages(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evaluate_fid, '_FINAL_COUNT', 2)
    folder, manifest_path = _generated(tmp_path, 'fid', 2)
    stats = tmp_path / 'statistics.npz'
    stats.write_bytes(b'synthetic test statistics')
    reference = tmp_path / 'reference.json'
    record = {
        **FINAL_REFERENCE,
        'reference_stats_sha256': sha256(stats),
        'reference_images_sha256': 'a' * 64,
        'clean_fid_version': '0.1.35',
    }
    base = ['--generated', str(folder), '--stats', str(stats), '--final-reference', str(reference)]
    monkeypatch.setattr(evaluate_fid, '_local_result', lambda *args: {
        'fid': 1.5, 'mode': 'clean', 'feature_network': 'standard_inception_v3',
        'environment': {'versions': {'clean-fid': '0.1.35'}},
    })
    reference.write_text(json.dumps({**record, 'first_id': 0}))
    with pytest.raises(ValueError, match='test IDs'):
        evaluate_fid.main(base)

    reference.write_text(json.dumps(record))
    evaluate_fid.main(base)
    output = tmp_path / 'submissions/metrics/vae_fid.json'
    receipt = json.loads(output.read_text())
    assert receipt['status'] == 'final_clean_fid_completed'
    assert receipt['generated_count'] == 2 and receipt['reference'] == record
    assert receipt['generation_manifest_sha256'] == sha256(manifest_path)

    # Packaging keeps the production 10k requirement even with a two-image CLI fixture.
    manifest = json.loads(manifest_path.read_text())
    with pytest.raises(ValueError, match='invalid final FID receipt'):
        build_submission._validate_fid_receipt(output, 'vae', manifest, sha256(manifest_path))
    receipt['generated_count'] = 10_000
    output.write_text(json.dumps(receipt))
    assert build_submission._validate_fid_receipt(output, 'vae', manifest, sha256(manifest_path))[0] == receipt
    receipt['reference']['reference_images_sha256'] = 'b' * 64
    output.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='invalid clean-fid receipt'):
        build_submission._validate_fid_receipt(output, 'vae', manifest, sha256(manifest_path))
