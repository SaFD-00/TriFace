"""Deterministic timing and comparison oracles; GPU measurements use the benchmark CLI."""
import csv
import json
from types import SimpleNamespace

import pytest

from src import experiment_analysis as analysis


def test_timing_counts_successes_and_synchronizes_window_boundaries(monkeypatch):
    ticks = iter((10.0, 11.0, 13.0))
    sync = []
    device = SimpleNamespace(type='cuda')
    monkeypatch.setattr(analysis.time, 'monotonic', ticks.__next__)
    monkeypatch.setattr(analysis.torch.cuda, 'synchronize', sync.append)
    monkeypatch.setattr(analysis.torch.cuda, 'max_memory_allocated', lambda device: 1024)
    monkeypatch.setattr(analysis.torch.cuda, 'max_memory_reserved', lambda device: 2048)
    timer = analysis.UpdateTiming(warmup=2, window=2)
    for step, skipped in enumerate((0, 1, 1, 3, 3, 4), start=1):
        timer.update(step, skipped, device)
    report = timer.report()
    assert sync == [device] * 3
    assert report['warmup_updates'] == 2
    assert report['measured_updates'] == 4
    assert report['skipped_fp16_updates'] == 4
    assert [row['skipped_fp16_updates'] for row in report['windows']] == [2, 1]
    assert report['median_updates_per_second'] == pytest.approx(1.5)
    assert report['slow_updates_per_second'] == pytest.approx(1)
    assert report['peak_allocated_bytes'] == 1024
    assert report['peak_reserved_bytes'] == 2048
    assert report['stable'] is False


def test_require_positive_finite_timing(monkeypatch):
    ticks = iter((10.0, 10.0))
    monkeypatch.setattr(analysis.time, 'monotonic', ticks.__next__)
    timer = analysis.UpdateTiming(warmup=1, window=1)
    device = SimpleNamespace(type='cpu')
    timer.update(1, 0, device)
    with pytest.raises(RuntimeError, match='interval'):
        timer.update(2, 0, device)


def test_paired_means_and_pareto_only_compare_verified_complete_rows(tmp_path):
    def row(trial, score, seconds, seed=5, status='COMPLETED', group='matched'):
        return {'trial': trial, 'status': status, 'fid': score, 'seconds_per_image': seconds,
                'seed': seed, 'evaluation_seeds': (5, 6), 'group': group,
                'group_description': 'Flow at 50 NFE', 'count': 2000, 'nfe': 50}

    rows = [
        row('A', 10.0, 1.0), row('A', 12.0, 1.0, seed=6),
        row('B', 14.0, 0.5), row('B', 8.0, 0.5, seed=6),
        row('C', 15.0, 2.0), row('C', 17.0, 2.0, seed=6),
        row('D', 0.0, 0.0, status='FAILED', group=None),
        row('E', 1.0, 0.2, group='other'),
    ]
    groups = analysis.comparison_groups(rows)
    assert set(groups) == {'matched', 'other'}
    assert not analysis.paired_means(groups['other'])
    means = analysis.paired_means(groups['matched'])
    assert [item['fid_mean'] for item in means] == [11.0, 11.0, 16.0]
    front = analysis.pareto([{**item, 'fid': item['fid_mean'], 'status': 'COMPLETED'} for item in means])
    assert [item['trial'] for item in front] == ['B']
    report = analysis.export_report(rows, tmp_path / 'comparison')
    assert 'D (FAILED)' in (report / 'comparison.md').read_text()
    assert 'Pareto trials: B' in (report / 'comparison.md').read_text()
    assert 'training_hours' in (report / 'results.csv').read_text()
    with pytest.raises(FileExistsError):
        analysis.export_report(rows, report)


def test_collect_groups_by_exact_reference_and_keeps_failed_or_tampered_rows(monkeypatch):
    from src import experiment_runner, experiments

    cfg = {'model': {'name': 'flow'}, 'training': {'micro_batch': 2, 'accumulation': 4}, 'seed': 9}
    ids = ('A', 'B', 'C', 'D')
    trials = [{'id': trial, 'config': cfg, 'evals': [{'seed': 17}]} for trial in ids]
    plan = {'suite_id': 'test', 'tag': 'quality', 'suite': {}, 'strategy': 'explicit', 'trials': trials}
    monkeypatch.setattr(experiments, 'load_plan', lambda *args, **kwargs: plan)
    states = {key: {'status': 'COMPLETED'} for key in ids}
    states['D'] = {'status': 'FAILED', 'failure': {'reason': 'interrupted'}}
    monkeypatch.setattr(experiment_runner, 'get_state', lambda *args, **kwargs: states)
    base = {'model': 'flow', 'effective_sampling': {'sampler': 'heun', 'steps': 25},
            'cache_fingerprint': 'a' * 64, 'reference_sha256': 'b' * 64, 'reference_sidecar_sha256': 'c' * 64,
            'checkpoint_sha256': 'd' * 64, 'count': 2000, 'precision_used': 'torch.bfloat16',
            'actual_nfe': 50, 'evaluator_settings': {}, 'updates': 20_000, 'fid': 15.,
            'generation_seconds': 200., 'training_seconds': 3600., 'parameters': 50,
            'peak_gpu_bytes': 1, 'seed': 17}

    def verify(path, trial, **kwargs):
        if trial == 'C':
            raise ValueError('Checkpoint digest changed')
        return [{**base, 'reference_sha256': str(trial).lower() * 64}]

    monkeypatch.setattr(experiment_runner, 'verify_artifact', verify)
    rows = analysis.collect_results('plan.json', '.')
    assert len(analysis.comparison_groups(rows)) == 2
    assert rows[0]['seconds_per_image'] == 0.1 and rows[0]['training_hours'] == 1
    assert [row['status'] for row in rows] == ['COMPLETED', 'COMPLETED', 'UNVERIFIED', 'FAILED']
    assert rows[2]['error'] == 'Checkpoint digest changed'
    assert rows[3]['error'] == 'interrupted'

    trial = trials[0]
    updated = analysis._result_row(plan, trial, base)
    plan['suite'] = {'comparison': 'wall_clock', 'target_training_seconds': 3600.}
    timed = analysis._result_row(plan, trial, base)
    assert updated['group'] != timed['group']
    assert analysis._result_row(plan, trial, {**base, 'training_seconds': 7200.})['status'] == 'UNMATCHED_TIME'


def test_spacing_is_reported_without_splitting_the_equal_nfe_group(tmp_path):
    cfg = {'training': {'micro_batch': 2, 'accumulation': 4}, 'seed': 9}
    plan = {'suite_id': 'grid', 'tag': 'quality', 'suite': {}, 'strategy': 'sampler_only'}
    result = {'model': 'flow', 'cache_fingerprint': 'a' * 64, 'reference_sha256': 'b' * 64,
              'reference_sidecar_sha256': 'c' * 64, 'checkpoint_sha256': 'd' * 64, 'count': 2000,
              'precision_used': 'torch.bfloat16', 'actual_nfe': 50, 'evaluator_settings': {}, 'updates': 20_000,
              'fid': 15., 'generation_seconds': 200., 'training_seconds': 3600., 'parameters': 50,
              'peak_gpu_bytes': 1, 'seed': 17}
    names = ['quadratic_noise', 'power_heun_150', 'power_heun_250']
    rows = [analysis._result_row(plan, {'id': name, 'config': cfg, 'evals': [{'seed': 17}]},
                                 {**result, 'effective_sampling': {'sampler': 'heun', 'steps': 25, 'spacing': name}})
            for name in names]
    assert len(analysis.comparison_groups(rows)) == 1
    report = analysis.export_report(rows, tmp_path / 'comparison')
    with (report / 'results.csv').open(newline='', encoding='utf-8') as stream:
        assert [row['spacing'] for row in csv.DictReader(stream)] == names
    assert [json.loads(line)['spacing'] for line in (report / 'results.jsonl').read_text().splitlines()] == names
    table = [[cell.strip() for cell in line.strip('|').split('|')]
             for line in (report / 'comparison.md').read_text().splitlines() if line.startswith('|')]
    column = table[0].index('Spacing')
    assert [row[column] for row in table[2:]] == names
