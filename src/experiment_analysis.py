"""Measured training windows and reproducible development comparisons."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median, mean
import time

import torch


class UpdateTiming:
    """Time complete windows by successful optimizer updates."""
    def __init__(self, warmup=50, window=50):
        if type(warmup) is not int or warmup < 1 or type(window) is not int or window < 1:
            raise ValueError('Timing warmup and window must be positive integers')
        self.warmup = warmup
        self.window = window
        self.windows = []
        self.previous_time = None
        self.previous_skips = 0
        self.cache_seconds = 0.0
        self.checkpoint_seconds = 0.0
        self.checkpoint_bytes = 0
        self.peak_allocated_bytes = None
        self.peak_reserved_bytes = None

    def update(self, step, skipped, device):
        if step < self.warmup or (step - self.warmup) % self.window:
            return
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            self.peak_allocated_bytes = torch.cuda.max_memory_allocated(device)
            self.peak_reserved_bytes = torch.cuda.max_memory_reserved(device)
        current = time.monotonic()
        if self.previous_time is not None:
            seconds = current - self.previous_time
            if not math.isfinite(seconds) or seconds <= 0:
                raise RuntimeError('Invalid synchronized update interval')
            self.windows.append({'end_step': step, 'updates': self.window, 'seconds': seconds,
                                 'skipped_fp16_updates': skipped - self.previous_skips,
                                 'updates_per_second': self.window / seconds})
        self.previous_time, self.previous_skips = current, skipped

    def report(self):
        if not self.windows:
            raise ValueError('No measured successful update windows')
        rates = [row['updates_per_second'] for row in self.windows]
        middle = median(rates)
        spread = (max(rates) - min(rates)) / middle
        return {'warmup_updates': self.warmup, 'measured_updates': len(rates) * self.window,
                'windows': self.windows, 'median_updates_per_second': middle,
                'slow_updates_per_second': min(rates), 'relative_rate_spread': spread,
                'stable': spread <= 0.10, 'skipped_fp16_updates': self.previous_skips,
                'peak_allocated_bytes': self.peak_allocated_bytes,
                'peak_reserved_bytes': self.peak_reserved_bytes,
                'cache_seconds': self.cache_seconds, 'checkpoint_seconds': self.checkpoint_seconds,
                'checkpoint_bytes': self.checkpoint_bytes}


def comparison_groups(rows):
    """Group complete results from compatible data, seeds and training conditions."""
    groups = defaultdict(list)
    for row in rows:
        group = row.get('group')
        if group is not None:
            groups[group].append(row)
    return dict(groups)


def _comparison_key(plan, trial, result):
    from .experiments import canonical_digest

    cfg = trial['config']
    seeds = tuple(entry['seed'] for entry in trial['evals'])
    mode = 'equal_nfe' if plan['strategy'] == 'sampler_only' else plan['suite'].get('comparison', 'updates')
    conditions = {
        'suite': plan['suite_id'], 'tag': plan['tag'], 'mode': mode, 'family': result['model'],
        'cache': result['cache_fingerprint'], 'reference': result['reference_sha256'],
        'reference_sidecar': result['reference_sidecar_sha256'],
        'count': result['count'], 'evaluation_seeds': seeds, 'training_seed': cfg['seed'],
        'effective_batch': cfg['training']['micro_batch'] * cfg['training']['accumulation'],
        'precision': result['precision_used'], 'nfe': result['actual_nfe'],
        'evaluator': result['evaluator_settings'],
    }
    if mode == 'equal_nfe':
        conditions['checkpoint'] = result['checkpoint_sha256']
    else:
        conditions.update(model=cfg['model'], sampling=result['effective_sampling'])
    if mode == 'wall_clock':
        conditions['target_seconds'] = plan['suite']['target_training_seconds']
    else:
        conditions['updates'] = result['updates']
    return mode, canonical_digest(conditions)[:16], seeds


def _result_row(plan, trial, result):
    mode, group, seeds = _comparison_key(plan, trial, result)
    score = result['fid']
    seconds, training = result['generation_seconds'], result['training_seconds']
    if (type(score) not in (int, float) or not math.isfinite(score) or score < 0
            or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0
            or type(training) not in (int, float) or not math.isfinite(training) or training <= 0):
        raise ValueError('Comparison requires finite verified FID and timing measurements')
    within_time = mode != 'wall_clock' or abs(training / plan['suite']['target_training_seconds'] - 1) <= 0.1
    return {'trial': trial['id'], 'family': result['model'],
            'status': 'COMPLETED' if within_time else 'UNMATCHED_TIME', 'comparison': mode,
            'group': group if within_time else None,
            'group_description': f"{result['model']} · {mode} · {result['actual_nfe']} NFE",
            'evaluation_seeds': seeds, 'seed': result['seed'], 'count': result['count'], 'fid': score,
            'sampler': result['effective_sampling']['sampler'],
            'spacing': result['effective_sampling'].get('spacing'), 'nfe': result['actual_nfe'],
            'seconds_per_image': seconds / result['count'], 'training_hours': training / 3600,
            'updates': result['updates'], 'parameters': result['parameters'],
            'peak_allocated_bytes': result['peak_gpu_bytes'], 'checkpoint_sha256': result['checkpoint_sha256'],
            'reference_sha256': result['reference_sha256'],
            'error': None if within_time else 'Training time differs from the paired target by more than 10%'}


def collect_results(plan_path, root):
    """Keep failed rows and derive comparable metrics only from verified results."""
    from .experiment_runner import get_state, verify_artifact
    from .experiments import load_plan

    plan = load_plan(plan_path, root=root, verify=False)
    states = get_state(plan_path, root=root)
    rows = []
    for trial in plan['trials']:
        key = trial['id']
        state = states[key]
        row = {'trial': key, 'family': trial['config']['model']['name'],
               'status': state['status'], 'error': (state.get('failure') or {}).get('reason')}
        if state['status'] != 'COMPLETED':
            rows.append(row)
            continue
        try:
            results = verify_artifact(plan_path, key, root=root)
            if len(results) != len(trial['evals']):
                raise ValueError('Incomplete evaluation seed set')
            verified_rows = [_result_row(plan, trial, result) for result in results]
        except (ValueError, KeyError, OSError, RuntimeError) as error:
            rows.append({**row, 'status': 'UNVERIFIED', 'error': str(error)})
        else:
            rows.extend(verified_rows)
    return rows


def pareto(rows):
    valid = [row for row in rows if row.get('status') == 'COMPLETED'
             and row.get('fid') is not None and row.get('seconds_per_image') is not None]

    def dominates(left, right):
        time_axis = 'seconds_per_image' if left.get('comparison') in (None, 'equal_nfe') else 'training_hours'
        keys = ('fid', time_axis)
        return (all(left[key] <= right[key] for key in keys)
                and any(left[key] < right[key] for key in keys))

    return [row for row in valid if not any(dominates(other, row) for other in valid)]


def paired_means(rows):
    trials = defaultdict(list)
    for row in rows:
        if row.get('status') == 'COMPLETED' and row.get('fid') is not None:
            trials[row['trial']].append(row)
    results = []
    for trial, members in trials.items():
        seeds = {row['seed']: row['fid'] for row in members}
        if len(seeds) != len(members) or set(seeds) != set(members[0]['evaluation_seeds']):
            continue
        results.append({'trial': trial, 'fid_by_seed': dict(sorted(seeds.items())),
                        'fid_mean': mean(seeds.values()),
                        'comparison': members[0].get('comparison'),
                        'training_hours': members[0].get('training_hours'),
                        'seconds_per_image': mean(row['seconds_per_image'] for row in members)})
    return results


def export_report(rows, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    columns = ('trial', 'family', 'status', 'comparison', 'group', 'seed', 'count', 'fid',
               'sampler', 'spacing', 'nfe', 'seconds_per_image', 'training_hours', 'updates', 'parameters',
               'peak_allocated_bytes', 'checkpoint_sha256', 'reference_sha256', 'error')
    with (out / 'results.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    with (out / 'results.jsonl').open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    lines = ['# TriFace development comparison', '',
             'FID is measured on the development reference. Like-for-like groups include fixed seeds and image counts.',
             'Pareto axes are development FID and training hours. Solver groups use generation seconds per image.', '']
    for group, members in comparison_groups(rows).items():
        description = members[0]['group_description']
        lines.extend([f'## {description} ({group})', '',
                      '| Trial | State | Seed | Count | FID | Spacing | NFE | s/image | Train h |',
                      '|---|---|---|---|---|---|---|---|---|'])
        for member in members:
            display = {key: ('—' if member.get(key) is None else member[key]) for key in columns}
            lines.append('| {trial} | {status} | {seed} | {count} | {fid} | {spacing} | {nfe} | {seconds_per_image} | {training_hours} |'.format(**display))
        lines.append('')
        summaries = paired_means(members)
        for row in summaries:
            lines.append(f"- {row['trial']} mean FID {row['fid_mean']:.5f}, paired seeds {row['fid_by_seed']}")
        mean_front = pareto([{**row, 'status': 'COMPLETED', 'fid': row['fid_mean']} for row in summaries])
        if mean_front:
            lines.append(f"- Pareto trials: {', '.join(item['trial'] for item in mean_front)}")
        lines.append('')
    open_rows = [row for row in rows if row.get('group') is None]
    if open_rows:
        lines.extend(['## Without verified comparison evidence', ''])
        for row in open_rows:
            lines.append(f"- {row['trial']} ({row['status']}): {row.get('error', '')}")
    (out / 'comparison.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out
