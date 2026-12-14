"""Advance sealed development trials one at a time on whichever pooled GPU is free."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import experiment_runner as runner

MAX_FAILURES = 3


def log(event, **details):
    print(json.dumps({'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'event': event, **details}),
          flush=True)


def wait_for_gpu(uuids, *, settle=60, poll=10, preferred=None):
    """Return the first UUID without compute processes for `settle` consecutive seconds.

    `preferred` names the GPU this queue just released. It is reused at once while still idle.
    """
    free_since = {}
    waiting = False
    while True:
        try:
            busy = runner.busy_gpus()
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            log('gpu_query_failed', error=str(error))
            busy = dict.fromkeys(uuids)
        now = time.monotonic()
        if preferred in uuids and preferred not in busy:
            return preferred
        preferred = None
        for uuid in uuids:
            if uuid in busy:
                free_since.pop(uuid, None)
            elif now - free_since.setdefault(uuid, now) >= settle:
                return uuid
        if not waiting:
            log('waiting_for_gpu', busy={uuid: busy[uuid] for uuid in uuids if uuid in busy})
            waiting = True
        time.sleep(poll)


def next_action(run, trial, state):
    """Map a recorded trial state to the CLI action that advances it, or None when finished."""
    if state['active'] is not None or state['status'] in runner._ACTIVE.values():
        active = state['active'] or {}
        if runner._alive(active.get('driver')) or runner._alive(active.get('child')):
            return 'wait'
        return 'reconcile'
    if state['status'] == 'COMPLETED':
        return None
    if state['status'] not in runner._FAILED:
        return 'run'
    training = state['training']
    if state['failure']['stage'] != 'train' or not training or training['checkpoint'] is not None:
        return 'retry'
    checkpoints, _ = runner._training_paths(run, {**trial['config'], 'run_name': training['run_name']})
    if (checkpoints / 'final.pt').exists():
        return 'stop'  # A finished model failed verification. Retraining would hide the cause.
    return 'resume' if (checkpoints / 'last.pt').exists() else 'retry'


def run_queue(plan_paths, *, root, settle=60, poll=10):
    """Run every trial in order. Return the trials that still need attention."""
    root = Path(root).resolve()
    unfinished = []
    last_gpu = None
    for plan_path in plan_paths:
        run = runner._open_run(plan_path, root)
        uuids = [gpu['uuid'] for gpu in run.plan['bindings']['environment']['gpu_pool']]
        for trial in run.plan['trials']:
            job = {'plan': str(run.path), 'trial': trial['id']}
            failures = 0
            while True:
                state = runner.get_state(run.path, trial['id'], root=root)
                action = next_action(run, trial, state)
                if action is None:
                    log('completed', **job)
                    break
                if action == 'stop' or failures >= MAX_FAILURES:
                    log('needs_attention', **job, failure=state['failure'])
                    unfinished.append(job)
                    break
                if action == 'wait':
                    time.sleep(poll)
                    continue
                uuid = uuids[0] if action == 'reconcile' else wait_for_gpu(
                    uuids, settle=settle, poll=poll, preferred=last_gpu)
                log('dispatch', **job, action=action, gpu=uuid)
                command = [sys.executable, str(root / 'scripts/experiment.py'), action,
                           '--plan', str(run.path), '--trial', trial['id']]
                result = subprocess.run(command, cwd=root, stdout=subprocess.DEVNULL,
                                        env={**os.environ, 'CUDA_VISIBLE_DEVICES': uuid})
                updated = runner.get_state(run.path, trial['id'], root=root)
                failure = updated['failure'] or {}
                # An unchanged state means the command was rejected before reaching the trial.
                lost_gpu = updated != state and failure.get('gpu_busy', False)
                last_gpu = None if lost_gpu or action == 'reconcile' else uuid
                if result.returncode:
                    log('stage_failed', **job, action=action, returncode=result.returncode, failure=failure)
                    if not lost_gpu:
                        failures += 1
                        time.sleep(poll)
    return unfinished
