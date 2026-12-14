"""Plan and run reproducible TriFace development experiments."""
try:
    from . import _bootstrap
except ImportError:
    import _bootstrap

import argparse
import json
from pathlib import Path

from src.experiments import load_suite, make_plan, path_guard, seal_plan


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    planner = commands.add_parser('plan', help='Resolve and seal a development suite')
    planner.add_argument('--suite', type=Path, required=True)
    planner.add_argument('--budget', type=Path, help='Measured benchmark budget receipt')
    actions = {
        'status': 'Read an experiment plan and attempt state',
        'run': 'Execute ready trials sequentially on the visible GPU',
        'resume': 'Resume an interrupted training attempt from its verified last.pt',
        'retry': 'Retry a failed stage without overwriting prior artifacts',
        'reconcile': 'Check interrupted attempts against their processes and artifacts',
    }
    for name, help_text in actions.items():
        command = commands.add_parser(name, help=help_text)
        command.add_argument('--plan', type=Path, required=True)
        if name in ('status', 'run'):
            command.add_argument('--trial', default='all')
        else:
            command.add_argument('--trial', required=True)
        if name == 'run':
            command.add_argument('--dry-run', action='store_true', help='Verify the plan without dispatching a job')
    queue = commands.add_parser('queue', help='Advance plans one trial at a time on the first free pooled GPU')
    queue.add_argument('--plan', type=Path, nargs='+', required=True)
    queue.add_argument('--settle', type=float, default=60, help='Seconds without compute processes before use')
    compare = commands.add_parser('compare', help='Compare verified dev results and keep failed trial rows')
    compare.add_argument('--plan', type=Path, required=True)
    compare.add_argument('--out', type=Path, help='New report directory under artifacts/dev')
    args = parser.parse_args(argv)

    if args.command == 'plan':
        plan = make_plan(load_suite(args.suite), bindings={
            'root': ROOT, 'suite_path': args.suite, 'budget_path': args.budget,
        })
        if plan['status'] != 'READY':
            print(json.dumps({'status': plan['status'], 'blocked_reasons': plan['blocked_reasons']}, indent=2))
            return 2
        print(seal_plan(plan, root=ROOT))
    elif args.command == 'queue':
        from src.experiment_queue import run_queue

        return 1 if run_queue(args.plan, root=ROOT, settle=args.settle) else 0
    elif args.command == 'compare':
        from src.experiment_analysis import collect_results, export_report

        plan_path = args.plan.relative_to(ROOT) if args.plan.is_absolute() else args.plan
        out = path_guard(ROOT, args.out or plan_path.parent / 'comparison', within='artifacts/dev')
        print(export_report(collect_results(plan_path, ROOT), out).relative_to(ROOT))
    else:
        from src import experiment_runner as runner

        execute = {
            'status': runner.get_state,
            'run': runner.execute_plan,
            'resume': runner.resume_attempt,
            'retry': runner.retry_attempt,
            'reconcile': runner.reconcile_attempt,
        }[args.command]
        options = {'dry_run': args.dry_run} if args.command == 'run' else {}
        try:
            result = execute(args.plan, args.trial, root=ROOT, **options)
        except (OSError, RuntimeError, ValueError) as error:
            parser.exit(2, f'experiment {args.command}: {error}\n')
        print(json.dumps(result, indent=2, ensure_ascii=False))
        if args.command == 'run' and args.dry_run and result['plan_status'] == 'BLOCKED':
            return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
