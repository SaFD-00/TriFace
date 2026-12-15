"""Report inputs must represent one complete, resumed training history."""
import json
import pytest
from matplotlib.backends.backend_pdf import PdfPages
from pypdf import PdfReader
from torch.utils.tensorboard import SummaryWriter

from scripts.build_report import methods, read_core_comparison, read_development, read_training_events, training_curves, write_report


def _events(log, *, wrong=False):
    log.mkdir()
    event_dir = log / 'tensorboard'
    rows = []
    for step in range(1, 5):
        rows.append({'step': step, 'epsilon_mse': step / 10})
    with SummaryWriter(str(event_dir)) as writer:
        for row in rows[:2]:
            writer.add_scalar('epsilon_mse', row['epsilon_mse'], row['step'])
        writer.add_scalar('epsilon_mse', 99, 3)  # stale event after checkpoint
    with SummaryWriter(str(event_dir), purge_step=3) as writer:
        for row in rows[2:]:
            writer.add_scalar('epsilon_mse', 9 if wrong and row['step'] == 4 else row['epsilon_mse'], row['step'])
    (log / 'train.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))


def test_tensorboard_resume_is_purged_and_cross_checked(tmp_path):
    log = tmp_path / 'log'
    _events(log)
    curve = read_training_events(log, 'diffusion', 4)['epsilon_mse']
    assert [step for step, _ in curve] == [1, 2, 3, 4]
    assert [v for _, v in curve] == pytest.approx([.1, .2, .3, .4])
    with pytest.raises(ValueError, match='incomplete'):
        read_training_events(log, 'diffusion', 5)
    with pytest.raises(ValueError, match='missing TensorBoard'):
        read_training_events(log, 'flow', 4)


def test_tensorboard_changed_value_and_truncated_jsonl_fail(tmp_path):
    log = tmp_path / 'log'
    _events(log, wrong=True)
    with pytest.raises(ValueError, match='values differ'):
        read_training_events(log, 'diffusion', 4)
    (log / 'train.jsonl').write_text('{"step":1,"epsilon_mse":0.1}\n')
    with pytest.raises(ValueError, match='incomplete'):
        read_training_events(log, 'diffusion', 4)


def test_existing_report_is_never_opened_or_replaced(tmp_path):
    output = tmp_path / 'report.pdf'
    output.write_bytes(b'preserve')
    with pytest.raises(FileExistsError):
        write_report(tmp_path, tmp_path, output, core_evidence=tmp_path / 'core.json')
    assert output.read_bytes() == b'preserve'


def test_development_diagnostic_must_match_baseline(tmp_path):
    (tmp_path / 'vae-diagnostic').mkdir()
    (tmp_path / 'samples').mkdir()
    comp = {'status': 'verified_development_only', 'reference_stats_sha256': 'ref',
            'comparison': {'vae_beta050': {'by_seed': {'314159': 3., '414159': 5.}, 'mean': 4.}}}
    diag = {'scope': 'internal_held_out_training_split_reconstruction_and_prior_diagnostics',
            'images_per_arm': 2000, 'seed': 314159, 'reference_sha256': 'ref',
            'checkpoint_sha256': 'same', 'cache_fingerprint': 'cache',
            'results': {'gaussian_prior': {'fid': 3.}}}
    baseline = {'checkpoint_sha256': 'same', 'cache_fingerprint': 'cache',
                'checkpoint_step': 20000, 'train_count': 58000}
    plan = {'parents': {'vae': {'checkpoint_sha256': 'same', 'config': {
        'model': {'z_channels': 128}, 'vae': {'beta': .5}, 'training': {'steps': 20000}}}}}
    (tmp_path / 'verified-comparison.json').write_text(json.dumps(comp))
    (tmp_path / 'plan.json').write_text(json.dumps(plan))
    path = tmp_path / 'vae-diagnostic/diagnostics.json'
    path.write_text(json.dumps(diag))
    (tmp_path / 'samples/vae_beta050-314159.manifest.json').write_text(json.dumps(baseline))
    assert read_development(tmp_path)[1]['gaussian_prior']['fid'] == 3
    diag['checkpoint_sha256'] = 'other'
    path.write_text(json.dumps(diag))
    with pytest.raises(ValueError, match='cohort'):
        read_development(tmp_path)


def test_training_figure_has_four_real_curves_and_resume_marker(tmp_path):
    curve = [(1, .9), (2, .8)]
    data = {'models': {
        'vae': {'curves': {key: curve for key in ('loss', 'reconstruction_mse', 'kl_per_input_element',
                                                    'beta', 'posterior_std_mean')},
                'config': {'vae': {'kl_warmup_steps': 2}}},
        'diffusion': {'curves': {'epsilon_mse': curve}, 'resumes': [1]},
        'flow': {'curves': {'velocity_mse': curve}},
    }}
    fig = training_curves(data)
    assert [len(ax.lines) for ax in fig.axes] == [3, 2, 2, 1]
    assert list(fig.axes[2].lines[1].get_xdata()) == [.001, .001]
    output = tmp_path / 'curves.pdf'
    with PdfPages(output) as pdf:
        pdf.savefig(fig)
    content = PdfReader(output).pages[0].extract_text()
    assert 'TensorBoard training curves' in content
    assert 'KL / 4096' in content and 'epsilon MSE' in content and 'velocity MSE' in content


def test_core_comparison_requires_paired_results(tmp_path):
    evaluations = [{'seed': seed, 'actual_nfe': 50, 'fid': value}
                   for seed, value in ((314159, 3.0), (414159, 5.0))]
    ranking = {
        family: [{'core_trial': trial, 'evaluations': evaluations, 'fid_pair_mean': 4.0} for trial in trials]
        for family, trials in (('diffusion', ('D00', 'D01')), ('flow', ('F00', 'F01')))
    }
    report = {'status': 'VERIFIED', 'count': 2000, 'ranking': ranking}
    path = tmp_path / 'core.json'
    path.write_text(json.dumps(report))
    assert read_core_comparison(path) == dict.fromkeys(('D00', 'D01', 'F00', 'F01'), 4.0)
    ranking['diffusion'][0]['fid_pair_mean'] = 5.0
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='D00'):
        read_core_comparison(path)


def test_report_methods_describe_eight_by_ten_interpolation(tmp_path):
    run = {'interpolation_seed': 20270101, 'config': {
        'model': {'channels': [160, 320, 640], 'z_channels': 32, 'z_resolution': 8},
        'vae': {'beta': .5, 'kl_warmup_steps': 20000},
    }}
    output = tmp_path / 'methods.pdf'
    with PdfPages(output) as pdf:
        pdf.savefig(methods({'models': dict.fromkeys(('vae', 'diffusion', 'flow'), run)}))
    content = ' '.join(PdfReader(output).pages[0].extract_text().split())
    assert '8×10 Gaussian interpolation' in content
    assert '20270101' in content and 'eight independent Gaussian endpoint pairs' in content
    assert 'ten evenly spaced positions' in content
    assert 'cos(πu/2) a + sin(πu/2) b' in content


def test_paired_release_requires_verified_pairs_and_frozen_parents():
    from pathlib import Path
    from scripts.build_report import paired_results, paired_page
    import matplotlib.pyplot as plt
    source = Path(__file__).resolve().parents[1]/'docs/validation/paired_development.json'
    rows = json.loads(source.read_text())
    paired = paired_results(rows)
    assert paired[1]['SD'] == 'SD01' and paired[1]['SF'] == 'SF00'
    page = paired_page({'paired':paired})
    assert min(t.get_position()[1] for t in page.texts) > .035
    plt.close(page)
    with pytest.raises(ValueError):
        paired_results(rows[:-1])
    for key, field, value in [('SF01','checkpoint_sha256','a'*64), ('SD01','nfe',51),
                              ('V01','fid',999), ('F01','seed',1), ('D01','status','FAILED')]:
        changed = [dict(r, **{field:value}) if r['trial']==key else r for r in rows]
        with pytest.raises(ValueError):
            paired_results(changed)


def test_canonical_report_pages_render_within_bounds(tmp_path):
    from pathlib import Path
    import matplotlib.pyplot as plt
    from scripts.build_report import development_comparisons_page
    from src.config import load_config

    root = Path(__file__).resolve().parents[1]
    dev_comp = json.loads((root / 'docs/validation/development_comparisons.json').read_text())
    dev_fig = development_comparisons_page({'dev_comparisons': dev_comp})
    assert min(t.get_position()[1] for t in dev_fig.texts) > 0.04
    plt.close(dev_fig)

    models = {
        family: {
            'interpolation_seed': 20270101,
            'config': load_config(root / f'configs/submission/{family}.yaml'),
            'sampling': load_config(root / f'configs/submission/{family}.yaml')['sampling'],
        }
        for family in ('vae', 'diffusion', 'flow')
    }
    m_fig = methods({'models': models, 'dev_comparisons': dev_comp})
    assert min(t.get_position()[1] for t in m_fig.texts) > 0.035
    output = tmp_path / 'methods.pdf'
    with PdfPages(output) as pdf:
        pdf.savefig(m_fig)
    plt.close(m_fig)
    content = ' '.join(PdfReader(output).pages[0].extract_text().split())
    assert '1D global' in content and 'LightningDiT' in content and 'ADM/EDM2-style' in content
    assert '8×10 Gaussian interpolation' in content and 'cos(πu/2) a + sin(πu/2) b' in content

    curve = [(1, .9), (2, .8)]
    tc_data = {
        'dev_comparisons': dev_comp,
        'models': {
            'vae': {'curves': {k: curve for k in ('loss', 'reconstruction_mse', 'kl_per_input_element',
                                                  'beta', 'posterior_std_mean')},
                    'config': {'vae': {'kl_warmup_steps': 10000}}},
            'diffusion': {'curves': {'epsilon_mse': curve}, 'resumes': []},
            'flow': {'curves': {'velocity_mse': curve}},
        },
    }
    tc_fig = training_curves(tc_data)
    assert min(t.get_position()[1] for t in tc_fig.texts) > 0.04
    tc_out = tmp_path / 'curves.pdf'
    with PdfPages(tc_out) as pdf:
        pdf.savefig(tc_fig)
    plt.close(tc_fig)
    tc_text = ' '.join(PdfReader(tc_out).pages[0].extract_text().split())
    assert 'Generalization and overfitting check' in tc_text and '120,000 distinct training views' in tc_text
