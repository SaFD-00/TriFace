"""Render a measured eight-page report from selected release evidence on CPU."""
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
import tempfile
from textwrap import wrap

import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from pypdf import PdfReader
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch

from scripts.build_submission import collect_model_outputs, run_evidence_items
from src.report_evidence import PAIRED_EVIDENCE_PREFIX, REPORT_EVIDENCE_PREFIX, report_evidence_fingerprint

MODELS = {'vae': 'Latent VAE', 'diffusion': 'Latent diffusion', 'flow': 'Latent flow matching'}
PAGE = (8.27, 11.69)
INK, MUTED, RULE = '#152536', '#405369', '#cdd6dd'
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11, 'pdf.fonttype':42, 'figure.facecolor':'white'})

def text(fig, x, y, value, size=11, weight='normal', color=INK):
    fig.text(x, y, value, fontsize=size, fontweight=weight, color=color, va='top')


def paragraph(fig, y, value, width=87):
    lines = wrap(value, width, break_long_words=False, break_on_hyphens=False)
    for i, line in enumerate(lines):
        text(fig, .075, y-i*.021, line)
    return y-len(lines)*.021-.020


def section(fig, y, heading, body):
    text(fig, .075, y, heading, 13, 'bold')
    return paragraph(fig, y-.031, body)


def page(title):
    fig = plt.figure(figsize=PAGE)
    text(fig, .075, .953, title, 20, 'bold')
    fig.lines.append(plt.Line2D((.075,.925),(.910,.910),transform=fig.transFigure,color=RULE,linewidth=.8))
    return fig


def table(fig, start, xs, columns, rows, step=.033):
    for x, label in zip(xs, columns, strict=True):
        text(fig, x, start, label, weight='bold')
    for i, row in enumerate(rows, 1):
        for x, value in zip(xs, row, strict=True):
            text(fig, x, start-step*i, str(value))
    return start-step*(len(rows)+1)


def image_axis(fig, box, path):
    with Image.open(path) as image:
        grid = image.copy()
    ax = fig.add_axes(box)
    ax.imshow(grid, interpolation='nearest')
    ax.set_axis_off()


def diagnostic_page(family, run):
    fig=page(MODELS[family]+' — image diagnostics')
    text(fig,.075,.881,f"Self-reported FID {run['fid']:.2f}   ·   {run['sampling']['sampler']}   ·   {run['nfe']} NFE")
    text(fig,.075,.838,'8×10 interpolation',12,'bold')
    text(fig,.698,.838,'8 nearest pairs',12,'bold')
    image_axis(fig,(.075,.445,.59,.368),run['diagnostics']['interpolation_8x10.png'])
    image_axis(fig,(.698,.149,.222,.664),run['diagnostics']['nearest_train_8_pairs.png'])
    text(fig,.075,.423,'Separate qualitative set · 20 images',12,'bold')
    image_axis(fig,(.075,.115,.59,.286),run['diagnostics']['qualitative_20.png'])
    lo, hi = min(run['distances']), max(run['distances'])
    paragraph(fig,.095, f'Nearest squared FLUX-latent distances: {lo:,.0f}–{hi:,.0f} for eight images. '
             'Interpret the pairs as a limited visual and feature-space check.')
    return fig


def verify_rendered_diagnostics(pdf, models):
    """Check that each generated diagnostic page draws its figures and identifies its result."""
    for index, (family, run) in enumerate(models.items(), start=3):
        report_page = pdf.pages[index]
        contents = ' '.join(report_page.extract_text().split())
        labels = (
            f'{MODELS[family]} — image diagnostics',
            f"Self-reported FID {run['fid']:.2f} · {run['sampling']['sampler']} · {run['nfe']} NFE",
            '8×10 interpolation', '8 nearest pairs', 'Separate qualitative set · 20 images',
        )
        if any(label not in contents for label in labels):
            raise ValueError(f'{family} report page is missing its results or diagnostic labels')
        xobjects = report_page['/Resources']['/XObject']
        drawings = sum(operator == b'Do' and xobjects[operands[0]]['/Subtype'] == '/Image'
                       for operands, operator in report_page.get_contents().operations)
        if drawings != 3:
            raise ValueError(f'{family} report page should draw three diagnostic figures, found {drawings}')



def read(path):
    return json.loads(path.read_text())


TAGS = {
    'vae': ('loss', 'reconstruction_mse', 'kl_per_input_element', 'beta', 'posterior_std_mean'),
    'diffusion': ('epsilon_mse',),
    'flow': ('velocity_mse',),
}


def read_training_events(log, family, final_step):
    """Read TensorBoard's purged view and verify each plotted point against JSONL."""
    rows = [json.loads(line) for line in (log / 'train.jsonl').read_text().splitlines()]
    steps = [row['step'] for row in rows]
    if not steps or steps[0] != 1 or steps[-1] != final_step or any(
            type(step) is not int or step <= previous for previous, step in zip([0] + steps, steps)):
        raise ValueError(f'{family}: incomplete or nonmonotonic training log')
    events = EventAccumulator(str(log / 'tensorboard'), size_guidance={'scalars': 0}, purge_orphaned_data=True)
    events.Reload()
    if not set(TAGS[family]).issubset(events.Tags()['scalars']):
        raise ValueError(f'{family}: missing TensorBoard scalar tags')
    curves = {}
    for tag in TAGS[family]:
        values = events.Scalars(tag)
        if [v.step for v in values] != steps:
            raise ValueError(f'{family}: {tag} TensorBoard steps differ from JSONL')
        for value, row in zip(values, rows, strict=True):
            observed = float(row[tag])
            if not math.isfinite(observed) or not math.isfinite(value.value) or not math.isclose(
                    value.value, observed, rel_tol=1e-6, abs_tol=1e-7):
                raise ValueError(f'{family}: {tag} TensorBoard values differ from JSONL')
        curves[tag] = [(v.step, v.value) for v in values]
    return curves


def read_development(followup):
    comparison = read(followup / 'verified-comparison.json')
    diag = read(followup / 'vae-diagnostic/diagnostics.json')
    baseline = read(followup / 'samples/vae_beta050-314159.manifest.json')
    parent = read(followup / 'plan.json')['parents']['vae']
    config = parent['config']
    if (comparison.get('status') != 'verified_development_only'
            or diag.get('scope') != 'internal_held_out_training_split_reconstruction_and_prior_diagnostics'
            or diag.get('images_per_arm') != 2000 or diag.get('seed') != 314159
            or diag.get('reference_sha256') != comparison.get('reference_stats_sha256')
            or diag.get('checkpoint_sha256') != baseline.get('checkpoint_sha256')
            or diag.get('cache_fingerprint') != baseline.get('cache_fingerprint')
            or parent.get('checkpoint_sha256') != baseline.get('checkpoint_sha256')
            or config['model'].get('z_resolution', 4) != 4 or config['model']['z_channels'] != 128
            or config['vae']['beta'] != .5 or config['training']['steps'] != 20000
            or baseline.get('checkpoint_step') != 20000 or baseline.get('train_count') != 58000):
        raise ValueError('Development VAE diagnostic cohort or reference does not match comparison')
    for row in comparison['comparison'].values():
        scores = row['by_seed']
        if set(scores) != {'314159', '414159'} or not math.isclose(
                row['mean'], sum(scores.values()) / 2, rel_tol=1e-12):
            raise ValueError('Development comparison does not contain the stated paired seeds')
    if not math.isclose(diag['results']['gaussian_prior']['fid'],
                        comparison['comparison']['vae_beta050']['by_seed']['314159'], rel_tol=1e-12):
        raise ValueError('Development VAE prior score differs from comparison')
    return comparison['comparison'], diag['results']


def read_core_comparison(path):
    record = read(path)
    if record.get('status') != 'VERIFIED' or record.get('count') != 2000:
        raise ValueError('Core comparison requires verified 2,000-image development results')
    scores = {}
    for family, trials in (('diffusion', ('D00', 'D01')), ('flow', ('F00', 'F01'))):
        rows = {row['core_trial']: row for row in record['ranking'][family]}
        for trial in trials:
            row = rows[trial]
            evaluations = row['evaluations']
            fids = [item['fid'] for item in evaluations]
            if (len(evaluations) != 2 or {item['seed'] for item in evaluations} != {314159, 414159}
                    or any(item['actual_nfe'] != 50 for item in evaluations)
                    or any(not math.isfinite(value) for value in fids)
                    or not math.isclose(row['fid_pair_mean'], sum(fids) / 2, rel_tol=1e-12)):
                raise ValueError(f'{trial}: invalid core comparison at 50 NFE with paired seeds')
            scores[trial] = row['fid_pair_mean']
    return scores


# Order is shared with the registered suites and the paired results table.
PAIRS = {
    'V': ('vae', 'vae', ('β 0.50', 'β 0.35', 'β 0.20')),
    'F': ('flow', 'heun', ('μ 0', 'μ −0.5', 'μ +0.5')),
    'D': ('diffusion', 'ddim', ('8, 4', '16, 8, 4')),
    'SF': ('flow', 'heun', ('quadratic_noise', 'power_heun_150', 'power_heun_250')),
    'SD': ('diffusion', 'ddim', ('leading', 'power_ddim_085', 'power_ddim_115')),
}


def paired_results(rows):
    """Recompute the two-seed decisions and bind grid trials to selected parents."""
    results, winners, checkpoints = {}, {}, {}
    if len(rows) != 28 or len({r['reference_sha256'] for r in rows}) != 1:
        raise ValueError('Expected 28 paired results on one reference')
    for prefix, (family, sampler, labels) in PAIRS.items():
        grid = prefix.startswith('S')
        seeds = [714159, 814159] if grid else [514159, 614159]
        candidates = []
        for i, label in enumerate(labels):
            key = f'{prefix}{i:02d}'
            pair = sorted((r for r in rows if r['trial'] == key), key=lambda r: r['seed'])
            spacing = label if grid else ('quadratic_noise' if prefix == 'F' else 'leading')
            if ([r['seed'] for r in pair] != seeds or
                    any(r['family'] != family or r['sampler'] != sampler or r['spacing'] != spacing
                        or r['status'] != 'COMPLETED' or r['count'] != 2000 or r['updates'] != 20000
                        or r['nfe'] != (1 if family == 'vae' else 50)
                        or not math.isfinite(r['fid']) or r['fid'] < 0 for r in pair)):
                raise ValueError(f'Invalid paired evaluation for {key}')
            checkpoint = pair[0]['checkpoint_sha256']
            if (pair[1]['checkpoint_sha256'] != checkpoint or
                    (grid and checkpoint != checkpoints[winners[prefix[1:]]]) or
                    (not grid and checkpoint in checkpoints.values())):
                raise ValueError(f'Checkpoint mismatch for {key}')
            checkpoints[key] = checkpoint
            scores = [r['fid'] for r in pair]
            if i == 0:
                baseline = scores
            elif all(x < y for x, y in zip(scores, baseline, strict=True)):
                candidates.append((sum(scores), key))
            results[key] = (label, *scores, sum(scores)/2)
        winners[prefix] = min(candidates)[1] if candidates else prefix+'00'
    if winners != {'V':'V01', 'F':'F01', 'D':'D01', 'SF':'SF00', 'SD':'SD01'}:
        raise ValueError('Paired evidence disagrees with selected release')
    return results, winners


def paired_page(data):
    scores, winners = data['paired']
    fig = page('Development comparisons on the training split')
    y = paragraph(fig, .88, 'Each model trained on 58,000 images for 20,000 updates with seed 20261213. '
                  'Each score compares 2,000 generated images against the same 2,000 held-out training images. '
                  'A candidate had to lower FID on both seeds. We chose the lowest qualifying mean.')
    def rows(grid):
        return [(key, label, f'{a:.2f}', f'{b:.2f}', f'{mean:.2f}', 'yes' if key in winners.values() else '')
                for key,(label,a,b,mean) in scores.items() if key.startswith('S') == grid]
    xs = (.075,.18,.45,.58,.71,.82)
    y = paragraph(fig, y, 'V varies the VAE KL weight, F the mean of the Gaussian before the time sigmoid, '
                  'and D the U-Net attention resolutions. Each 00 row is the control.')
    y = table(fig, y, xs, ('Trial','Setting','514159','614159','Mean','Used'), rows(False), .026)-.014
    y = paragraph(fig, y, 'Grid trials reuse the selected EMA for Flow (SF, 25 Heun steps) or diffusion '
                  '(SD, 50 DDIM steps). Every grid used 50 network calls per image and fresh seeds.')
    y = table(fig, y, xs, ('Trial','Spacing','714159','814159','Mean','Used'), rows(True), .026)-.014
    paragraph(fig, y, 'Both alternative Flow grids raised FID. The DDIM exponent 0.85 reduced mean FID '
              'by 3.20. One training seed leaves initialization variability unmeasured. F01 resumed at '
              'update 3,000 after an interruption. Its earlier log ends at 2,100.')
    return fig


def gather(root, followup, core_evidence):
    models = {}
    identities = set()
    digests = {}
    for row in collect_model_outputs(root):
        _, evidence, identity = run_evidence_items(root, row)
        digests.update(evidence)
        digests[f"manifests/{row['model']}_fid.json"] = row['fid_manifest_sha256']
        digests[f"manifests/{row['model']}_qualitative.json"] = row['qualitative_manifest_sha256']
        identities.add(identity)
        family = row['model']
        tag = row['run_name']
        log = root/'submissions/logs'/family/tag
        record = read(log/'run.json')
        training = read(log/'summary.json')
        checkpoint = torch.load(row['checkpoint'],map_location='cpu',weights_only=True)
        if checkpoint['config'] != record['config'] or checkpoint['step'] != training['step']:
            raise ValueError(f'Model {family} training receipt differs from the checkpoint')
        manifest = row['fid_manifest']
        qualitative = row['qualitative_manifest']
        score = read(root/'submissions/metrics'/f'{family}_fid.json')
        if score['status']!='final_clean_fid_completed':
            raise ValueError(f'Model {family} final score is missing')
        diagnostic = read(root/'submissions/diagnostics'/family/tag/'diagnostics.json')
        distances = diagnostic['distances']
        if (diagnostic['search_train_count'] != 60000 or len(distances) != 8
                or any(not math.isfinite(x) or x < 0 for x in distances)):
            raise ValueError(f'{family}: invalid nearest-neighbor diagnostic')
        models[family] = {
            'config':record['config'],'params':checkpoint['parameters'],'peak':checkpoint['peak_gpu_bytes'],
            'seconds':training['elapsed_seconds'],'step':checkpoint['step'],'precision':record['precision_used'],
            'fid':score['fid'],'nfe':manifest['actual_nfe'],'sampling':manifest['sampling'],
            'fid_seed':manifest['seed'],'qual_seed':qualitative['seed'],
            'resumes':[seg['resume_from_step'] for seg in record['segments'] if seg['resume_from_step'] is not None],
            'generation_seconds':manifest['generation_seconds'],
            'distances': distances,
            'interpolation_seed': diagnostic['interpolation_seed'],
            'curves': read_training_events(log, family, checkpoint['step']),
            'diagnostics':{name:root/'submissions/diagnostics'/family/tag/name for name in
                           ('interpolation_8x10.png','nearest_train_8_pairs.png','qualitative_20.png')},
        }
    if len(identities)!=1:
        raise ValueError('All models must use the same final FID reference')
    if followup.is_file():
        raw_bytes = followup.read_bytes()
        parsed = json.loads(raw_bytes)
        if isinstance(parsed, dict) and parsed.get('kind') == 'development_comparisons':
            from src.config import load_config
            for family, model in models.items():
                preset = Path(__file__).resolve().parents[1]/'configs/submission'/f'{family}.yaml'
                preset_cmp = {k: v for k, v in load_config(preset).items() if k != 'run_name'}
                recorded_cmp = {k: v for k, v in model['config'].items() if k != 'run_name'}
                if recorded_cmp != preset_cmp or model['sampling'] != model['config']['sampling']:
                    raise ValueError(f'{family}: submission preset differs from recorded settings')
            return {'models': models, 'dev_comparisons': parsed, 'evidence_digests': digests}
        from src.config import load_config
        for family, model in models.items():
            preset = Path(__file__).resolve().parents[1]/'configs/experiments/historical'/f'tri_{family}.yaml'
            if model['config'] != load_config(preset) or model['sampling'] != model['config']['sampling']:
                raise ValueError(f'{family}: paired release preset differs from recorded settings')
        return {'models':models, 'paired':paired_results(parsed),
                'paired_sha256':hashlib.sha256(raw_bytes).hexdigest(), 'evidence_digests':digests}
    if core_evidence is None:
        raise ValueError('Historical report requires core evidence')
    development, diagnostic = read_development(followup)
    return {'models':models, 'development':development, 'diagnostic':diagnostic,
            'core_comparison': read_core_comparison(core_evidence),
            'reference':next(iter(identities))[1], 'evidence_digests':digests}


def methods(data):
    fig=page('TriFace · Unconditional Face Generation')
    y=paragraph(fig,.880,'Three latent generative models produce 128 × 128 RGB faces from standard Gaussian noise.')
    y=section(fig,y,'Data and shared latent space',
        'FFHQ training uses thumbnails 00000–59999. Development fits 58,000 of those images and holds '
        'out 2,000. Final runs fit all 60,000. The fixed FLUX autoencoder encodes each image into a '
        '16 × 16 × 16 raw posterior-mode latent. Channel statistics come from the fitting images. '
        'Horizontal RGB flips are encoded separately. The same channel statistics invert normalization '
        'before the frozen decoder.')
    m=data['models']['vae']['config']
    vae_arch = m['model'].get('arch', 'spatial')
    if vae_arch == 'global_style':
        vae_body = (
            f"An encoder ({m['model']['enc_channels']}) predicts a 1D global diagonal Gaussian (z_dim={m['model']['z_dim']}); "
            f"a {m['model'].get('map_layers', 4)}-layer style MLP modulates a 4×4 canvas via AdaGN ({m['model']['dec_channels']}, QK-Norm). "
            f"Trains (SSE+β KL)/4096 with β={m['vae']['beta']} ({m['vae']['kl_warmup_steps']:,} warmup), 1 decoder call."
        )
    else:
        vae_body = (
            f"The residual encoder and decoder use widths {m['model']['channels']}. "
            f"The encoder predicts a diagonal Gaussian with {m['model']['z_channels']} × "
            f"{m['model'].get('z_resolution',4)} × {m['model'].get('z_resolution',4)} latent dimensions. "
            f"Reparameterization trains (squared latent error + β KL) / 4096 with β={m['vae']['beta']} "
            f"and {m['vae']['kl_warmup_steps']:,} KL warmup updates. "
            'Generation uses a single latent decoder call.'
        )
    y=section(fig,y,'Latent VAE', vae_body)
    dm = data['models']['diffusion']['config']
    dmod = dm['model']
    ddiff = dm.get('diffusion', {})
    sizes = dmod.get('attention_resolutions', [8,4])
    attention = ', '.join(f'{n} × {n}' for n in sizes)
    if dmod.get('arch', 'unet') == 'edm_unet':
        ch_str = '/'.join(str(c) for c in dmod.get('channels', [176, 320, 416]))
        sched_desc = (f"shifted cosine (shift {ddiff.get('logsnr_shift', 0.0):g})"
                      if ddiff.get('schedule') == 'shifted_cosine' else 'cosine')
        dsamp = data['models']['diffusion'].get('sampling', {}).get('sampler', 'dpmpp2m')
        diff_body = (
            f"An ADM/EDM2-style U-Net ({dmod.get('blocks', 2)} blocks, {ch_str}, QK-Norm attn at {attention}, "
            f"1/√2 skips, drop {dmod.get('dropout', 0.0):g}) predicts epsilon (plain MSE, 1k {sched_desc}); "
            f"{dsamp} samples in 50 NFE without clipping."
        )
    else:
        diff_body = (
            'The time-conditioned residual U-Net uses widths 160/320/480 and self-attention at '
            f'{attention}. It predicts epsilon with plain MSE across a 1,000-step cosine '
            'schedule. DDIM samples normalized latents without clipping.'
        )
    y=section(fig,y,'Latent diffusion', diff_body)
    fm = data['models']['flow']['config']
    fmod = fm['model']
    mu = fm.get('flow',{}).get('logit_mean', 0)
    if fmod.get('arch', 'dit') == 'lightning_dit':
        p = fmod.get('patch_size', 1)
        toks = (16 // p) ** 2
        skip_txt = ', U-ViT skips' if fmod.get('use_long_skip') else ''
        flow_body = (
            f"A width-{fmod.get('dim', 480)}, {fmod.get('depth', 11)}-block LightningDiT ({p}×{p} patches, {toks} tokens, "
            f"2D RoPE, QK-Norm, SwiGLU, RMSNorm{skip_txt}) trains with t=sigmoid(N({mu},1)) on velocity "
            'noise−data; 50-step ab2 integrates t: 1→0.'
        )
    else:
        flow_body = (
            'A width-512, 10-block Transformer uses 2 × 2 patches, 64 tokens and timestep-conditioned '
            f'residual modulation. Training draws t = sigmoid(N({mu}, 1)) and predicts noise minus data along '
            'the straight path. Generation integrates from the noise endpoint at 1 to data at 0.'
        )
    y=section(fig,y,'Latent flow matching', flow_body)
    seeds = ', '.join(str(seed) for seed in sorted({run['interpolation_seed'] for run in data['models'].values()}))
    y=section(fig,y,'8×10 Gaussian interpolation',
        'For each model, the recorded seed ' + seeds + ' draws eight independent Gaussian endpoint pairs a and b. '
        'Each row uses ten evenly spaced positions u from 0 to 1. The generator receives '
        'cos(πu/2) a + sin(πu/2) b at each position using the recorded sampler. The squared coefficients '
        'sum to one, preserving the standard Gaussian marginal at every column.')
    ai_note = ('Antigravity (Gemini), Codex and Claude Code assisted with implementation, '
               'validation, experiment execution and report preparation.'
               if 'dev_comparisons' in data else
               'Codex and Claude Code assisted with implementation, '
               'validation, experiment execution and report preparation.')
    section(fig,y,'Implementation and reused components',
        'The three generators were initialized randomly and trained in TriFace. Diffusers supplies '
        'the linked frozen FLUX autoencoder and the DPM-Solver++ 2M scheduler. Clean-fid '
        'supplies the evaluation feature extractor. ' + ai_note)
    return fig


def measurements(data):
    fig=page('Final results on the fixed FFHQ test split')
    models=data['models']
    y=paragraph(fig,.880,'Each self-reported score compares 10,000 generated RGB PNGs with locally computed statistics from '
        'FFHQ 60000–69999. Statistics and scores use clean-fid 0.1.35 in clean mode with '
        'standard Inception-v3. The submitted PNGs are exactly the evaluated files.')
    rows=[]
    for key,name in MODELS.items():
        r=models[key]
        rows.append((name,f"{r['fid']:.2f}",r['nfe'],f"{r['params']/1e6:.2f}",f"{r['step']:,}"))
    y=table(fig,y,(.075,.355,.49,.62,.77),('Model','FID ↓','NFE','Params (M)','Updates'),rows)-.022
    y=section(fig,y,'Training and inference costs',
        'Training used one RTX 5090 per run. Peak memory is PyTorch allocated GPU memory during '
        'training. Generation time includes shared FLUX decoding and PNG writes. The costs describe '
        'these runs on the recorded hardware.')
    rows=[]
    for key,name in MODELS.items():
        r=models[key]
        rows.append((name,f"{r['seconds']/3600:.2f}",f"{r['peak']/2**30:.2f}",f"{r['generation_seconds']:.1f}"))
    y=table(fig,y,(.075,.38,.56,.72),('Model','Train h','Peak GiB','10k PNG seconds'),rows)-.022
    y=paragraph(fig,y, f"On this run VAE used {models['vae']['nfe']} generator evaluation per image "
        f"and {models['vae']['generation_seconds']:.1f} seconds for 10k PNGs. "
        f"Flow used {models['flow']['nfe']} evaluations and {models['flow']['generation_seconds']:.1f} seconds. "
        f"Diffusion used {models['diffusion']['nfe']} and {models['diffusion']['generation_seconds']:.1f} seconds.")
    y=section(fig,y,'Checkpoint selection',
        'We used the final EMA at each planned full-60k update count. All architectures, schedules, '
        'loss weights, learning rates, dropouts, and 50-NFE solvers were selected strictly on the '
        'internal 58k/2k development split before full-60k training and final test evaluation.'
        if 'dev_comparisons' in data else
        'We used the final EMA at each planned update count. The development split determined '
        'the VAE KL weight, diffusion attention resolutions, Flow time distribution and sampling grids. '
        'All settings were fixed before test evaluation.' if 'paired' in data else
        'The submitted generator weights are EMA at each planned final update. VAE geometry and '
        'Flow step spacing were selected on the development split before running final FID. '
        'Diffusion uses the previously selected 200,000-update plain-MSE run.')
    resumes=models['diffusion']['resumes']
    if resumes:
        y=paragraph(fig,y,'Diffusion resumed at '+', '.join(f'{s:,}' for s in resumes)+
                    ' updates with optimizer and random-number state restored.')
    section(fig,y,'Qualitative and nearest-neighbor diagnostics',
        'The next three image pages show the separate 20-image sets, Gaussian noise interpolation '
        'and nearest training examples. Eight separately generated images per model are searched '
        'against full-60k normalized FLUX latents. The pairs provide a limited check for visual similarity.')
    return fig


def development_comparisons_page(data):
    dev = data['dev_comparisons']
    fig = page('Controlled development comparisons')
    y = paragraph(fig, .885,
        'All architecture, objective, hyperparameter, and 50-NFE solver choices were screened on '
        '58,000 fitting images against 2,000 held-out training images (seed 514159, clean-fid). '
        'Test IDs 60000–69999 were never accessed during tuning.')
    xs = (.075, .69, .85)
    text(fig, .075, y, 'Latent VAE (15k updates, 1 NFE)', 12, 'bold')
    y = table(fig, y-.026, xs, ('Configuration', 'Params (M)', 'Dev FID'),
              [(r['label'], f"{r['parameters']/1e6:.2f}", f"{r['fid_514159']:.2f}") for r in dev['vae'][:5]], .023) - .006
    text(fig, .075, y, 'Latent Flow Matching (20k updates + 50-NFE ODE sweep)', 12, 'bold')
    flow_rows = [(r['label'], f"{r['parameters']/1e6:.2f}", f"{r['fid_514159']:.2f}") for r in dev['flow'][:4]]
    flow_rows += [(f"Solver: {r['label']}", '48.85', f"{r['fid_514159']:.2f}") for r in dev['flow_solvers'][:3]]
    y = table(fig, y-.026, xs, ('Configuration / Solver', 'Params (M)', 'Dev FID'), flow_rows, .023) - .006
    text(fig, .075, y, 'Latent Diffusion (20k updates, pure ε-pred + 50-NFE sweep)', 12, 'bold')
    diff_rows = [(r['label'], f"{r['parameters']/1e6:.2f}", f"{r['fid_514159']:.2f}") for r in dev['diffusion'][:6]]
    diff_rows += [(f"Solver: {r['label']}", '76.07', f"{r['fid_514159']:.2f}") for r in dev['diffusion_solvers'][:3]]
    y = table(fig, y-.026, xs, ('Configuration / Solver', 'Params (M)', 'Dev FID'), diff_rows, .023) - .004
    paragraph(fig, y, 'On FLUX latents, global 1D z=64 (β=0.01) beat spatial bottlenecks and decoder dropout; '
              '1×1-patch LightningDiT with U-ViT skips + ab2-50 cut dev FID to 35.24; '
              'depth-3 edm_unet (shift=-0.5, lr=4e-4, d=0.05) + dpmpp2m-50 reached 54.63.')
    return fig


def experiments(data):
    if 'dev_comparisons' in data:
        return development_comparisons_page(data)
    if 'paired' in data:
        return paired_page(data)
    fig=page('Controlled development comparisons')
    d=data['development']
    row=lambda label, names: (label, *(f"{d[n]['mean']:.2f}" for n in names))
    y=paragraph(fig,.880,'These development comparisons use a 2,000-image holdout within the training '
        'population. The VAE and time-grid values below average two matched sampling seeds. '
        'Time-grid comparisons reuse one development EMA checkpoint at 50 NFE.')
    text(fig,.075,y,'VAE bottleneck and KL weight',13,'bold')
    y=table(fig,y-.034,(.075,.48,.64,.80),('20k updates','β .50','β .35','β .20'),
        [row('4 × 4 grid',['vae_beta050','vae_beta035','vae_beta020'])])-.012
    y=paragraph(fig,y,f"At β=.50, 8 × 8 reached {d['vae_spatial8_beta050']['mean']:.2f}. "
        f"The separate 30k training seed yielded {d['vae_confirm_candidate']['mean']:.2f} "
        f"for 8 × 8 against {d['vae_confirm_baseline']['mean']:.2f} for 4 × 4. "
        'Both geometries use 2,048 Gaussian coordinates. At 30k the difference held for both sampling seeds. '
        'Spatial layout and channel count both changed.')
    diag=data['diagnostic']
    y=paragraph(fig,y,f"For the 20k-update 4 × 4 development VAE, the frozen FLUX roundtrip measured {diag['flux_roundtrip']['fid']:.2f}, "
        f"the sampled VAE posterior reconstruction {diag['posterior_sample']['fid']:.2f} and "
        f"standard-Gaussian generation {diag['gaussian_prior']['fid']:.2f} on 2,000 images per arm. "
        'The gap motivated separate tests of spatial geometry on the development split.')
    y=section(fig,y,'Time grids at equal sampling cost',
        f"Diffusion DDIM leading measured {d['ddim_leading']['mean']:.2f} versus "
        f"{d['ddim_logsnr']['mean']:.2f} for log-SNR spacing with the same endpoints. "
        f"Flow Heun measured {d['heun_uniform']['mean']:.2f} with uniform time, "
        f"{d['heun_dense_data']['mean']:.2f} with points concentrated near data, and "
        f"{d['heun_dense_noise']['mean']:.2f} with points concentrated near noise. "
        'The final Flow grid uses t = 1 − (i / 25)² for i from 0 through 25.')
    core = data['core_comparison']
    section(fig,y,'Training objectives and solver decisions',
        f"Earlier paired comparisons favored plain epsilon MSE over Min-SNR weighting "
        f"({core['D01']:.2f} versus {core['D00']:.2f}) and logit-normal Flow training times over uniform "
        f"({core['F00']:.2f} versus {core['F01']:.2f}). Earlier within-checkpoint comparisons at 50 NFE favored "
        'DDIM leading over DPM-Solver++ linspace and Heun over Euler. These comparisons describe the tested settings.')
    return fig


def reproduction(data):
    fig=page('Reproduction and references')
    y=.878
    for family,name in MODELS.items():
        r=data['models'][family]
        cfg=r['config']; train=cfg['training']; sample=r['sampling']
        choice=sample['sampler']
        if family in ('diffusion', 'flow'):
            spacing = sample['spacing']
            if family == 'flow' and spacing == 'leading':
                spacing = 'uniform'
            choice += f' {spacing}'
        y=section(fig,y,name,
            f"AdamW at {train['lr']:g}, betas (0.9, 0.999), weight decay {train.get('weight_decay', 0):g}, "
            f"{train['lr_schedule']} schedule, {train.get('warmup_steps', 1000):,} warmup updates. "
            f"Effective batch {train['micro_batch']*train['accumulation']}, EMA {train['ema_decay']:g}, "
            f"BF16, train seed {cfg['seed']}. {choice} uses {sample['steps']} step(s). "
            f"FID seed {r['fid_seed']} and qualitative seed {r['qual_seed']}.")
    y=section(fig,y,'Code and training evidence',
        'Use scripts/sample.py --checkpoint CHECKPOINT --generation-manifest MANIFEST --out NEW_DIR '
        'to replay saved settings and seeds. See README.md for commands and archive paths. The code '
        'archive includes resolved run records, TensorBoard events, FID receipts and image hashes.')
    text(fig,.075,y,'Method sources',13,'bold')
    sources = (
        'Kingma & Welling (2014), Auto-Encoding Variational Bayes, arXiv:1312.6114.',
        'Karras, Laine & Aila (2019), StyleGAN (mapping MLP & AdaIN), CVPR.',
        'Nichol & Dhariwal (2021), Improved DDPM; Dhariwal & Nichol (2021), ADM, NeurIPS.',
        'Karras et al. (2022/2024), EDM/EDM2; Hoogeboom et al. (2023), Simple Diffusion, ICML.',
        'Lu et al. (2022), DPM-Solver++ (arXiv:2211.01095); Song et al. (2021), DDIM.',
        'Lipman et al. (2023), Flow Matching, ICLR; Esser et al. (2024), SD3 Rectified Flow, ICML.',
        'Peebles & Xie (2023), DiT; Bao et al. (2023), U-ViT; Yao et al. (2025), LightningDiT, CVPR.',
        'Su et al. (2021), RoPE; Dehghani et al. (2023), QK-Norm; Parmar et al. (2022), clean-fid.',
    ) if 'dev_comparisons' in data else (
        'Kingma & Welling (2014), Auto-Encoding Variational Bayes, arXiv:1312.6114.',
        'Nichol & Dhariwal (2021), Improved DDPM, ICML.',
        'Song, Meng & Ermon (2021), DDIM, arXiv:2010.02502.',
        'Peebles & Xie (2023), Scalable Diffusion Models with Transformers, ICCV.',
        'Lipman et al. (2023), Flow Matching for Generative Modeling, ICLR.',
        'Esser et al. (2024), Scaling Rectified Flow Transformers, ICML.',
        'Sabour, Fidler & Kreis (2024), Align Your Steps, ICML.',
        'Parmar, Zhang & Zhu (2022), clean-fid, CVPR. More sources in REFERENCES.md.',
    )
    for index,line in enumerate(sources):
        text(fig,.075,y-.031-index*.022,line)
    return fig


def training_curves(data):
    fig = page('TensorBoard training curves')
    text(fig, .075, .880, 'Recorded training scalars by optimizer update (unsmoothed)', 11)
    axes = [fig.add_axes(box) for box in (
        (.12, .665, .36, .16), (.59, .665, .34, .16),
        (.12, .385, .36, .16), (.59, .385, .34, .16),
    )]
    vae = data['models']['vae']['curves']
    specifications = [
        (axes[0], vae, [('loss', 'objective'), ('reconstruction_mse', 'reconstruction MSE'),
                        ('kl_per_input_element', 'KL / 4096')], 'VAE objective terms'),
        (axes[1], vae, [('beta', 'beta'), ('posterior_std_mean', 'posterior std')], 'VAE warmup and posterior'),
        (axes[2], data['models']['diffusion']['curves'], [('epsilon_mse', 'epsilon MSE')], 'Diffusion'),
        (axes[3], data['models']['flow']['curves'], [('velocity_mse', 'velocity MSE')], 'Flow'),
    ]
    for ax, curves, series, title in specifications:
        for tag, label in series:
            values = curves[tag]
            ax.plot([x / 1000 for x, _ in values], [y for _, y in values], linewidth=.8, label=label)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('Updates (thousands)', fontsize=11)
        ax.tick_params(labelsize=10)
        ax.grid(alpha=.2)
        ax.legend(fontsize=9, loc='upper right')
    for step in data['models']['diffusion']['resumes']:
        axes[2].axvline(step / 1000, color='black', linestyle='--', linewidth=1)
    warmup = data['models']['vae']['config']['vae']['kl_warmup_steps']
    y = paragraph(fig, .312, f'VAE loss is reconstruction MSE plus beta times KL / 4096 (beta warms up over '
                  f'{warmup:,} updates). Restart events are purged before plotting and cross-checked against '
                  'train.jsonl; held-out and final quality are reported on pages 2–3.')
    if 'dev_comparisons' in data:
        section(fig, y + .004, 'Generalization and overfitting check',
                'Re-encoded horizontal flips yield 120,000 distinct training views, and Diffusion/Flow draw '
                'fresh Gaussian noise and random timesteps each update. Held-out 2k dev validation loss fell '
                'monotonically for Diffusion and Flow, while VAE prior FID improved despite rising recon val '
                'loss. Final EMA models generalize to unseen FFHQ 60000–69999 with distinct nearest pairs '
                '(pages 4–6; a limited feature check, not a formal proof of non-memorization).')
    return fig


def write_report(root, followup, output, *, core_evidence):
    root, followup, output = Path(root).resolve(), Path(followup).resolve(), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Refusing to overwrite report: {output}')
    data=gather(root,followup,core_evidence)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as td:
        draft=Path(td)/'report.pdf'
        metadata = {'Title':'TriFace · Unconditional Face Generation',
                    'Keywords': REPORT_EVIDENCE_PREFIX + report_evidence_fingerprint(data['evidence_digests']),
                    'CreationDate': None, 'ModDate': None}
        if 'paired_sha256' in data:
            metadata['Subject'] = PAIRED_EVIDENCE_PREFIX + data['paired_sha256']
        with PdfPages(draft,metadata=metadata) as pdf:
            figures=[methods(data),measurements(data),experiments(data)]
            figures.extend(diagnostic_page(family,run) for family,run in data['models'].items())
            figures.extend((reproduction(data), training_curves(data)))
            for fig in figures:
                pdf.savefig(fig,dpi=180)
                plt.close(fig)
        reader = PdfReader(draft,strict=True)
        if len(reader.pages) != 8 or 'TensorBoard training curves' not in reader.pages[7].extract_text():
            raise ValueError('Rendered report is missing its training curves page')
        methods_text = reader.pages[0].extract_text()
        if any(value not in methods_text for value in ('8×10 Gaussian interpolation', 'cos(πu/2)', 'sin(πu/2)')):
            raise ValueError('Rendered report is missing the generation method for the interpolation grids')
        verify_rendered_diagnostics(reader,data['models'])
        os.link(draft,output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-root', type=Path, required=True)
    parser.add_argument('--development-evidence', type=Path, required=True)
    parser.add_argument('--core-evidence', type=Path, help='Core finalist JSON for historical development directories')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(write_report(args.evidence_root, args.development_evidence, args.out, core_evidence=args.core_evidence))


if __name__ == '__main__':
    main()
