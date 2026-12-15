"""Shared samplers for final generation AND diagnostics. Actual forward-call counter.
No guidance, rejection, truncation, latent clipping or dynamic thresholding.
"""
import math
import torch
from .objectives import DiffusionSchedule

# Registered power grids: name -> (sampler, steps, exponent p).
POWER_GRIDS = {
    'power_ddim_085': ('ddim', 50, 0.85),
    'power_ddim_115': ('ddim', 50, 1.15),
    'power_heun_150': ('heun', 25, 1.5),
    'power_heun_250': ('heun', 25, 2.5),
}
FLOW_EXTRA_SPACINGS = ('shift_s2', 'shift_s3', 'shift_s05', 'cosine_grid')
SPACINGS = ('leading', 'linspace', 'quadratic_noise', 'karras', *POWER_GRIDS, *FLOW_EXTRA_SPACINGS)
DIFFUSION_SAMPLERS = ('ddim', 'dpmpp2m', 'dpmpp2m_karras', 'unipc')
FLOW_SAMPLERS = ('euler', 'heun', 'midpoint', 'ab2', 'ab3')
ALL_SAMPLERS = ('vae', *DIFFUSION_SAMPLERS, *FLOW_SAMPLERS)


class Counter:
    def __init__(self, model, limit=50):
        self.model = model
        self.calls = 0
        self.limit = limit

    def __call__(self, *args):
        if self.calls >= self.limit:
            raise RuntimeError('NFE budget exceeded')
        self.calls += 1
        return self.model(*args)


def supports_explicit_spacing(sampler, spacing):
    if spacing in POWER_GRIDS:
        grid_sampler = POWER_GRIDS[spacing][0]
        return sampler in ('ddim', 'dpmpp2m_karras') if grid_sampler == 'ddim' else sampler == grid_sampler
    if sampler == 'ddim':
        return spacing in ('leading', 'linspace', 'karras')
    if sampler == 'dpmpp2m':
        return spacing == 'linspace'
    if sampler == 'dpmpp2m_karras':
        return spacing in ('karras', 'leading', 'linspace', 'power_ddim_085', 'power_ddim_115')
    if sampler == 'unipc':
        return spacing == 'linspace'
    if sampler == 'euler':
        return spacing in FLOW_EXTRA_SPACINGS
    if sampler in ('heun', 'midpoint', 'ab2', 'ab3'):
        return spacing in ('quadratic_noise', *FLOW_EXTRA_SPACINGS)
    return False


def records_spacing(sampler, spacing):
    """Whether spacing identifies the executed grid; otherwise it is unused or uniform metadata."""
    return (
        sampler not in ('vae', *FLOW_SAMPLERS)
        or spacing in ('quadratic_noise', *FLOW_EXTRA_SPACINGS)
        or spacing in POWER_GRIDS
    )


def effective_sampling(cfg, overrides=None):
    """Resolve explicit overrides and the actual spacing used by the selected solver."""
    overrides = overrides or {}
    unknown = overrides.keys() - {'sampler', 'steps', 'spacing', 'batch_size', 'weights'}
    if unknown:
        raise ValueError(f'Unknown sampling override: {sorted(unknown)}')
    sampling = {**cfg['sampling'], **overrides}
    sampler = sampling['sampler']
    if 'spacing' in overrides and not supports_explicit_spacing(sampler, overrides['spacing']):
        raise ValueError('Explicit spacing is incompatible with the selected sampler')
    if sampler == 'dpmpp2m':
        sampling['spacing'] = 'linspace'
    elif sampler == 'dpmpp2m_karras':
        if sampling.get('spacing') not in ('karras', 'leading', 'linspace', 'power_ddim_085', 'power_ddim_115'):
            sampling['spacing'] = 'karras'
    elif sampler == 'unipc':
        sampling['spacing'] = 'linspace'
    elif (sampler == 'euler' and cfg['sampling']['sampler'] != 'euler'
          and not supports_explicit_spacing('euler', sampling.get('spacing'))):
        # Flow Euler uses the uniform grid represented by legacy leading metadata.
        sampling['spacing'] = 'leading'
    elif (sampler in ('midpoint', 'ab2', 'ab3') and sampling.get('spacing') in POWER_GRIDS):
        sampling['spacing'] = 'leading'
    return sampling


def expected_nfe(cfg):
    """Validate the budget using the model name and sampling metadata alone."""
    name = cfg['model']['name']
    sampler = cfg['sampling']['sampler']
    steps = cfg['sampling']['steps']
    spacing = cfg['sampling'].get('spacing')
    if spacing == 'quadratic_noise' and (name != 'flow' or sampler not in ('heun', 'midpoint', 'ab2', 'ab3')):
        raise ValueError('quadratic_noise spacing requires Flow heun/midpoint/ab2/ab3')
    if spacing in FLOW_EXTRA_SPACINGS and name != 'flow':
        raise ValueError(f'{spacing} spacing requires Flow model')
    if spacing == 'karras' and name != 'diffusion':
        raise ValueError('karras spacing requires Diffusion model')
    if spacing in POWER_GRIDS:
        grid_sampler, grid_steps, exponent = POWER_GRIDS[spacing]
        allowed = ('ddim', 'dpmpp2m_karras') if grid_sampler == 'ddim' else (grid_sampler,)
        if sampler not in allowed or steps != grid_steps:
            raise ValueError(f'{spacing} spacing requires {grid_sampler} with {grid_steps} steps')
    if type(steps) is not int or steps <= 0:
        raise ValueError('steps must be a positive integer')
    if name == 'vae':
        if sampler != 'vae' or steps != 1:
            raise ValueError('VAE requires one decoder pass')
        return 1
    if name not in ('diffusion', 'flow'):
        raise ValueError(f'Unknown model: {name}')
    if name == 'diffusion' and sampler not in DIFFUSION_SAMPLERS:
        raise ValueError('Unknown diffusion sampler')
    if sampler == 'ddim' and steps < 2:
        raise ValueError('DDIM requires at least two steps')
    if name == 'flow' and sampler not in FLOW_SAMPLERS:
        raise ValueError('Unknown flow solver')
    if name == 'flow' and spacing not in (None, *SPACINGS):
        raise ValueError(f'Unknown flow spacing: {spacing}')
    n = steps * (2 if sampler in ('heun', 'midpoint') else 1)
    if n > 50:
        raise ValueError(f'{n} NFE > 50; reducing steps silently is not allowed')
    return n


def initial_noise(model, cfg, ids, seed, device):
    shape = model.z_shape if cfg['model']['name'] == 'vae' else (16, 16, 16)
    # Per-image CPU seeds keep the initial Gaussian independent of generation batch size.
    tensors = []
    for i in ids:
        g = torch.Generator(device='cpu').manual_seed(int(seed) + int(i))
        tensors.append(torch.randn(shape, generator=g))
    return torch.stack(tensors).to(device)


def validate_seed_range(seed, count):
    """Validate the consecutive per-image seeds passed to torch.Generator."""
    if (type(seed) is not int or type(count) is not int or count < 1
            or seed < -(2 ** 63) or seed + count > 2 ** 64):
        raise ValueError('Image seeds must fit the PyTorch generator range')


def seed_ranges_overlap(first_seed, first_count, second_seed, second_count):
    validate_seed_range(first_seed, first_count)
    validate_seed_range(second_seed, second_count)
    # The CPU generator's random draws alias seeds with the same low 32 bits.
    period = 2 ** 32
    offset = (second_seed - first_seed) % period
    return offset < first_count or (-offset) % period < second_count


def _power_exponent(spacing, sampler, steps):
    grid_sampler, grid_steps, exponent = POWER_GRIDS[spacing]
    allowed = ('ddim', 'dpmpp2m_karras') if grid_sampler == 'ddim' else (grid_sampler,)
    if sampler not in allowed or steps != grid_steps:
        raise ValueError(f'{spacing} spacing requires {grid_sampler} with {grid_steps} steps')
    return exponent


def _karras_ddim_indices(alpha_bar, steps, device, rho=7.0):
    """Map Karras sigma grid (EDM, Karras et al. 2022) onto unique strictly descending timesteps."""
    ab = alpha_bar.detach().cpu().double()
    sigmas = ((1.0 - ab) / ab).sqrt()
    sigma_min = sigmas[0].item()
    sigma_max = sigmas[-1].item()
    ramp = torch.linspace(0.0, 1.0, steps, dtype=torch.float64)
    target_sigmas = (sigma_max ** (1.0 / rho) + ramp * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))) ** rho
    # Map each target sigma to nearest discrete timestep while enforcing strict descent.
    raw = []
    T = len(ab)
    for s in target_sigmas.tolist():
        idx = int(torch.argmin((sigmas - s).abs()).item())
        raw.append(idx)
    raw[0] = T - 1
    raw[-1] = 0
    # Enforce strict monotonicity from T-1 down to 0 without skipping steps.
    for i in range(1, steps - 1):
        upper = raw[i - 1] - 1
        lower = steps - 1 - i
        raw[i] = max(lower, min(upper, raw[i]))
    ts = torch.tensor(raw, dtype=torch.long)
    if not (ts[1:] < ts[:-1]).all():
        raise ValueError('Karras DDIM timestep grid must strictly descend')
    return ts.to(device)


def ddim_indices(T, steps, spacing, device, alpha_bar=None):
    if type(steps) is not int or steps < 2:
        raise ValueError('DDIM requires at least two steps')
    if steps > T:
        raise ValueError('More inference than training timesteps')
    if spacing == 'karras':
        if alpha_bar is None:
            raise ValueError('karras DDIM spacing requires schedule alpha_bar')
        return _karras_ddim_indices(alpha_bar, steps, device)
    if spacing in POWER_GRIDS:
        if T != 1000:
            raise ValueError(f'{spacing} spacing requires 1000 training timesteps')
        exponent = _power_exponent(spacing, 'ddim', steps)
        i = torch.arange(steps, device='cpu', dtype=torch.float64)
        ts = (980 * (1 - i / (steps - 1)) ** exponent).round().long()
        if ts[0] != 980 or ts[-1] != 0 or not (ts[1:] < ts[:-1]).all():
            raise ValueError(f'{spacing} timestep grid must strictly descend from 980 to 0')
        return ts.to(device)
    if spacing == 'leading':
        ts = torch.arange(steps, device=device) * (T // steps)
    elif spacing == 'linspace':
        ts = torch.linspace(0, T - 1, steps, device=device).round().long()
    else:
        raise ValueError('spacing must be leading or linspace, karras, or a registered DDIM power grid')
    return ts.flip(0).long()


def _diffusion_sampling(cfg, device):
    diffusion = cfg['diffusion']
    sampling = cfg['sampling']
    timesteps = diffusion['timesteps']
    steps = sampling['steps']
    if type(timesteps) is not int or timesteps <= 0:
        raise ValueError('Diffusion timesteps must be a positive integer')
    if steps > timesteps:
        raise ValueError('More inference than training timesteps')

    schedule = DiffusionSchedule(diffusion, device)
    alpha = schedule.alpha_bar
    if not ((alpha > 0) & (alpha < 1)).all() or not (alpha[1:] < alpha[:-1]).all():
        raise ValueError('Diffusion cumulative alphas must strictly decrease within (0, 1)')
    sampler = sampling['sampler']
    if sampler in ('ddim', 'dpmpp2m_karras'):
        return schedule, ddim_indices(timesteps, steps, sampling['spacing'], device, alpha_bar=alpha), None

    if sampler == 'dpmpp2m':
        from diffusers import DPMSolverMultistepScheduler

        scheduler = DPMSolverMultistepScheduler(
            num_train_timesteps=timesteps,
            trained_betas=schedule.betas.cpu().numpy(),
            algorithm_type='dpmsolver++',
            solver_order=2,
            prediction_type='epsilon',
            thresholding=False,
            timestep_spacing='linspace',
            lambda_min_clipped=-5.1 if diffusion['schedule'] in ('cosine', 'shifted_cosine') else -float('inf'),
        )
    elif sampler == 'unipc':
        from diffusers import UniPCMultistepScheduler

        scheduler = UniPCMultistepScheduler(
            num_train_timesteps=timesteps,
            trained_betas=schedule.betas.cpu().numpy(),
            solver_order=2,
            prediction_type='epsilon',
            thresholding=False,
            timestep_spacing='linspace',
        )
    else:
        raise ValueError(f'Unknown diffusion sampler: {sampler}')

    scheduler.set_timesteps(steps, device=device)
    indices = scheduler.timesteps
    label = 'DPM++' if sampler == 'dpmpp2m' else sampler
    if (len(indices) != steps or not ((indices >= 0) & (indices < timesteps)).all()
            or not (indices[1:] < indices[:-1]).all()):
        raise ValueError(f'{label} timestep grid must be strictly descending with one in-range index per step')
    sigmas = scheduler.sigmas
    if not torch.isfinite(sigmas).all() or not (sigmas[1:] < sigmas[:-1]).all():
        raise ValueError(f'{label} sigma grid must be finite and strictly descending')
    return schedule, indices, scheduler


def validate_sampling(cfg):
    """Validate the configured sampler and its full schedule before inference."""
    budget = expected_nfe(cfg)
    if cfg['model']['name'] == 'diffusion':
        _diffusion_sampling(cfg, 'cpu')
    return budget


def flow_time_grid(steps, spacing, device):
    if spacing == 'quadratic_noise':
        # Materialize the same FP32 nodes selected in the GPU1 development comparison.
        uniform = torch.linspace(1, 0, steps + 1, device='cpu', dtype=torch.float32)
        return (1 - (1 - uniform).square()).to(device)
    if spacing in POWER_GRIDS:
        exponent = _power_exponent(spacing, 'heun', steps)
        i = torch.arange(steps + 1, device='cpu', dtype=torch.float64)
        grid = (1 - (i / steps) ** exponent).float()
        if grid[0] != 1 or grid[-1] != 0 or not (grid[1:] < grid[:-1]).all():
            raise ValueError(f'{spacing} time grid must strictly descend from 1 to 0')
        return grid.to(device)
    if spacing in ('shift_s2', 'shift_s3', 'shift_s05'):
        shift = {'shift_s2': 2.0, 'shift_s3': 3.0, 'shift_s05': 0.5}[spacing]
        u = torch.linspace(1, 0, steps + 1, device='cpu', dtype=torch.float64)
        grid = (shift * u / (1.0 + (shift - 1.0) * u)).float()
        grid[0] = 1.0
        grid[-1] = 0.0
        return grid.to(device)
    if spacing == 'cosine_grid':
        i = torch.arange(steps + 1, device='cpu', dtype=torch.float64)
        grid = (0.5 * (1.0 + torch.cos(math.pi * i / steps))).float()
        grid[0] = 1.0
        grid[-1] = 0.0
        return grid.to(device)
    return torch.linspace(1, 0, steps + 1, device=device, dtype=torch.float32)


@torch.no_grad()
def generate_latents(model, noise, cfg):
    budget = expected_nfe(cfg)
    name = cfg['model']['name']
    s = cfg['sampling']
    if name == 'vae':
        return model.decode(noise).float(), 1
    call = Counter(model, 50)
    x = noise.float()
    batch = len(x)
    if name == 'flow':
        grid = flow_time_grid(s['steps'], s.get('spacing'), x.device)
        sampler = s['sampler']
        if sampler in ('euler', 'heun', 'midpoint'):
            for t, t_next in zip(grid[:-1], grid[1:]):
                dt = t_next - t
                v = call(x, t.expand(batch)).float()
                if sampler == 'euler':
                    x = x + dt * v
                elif sampler == 'heun':
                    v_next = call(x + dt * v, t_next.expand(batch)).float()
                    x = x + dt * (v + v_next) / 2.0
                else:
                    t_mid = 0.5 * (t + t_next)
                    v_mid = call(x + 0.5 * dt * v, t_mid.expand(batch)).float()
                    x = x + dt * v_mid
        elif sampler in ('ab2', 'ab3'):
            # Variable-step Adams-Bashforth 2nd / 3rd order multistep (1 NFE/step -> 50 steps = 50 NFE).
            order = 2 if sampler == 'ab2' else 3
            hist_v = []
            hist_t = []
            for k in range(len(grid) - 1):
                t = grid[k]
                t_next = grid[k + 1]
                h = float((t_next - t).item())
                v = call(x, t.expand(batch)).float()
                hist_v.append(v)
                hist_t.append(float(t.item()))
                if len(hist_v) == 1:
                    x = x + h * v
                elif len(hist_v) == 2 or order == 2:
                    h_prev = hist_t[-1] - hist_t[-2]
                    r = h / (2.0 * h_prev)
                    x = x + h * ((1.0 + r) * hist_v[-1] - r * hist_v[-2])
                else:
                    t0 = hist_t[-1]
                    r1 = hist_t[-2] - t0
                    r2 = hist_t[-3] - t0
                    w0 = (h ** 3 / 3.0 - 0.5 * (r1 + r2) * h ** 2 + r1 * r2 * h) / (r1 * r2)
                    w1 = (h ** 3 / 3.0 - 0.5 * r2 * h ** 2) / (r1 * (r1 - r2))
                    w2 = (h ** 3 / 3.0 - 0.5 * r1 * h ** 2) / (r2 * (r2 - r1))
                    x = x + w0 * hist_v[-1] + w1 * hist_v[-2] + w2 * hist_v[-3]
                if len(hist_v) > order:
                    hist_v.pop(0)
                    hist_t.pop(0)
        else:
            raise ValueError(f'Unknown flow sampler: {sampler}')
    else:
        schedule, ts, scheduler = _diffusion_sampling(cfg, x.device)
        if scheduler is not None:
            for t in ts:
                eps = call(x, t.expand(batch)).float()
                x = scheduler.step(eps, t, x).prev_sample
        elif s['sampler'] == 'dpmpp2m_karras':
            # Native DPM-Solver++ 2M (Lu et al. 2022, Alg. 2) on any strictly descending discrete grid.
            prev_x0 = None
            prev_h = None
            for i, t in enumerate(ts):
                ab = schedule.alpha_bar[t].double()
                alpha_i = ab.sqrt()
                sigma_i = (1.0 - ab).sqrt()
                lam_i = torch.log(alpha_i / sigma_i)
                eps = call(x, t.expand(batch)).float()
                x0 = ((x.double() - sigma_i * eps.double()) / alpha_i).float()
                if i + 1 == len(ts):
                    x = x0
                    break
                ab_next = schedule.alpha_bar[ts[i + 1]].double()
                alpha_next = ab_next.sqrt()
                sigma_next = (1.0 - ab_next).sqrt()
                lam_next = torch.log(alpha_next / sigma_next)
                h = lam_next - lam_i
                if prev_x0 is None:
                    d_x0 = x0
                else:
                    r = float((prev_h / h).item())
                    d_x0 = (1.0 + 1.0 / (2.0 * r)) * x0 - (1.0 / (2.0 * r)) * prev_x0
                x = ((sigma_next / sigma_i) * x.double() + alpha_next * (1.0 - torch.exp(-h)) * d_x0.double()).float()
                prev_x0 = x0
                prev_h = h
        else:
            for i, t in enumerate(ts):
                a = schedule.alpha_bar[t]
                prev = schedule.alpha_bar[ts[i + 1]] if i + 1 < len(ts) else x.new_tensor(1.0)
                eps = call(x, t.expand(batch)).float()
                clean = (x - (1 - a).sqrt() * eps) / a.sqrt()
                x = prev.sqrt() * clean + (1 - prev).sqrt() * eps  # eta=0; no fresh noise
    if call.calls != budget:
        raise RuntimeError(f'Actual NFE {call.calls} differs from configured {budget}')
    if not torch.isfinite(x).all():
        raise FloatingPointError('Sampler produced NaN/Inf; do not filter samples')
    return x, call.calls
