"""Shared samplers for final generation AND diagnostics. Actual forward-call counter.
No guidance, rejection, truncation, latent clipping or dynamic thresholding.
"""
import torch
from .objectives import DiffusionSchedule

class Counter:
    def __init__(self,model,limit=50):self.model=model;self.calls=0;self.limit=limit
    def __call__(self,*args):
        if self.calls>=self.limit:raise RuntimeError('NFE budget exceeded')
        self.calls+=1
        return self.model(*args)

def supports_explicit_spacing(sampler, spacing):
    if sampler == 'ddim':
        return spacing in ('leading', 'linspace')
    if sampler == 'dpmpp2m':
        return spacing == 'linspace'
    return sampler == 'heun' and spacing == 'quadratic_noise'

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
        # Older diffusion presets inherit DDIM leading spacing.
        sampling['spacing'] = 'linspace'
    elif (sampler == 'euler' and cfg['sampling']['sampler'] == 'heun'
          and sampling['spacing'] == 'quadratic_noise'):
        # Flow Euler uses the uniform grid represented by legacy leading metadata.
        sampling['spacing'] = 'leading'
    return sampling

def expected_nfe(cfg):
    """Validate the budget using the model name and sampling metadata alone."""
    name = cfg['model']['name']
    sampler = cfg['sampling']['sampler']
    steps = cfg['sampling']['steps']
    if cfg['sampling'].get('spacing') == 'quadratic_noise' and (name != 'flow' or sampler != 'heun'):
        raise ValueError('quadratic_noise spacing requires Flow Heun')
    if type(steps) is not int or steps <= 0:
        raise ValueError('steps must be a positive integer')
    if name == 'vae':
        if sampler != 'vae' or steps != 1:
            raise ValueError('VAE requires one decoder pass')
        return 1
    if name not in ('diffusion', 'flow'):
        raise ValueError(f'Unknown model: {name}')
    if name == 'diffusion' and sampler not in ('ddim', 'dpmpp2m'):
        raise ValueError('Unknown diffusion sampler')
    if sampler == 'ddim' and steps < 2:
        raise ValueError('DDIM requires at least two steps')
    if name == 'flow' and sampler not in ('euler', 'heun'):
        raise ValueError('Unknown flow solver')
    n = steps * (2 if sampler == 'heun' else 1)
    if n > 50:
        raise ValueError(f'{n} NFE > 50; reducing steps silently is not allowed')
    return n

def initial_noise(model,cfg,ids,seed,device):
    shape=model.z_shape if cfg['model']['name']=='vae' else (16,16,16)
    # Per-image CPU seeds keep the initial Gaussian independent of generation batch size.
    tensors=[]
    for i in ids:
        g=torch.Generator(device='cpu').manual_seed(int(seed)+int(i))
        tensors.append(torch.randn(shape,generator=g))
    return torch.stack(tensors).to(device)

def validate_seed_range(seed,count):
    """Validate the consecutive per-image seeds passed to torch.Generator."""
    if (type(seed) is not int or type(count) is not int or count<1
            or seed<-(2**63) or seed+count>2**64):
        raise ValueError('Image seeds must fit the PyTorch generator range')

def seed_ranges_overlap(first_seed,first_count,second_seed,second_count):
    validate_seed_range(first_seed,first_count)
    validate_seed_range(second_seed,second_count)
    # The CPU generator's random draws alias seeds with the same low 32 bits.
    period=2**32
    offset=(second_seed-first_seed)%period
    return offset<first_count or (-offset)%period<second_count

def ddim_indices(T,steps,spacing,device):
    if type(steps) is not int or steps < 2:raise ValueError('DDIM requires at least two steps')
    if steps>T:raise ValueError('More inference than training timesteps')
    if spacing=='leading': ts=torch.arange(steps,device=device)*(T//steps)
    elif spacing=='linspace': ts=torch.linspace(0,T-1,steps,device=device).round().long()
    else:raise ValueError('spacing must be leading or linspace')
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
    if sampling['sampler'] == 'ddim':
        return schedule, ddim_indices(timesteps, steps, sampling['spacing'], device), None

    from diffusers import DPMSolverMultistepScheduler

    # Scheduler only; its cosine stability cutoff can create duplicate timesteps.
    scheduler = DPMSolverMultistepScheduler(
        num_train_timesteps=timesteps,
        trained_betas=schedule.betas.cpu().numpy(),
        algorithm_type='dpmsolver++',
        solver_order=2,
        prediction_type='epsilon',
        thresholding=False,
        timestep_spacing='linspace',
        lambda_min_clipped=-5.1 if diffusion['schedule'] == 'cosine' else -float('inf'),
    )
    scheduler.set_timesteps(steps, device=device)
    indices = scheduler.timesteps
    if (len(indices) != steps or not ((indices >= 0) & (indices < timesteps)).all()
            or not (indices[1:] < indices[:-1]).all()):
        raise ValueError('DPM++ timestep grid must be strictly descending with one in-range index per step')
    sigmas = scheduler.sigmas
    if not torch.isfinite(sigmas).all() or not (sigmas[1:] < sigmas[:-1]).all():
        raise ValueError('DPM++ sigma grid must be finite and strictly descending')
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
    return torch.linspace(1, 0, steps + 1, device=device, dtype=torch.float32)

@torch.no_grad()
def generate_latents(model,noise,cfg):
    budget=expected_nfe(cfg);name=cfg['model']['name'];s=cfg['sampling']
    if name=='vae':return model.decode(noise).float(),1
    call=Counter(model,50);x=noise.float();batch=len(x)
    if name=='flow':
        grid=flow_time_grid(s['steps'],s.get('spacing'),x.device)
        for t,t_next in zip(grid[:-1],grid[1:]):
            dt=t_next-t;v=call(x,t.expand(batch)).float()
            if s['sampler']=='euler':x=x+dt*v
            else:
                v_next=call(x+dt*v,t_next.expand(batch)).float()
                x=x+dt*(v+v_next)/2
    else:
        schedule,ts,scheduler=_diffusion_sampling(cfg,x.device)
        if scheduler is not None:
            for t in ts:
                eps=call(x,t.expand(batch)).float()
                x=scheduler.step(eps,t,x).prev_sample
        else:
            for i,t in enumerate(ts):
                a=schedule.alpha_bar[t]
                prev=schedule.alpha_bar[ts[i+1]] if i+1<len(ts) else x.new_tensor(1.)
                eps=call(x,t.expand(batch)).float()
                clean=(x-(1-a).sqrt()*eps)/a.sqrt()
                x=prev.sqrt()*clean+(1-prev).sqrt()*eps  # eta=0; no fresh noise
    if call.calls!=budget:raise RuntimeError(f'Actual NFE {call.calls} differs from configured {budget}')
    if not torch.isfinite(x).all():raise FloatingPointError('Sampler produced NaN/Inf; do not filter samples')
    return x,call.calls
