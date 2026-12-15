import math
import torch
from .models.vae import vae_loss


class DiffusionSchedule:
    def __init__(self, options, device='cpu'):
        T = options['timesteps']
        kind = options['schedule']
        if kind in ('cosine', 'shifted_cosine'):
            s = options.get('cosine_s', 0.008)
            u = torch.linspace(0, 1, T + 1, dtype=torch.float64)
            f = torch.cos((u + s) / (1 + s) * math.pi / 2).square()
            alpha_bar_0 = (f / f[0]).clamp(1e-8, 1.0 - 1e-8)
            if kind == 'shifted_cosine':
                shift = float(options.get('logsnr_shift', 0.0))
                if not math.isfinite(shift):
                    raise ValueError('diffusion.logsnr_shift must be finite')
                log_snr = torch.log(alpha_bar_0[1:] / (1.0 - alpha_bar_0[1:])) + shift
                ab = torch.sigmoid(log_snr).clamp(1e-7, 1.0 - 1e-7)
                ab_prev = torch.cat((torch.ones(1, dtype=torch.float64), ab[:-1]))
                betas = (1.0 - ab / ab_prev).clamp(1e-6, 0.999)
            else:
                betas = (1 - f[1:] / f[:-1]).clamp(max=0.999)
        elif kind == 'linear':
            betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
        else:
            raise ValueError('Unknown schedule')
        self.betas = betas.float().to(device)
        self.alpha_bar = (1 - betas).cumprod(0).float().to(device)

    def noisy(self, x, noise, t):
        a = self.alpha_bar[t].view(-1, 1, 1, 1)
        return a.sqrt() * x + (1 - a).sqrt() * noise


def min_snr_weight(alpha_bar, t, gamma):
    snr = alpha_bar[t] / (1 - alpha_bar[t]).clamp_min(1e-12)
    if gamma is None:
        return torch.ones_like(snr)
    if type(gamma) not in (int, float) or not math.isfinite(gamma) or gamma <= 0:
        raise ValueError('Min-SNR gamma must be finite and positive')
    return snr.clamp(max=float(gamma)) / snr.clamp_min(1e-12)


def diffusion_loss_weight(alpha_bar, t, options):
    weighting = options.get('loss_weighting', 'default')
    if weighting == 'default':
        return min_snr_weight(alpha_bar, t, options['min_snr_gamma'])
    snr = alpha_bar[t] / (1 - alpha_bar[t]).clamp_min(1e-12)
    if weighting == 'soft_min_snr':
        gamma = options.get('min_snr_gamma')
        if gamma is None:
            gamma = 5.0
        if type(gamma) not in (int, float) or not math.isfinite(gamma) or gamma <= 0:
            raise ValueError('soft_min_snr requires finite positive min_snr_gamma')
        return float(gamma) / (snr + float(gamma))
    if weighting == 'p2':
        p2_gamma = options.get('p2_gamma', 0.5)
        if type(p2_gamma) not in (int, float) or not math.isfinite(p2_gamma) or p2_gamma < 0:
            raise ValueError('diffusion.p2_gamma must be finite and nonnegative')
        return (1.0 + snr).pow(-float(p2_gamma))
    raise ValueError(f'Unknown diffusion loss_weighting: {weighting}')


def flow_times(n, device, options):
    kind = options['time_distribution']
    if kind == 'uniform':
        return torch.rand(n, device=device)
    if kind == 'logit_normal':
        mean, std = options['logit_mean'], options['logit_std']
        if type(std) not in (int, float) or not math.isfinite(std) or std <= 0:
            raise ValueError('Flow logit_std must be finite and positive')
        if type(mean) not in (int, float) or not math.isfinite(mean):
            raise ValueError('Flow logit_mean must be finite')
        return (torch.randn(n, device=device) * std + mean).sigmoid()
    if kind == 'mode':
        # SD3 mode sampling (Esser et al., ICML 2024): concentrates mass around middle/detail regions.
        s = float(options.get('mode_scale', 1.29))
        if not math.isfinite(s) or not -1.0 <= s <= 2.0:
            raise ValueError('Flow mode_scale must be finite and in [-1, 2]')
        u = torch.rand(n, device=device)
        return (1.0 - u - s * (torch.cos(math.pi * 0.5 * u).square() - 1.0 + u)).clamp(1e-5, 1.0 - 1e-5)
    raise ValueError(f'Unknown flow time distribution: {kind}')


class Objective:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.name = cfg['model']['name']
        self.schedule = DiffusionSchedule(cfg['diffusion'], device) if self.name == 'diffusion' else None

    def __call__(self, model, x, step=None):
        if self.name == 'vae':
            c = self.cfg['vae']
            beta = c['beta']
            if step is not None:
                # The training schedule anneals KL. Validation compares at the final beta.
                fraction = min(1.0, step / max(1, c['kl_warmup_steps']))
                beta = c['beta_start'] + (beta - c['beta_start']) * fraction
            recon, mu, lv = model(x)
            return vae_loss(x, recon, mu, lv, beta)
        if self.name == 'diffusion':
            t = torch.randint(len(self.schedule.alpha_bar), (len(x),), device=x.device)
            noise = torch.randn_like(x)
            xt = self.schedule.noisy(x, noise, t)
            error = (model(xt, t).float() - noise).square().flatten(1).mean(1)
            weights = diffusion_loss_weight(self.schedule.alpha_bar, t, self.cfg['diffusion'])
            loss = (weights * error).mean()
            return loss, {'epsilon_mse': error.mean().detach(), 'weighted_mse': loss.detach()}
        t = flow_times(len(x), x.device, self.cfg['flow'])
        noise = torch.randn_like(x)
        s = t[:, None, None, None]
        xt = (1 - s) * x + s * noise
        loss = (model(xt, t).float() - (noise - x)).square().mean()
        return loss, {'velocity_mse': loss.detach(), 'time_mean': t.mean().detach()}
