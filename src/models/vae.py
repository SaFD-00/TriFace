"""Spatial diagonal-Gaussian beta-VAE. Input/output: normalized AE latent.
There are NO encoder-to-decoder skip connections; prior samples need no image.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .common import Residual, SpatialAttention, norm

class LatentVAE(nn.Module):
    def __init__(self, channels=(160,320,640), z_channels=32, blocks=2, heads=8, z_resolution=4):
        super().__init__()
        if len(channels)!=3: raise ValueError('Three levels: 16 -> 8 -> 4')
        if type(z_channels) is not int or z_channels <= 0:
            raise ValueError('VAE z_channels must be a positive integer')
        if type(blocks) is not int or blocks <= 0:
            raise ValueError('VAE blocks must be a positive integer')
        if type(z_resolution) is not int or z_resolution not in (4, 8):
            raise ValueError('VAE latent resolution must be 4 or 8')
        self.z_shape = (z_channels,z_resolution,z_resolution)
        self.stem = nn.Conv2d(16,channels[0],3,padding=1)
        self.enc = nn.ModuleList()
        for i,c in enumerate(channels):
            self.enc.append(nn.Sequential(*[Residual(c,c) for _ in range(blocks)]))
            if i<len(channels)-1:
                stride = 1 if i == 1 and z_resolution == 8 else 2
                self.enc.append(nn.Conv2d(c,channels[i+1],3,stride=stride,padding=1))
        self.enc_attn = SpatialAttention(channels[-1],heads)
        self.posterior = nn.Sequential(norm(channels[-1]),nn.SiLU(),nn.Conv2d(channels[-1],2*z_channels,1))
        self.z_in = nn.Conv2d(z_channels,channels[-1],3,padding=1)
        self.dec_attn = SpatialAttention(channels[-1],heads)
        self.dec = nn.ModuleList()
        for i in reversed(range(len(channels))):
            c=channels[i]
            self.dec.append(nn.Sequential(*[Residual(c,c) for _ in range(blocks)]))
            if i>0:
                upsample = nn.Identity() if i == 2 and z_resolution == 8 else nn.Upsample(scale_factor=2,mode='nearest')
                self.dec.append(nn.Sequential(upsample, nn.Conv2d(c,channels[i-1],3,padding=1)))
        self.output = nn.Sequential(norm(channels[0]),nn.SiLU(),nn.Conv2d(channels[0],16,3,padding=1))
        # Small initial posterior mean; variance starts near one, not zero.
        nn.init.normal_(self.posterior[-1].weight,std=0.01)
        nn.init.zeros_(self.posterior[-1].bias)
    def encode(self,x):
        h=self.stem(x)
        for layer in self.enc: h=layer(h)
        mu,lv=self.posterior(self.enc_attn(h)).float().chunk(2,dim=1)
        return mu,lv.clamp(-12.,8.)
    def decode(self,z):
        h=self.dec_attn(self.z_in(z))
        for layer in self.dec: h=layer(h)
        return self.output(h)
    def forward(self,x):
        mu,lv=self.encode(x)
        z=mu+(0.5*lv).exp()*torch.randn_like(mu)
        return self.decode(z),mu,lv

def vae_loss(x,recon,mu,logvar,beta):
    """(sum squared error + beta * sum KL)/4096, averaged over examples.
    Scaling BOTH terms by the same constant preserves handout beta semantics.
    """
    x,recon,mu,logvar = [v.float() for v in (x,recon,mu,logvar)]
    d=x[0].numel()
    rec=(recon-x).square().flatten(1).sum(1).mean()/d
    kl=(-.5*(1+logvar-mu.square()-logvar.exp())).flatten(1).sum(1).mean()
    loss=rec+beta*kl/d
    return loss, {'reconstruction_mse':rec.detach(),'kl_sum':kl.detach(),
                  'kl_per_input_element':(kl/d).detach(), 'beta':beta,
                  'posterior_mu_rms':mu.square().mean().sqrt().detach(),
                  'posterior_std_mean':(logvar*.5).exp().mean().detach()}
