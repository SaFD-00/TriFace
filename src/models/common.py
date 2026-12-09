"""Original small blocks implementing standard residual/attention equations.
Design sources: DDPM/ADM and DiT; see REFERENCES.md. No source weights are used.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

def norm(c):
    return nn.GroupNorm(math.gcd(32, c), c, eps=1e-6)

def zero(module):
    for p in module.parameters(): nn.init.zeros_(p)
    return module

def time_features(t, dim=256):
    freq = torch.exp(-math.log(10000) * torch.arange(dim//2, device=t.device).float()/(dim//2))
    phase = t.float()[:, None] * freq[None]
    return torch.cat((phase.cos(), phase.sin()), dim=1)

class TimeEmbedding(nn.Module):
    def __init__(self, dim, input_dim=256, scale=1.):
        super().__init__()
        self.input_dim, self.scale = input_dim, scale
        self.net = nn.Sequential(nn.Linear(input_dim,dim),nn.SiLU(),nn.Linear(dim,dim))
    def forward(self,t): return self.net(time_features(t*self.scale,self.input_dim))

class Residual(nn.Module):
    def __init__(self, ci, co, time_dim=None, dropout=0., zero_last=False):
        super().__init__()
        self.n1, self.n2 = norm(ci), norm(co)
        self.c1, self.c2 = nn.Conv2d(ci,co,3,padding=1), nn.Conv2d(co,co,3,padding=1)
        self.skip = nn.Conv2d(ci,co,1) if ci!=co else nn.Identity()
        self.drop = nn.Dropout(dropout)
        self.time = nn.Sequential(nn.SiLU(),nn.Linear(time_dim,2*co)) if time_dim else None
        if zero_last: zero(self.c2)
    def forward(self,x,t=None):
        h = self.c1(F.silu(self.n1(x)))
        h = self.n2(h)
        if self.time is not None:
            if t is None: raise ValueError('Missing timestep embedding')
            scale,shift = self.time(t).chunk(2,dim=1)
            h = h*(1+scale[:,:,None,None])+shift[:,:,None,None]
        return self.skip(x)+self.c2(self.drop(F.silu(h)))

class SpatialAttention(nn.Module):
    def __init__(self, c, heads=8, zero_out=True):
        super().__init__()
        if c%heads: raise ValueError('Channels must be divisible by heads')
        self.heads = heads
        self.norm, self.qkv = norm(c), nn.Conv2d(c,3*c,1)
        self.out = nn.Conv2d(c,c,1)
        if zero_out: zero(self.out)
    def forward(self,x):
        b,c,h,w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b,3,self.heads,c//self.heads,h*w)
        q,k,v = qkv.permute(1,0,2,4,3).unbind(0)
        y = F.scaled_dot_product_attention(q,k,v,dropout_p=0.)
        return x+self.out(y.transpose(-1,-2).reshape(b,c,h,w))
