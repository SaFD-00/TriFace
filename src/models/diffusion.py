"""Unconditional epsilon U-Net. Residual scale/shift time conditioning.
Explicit level indexing handles repeated channel multipliers correctly.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .common import Residual, SpatialAttention, TimeEmbedding, norm, zero

class Stage(nn.Module):
    def __init__(self, ci, co, n, td, attention, heads, dropout):
        super().__init__()
        self.blocks=nn.ModuleList([Residual(ci if i==0 else co,co,td,dropout,True) for i in range(n)])
        self.attn=nn.ModuleList([SpatialAttention(co,heads) if attention else nn.Identity() for _ in range(n)])
    def forward(self,x,t):
        for rb,attn in zip(self.blocks,self.attn): x=attn(rb(x,t))
        return x

class UNet(nn.Module):
    def __init__(self, channels=(160,320,480), blocks=2, heads=8,
                 attention_resolutions=(8,4), dropout=0.):
        super().__init__()
        if type(blocks) is not int or blocks <= 0:
            raise ValueError('Diffusion blocks must be a positive integer')
        self.time=TimeEmbedding(channels[0]*4)
        td=channels[0]*4
        self.stem=nn.Conv2d(16,channels[0],3,padding=1)
        self.down=nn.ModuleList(); self.downsample=nn.ModuleList()
        ch=channels[0]
        for i,c in enumerate(channels):
            self.down.append(Stage(ch,c,blocks,td,16//2**i in attention_resolutions,heads,dropout))
            self.downsample.append(nn.Conv2d(c,c,3,stride=2,padding=1) if i<len(channels)-1 else nn.Identity())
            ch=c
        self.mid1=Residual(ch,ch,td,dropout,True)
        self.midattn=SpatialAttention(ch,heads)
        self.mid2=Residual(ch,ch,td,dropout,True)
        self.up=nn.ModuleList();self.upsample=nn.ModuleList()
        for i in reversed(range(len(channels))):
            c=channels[i]
            self.up.append(Stage(ch+c,c,blocks+1,td,16//2**i in attention_resolutions,heads,dropout))
            self.upsample.append(nn.Sequential(nn.Upsample(scale_factor=2,mode='nearest'),
                                               nn.Conv2d(c,c,3,padding=1)) if i>0 else nn.Identity())
            ch=c
        self.output=nn.Sequential(norm(ch),nn.SiLU(),zero(nn.Conv2d(ch,16,3,padding=1)))
    def forward(self,x,t):
        te=self.time(t);h=self.stem(x);skips=[]
        for stage,down in zip(self.down,self.downsample):
            h=stage(h,te);skips.append(h);h=down(h)
        h=self.mid2(self.midattn(self.mid1(h,te)),te)
        for stage,up in zip(self.up,self.upsample):
            skip=skips.pop()
            if h.shape[-2:]!=skip.shape[-2:]: raise RuntimeError('U-Net skip shape mismatch')
            h=up(stage(torch.cat((h,skip),dim=1),te))
        return self.output(h)
