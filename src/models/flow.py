"""Time-only DiT-style velocity network; no labels/text/CFG.
Independent blocks, adaLN-Zero, fixed 2-D positions. Original implementation of
published equations, not a copy of the full DiT project. See REFERENCES.md.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .common import TimeEmbedding, zero

def positions(grid,dim):
    if dim%4: raise ValueError('Position dimension must be divisible by four')
    y,x=torch.meshgrid(torch.arange(grid).float(),torch.arange(grid).float(),indexing='ij')
    f=torch.exp(-math.log(10000)*torch.arange(dim//4).float()/(dim//4))
    a=x.flatten()[:,None]*f; b=y.flatten()[:,None]*f
    return torch.cat((a.sin(),a.cos(),b.sin(),b.cos()),dim=1)[None]

class Attention(nn.Module):
    def __init__(self,dim,heads):
        super().__init__()
        if dim%heads: raise ValueError('dim must divide heads')
        self.heads=heads
        self.qkv=nn.Linear(dim,dim*3);self.proj=nn.Linear(dim,dim)
    def forward(self,x):
        b,n,d=x.shape
        q,k,v=self.qkv(x).view(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        y=F.scaled_dot_product_attention(q,k,v,dropout_p=0.)
        return self.proj(y.transpose(1,2).reshape(b,n,d))

class ModulatedBlock(nn.Module):
    def __init__(self,dim,heads,mlp_ratio):
        super().__init__()
        self.n1=nn.LayerNorm(dim,eps=1e-6,elementwise_affine=False)
        self.n2=nn.LayerNorm(dim,eps=1e-6,elementwise_affine=False)
        self.attn=Attention(dim,heads)
        self.mlp=nn.Sequential(nn.Linear(dim,dim*mlp_ratio),nn.GELU(approximate='tanh'),nn.Linear(dim*mlp_ratio,dim))
        self.mod=nn.Sequential(nn.SiLU(),nn.Linear(dim,6*dim))
    def forward(self,x,t):
        s1,b1,g1,s2,b2,g2=self.mod(t).chunk(6,dim=1)
        h=self.n1(x)*(1+s1[:,None])+b1[:,None]
        x=x+g1[:,None]*self.attn(h)
        h=self.n2(x)*(1+s2[:,None])+b2[:,None]
        return x+g2[:,None]*self.mlp(h)

class FlowTransformer(nn.Module):
    def __init__(self,dim=512,depth=10,heads=8,patch_size=2,mlp_ratio=4):
        super().__init__()
        if type(depth) is not int or depth <= 0:
            raise ValueError('Flow depth must be a positive integer')
        if type(patch_size) is not int or patch_size <= 0 or 16 % patch_size:
            raise ValueError('Flow patch_size must be a positive integer that divides the latent grid')
        self.patch=patch_size;self.grid=16//patch_size
        self.embed=nn.Conv2d(16,dim,patch_size,stride=patch_size)
        self.register_buffer('position',positions(self.grid,dim))
        self.time=TimeEmbedding(dim,scale=1000.)
        self.blocks=nn.ModuleList([ModulatedBlock(dim,heads,mlp_ratio) for _ in range(depth)])
        self.norm=nn.LayerNorm(dim,elementwise_affine=False,eps=1e-6)
        self.final_mod=nn.Sequential(nn.SiLU(),nn.Linear(dim,2*dim))
        self.out=nn.Linear(dim,16*patch_size**2)
        self.initialize()
    def initialize(self):
        for m in self.modules():
            if isinstance(m,nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.embed.weight.flatten(1));nn.init.zeros_(self.embed.bias)
        for m in (self.time.net[0],self.time.net[2]): nn.init.normal_(m.weight,std=.02)
        for block in self.blocks: zero(block.mod[-1])
        zero(self.final_mod[-1]);zero(self.out)
    def forward(self,x,t):
        h=self.embed(x).flatten(2).transpose(1,2)+self.position
        te=self.time(t)
        for block in self.blocks: h=block(h,te)
        scale,shift=self.final_mod(te).chunk(2,dim=1)
        h=self.norm(h)*(1+scale[:,None])+shift[:,None]
        p,g=self.patch,self.grid
        y=self.out(h).view(x.shape[0],g,g,16,p,p)
        return y.permute(0,3,1,4,2,5).reshape(x.shape[0],16,16,16)
