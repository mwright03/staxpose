from __future__ import annotations
import math, torch, torch.nn as nn, torch.nn.functional as F
from staxpose_transformer_std import AttnBlockStd, MLPStd

def build_dct_matrix(T, f):
    n=torch.arange(T,dtype=torch.float32); k=torch.arange(f,dtype=torch.float32)
    C=torch.cos(math.pi*(2.0*n[None,:]+1.0)*k[:,None]/(2.0*T))
    alpha=torch.full((f,),math.sqrt(2.0/T))
    if f>0: alpha[0]=math.sqrt(1.0/T)
    return alpha[:,None]*C

class SpectralTemporalMixStd(nn.Module):
    def __init__(self, dim, T, sigma, heads):
        super().__init__()
        f=max(1,math.ceil(T*sigma)); self.h=heads; self.dk=dim//heads; self.scale=self.dk**-0.5
        C=build_dct_matrix(T,f)
        self.register_buffer("C",C,persistent=False)
        self.register_buffer("Ct",C.t().contiguous(),persistent=False)
        self.q=nn.Linear(dim,dim); self.k=nn.Linear(dim,dim); self.v=nn.Linear(dim,dim); self.o=nn.Linear(dim,dim)
    def forward(self, x, freq_id=None):
        B,T,J,D=x.shape
        comp=torch.matmul(x.permute(0,2,3,1),self.Ct).permute(0,3,1,2)
        if freq_id is not None:
            comp=comp+freq_id
        f=comp.shape[1]
        xr=comp.permute(0,2,1,3).reshape(B*J,f,D)
        q=self.q(xr).view(B*J,f,self.h,self.dk).transpose(1,2)
        k=self.k(xr).view(B*J,f,self.h,self.dk).transpose(1,2)
        v=self.v(xr).view(B*J,f,self.h,self.dk).transpose(1,2)
        attn=torch.matmul(q,k.transpose(-2,-1))*self.scale
        attn=attn.softmax(-1)
        out=torch.matmul(attn,v).transpose(1,2).contiguous().view(B*J,f,D)
        out=self.o(out).reshape(B,J,f,D).permute(0,2,1,3)
        return torch.matmul(out.permute(0,2,3,1),self.C).permute(0,3,1,2)

class SpectralTemporalBlockStd(nn.Module):
    def __init__(self, dim, T, sigma, heads, mlp_ratio):
        super().__init__()
        self.n1=nn.LayerNorm(dim); self.mix=SpectralTemporalMixStd(dim,T,sigma,heads)
        self.n2=nn.LayerNorm(dim); self.mlp=MLPStd(dim,mlp_ratio)
    def forward(self,x,freq_id=None):
        x=x+self.mix(self.n1(x),freq_id=freq_id); x=x+self.mlp(self.n2(x)); return x

class SCTBlockStd(nn.Module):
    def __init__(self, dim, T, sigma, heads=4, mlp_ratio=2):
        super().__init__()
        self.st_spatial=AttnBlockStd(dim,heads,mlp_ratio,"J")
        self.st_temporal=SpectralTemporalBlockStd(dim,T,sigma,heads,mlp_ratio)
        self.ts_temporal=SpectralTemporalBlockStd(dim,T,sigma,heads,mlp_ratio)
        self.ts_spatial=AttnBlockStd(dim,heads,mlp_ratio,"J")
        self.fuse_a=nn.Linear(dim*2,dim); self.fuse_b=nn.Linear(dim,2)
    def forward(self,x,j_bias=None,freq_id=None):
        fid_st,fid_ts=(None,None) if freq_id is None else freq_id
        f_st=self.st_temporal(self.st_spatial(x,bias=j_bias),freq_id=fid_st)
        f_ts=self.ts_spatial(self.ts_temporal(x,freq_id=fid_ts),bias=j_bias)
        pair=torch.cat([f_st,f_ts],dim=-1)
        w=self.fuse_b(F.gelu(self.fuse_a(pair),approximate="tanh")).softmax(-1)
        return f_st*w[...,0:1]+f_ts*w[...,1:2]

def make_sct_blocks_std(dim, T, heads, depth, mlp_ratio, sigma):
    return nn.ModuleList([SCTBlockStd(dim,T,sigma,heads,mlp_ratio) for _ in range(depth)])
