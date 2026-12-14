from __future__ import annotations
import torch, torch.nn as nn, torch.nn.functional as F

import staxpose_contract as _contract

from staxpose_rot import (staxpose_softplus as _staxpose_softplus, init_rotation_head_ as _init_rotation_head_)
from staxpose_transformer import (build_body25_adjacency, BodyFK, TimeEncoder,
                                 tril_ones, rel_time_from_dt, window_bin_hz,
                                 tail_pe_fourier, hand_anchor_mix)

class MHSAStd(nn.Module):
    def __init__(self, dim, heads, axis):
        super().__init__()
        assert dim % heads == 0 and axis in ("J","T")
        self.h=heads; self.dh=dim//heads; self.axis=axis; self.scale=self.dh**-0.5
        self.q=nn.Linear(dim,dim); self.k=nn.Linear(dim,dim)
        self.v=nn.Linear(dim,dim); self.o=nn.Linear(dim,dim)
    def _attn(self, x, bias):
        N,L,D=x.shape
        q=self.q(x).view(N,L,self.h,self.dh).transpose(1,2)
        k=self.k(x).view(N,L,self.h,self.dh).transpose(1,2)
        v=self.v(x).view(N,L,self.h,self.dh).transpose(1,2)
        attn=torch.matmul(q,k.transpose(-2,-1))*self.scale
        if bias is not None: attn=attn+bias
        attn=attn.softmax(-1)
        out=torch.matmul(attn,v).transpose(1,2).contiguous().view(N,L,D)
        return self.o(out)
    def forward(self, x, bias=None):
        B,T,J,D=x.shape
        if self.axis=="J":
            return self._attn(x.reshape(B*T,J,D), bias).reshape(B,T,J,D)
        else:
            xr=x.transpose(1,2).reshape(B*J,T,D)
            return self._attn(xr, None).reshape(B,J,T,D).transpose(1,2).contiguous()

class MLPStd(nn.Module):
    def __init__(self, dim, expansion=2):
        super().__init__(); h=dim*expansion
        self.fc1=nn.Linear(dim,h); self.fc2=nn.Linear(h,dim)
    def forward(self,x): return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))

class AttnBlockStd(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, axis):
        super().__init__()
        self.n1=nn.LayerNorm(dim); self.attn=MHSAStd(dim,heads,axis)
        self.n2=nn.LayerNorm(dim); self.mlp=MLPStd(dim,mlp_ratio)
    def forward(self,x,bias=None):
        x=x+self.attn(self.n1(x),bias=bias); x=x+self.mlp(self.n2(x)); return x

class DualStreamBlockStd(nn.Module):
    def __init__(self, dim, heads=4, mlp_ratio=2):
        super().__init__()
        self.st_spatial=AttnBlockStd(dim,heads,mlp_ratio,"J")
        self.st_temporal=AttnBlockStd(dim,heads,mlp_ratio,"T")
        self.ts_temporal=AttnBlockStd(dim,heads,mlp_ratio,"T")
        self.ts_spatial=AttnBlockStd(dim,heads,mlp_ratio,"J")
        self.fuse_a=nn.Linear(dim*2,dim); self.fuse_b=nn.Linear(dim,2)
    def forward(self,x,j_bias=None):
        f_st=self.st_temporal(self.st_spatial(x,bias=j_bias))
        f_ts=self.ts_spatial(self.ts_temporal(x),bias=j_bias)
        pair=torch.cat([f_st,f_ts],dim=-1)
        w=self.fuse_b(F.gelu(self.fuse_a(pair),approximate="tanh")).softmax(-1)
        return f_st*w[...,0:1]+f_ts*w[...,1:2]

class StaxposeTransformerStd(nn.Module):
    def __init__(self, T=None, J=None, d=192, heads=4, depth=5, mlp_ratio=2,
                 sigma: float | None = _contract.SIGMA,
                 num_rot=24, num_ext=2, n_hops=3, use_img_feat=True,
                 use_tail: bool = True, use_hist_state: bool = True):
        super().__init__()
        if T is None:
            T = _contract.Shapes().T
        if J is None:
            J = _contract.Shapes().K
        s=_contract.Shapes()
        self.T,self.J,self.d=T,J,d; self.num_rot=num_rot; self.num_ext=num_ext
        self.use_img_feat=use_img_feat
        self.use_tail=use_tail; self.use_hist_state=use_hist_state
        self.total_tokens=J+num_ext+(s.TAIL_N if use_tail else 0)
        if use_tail and self.total_tokens != _contract.TEMPORAL_TOKENS:
            raise _contract.ContractViolation(
                f"token grid {self.total_tokens} != contract TEMPORAL_TOKENS "
                f"{_contract.TEMPORAL_TOKENS}")
        self.in_proj=nn.Linear(4,d); self.bbox_proj=nn.Linear(4,d)
        if use_img_feat:
            self.img_proj=nn.Linear(d,d)
            nn.init.zeros_(self.img_proj.weight); nn.init.zeros_(self.img_proj.bias)
        if use_tail:
            self.tail_proj=nn.Linear(129,d)
            self.type_tail=nn.Parameter(torch.zeros(1,1,1,d))
            nn.init.trunc_normal_(self.type_tail,std=0.02)
        if use_hist_state:
            self.hist_proj=nn.Linear(2,d)
            nn.init.zeros_(self.hist_proj.weight); nn.init.zeros_(self.hist_proj.bias)
        self.time_enc=TimeEncoder(d)
        self.register_buffer("_tril",tril_ones(T),persistent=False)
        pe_j=torch.zeros(1,1,self.total_tokens,d)
        nn.init.trunc_normal_(pe_j,std=0.02)
        if use_tail:
            pe_j[:,:,J+num_ext:,:]=tail_pe_fourier(d).view(1,1,s.TAIL_N,d)
        self.pe_j=nn.Parameter(pe_j)
        self.type_body=nn.Parameter(torch.zeros(1,1,1,d)); self.type_ext=nn.Parameter(torch.zeros(1,1,1,d))
        nn.init.trunc_normal_(self.type_body,std=0.02); nn.init.trunc_normal_(self.type_ext,std=0.02)
        adj=build_body25_adjacency(J); full=torch.zeros(self.total_tokens,self.total_tokens); full[:J,:J]=adj
        hops,reach=[],full.clone()
        for _ in range(n_hops): hops.append((reach>0).float()); reach=reach@full
        self.register_buffer("hop_masks",torch.stack(hops,0)); self.hop_gamma=nn.Parameter(torch.zeros(n_hops))
        self.sct=sigma is not None
        if sigma is not None:
            from sct_std import make_sct_blocks_std
            self.blocks=make_sct_blocks_std(d,T,heads,depth,mlp_ratio,sigma)
            import math as _math
            f=max(1,_math.ceil(T*sigma))
            self.sct_f=f
            self.freq_enc=TimeEncoder(d,zero_init=True)
            self.fid_stream=nn.Parameter(torch.zeros(2,d))
        else:
            self.blocks=nn.ModuleList([DualStreamBlockStd(d,heads,mlp_ratio) for _ in range(depth)])
        self.final_norm=nn.LayerNorm(d); self.final_proj=nn.Linear(d,d)
        self.head_kpt=nn.Linear(d,3); self.head_vel=nn.Linear(d,3)
        self.rot_mix=nn.Parameter(torch.empty(num_rot,J)); nn.init.trunc_normal_(self.rot_mix,std=0.05)
        self.head_rot=nn.Linear(d,6); self.head_trans=nn.Linear(d,3); self.fk=BodyFK()
        _init_rotation_head_(self.head_rot)
        self.head_sigma=nn.Linear(d,3); self.head_vis=nn.Linear(d,3)
        self.register_buffer("hand_box_mix", hand_anchor_mix(J), persistent=False)
        self.head_hand_box=nn.Linear(d,3)
    def _j_bias(self): return (self.hop_gamma.view(-1,1,1)*self.hop_masks).sum(0)
    def fold_export_constants(self):
        self._export_folded = True
        return self
    def bake_tail_standardization(self, mean, inv_std):
        if not self.use_tail:
            raise ValueError("bake_tail_standardization on a use_tail=False build")
        want = (1, 129, 1, _contract.Shapes().TAIL_N)
        if tuple(mean.shape) != want or tuple(inv_std.shape) != want:
            raise ValueError(f"tail standardization constants must be {want}; got "
                             f"{tuple(mean.shape)} / {tuple(inv_std.shape)}")
        self.register_buffer("_tail_std_mean", mean.float().clone(), persistent=False)
        self.register_buffer("_tail_std_inv_std", inv_std.float().clone(), persistent=False)
        return self
    def forward(self, hist_kpt, hist_cnf, hist_bbox, ext_summaries, img_feat=None,
                tail_dct=None, hist_state=None, hist_dt=None):
        body=self.in_proj(torch.cat([hist_kpt,hist_cnf.unsqueeze(-1)],dim=-1))
        body=body+self.bbox_proj(hist_bbox).unsqueeze(2)+self.type_body
        if self.use_img_feat:
            if img_feat is None:
                raise ValueError(
                    "img_feat is required when use_img_feat=True (the contract declares "
                    "5 inputs for this variant).")
            body = body + self.img_proj(img_feat)
        elif img_feat is not None:
            raise ValueError(
                "img_feat was passed to a model built with use_img_feat=False; it would "
                "be silently ignored.")
        if hist_dt is None:
            raise ValueError(
                "hist_dt (B,T,1) is a required v8.0.0 contract input — the seconds "
                "between consecutive history slots; feed 1/fps for a regular stream.")
        if self.use_hist_state:
            if hist_state is None:
                raise ValueError(
                    "hist_state (1,T,J,2) is a required v7.0.0 contract input; feed "
                    "zeros to opt out semantically, never omit the tensor.")
            body=body+self.hist_proj(hist_state)
        elif hist_state is not None:
            raise ValueError("hist_state passed to a use_hist_state=False build "
                             "would be silently ignored.")
        ext=ext_summaries+self.type_ext
        if self.use_tail:
            if tail_dct is None:
                raise ValueError(
                    "tail_dct (1,129,1,TAIL_N) is a required v7.0.0 contract input; "
                    "feed standardized zeros to opt out semantically.")
            if getattr(self, "_tail_std_mean", None) is not None:
                tail_dct=(tail_dct-self._tail_std_mean)*self._tail_std_inv_std
            tail=self.tail_proj(tail_dct.permute(0,2,3,1))+self.type_tail
            tail=tail.expand(-1,self.T,-1,-1)
            x=torch.cat([body,ext,tail],dim=2)
        elif tail_dct is not None:
            raise ValueError("tail_dct passed to a use_tail=False build, "
                             "which takes no tail.")
        else:
            x=torch.cat([body,ext],dim=2)
        pe_t=self.time_enc(rel_time_from_dt(hist_dt,self._tril)).unsqueeze(2)
        x=x+pe_t+self.pe_j
        jb=self._j_bias()
        if self.sct:
            fid=self.freq_enc(window_bin_hz(hist_dt,self.sct_f,self.T))
            freq_id=((fid+self.fid_stream[0]).unsqueeze(2),
                     (fid+self.fid_stream[1]).unsqueeze(2))
        for i,blk in enumerate(self.blocks):
            x=blk(x,j_bias=jb,freq_id=freq_id) if (i==0 and self.sct) else blk(x,j_bias=jb)
        x=self.final_proj(self.final_norm(x))
        body_feat=x[:,:,:self.J,:]
        refined=self.head_kpt(body_feat).permute(0,3,1,2).contiguous()
        velocity=self.head_vel(body_feat).permute(0,3,1,2).contiguous()
        rot_feat=torch.matmul(self.rot_mix,body_feat)
        rot6_std=self.head_rot(rot_feat)
        rotations=rot6_std.permute(0,2,3,1).flatten(1,2).unsqueeze(-1)
        translation=self.head_trans(body_feat.mean(dim=2,keepdim=True)).permute(0,3,1,2).contiguous()
        rot6_nchw=rot6_std.permute(0,3,1,2).contiguous()
        fk_joints=self.fk(rot6_nchw, translation)
        hb_feat=torch.matmul(self.hand_box_mix,body_feat)
        hand_box_next=self.head_hand_box(hb_feat).permute(0,3,1,2).contiguous()
        refined_sigma=_staxpose_softplus(self.head_sigma(body_feat), eps=1e-3).permute(0,3,1,2).contiguous()
        refined_vis=self.head_vis(body_feat).softmax(-1).permute(0,3,1,2).contiguous()
        return refined, rotations, translation, velocity, fk_joints, hand_box_next, refined_sigma, refined_vis
