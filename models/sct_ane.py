from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_dct_matrix(T: int, f: int) -> torch.Tensor:
    n = torch.arange(T, dtype=torch.float32)
    k = torch.arange(f, dtype=torch.float32)
    C = torch.cos(math.pi * (2.0 * n[None, :] + 1.0) * k[:, None] / (2.0 * T))
    alpha = torch.full((f,), math.sqrt(2.0 / T))
    if f > 0:
        alpha[0] = math.sqrt(1.0 / T)
    return alpha[:, None] * C


def make_sct_blocks(mod, dim, T, heads, depth, mlp_ratio, sigma):
    LayerNormANE = mod.LayerNormANE
    AttnBlock = mod.AttnBlock
    MLP_ANE = mod.MLP_ANE

    class SpectralTemporalMix(nn.Module):
        def __init__(self, dim, T, sigma, heads):
            super().__init__()
            f = max(1, math.ceil(T * sigma))
            self.h, self.dk = heads, dim // heads
            self.scale = self.dk ** -0.5
            C = build_dct_matrix(T, f)
            self.register_buffer("C", C, persistent=False)
            self.register_buffer("Ct", C.t().contiguous(), persistent=False)
            self.q = nn.Conv2d(dim, dim, 1); self.k = nn.Conv2d(dim, dim, 1)
            self.v = nn.Conv2d(dim, dim, 1); self.o = nn.Conv2d(dim, dim, 1)

        def forward(self, x, freq_id=None):
            comp = torch.matmul(x.permute(0, 1, 3, 2), self.Ct).permute(0, 1, 3, 2)
            if freq_id is not None:
                comp = comp + freq_id
            q = self.q(comp); k = self.k(comp); v = self.v(comp)
            outs = []
            for i in range(self.h):
                s, e = i * self.dk, (i + 1) * self.dk
                qh, kh, vh = q[:, s:e], k[:, s:e], v[:, s:e]
                attn = torch.einsum("bdtj,bdkj->bjtk", qh, kh) * self.scale
                attn = attn.softmax(dim=-1)
                oh = torch.einsum("bjtk,bdkj->bdtj", attn, vh)
                outs.append(oh)
            out = self.o(torch.cat(outs, dim=1))
            return torch.matmul(out.permute(0, 1, 3, 2), self.C).permute(0, 1, 3, 2)

    class SpectralTemporalBlock(nn.Module):
        def __init__(self, dim, T, sigma, heads, mlp_ratio):
            super().__init__()
            self.n1 = LayerNormANE(dim); self.mix = SpectralTemporalMix(dim, T, sigma, heads)
            self.n2 = LayerNormANE(dim); self.mlp = MLP_ANE(dim, expansion=mlp_ratio)

        def forward(self, x, freq_id=None):
            x = x + self.mix(self.n1(x), freq_id=freq_id)
            x = x + self.mlp(self.n2(x))
            return x

    class SCTBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.st_spatial = AttnBlock(dim, heads, mlp_ratio, axis="J")
            self.st_temporal = SpectralTemporalBlock(dim, T, sigma, heads, mlp_ratio)
            self.ts_temporal = SpectralTemporalBlock(dim, T, sigma, heads, mlp_ratio)
            self.ts_spatial = AttnBlock(dim, heads, mlp_ratio, axis="J")
            self.fuse_a = nn.Conv2d(dim * 2, dim, 1); self.fuse_b = nn.Conv2d(dim, 2, 1)

        def forward(self, x, j_bias=None, freq_id=None):
            fid_st, fid_ts = (None, None) if freq_id is None else freq_id
            f_st = self.st_temporal(self.st_spatial(x, bias=j_bias), freq_id=fid_st)
            f_ts = self.ts_spatial(self.ts_temporal(x, freq_id=fid_ts), bias=j_bias)
            pair = torch.cat([f_st, f_ts], dim=1)
            w = self.fuse_b(F.gelu(self.fuse_a(pair), approximate="tanh")).softmax(dim=1)
            return f_st * w[:, 0:1] + f_ts * w[:, 1:2]

    return nn.ModuleList([SCTBlock() for _ in range(depth)])
