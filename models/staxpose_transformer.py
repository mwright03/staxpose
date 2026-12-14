from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

class _LazyCT:
    def __getattr__(self, name):
        import coremltools as _ct
        globals()["ct"] = _ct
        return getattr(_ct, name)


ct = _LazyCT()
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import staxpose_contract as _contract
from staxpose_logging import get_logger, log_kv

_log = get_logger(__name__)


def _require_contract_dimensions(T: int, J: int, d: int,
                                 num_rot: int, num_ext: int) -> None:
    s = _contract.Shapes()
    if T not in s.T_EXPORTS:
        raise _contract.ContractViolation(
            f"body transformer T={T} must be one of the legal static exports "
            f"{s.T_EXPORTS}; flexible/experimental windows require a separate contract"
        )
    expected = (s.K, s.D, s.BODY_ROT, s.NUM_HANDS)
    got = (J, d, num_rot, num_ext)
    if got != expected:
        raise _contract.ContractViolation(
            f"body transformer supports only contract (J, d, rotations, hands)="
            f"{expected}, got {got}; experimental dimensions require a separate contract"
        )


from staxpose_rot import (
    rot6d_to_matrix,
    matrix_to_rot6d,
    staxpose_softplus as _staxpose_softplus,
    init_rotation_head_ as _init_rotation_head_,
)

class BodyFK(nn.Module):

    def __init__(self, cfg_path: str | None = None, normalize_offsets: bool = True):
        super().__init__()
        if cfg_path is None:
            cfg_path = os.path.join(os.path.dirname(__file__), "body22_fk.json")
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = json.load(fh)
        self.parents = list(cfg["parents"])
        self.N = len(self.parents)
        self.body_height_cm = float(cfg["body_height_cm"])
        local_off = torch.tensor(cfg["rest_local_offset"], dtype=torch.float32)
        if normalize_offsets:
            local_off = local_off / self.body_height_cm
        self.register_buffer("local_off", local_off)
        self.register_buffer("orient", torch.tensor(cfg["orient"], dtype=torch.float32))
        self.register_buffer("orient_parent_T", torch.tensor(cfg["orient_parent_T"], dtype=torch.float32))

    def forward(self, rot6: torch.Tensor, root_transl: torch.Tensor) -> torch.Tensor:
        _in_dtype = rot6.dtype
        rot6 = rot6.float()
        root_transl = root_transl.float()
        r = rot6.permute(0, 2, 3, 1).contiguous()
        R_rel = rot6d_to_matrix(r)
        _opT = self.orient_parent_T.float()
        _ori = self.orient.float()
        R_abs = _opT[None, None] @ R_rel @ _ori[None, None]
        root_t = root_transl.permute(0, 2, 3, 1).squeeze(2)
        G: list = [None] * self.N
        P: list = [None] * self.N
        for j in range(self.N):
            p = self.parents[j]
            Rj = R_abs[:, :, j]
            oj = self.local_off[j].float().view(1, 1, 3, 1)
            if p < 0:
                G[j] = Rj
                P[j] = root_t
            else:
                G[j] = torch.matmul(G[p], Rj)
                trans = torch.matmul(G[p], oj)[..., 0]
                P[j] = P[p] + trans
        Pos = torch.cat([p.unsqueeze(2) for p in P], dim=2)
        out = Pos.permute(0, 3, 1, 2).contiguous()
        return out.to(_in_dtype)
BODY25_BONES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 11), (6, 12), (11, 12),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (9, 17), (9, 18), (10, 19), (10, 20),
    (15, 21), (15, 22), (16, 23), (16, 24),
    (9, 25), (10, 26),
    (15, 27), (16, 28),
    (11, 29), (12, 29), (29, 30), (30, 5), (30, 6),
]

_contract.assert_bones("BODY25_BONES", BODY25_BONES, _contract.BODY25_BONES)


def build_body25_adjacency(J: int = 25) -> torch.Tensor:
    a = torch.zeros(J, J)
    for i, j in BODY25_BONES:
        a[i, j] = 1.0
        a[j, i] = 1.0
    return a


TIME_ENC_BANDS = 32
TIME_ENC_HZ_LO = 1.0 / _contract.Shapes().TAIL_SEC
TIME_ENC_HZ_HI = 100.0


def fourier_bands(n: int = TIME_ENC_BANDS, hz_lo: float = TIME_ENC_HZ_LO,
                  hz_hi: float = TIME_ENC_HZ_HI) -> torch.Tensor:
    return torch.exp(torch.linspace(math.log(hz_lo), math.log(hz_hi), n))


def fourier_features(x: torch.Tensor, bands: torch.Tensor) -> torch.Tensor:
    ang = 2.0 * math.pi * x * bands
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


def rel_time_from_dt(hist_dt: torch.Tensor, tril: torch.Tensor) -> torch.Tensor:
    t_abs = torch.matmul(tril, hist_dt)
    return t_abs - t_abs[:, -1:, :]


def window_bin_hz(hist_dt: torch.Tensor, f: int, T: int) -> torch.Tensor:
    span = hist_dt[:, 1:, :].sum(dim=1, keepdim=True)
    dt_mean = (span / float(max(T - 1, 1))).clamp_min(1e-4)
    k = torch.arange(f, dtype=hist_dt.dtype, device=hist_dt.device).view(1, f, 1)
    return k / (2.0 * float(T) * dt_mean)


class TimeEncoder(nn.Module):

    def __init__(self, d: int, n_bands: int = TIME_ENC_BANDS,
                 hz_lo: float = TIME_ENC_HZ_LO, hz_hi: float = TIME_ENC_HZ_HI,
                 zero_init: bool = False):
        super().__init__()
        self.register_buffer("bands", fourier_bands(n_bands, hz_lo, hz_hi),
                             persistent=False)
        self.proj = nn.Linear(2 * n_bands, d, bias=False)
        if zero_init:
            nn.init.zeros_(self.proj.weight)
        else:
            nn.init.trunc_normal_(self.proj.weight, std=0.02 / math.sqrt(n_bands))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(fourier_features(x, self.bands))


def tail_pe_fourier(d: int) -> torch.Tensor:
    s = _contract.Shapes()
    if d % 2 != 0:
        raise ValueError(f"tail_pe_fourier needs an even width, got d={d}")
    hz = torch.arange(s.TAIL_N, dtype=torch.float32) / (2.0 * s.TAIL_SEC)
    half = d // 2
    band_lo = 1.0 / (2.0 * s.TAIL_SEC)
    band_hi = s.TAIL_F / (2.0 * s.TAIL_SEC)
    bands = torch.exp(torch.linspace(math.log(band_lo), math.log(band_hi), half))
    ang = 2.0 * math.pi * hz[:, None] / bands[None, :]
    feat = torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)
    return feat * (0.02 / feat.std().clamp_min(1e-8))


def tril_ones(T: int) -> torch.Tensor:
    return torch.tril(torch.ones(T, T))


def hand_anchor_mix(J: int) -> torch.Tensor:
    sides = _contract.HAND_SIDE_ORDER
    m = torch.zeros(len(sides), J)
    for h, side in enumerate(sides):
        idx = [b for b, _ in _contract.HAND_ANCHOR_BODY_SLOTS[side]]
        if any(i >= J for i in idx):
            raise ValueError(f"hand anchor index {idx} outside J={J}")
        m[h, idx] = 1.0 / len(idx)
    return m


class LayerNormANE(nn.Module):

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        dev = x - mean
        var = (dev * dev).mean(dim=1, keepdim=True)
        x = dev * torch.rsqrt(var + self.eps)
        return x * self.weight + self.bias


class MHSA_ANE(nn.Module):

    def __init__(self, dim: int, heads: int, axis: str):
        super().__init__()
        assert dim % heads == 0
        assert axis in ("J", "T")
        self.h = heads
        self.dk = dim // heads
        self.scale = self.dk ** -0.5
        self.axis = axis
        self.q = nn.Conv2d(dim, dim, 1)
        self.k = nn.Conv2d(dim, dim, 1)
        self.v = nn.Conv2d(dim, dim, 1)
        self.o = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        q = self.q(x); k = self.k(x); v = self.v(x)
        outs = []
        for i in range(self.h):
            s, e = i * self.dk, (i + 1) * self.dk
            qh = q[:, s:e]
            kh = k[:, s:e]
            vh = v[:, s:e]
            if self.axis == "J":
                attn = torch.einsum("bdtj,bdtk->btjk", qh, kh) * self.scale
                if bias is not None:
                    attn = attn + bias
                attn = attn.softmax(dim=-1)
                oh = torch.einsum("btjk,bdtk->bdtj", attn, vh)
            else:
                attn = torch.einsum("bdtj,bdkj->bjtk", qh, kh) * self.scale
                attn = attn.softmax(dim=-1)
                oh = torch.einsum("bjtk,bdkj->bdtj", attn, vh)
            outs.append(oh)
        out = torch.cat(outs, dim=1)
        return self.o(out)


class MLP_ANE(nn.Module):
    def __init__(self, dim: int, expansion: int = 2):
        super().__init__()
        hid = dim * expansion
        self.fc1 = nn.Conv2d(dim, hid, 1)
        self.fc2 = nn.Conv2d(hid, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class AttnBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: int, axis: str):
        super().__init__()
        self.axis = axis
        self.n1 = LayerNormANE(dim)
        self.attn = MHSA_ANE(dim, heads=heads, axis=axis)
        self.n2 = LayerNormANE(dim)
        self.mlp = MLP_ANE(dim, expansion=mlp_ratio)

    def forward(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.n1(x), bias=bias)
        x = x + self.mlp(self.n2(x))
        return x


class DualStreamBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, mlp_ratio: int = 2):
        super().__init__()
        self.st_spatial = AttnBlock(dim, heads, mlp_ratio, axis="J")
        self.st_temporal = AttnBlock(dim, heads, mlp_ratio, axis="T")
        self.ts_temporal = AttnBlock(dim, heads, mlp_ratio, axis="T")
        self.ts_spatial = AttnBlock(dim, heads, mlp_ratio, axis="J")
        self.fuse_a = nn.Conv2d(dim * 2, dim, 1)
        self.fuse_b = nn.Conv2d(dim, 2, 1)

    def forward(self, x: torch.Tensor, j_bias: torch.Tensor | None = None) -> torch.Tensor:
        f_st = self.st_temporal(self.st_spatial(x, bias=j_bias))
        f_ts = self.ts_spatial(self.ts_temporal(x), bias=j_bias)
        pair = torch.cat([f_st, f_ts], dim=1)
        w = self.fuse_b(F.gelu(self.fuse_a(pair), approximate="tanh"))
        w = w.softmax(dim=1)
        w_st = w[:, 0:1]
        w_ts = w[:, 1:2]
        return f_st * w_st + f_ts * w_ts


class StaxposeTransformer(nn.Module):
    def __init__(
        self,
        T: int | None = None,
        J: int | None = None,
        d: int = 192,
        heads: int = 4,
        depth: int = 5,
        mlp_ratio: int = 2,
        num_rot: int = 24,
        num_ext: int = 2,
        n_hops: int = 3,
        use_img_feat: bool = True,
        sigma: float | None = _contract.SIGMA,
        include_fk: bool = True,
    ):
        s = _contract.Shapes()
        if T is None:
            T = s.T
        if J is None:
            J = s.K
        _require_contract_dimensions(T, J, d, num_rot, num_ext)
        super().__init__()
        self.T, self.J, self.d = T, J, d
        self.num_rot = num_rot
        self.num_ext = num_ext
        self.use_img_feat = use_img_feat
        self.include_fk = include_fk
        self.total_tokens = J + num_ext + s.TAIL_N
        if self.total_tokens != _contract.TEMPORAL_TOKENS:
            raise _contract.ContractViolation(
                f"token grid {self.total_tokens} != contract TEMPORAL_TOKENS "
                f"{_contract.TEMPORAL_TOKENS}")

        self.in_proj = nn.Conv2d(4, d, 1)
        self.bbox_proj = nn.Conv2d(4, d, 1)
        if use_img_feat:
            self.img_proj = nn.Conv2d(d, d, 1)
            nn.init.zeros_(self.img_proj.weight)
            nn.init.zeros_(self.img_proj.bias)
        self.tail_proj = nn.Conv2d(129, d, 1)
        self.hist_proj = nn.Conv2d(2, d, 1)
        nn.init.zeros_(self.hist_proj.weight)
        nn.init.zeros_(self.hist_proj.bias)

        self.time_enc = TimeEncoder(d)
        self.register_buffer("_tril", tril_ones(T), persistent=False)
        pe_j = torch.zeros(1, d, 1, self.total_tokens)
        nn.init.trunc_normal_(pe_j, std=0.02)
        pe_j[:, :, :, J + num_ext:] = tail_pe_fourier(d).t().view(1, d, 1, s.TAIL_N)
        self.pe_j = nn.Parameter(pe_j)

        self.type_body = nn.Parameter(torch.zeros(1, d, 1, 1))
        self.type_ext = nn.Parameter(torch.zeros(1, d, 1, 1))
        self.type_tail = nn.Parameter(torch.zeros(1, d, 1, 1))
        nn.init.trunc_normal_(self.type_body, std=0.02)
        nn.init.trunc_normal_(self.type_ext, std=0.02)
        nn.init.trunc_normal_(self.type_tail, std=0.02)

        adj = build_body25_adjacency(J)
        full = torch.zeros(self.total_tokens, self.total_tokens)
        full[:J, :J] = adj
        hops = []
        reach = full.clone()
        for _ in range(n_hops):
            hops.append((reach > 0).float())
            reach = reach @ full
        self.register_buffer("hop_masks", torch.stack(hops, 0))
        self.hop_gamma = nn.Parameter(torch.zeros(n_hops))

        self.sct = sigma is not None
        if sigma is not None:
            import sys as _sys
            from sct_ane import make_sct_blocks
            self.blocks = make_sct_blocks(_sys.modules[__name__], d, T, heads, depth, mlp_ratio, sigma)
            f = max(1, math.ceil(T * sigma))
            self.sct_f = f
            self.freq_enc = TimeEncoder(d, zero_init=True)
            self.fid_stream = nn.Parameter(torch.zeros(2, d))
        else:
            self.blocks = nn.ModuleList(
                [DualStreamBlock(d, heads=heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
            )
        self.final_norm = LayerNormANE(d)
        self.final_proj = nn.Conv2d(d, d, 1)

        self.head_kpt = nn.Conv2d(d, 3, 1)
        self.head_vel = nn.Conv2d(d, 3, 1)
        self.rot_mix = nn.Parameter(torch.empty(num_rot, J))
        nn.init.trunc_normal_(self.rot_mix, std=0.05)
        self.head_rot = nn.Conv2d(d, 6, 1)
        _init_rotation_head_(self.head_rot)
        self.head_trans = nn.Conv2d(d, 3, 1)
        self.fk = BodyFK()
        self.head_sigma = nn.Conv2d(d, 3, 1)
        self.head_vis = nn.Conv2d(d, 3, 1)
        self.register_buffer("hand_box_mix", hand_anchor_mix(J), persistent=False)
        self.head_hand_box = nn.Conv2d(d, 3, 1)

    def _j_bias(self) -> torch.Tensor:
        b = (self.hop_gamma.view(-1, 1, 1) * self.hop_masks).sum(0)
        return b.unsqueeze(0).unsqueeze(0)

    def bake_tail_standardization(self, mean: torch.Tensor,
                                  inv_std: torch.Tensor):
        want = (1, 129, 1, _contract.Shapes().TAIL_N)
        if tuple(mean.shape) != want or tuple(inv_std.shape) != want:
            raise ValueError(f"tail standardization constants must be {want}; got "
                             f"{tuple(mean.shape)} / {tuple(inv_std.shape)}")
        self.register_buffer("_tail_std_mean", mean.float().clone(),
                             persistent=False)
        self.register_buffer("_tail_std_inv_std", inv_std.float().clone(),
                             persistent=False)
        return self

    def forward(
        self,
        hist_kpt: torch.Tensor,
        hist_cnf: torch.Tensor,
        hist_bbox: torch.Tensor,
        ext_summaries: torch.Tensor,
        img_feat: torch.Tensor | None = None,
        tail_dct: torch.Tensor | None = None,
        hist_state: torch.Tensor | None = None,
        hist_dt: torch.Tensor | None = None,
    ):
        body_tok = torch.cat([hist_kpt, hist_cnf.unsqueeze(-1)], dim=-1)
        body = body_tok.permute(0, 3, 1, 2).contiguous()
        body = self.in_proj(body)

        bbox = hist_bbox.permute(0, 2, 1).unsqueeze(-1).contiguous()
        body = body + self.bbox_proj(bbox) + self.type_body

        if self.use_img_feat:
            if img_feat is None:
                raise ValueError(
                    "img_feat is required when use_img_feat=True (the contract declares "
                    "5 inputs for this variant). Build with use_img_feat=False for the "
                    "4-input QNN/LiteRT variant instead of omitting the tensor.")
            body = body + self.img_proj(img_feat)
        elif img_feat is not None:
            raise ValueError(
                "img_feat was passed to a model built with use_img_feat=False; it would "
                "be silently ignored.")

        if tail_dct is None or hist_state is None:
            raise ValueError(
                "tail_dct and hist_state are required v7.0.0 contract inputs "
                "(tail_dct (1,129,1,TAIL_N), hist_state (1,T,J,2)); feed zeros to "
                "opt out semantically, never omit the tensors.")
        if hist_dt is None:
            raise ValueError(
                "hist_dt (1,T,1) is a required v8.0.0 contract input — the seconds "
                "between consecutive history slots. There is no default frame rate; "
                "feed 1/fps for a regular stream.")

        hs = hist_state.permute(0, 3, 1, 2).contiguous()
        body = body + self.hist_proj(hs)

        ext = ext_summaries + self.type_ext
        if getattr(self, "_tail_std_mean", None) is not None:
            tail_dct = (tail_dct - self._tail_std_mean) * self._tail_std_inv_std
        tail = self.tail_proj(tail_dct) + self.type_tail
        tail = tail.expand(-1, -1, self.T, -1)
        x = torch.cat([body, ext, tail], dim=3)
        t_rel = rel_time_from_dt(hist_dt, self._tril)
        pe_t = self.time_enc(t_rel)
        x = x + pe_t.permute(0, 2, 1).unsqueeze(-1) + self.pe_j

        j_bias = self._j_bias()
        if self.sct:
            hz = window_bin_hz(hist_dt, self.sct_f, self.T)
            fid = self.freq_enc(hz)
            fid_st = (fid + self.fid_stream[0]).permute(0, 2, 1).unsqueeze(-1)
            fid_ts = (fid + self.fid_stream[1]).permute(0, 2, 1).unsqueeze(-1)
            freq_id = (fid_st, fid_ts)
        for i, blk in enumerate(self.blocks):
            if i == 0 and self.sct:
                x = blk(x, j_bias=j_bias, freq_id=freq_id)
            else:
                x = blk(x, j_bias=j_bias)
        x = self.final_norm(x)
        x = self.final_proj(x)

        body_feat = x[:, :, :, : self.J]

        refined = self.head_kpt(body_feat)
        velocity = self.head_vel(body_feat)

        rot_feat = torch.einsum("bdtj,rj->bdtr", body_feat, self.rot_mix)
        rot6 = self.head_rot(rot_feat)
        rotations = rot6.permute(0, 3, 1, 2).flatten(1, 2).unsqueeze(-1)

        translation = self.head_trans(body_feat.mean(dim=3, keepdim=True))

        hb_feat = torch.einsum("bdtj,hj->bdth", body_feat, self.hand_box_mix)
        hand_box_next = self.head_hand_box(hb_feat)

        refined_sigma = _staxpose_softplus(self.head_sigma(body_feat), eps=1e-3)
        refined_vis = self.head_vis(body_feat).softmax(1)
        if self.include_fk:
            fk_joints = self.fk(rot6, translation)
            return (refined, rotations, translation, velocity, fk_joints,
                    hand_box_next, refined_sigma, refined_vis)
        return (refined, rotations, translation, velocity, hand_box_next,
                refined_sigma, refined_vis)


def load_tail_standardization_constants() -> tuple[torch.Tensor, torch.Tensor]:
    n = _contract.Shapes().TAIL_N
    path = Path(__file__).resolve().parent / "tail_stats.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            mean = torch.from_numpy(z["mean"]).float()
            std = torch.from_numpy(z["std"]).float()
        std = torch.where(std < 1e-4, torch.ones_like(std), std)
    else:
        mean = torch.zeros(129, n)
        std = torch.ones(129, n)
    return (mean.reshape(1, 129, 1, n).clone(),
            (1.0 / std).reshape(1, 129, 1, n).clone())


def bake_and_assert_tail_standardization(model, sample, input_names,
                                         name: str = "body_transformer",
                                         atol: float = 1e-5):
    mean, inv_std = load_tail_standardization_constants()
    idx = list(input_names).index("tail_dct")
    raw = sample[idx]
    std_sample = list(sample)
    std_sample[idx] = (raw - mean) * inv_std
    with torch.no_grad():
        ref = model(*std_sample)
    ref = tuple(ref) if isinstance(ref, (tuple, list)) else (ref,)
    model.bake_tail_standardization(mean, inv_std)
    with torch.no_grad():
        baked = model(*sample)
    baked = tuple(baked) if isinstance(baked, (tuple, list)) else (baked,)
    worst = 0.0
    for i, (a, b) in enumerate(zip(ref, baked)):
        mx = (a - b).abs().max().item()
        worst = max(worst, mx)
        assert mx < atol, (f"[{name}] tail standardization bake drift out[{i}]: "
                           f"{mx} (tol {atol})")
    assert torch.isfinite(mean.half()).all() and torch.isfinite(inv_std.half()).all(), (
        f"[{name}] tail standardization constants overflow fp16")
    z4 = torch.linspace(-4.0, 4.0, 9).view(-1, 1, 1, 1, 1)
    raw_dom = mean + z4 / inv_std
    pre16 = (raw_dom.half() - mean.half()) * inv_std.half()
    assert torch.isfinite(pre16).all(), (
        f"[{name}] baked tail pre-ops NON-FINITE in fp16 on in-distribution "
        "input — the two-step (x - mean) * inv_std order is required; do not "
        "fuse to x*scale+offset")
    worst_std = tail_fp16_worst_standardized(mean, inv_std)
    risk = worst_std > FP16_MAX
    if bool(risk.any()):
        n_risk = int(risk.sum())
        idx = risk.nonzero()
        first = idx[0].tolist()
        msg = (f"[{name}] TAIL fp16 OVERFLOW RISK: {n_risk} (channel,coeff) "
               f"standardization constants exceed fp16 range on the raw domain "
               f"|x|<={TAIL_RAW_ABS_MAX:g} (worst {float(worst_std.max()):.3g} > "
               f"{FP16_MAX:g}; first at channel {first[1]} coeff {first[3]}). "
               f"Cause: cells whose FITTED std is below the fp16-safe minimum "
               f"(models.staxpose_transformer.tail_fp16_min_safe_std) — a "
               f"degenerate near-constant fit, not a real signal. Repair the "
               f"artifact by refitting models/tail_stats.npz with the fp16 floor. "
               f"Set STAXPOSE_TAIL_FP16_STRICT=0 to downgrade this to a warning.")
        log_kv(_log, "tail_bake.fp16_overflow_risk", level=30, model=name,
               n_risk=n_risk, worst=float(worst_std.max()),
               raw_abs_max=TAIL_RAW_ABS_MAX)
        if os.environ.get("STAXPOSE_TAIL_FP16_STRICT", "1") != "0":
            raise AssertionError(msg)
        print("WARNING " + msg)
    print(f"[{name}] tail standardization baked as (x - mean) * inv_std pre-ops "
          f"before tail_proj: raw-input baked path == standardized-input live "
          f"path (max |Δ| {worst:.2e} < {atol:g}); fp16 pre-op output finite on "
          f"mean±4σ; raw-domain overflow channels: {int(risk.sum())}")
    return model


TAIL_RAW_ABS_MAX: float = 4.0
FP16_MAX: float = 65504.0
TAIL_FP16_HEADROOM: float = 2.0


def tail_raw_domain_bound(mean_like: torch.Tensor) -> torch.Tensor:
    f_hist = float(_contract.Shapes().TAIL_F)
    bound = torch.full_like(mean_like, math.sqrt(2.0 * f_hist) * TAIL_RAW_ABS_MAX)
    bound[..., 0] = math.sqrt(f_hist) * TAIL_RAW_ABS_MAX
    return bound


def tail_fp16_worst_standardized(mean: torch.Tensor,
                                 inv_std: torch.Tensor) -> torch.Tensor:
    bound = tail_raw_domain_bound(mean)
    return torch.maximum((bound - mean).abs(), (-bound - mean).abs()) * inv_std


def tail_fp16_min_safe_std(mean: torch.Tensor) -> torch.Tensor:
    bound = tail_raw_domain_bound(mean)
    return (torch.maximum((bound - mean).abs(), (-bound - mean).abs())
            * (TAIL_FP16_HEADROOM / FP16_MAX))


def export(out_path: Path, T: int | None = None, J: int | None = None, d: int = 192,
           use_img_feat: bool = True, ios_target: int = 17,
           checkpoint: str | None = None):
    if T is None:
        T = _contract.Shapes().T
    if J is None:
        J = _contract.Shapes().K
    s = _contract.Shapes()
    _require_contract_dimensions(T, J, d, s.BODY_ROT, s.NUM_HANDS)
    torch.manual_seed(0)
    include_fk = False
    import staxpose_factory as _factory
    arch_kw = _factory.ARCH["body_transformer"].resolved()
    overrides = {k: v for k, v in dict(T=T, J=J, d=d, use_img_feat=use_img_feat).items()
                 if v != arch_kw[k]}
    model = _factory.build("body_transformer", "ane", checkpoint=checkpoint,
                           **overrides).eval()
    model.include_fk = include_fk
    weights_digest = _factory.weights_fp32_std_digest(
        model, key="body_transformer", form="ane")
    hk = torch.randn(1, T, J, 3)
    hc = torch.rand(1, T, J)
    hb = torch.rand(1, T, 4)
    es = torch.randn(1, d, T, s.NUM_HANDS)
    td = torch.randn(1, 129, 1, s.TAIL_N)
    hst = torch.rand(1, T, J, 2)
    hdt = torch.full((1, T, 1), 1.0 / 30.0)
    args_t = (hk, hc, hb, es)
    inputs = [
        ct.TensorType(name="hist_kpt", shape=(1, T, J, 3), dtype=np.float16),
        ct.TensorType(name="hist_cnf", shape=(1, T, J), dtype=np.float16),
        ct.TensorType(name="hist_bbox", shape=(1, T, 4), dtype=np.float16),
        ct.TensorType(name="ext_summaries", shape=(1, d, T, s.NUM_HANDS), dtype=np.float16),
    ]
    if use_img_feat:
        im = torch.randn(1, d, T, J)
        args_t = (hk, hc, hb, es, im)
        inputs.append(ct.TensorType(name="img_feat", shape=(1, d, T, J), dtype=np.float16))
    args_t = args_t + (td, hst, hdt)
    inputs.append(ct.TensorType(name="tail_dct", shape=(1, 129, 1, s.TAIL_N),
                                dtype=np.float16))
    inputs.append(ct.TensorType(name="hist_state", shape=(1, T, J, 2),
                                dtype=np.float16))
    inputs.append(ct.TensorType(name="hist_dt", shape=(1, T, 1), dtype=np.float16))

    bake_and_assert_tail_standardization(model, args_t, [i.name for i in inputs],
                                         name="staxpose_transformer[coreml]")

    with torch.no_grad():
        out = model(*args_t)
    names = _contract.variant(
        "ane", use_img_feat, include_fk=include_fk
    )["body_transformer"].output_names()
    _contract.assert_outputs(
        "body_transformer", names, layout="ane", use_img_feat=use_img_feat,
        include_fk=include_fk,
    )
    _contract.assert_inputs("body_transformer", [i.name for i in inputs],
                            layout="ane", use_img_feat=use_img_feat,
                            include_fk=include_fk)
    source_shapes = {n_: tuple(t.shape) for n_, t in zip(names, out)}
    _contract.assert_shapes("body_transformer", source_shapes, layout="ane",
                            use_img_feat=use_img_feat, include_fk=include_fk)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log_kv(_log, "export.body_transformer", params_m=round(n_params, 2), outputs=len(out),
           use_img_feat=use_img_feat, contract=_contract.CONTRACT_VERSION,
           contract_hash=_contract.contract_hash(),
           shapes=";".join(f"{n_}{tuple(t.shape)}" for n_, t in zip(names, out)))

    traced = torch.jit.trace(model, args_t, strict=False)
    outputs = [ct.TensorType(name=n_, dtype=np.float16) for n_ in names]
    mlmodel = ct.convert(
        traced, inputs=inputs, outputs=outputs,
        convert_to="mlprogram",
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=getattr(ct.target, f"iOS{ios_target}"),
    )
    mlmodel.short_description = (
        "StaxposeTransformer body deploy (6 outputs, FK omitted, ANE)"
    )
    mlmodel.author = "staxpose"
    mlmodel.save(str(out_path))
    _contract.assert_shapes(
        "body_transformer", source_shapes, artifact_path=str(out_path),
        layout="ane", use_img_feat=use_img_feat, include_fk=include_fk,
    )
    stamp = _contract.export_stamp(
        "body_transformer", "ane", use_img_feat, artifact_path=str(out_path),
        include_fk=include_fk,
    )
    pre_stamp_digest = stamp.pop("staxpose.artifact_digest")
    stamp["staxpose.pre_stamp_artifact_digest"] = pre_stamp_digest
    stamp["staxpose.pre_stamp_artifact_digest_note"] = (
        "digest before metadata insertion; final shipped digest is in .contract.json"
    )
    stamp["staxpose.weights_fp32_std_digest"] = weights_digest
    for k_, v_ in stamp.items():
        mlmodel.user_defined_metadata[k_] = v_
    mlmodel.save(str(out_path))
    _contract.assert_shapes(
        "body_transformer", source_shapes, artifact_path=str(out_path),
        layout="ane", use_img_feat=use_img_feat, include_fk=include_fk,
    )
    sidecar = _contract.write_sidecar(
        "body_transformer", str(out_path), layout="ane",
        use_img_feat=use_img_feat, include_fk=include_fk,
        backend="coreml", params_m=round(n_params, 3),
        pre_stamp_artifact_digest=pre_stamp_digest,
        weights_fp32_std_digest=weights_digest,
        **({"weights_sha256": __import__("hashlib").sha256(
            Path(checkpoint).read_bytes()).hexdigest()} if checkpoint else {}),
    )
    log_kv(_log, "export.saved", path=str(out_path), sidecar=sidecar,
           model="body_transformer")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=Path.home() / "coreml_models" / "StaxposeTransformer.mlpackage")
    ap.add_argument("--T", type=int, default=_contract.Shapes().T,
                    help=f"static export window; legal set {_contract.Shapes().T_EXPORTS}")
    ap.add_argument("--J", type=int, default=_contract.Shapes().K)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--no-img-feat", dest="img_feat", action="store_false")
    ap.set_defaults(img_feat=True)
    ap.add_argument("--ios", type=int, default=17)
    ap.add_argument("--weights", type=str, default=None,
                    help="factory checkpoint (format-2 body_transformer.pt; canonical "
                         "set lives in export/canonical_ckpts/). Same semantics as the "
                         "ExecuTorch/ONNX exporters' --weights.")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    export(args.out, T=args.T, J=args.J, d=args.d, use_img_feat=args.img_feat,
           ios_target=args.ios, checkpoint=args.weights)
