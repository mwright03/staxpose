from __future__ import annotations

import argparse
from pathlib import Path

import logging

class _LazyCT:
    def __getattr__(self, name):
        import coremltools as _ct
        globals()["ct"] = _ct
        return getattr(_ct, name)


ct = _LazyCT()
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from staxpose_rot import (
    staxpose_softplus as _staxpose_softplus,
    init_rotation_head_ as _init_rotation_head_,
)

import staxpose_contract as _contract
from staxpose_logging import get_logger, log_kv

_log = get_logger(__name__)

_TEMPORAL_MODES = ("none", "tcn")

HAND_Z_ROOT: int = _contract.HAND21_KPT_NAMES.index("wrist")
HAND_Z_RANGE: float = 1.0


def _require_contract_shape(H: int, W: int, num_kpt: int, num_rot: int) -> None:
    s = _contract.Shapes()
    expected = (s.HAND_HW, s.HAND_HW, s.HAND_J, s.HAND_ROT)
    got = (H, W, num_kpt, num_rot)
    if got != expected:
        raise _contract.ContractViolation(
            f"hand pose supports only contract (H, W, K, rotations)={expected}, got {got}; "
            "experimental dimensions require a separate contract"
        )


class PriorHeatmap(nn.Module):

    def __init__(self, H: int = 192, W: int = 192, num_kpt: int = 21):
        super().__init__()
        self.H, self.W, self.K = H, W, num_kpt
        ys = (torch.arange(H, dtype=torch.float32) + 0.5).view(1, 1, H, 1) / H
        xs = (torch.arange(W, dtype=torch.float32) + 0.5).view(1, 1, 1, W) / W
        self.register_buffer("ys_grid", ys, persistent=False)
        self.register_buffer("xs_grid", xs, persistent=False)

    def forward(self, prior_kpt, prior_cnf):
        kx = prior_kpt[:, :, 0:1].unsqueeze(-1)
        ky = prior_kpt[:, :, 1:2].unsqueeze(-1)
        c = prior_cnf.clamp(0.0, 1.0)
        sigma = (0.02 + 0.10 * (1.0 - c)).unsqueeze(-1).unsqueeze(-1)
        dx = self.xs_grid - kx
        dy = self.ys_grid - ky
        heat = torch.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
        return heat * c.unsqueeze(-1).unsqueeze(-1)


class RepViTFeat(nn.Module):

    def __init__(self, in_chans: int = 24, variant: str = "repvit_m0_9",
                 pretrained: bool = True):
        super().__init__()
        try:
            net = timm.create_model(variant, pretrained=pretrained, num_classes=0,
                                    features_only=True, out_indices=(1, 2, 3))
        except Exception as exc:
            raise RuntimeError(
                f"failed to build {variant} with pretrained={pretrained}: {exc}. "
                "Pass pretrained=False explicitly for shape tests — never fall back silently."
            ) from exc
        if pretrained:
            log_kv(_log, "backbone.pretrained", variant=variant, in_chans=in_chans)
        else:
            log_kv(_log, "backbone.random_init", level=logging.WARNING, variant=variant,
                   note="RANDOM WEIGHTS — valid for shape tests only")
        stem_conv = net.stem.conv1.c
        if stem_conv.in_channels != in_chans:
            new_conv = nn.Conv2d(in_chans, stem_conv.out_channels,
                                 kernel_size=stem_conv.kernel_size, stride=stem_conv.stride,
                                 padding=stem_conv.padding, bias=(stem_conv.bias is not None))
            with torch.no_grad():
                new_conv.weight[:, :3] = stem_conv.weight
                new_conv.weight[:, 3:] = 0.0
                if stem_conv.bias is not None:
                    new_conv.bias.copy_(stem_conv.bias)
            net.stem.conv1.c = new_conv
        self.net = net
        self.out_channels = net.feature_info.channels()

    def forward(self, x):
        f2, f3, f4 = self.net(x)
        return f2, f3, f4


class Neck(nn.Module):
    def __init__(self, c2, c3, c4, out: int = 160):
        super().__init__()
        self.reduce2 = nn.Conv2d(c2, out, 1)
        self.reduce3 = nn.Conv2d(c3, out, 1)
        self.reduce4 = nn.Conv2d(c4, out, 1)
        self.fuse = nn.Conv2d(out * 3, out, 1)

    def forward(self, f2, f3, f4):
        r2 = self.reduce2(f2)
        r3 = F.interpolate(self.reduce3(f3), size=r2.shape[-2:], mode="bilinear", align_corners=False)
        r4 = F.interpolate(self.reduce4(f4), size=r2.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([r2, r3, r4], dim=1))


class GAU(nn.Module):
    def __init__(self, num_token: int, dim: int, expansion: int = 2, s: int = 128):
        super().__init__()
        self.n = num_token; self.e = dim * expansion; self.s = s
        self.ln = nn.LayerNorm(dim)
        self.uv = nn.Linear(dim, 2 * self.e + s)
        self.gamma = nn.Parameter(torch.rand(2, s))
        self.beta = nn.Parameter(torch.rand(2, s))
        self.o = nn.Linear(self.e, dim)
        self.act = nn.SiLU()

    def forward(self, x):
        res = x
        x = self.ln(x)
        uv = self.act(self.uv(x))
        u = uv[..., : self.e]; v = uv[..., self.e : 2 * self.e]; base = uv[..., 2 * self.e :]
        q = base * self.gamma[0] + self.beta[0]
        k = base * self.gamma[1] + self.beta[1]
        qk = torch.matmul(q, k.transpose(-1, -2)) / (float(self.s) ** 0.5)
        kernel = torch.relu(qk) ** 2
        return res + self.o(u * torch.matmul(kernel, v))


class SimCCHead(nn.Module):
    def __init__(self, in_ch, num_kpt, feat_h, feat_w, Bx=384, By=384, Bz=256, hidden=256):
        super().__init__()
        if not 0 <= HAND_Z_ROOT < num_kpt:
            raise ValueError(
                f"HAND_Z_ROOT must index {num_kpt} hand joints, got {HAND_Z_ROOT}")
        if HAND_Z_RANGE <= 0:
            raise ValueError(f"HAND_Z_RANGE must be positive, got {HAND_Z_RANGE}")
        self.K = num_kpt; self.Bx, self.By, self.Bz = Bx, By, Bz
        self.conv = nn.Conv2d(in_ch, num_kpt, 1)
        self.fc_expand = nn.Linear(feat_h * feat_w, hidden)
        self.gau = GAU(num_kpt, hidden)
        self.fc_x = nn.Linear(hidden, Bx); self.fc_y = nn.Linear(hidden, By); self.fc_z = nn.Linear(hidden, Bz)
        self.fc_logsigma = nn.Linear(hidden, 3)
        self.oks_head = nn.Sequential(nn.Linear(hidden, hidden // 4), nn.ReLU(inplace=True),
                                      nn.Linear(hidden // 4, 1))
        self.register_buffer("cx", (torch.arange(Bx, dtype=torch.float32) + 0.5) / Bx, persistent=False)
        self.register_buffer("cy", (torch.arange(By, dtype=torch.float32) + 0.5) / By, persistent=False)
        self.register_buffer("cz", (torch.arange(Bz, dtype=torch.float32) + 0.5) / Bz, persistent=False)
        _zm = torch.ones(1, num_kpt, 1, dtype=torch.float32)
        _zm[0, HAND_Z_ROOT, 0] = 0.0
        self.register_buffer("z_sigma_root_mask", _zm, persistent=False)

    def forward(self, feat, return_logits: bool = False):
        v = self.conv(feat).flatten(2)
        v = self.gau(self.fc_expand(v))
        xl = self.fc_x(v); yl = self.fc_y(v); zl = self.fc_z(v)
        px = xl.softmax(-1); py = yl.softmax(-1); pz = zl.softmax(-1)
        x = (px * self.cx).sum(-1); y = (py * self.cy).sum(-1)
        z_norm = (pz * self.cz).sum(-1)
        z = (2.0 * z_norm - 1.0) * HAND_Z_RANGE
        z = z - z[:, HAND_Z_ROOT : HAND_Z_ROOT + 1]
        kpt = torch.stack([x, y, z], dim=-1)
        cnf = 0.5 * (px.amax(-1) + py.amax(-1))
        sigma_norm = _staxpose_softplus(self.fc_logsigma(v), eps=1e-3)
        sigma_z_abs = sigma_norm[..., 2:3] * (2.0 * HAND_Z_RANGE)
        sigma_z_root = sigma_z_abs[:, HAND_Z_ROOT : HAND_Z_ROOT + 1]
        sigma_z = torch.sqrt(sigma_z_abs * sigma_z_abs + sigma_z_root * sigma_z_root)
        sigma_z = sigma_z * self.z_sigma_root_mask
        sigma = torch.cat([sigma_norm[..., :2], sigma_z], dim=-1)
        oks = torch.sigmoid(self.oks_head(v)).squeeze(-1)
        if return_logits:
            return kpt, cnf, sigma, oks, v, (xl, yl, zl)
        return kpt, cnf, sigma, oks, v


class CausalTCN(nn.Module):

    def __init__(self, d_in: int = 192, d: int = 64, window: int = 16,
                 dilations: tuple[int, ...] = (1, 2, 4), num_kpt: int = 21,
                 num_rot: int = 19):
        super().__init__()
        if window < 1 or window > 16:
            raise ValueError(f"temporal window must be in [1, 16], got {window}")
        span = 1 + 2 * sum(dilations)
        if span > window:
            raise ValueError(
                f"dilations {dilations} span {span} frames, more than the {window}-frame "
                "window; widen the window or drop a dilation")
        self.window = window
        self.d = d
        self.K = num_kpt
        self.R = num_rot
        self.dilations = tuple(dilations)
        self.proj_in = nn.Linear(d_in, d)
        self.depthwise = nn.ModuleList(
            [nn.Conv1d(d, d, 3, dilation=dl, groups=d) for dl in dilations])
        self.pointwise = nn.ModuleList([nn.Conv1d(d, d, 1) for _ in dilations])
        self.head_kpt = nn.Linear(d, num_kpt * 3)
        self.head_rot = nn.Linear(d, num_rot * 6)
        for head in (self.head_kpt, self.head_rot):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, hist_summary: torch.Tensor):
        if hist_summary.ndim != 3 or hist_summary.shape[1] != self.window:
            raise ValueError(
                f"hist_summary must have shape (B, {self.window}, d_summary), got "
                f"{tuple(hist_summary.shape)}")
        x = self.proj_in(hist_summary).transpose(1, 2)
        for conv, point, dilation in zip(self.depthwise, self.pointwise, self.dilations):
            h = conv(F.pad(x, (2 * dilation, 0)))
            x = x + point(F.gelu(h, approximate="tanh"))
        last = x[:, :, -1]
        delta_kpt = self.head_kpt(last).view(-1, self.K, 3)
        delta_rot = self.head_rot(last).view(-1, self.R, 6)
        return delta_kpt, delta_rot


class PoseHead(nn.Module):
    def __init__(self, in_ch=160, num_kpt=21, num_rot=19, feat_hw=(24, 24),
                 Bx=384, By=384, Bz=256, hidden=256, d_summary=192):
        super().__init__()
        self.K = num_kpt
        self.R = num_rot
        self.simcc = SimCCHead(in_ch, num_kpt, feat_hw[0], feat_hw[1], Bx, By, Bz, hidden)
        self.vis_conv = nn.Conv2d(in_ch, num_kpt * 3, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.rot_mix = nn.Parameter(torch.empty(num_rot, num_kpt))
        nn.init.trunc_normal_(self.rot_mix, std=0.05)
        self.head_rot = nn.Linear(hidden, 6)
        _init_rotation_head_(self.head_rot)
        self.head_summary = nn.Linear(hidden, d_summary)

    def slot_confidence(self, oks: torch.Tensor) -> torch.Tensor:
        return torch.matmul(oks, self.rot_mix.softmax(dim=-1).transpose(0, 1))

    def forward(self, feat, return_aux: bool = False):
        if return_aux:
            kpt, cnf, sigma, oks, tok, simcc_logits = self.simcc(feat, return_logits=True)
        else:
            kpt, cnf, sigma, oks, tok = self.simcc(feat)
        vis = self.pool(self.vis_conv(feat)).view(-1, self.K, 3).softmax(-1)
        rot_feat = torch.matmul(self.rot_mix, tok)
        rotations = self.head_rot(rot_feat)
        summary = self.head_summary(tok.mean(dim=1))
        if return_aux:
            aux = {"simcc_logits": simcc_logits, "neck_feat": feat, "joint_tok": tok}
            return (kpt, cnf, sigma, vis, oks, rotations, summary), aux
        return kpt, cnf, sigma, vis, oks, rotations, summary


class StaxposeHandPose(nn.Module):

    def __init__(self, H=192, W=192, num_kpt=21, num_rot=19, variant="repvit_m0_9",
                 pretrained: bool = True, d_summary: int = 192,
                 temporal: str = "none", temporal_window: int = 16,
                 temporal_dim: int = 64):
        _require_contract_shape(H, W, num_kpt, num_rot)
        if temporal not in _TEMPORAL_MODES:
            raise ValueError(
                f"temporal must be one of {list(_TEMPORAL_MODES)}, got {temporal!r}")
        super().__init__()
        self.H, self.W, self.K = H, W, num_kpt
        self.R = num_rot
        self.d_summary = d_summary
        self.temporal = temporal
        self.prior = PriorHeatmap(H=H, W=W, num_kpt=num_kpt)
        self.backbone = RepViTFeat(in_chans=3 + num_kpt, variant=variant, pretrained=pretrained)
        c2, c3, c4 = self.backbone.out_channels
        self.neck = Neck(c2=c2, c3=c3, c4=c4, out=160)
        self.head = PoseHead(in_ch=160, num_kpt=num_kpt, num_rot=num_rot,
                             feat_hw=(H // 8, W // 8), Bx=W * 2, By=H * 2, Bz=256,
                             d_summary=d_summary)
        if temporal == "tcn":
            self.tcn = CausalTCN(d_in=d_summary, d=temporal_dim, window=temporal_window,
                                 num_kpt=num_kpt, num_rot=num_rot)

    def forward(self, image, prior_kpt, prior_cnf, hist_summary=None,
                return_aux: bool = False):
        heat = self.prior(prior_kpt, prior_cnf)
        x = torch.cat([image, heat], dim=1)
        f2, f3, f4 = self.backbone(x)
        feat = self.neck(f2, f3, f4)
        out = self.head(feat, return_aux=return_aux)
        if return_aux:
            (kpt, cnf, sigma, vis, oks, rotations, summary), aux = out
        else:
            kpt, cnf, sigma, vis, oks, rotations, summary = out
        if self.temporal == "tcn":
            if hist_summary is None:
                raise ValueError(
                    "hist_summary is required when temporal='tcn' (the last "
                    f"{self.tcn.window} frames' summary tokens). Build with "
                    "temporal='none' for the shipped three-input graph instead of "
                    "omitting the tensor.")
            delta_kpt, delta_rot = self.tcn(hist_summary)
            kpt = kpt + (1.0 - oks).unsqueeze(-1) * delta_kpt
            slot_cnf = self.head.slot_confidence(oks)
            rotations = rotations + (1.0 - slot_cnf).unsqueeze(-1) * delta_rot
        elif hist_summary is not None:
            raise ValueError(
                "hist_summary was passed to a model built with temporal='none'; it "
                "would be silently ignored.")
        if return_aux:
            return (kpt, cnf, sigma, vis, oks, rotations, summary), aux
        return kpt, cnf, sigma, vis, oks, rotations, summary


def export(out_path: Path, H=192, W=192, batch=2, num_kpt=21, variant="repvit_m0_9",
           ios_target=17, pretrained: bool = True, checkpoint: str | None = None):
    s = _contract.Shapes()
    _require_contract_shape(H, W, num_kpt, s.HAND_ROT)
    if batch != s.HAND_BATCH:
        raise _contract.ContractViolation(
            f"hand export batch {batch} != contract {s.HAND_BATCH}; change "
            "staxpose_contract.Shapes and bump CONTRACT_VERSION instead of overriding export dimensions."
        )
    torch.manual_seed(0)
    import staxpose_factory as _factory
    overrides = {}
    arch_kw = _factory.ARCH["hand"].resolved()
    if (H, W, num_kpt) != (arch_kw["H"], arch_kw["W"], arch_kw["num_kpt"]):
        overrides.update(H=H, W=W, num_kpt=num_kpt)
    if variant != arch_kw["variant"]:
        overrides["variant"] = variant
    model = _factory.build("hand", "ane", pretrained=pretrained,
                           checkpoint=checkpoint, **overrides).eval()
    weights_digest = _factory.weights_fp32_std_digest(model)
    import timm.utils as _tu
    n_fusable = sum(1 for _, m in model.backbone.net.named_modules()
                    if hasattr(m, "fuse") or hasattr(m, "reparameterize"))
    model.backbone.net = _tu.reparameterize_model(model.backbone.net)
    left = sum(1 for _, m in model.backbone.net.named_modules()
               if hasattr(m, "fuse") or hasattr(m, "reparameterize"))
    assert left == 0, f"RepViT fusion incomplete: {left} fusable submodules remain"
    log_kv(_log, "export.fused", model="hand", blocks=n_fusable, remaining=left, variant=variant)
    img = torch.randn(batch, 3, H, W); pk = torch.rand(batch, num_kpt, 3); pc = torch.rand(batch, num_kpt)
    with torch.no_grad():
        out = model(img, pk, pc)
    names = _contract.MODELS["hand"].output_names()
    _contract.assert_outputs("hand", names)
    source_shapes = {n_: tuple(t.shape) for n_, t in zip(names, out)}
    _contract.assert_shapes("hand", source_shapes)
    n = sum(p.numel() for p in model.parameters()) / 1e6
    log_kv(_log, "export.hand", variant=variant, params_m=round(n, 2), pretrained=pretrained,
           num_kpt=num_kpt, batch=batch, contract=_contract.CONTRACT_VERSION,
           contract_hash=_contract.contract_hash(),
           shapes=";".join(f"{n_}{tuple(t.shape)}" for n_, t in zip(names, out)))
    traced = torch.jit.trace(model, (img, pk, pc), strict=False)
    inputs = [ct.TensorType(name="image", shape=(batch, 3, H, W), dtype=np.float16),
              ct.TensorType(name="prior_kpt", shape=(batch, num_kpt, 3), dtype=np.float16),
              ct.TensorType(name="prior_cnf", shape=(batch, num_kpt), dtype=np.float16)]
    _contract.assert_inputs("hand", [i.name for i in inputs])
    outputs = [ct.TensorType(name=n2, dtype=np.float16) for n2 in names]
    m = ct.convert(traced, inputs=inputs, outputs=outputs, convert_to="mlprogram",
                   compute_units=ct.ComputeUnit.CPU_AND_NE, compute_precision=ct.precision.FLOAT16,
                   minimum_deployment_target=getattr(ct.target, f"iOS{ios_target}"))
    m.short_description = (
        "StaxposeHandPose (RepViT-M0.9 + 3-level neck + SimCC-only, K=21, 19 finger rotations)")
    m.author = "staxpose"
    m.save(str(out_path))
    _contract.assert_shapes("hand", source_shapes, artifact_path=str(out_path))
    stamp = _contract.export_stamp("hand", artifact_path=str(out_path))
    pre_stamp_digest = stamp.pop("staxpose.artifact_digest")
    stamp["staxpose.pre_stamp_artifact_digest"] = pre_stamp_digest
    stamp["staxpose.pre_stamp_artifact_digest_note"] = (
        "digest before metadata insertion; final shipped digest is in .contract.json"
    )
    stamp["staxpose.weights_fp32_std_digest"] = weights_digest
    for k_, v_ in stamp.items():
        m.user_defined_metadata[k_] = v_
    m.save(str(out_path))
    _contract.assert_shapes("hand", source_shapes, artifact_path=str(out_path))
    weight_extra = {"weights_fp32_std_digest": weights_digest}
    if checkpoint:
        import hashlib as _hashlib
        weight_extra["weights_sha256"] = _hashlib.sha256(
            Path(checkpoint).read_bytes()).hexdigest()
    sidecar = _contract.write_sidecar(
        "hand", str(out_path), backend="coreml", variant=variant,
        pretrained=pretrained, params_m=round(n, 3),
        pre_stamp_artifact_digest=pre_stamp_digest,
        **weight_extra,
    )
    log_kv(_log, "export.saved", path=str(out_path), sidecar=sidecar,
           model="hand")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/tmp/StaxposeHandPose.mlpackage"))
    ap.add_argument("--height", type=int, default=192, help="contract-locked; noncanonical values are rejected")
    ap.add_argument("--width", type=int, default=192, help="contract-locked; noncanonical values are rejected")
    ap.add_argument("--batch", type=int, default=2, help="contract-locked; noncanonical values are rejected")
    ap.add_argument("--kpt", type=int, default=21, help="contract-locked; noncanonical values are rejected")
    ap.add_argument("--variant", type=str, default="repvit_m0_9"); ap.add_argument("--ios", type=int, default=17)
    ap.add_argument("--no-pretrained", action="store_true", help="use random weights for offline shape tests only")
    ap.add_argument("--weights", type=str, default=None,
                    help="factory checkpoint (staxpose_factory.save_checkpoint format-2 "
                         "hand.pt); loaded via staxpose_factory.build, same as the "
                         "ExecuTorch exporter's --weights")
    args = ap.parse_args()
    if args.weights is None and not args.no_pretrained:
        _canon = (Path(__file__).resolve().parent.parent / "export" /
                  "canonical_ckpts" / "hand.pt")
        if _canon.exists():
            args.weights = str(_canon)
            print(f"[weights] defaulting to canonical {_canon}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    export(args.out, H=args.height, W=args.width, batch=args.batch, num_kpt=args.kpt,
           variant=args.variant, ios_target=args.ios, pretrained=not args.no_pretrained,
           checkpoint=args.weights)
