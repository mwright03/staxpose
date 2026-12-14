from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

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

from staxpose_rot import staxpose_softplus as _staxpose_softplus

import staxpose_contract as _contract
from staxpose_logging import get_logger, log_kv

_log = get_logger(__name__)


_POSE_SHAPES = _contract.Shapes()
_POSE_H = _POSE_SHAPES.H
_POSE_W = _POSE_SHAPES.W
_POSE_K = _POSE_SHAPES.K
_POSE_BX = 384
_POSE_BY = 512
_POSE_BZ = 256
_DEFAULT_REPVIT_VARIANT = "repvit_m1_1.dist_450e_in1k"

from staxpose_contract import POSE_Z_RANGE, POSE_Z_ROOT_JOINTS, pose_z_root


def _require_contract_shape(H: int, W: int, num_kpt: int) -> None:
    expected = (_POSE_H, _POSE_W, _POSE_K)
    got = (H, W, num_kpt)
    if got != expected:
        raise ValueError(
            f"pose supports only contract (H, W, K)={expected}, got {got}; "
            "experimental sizes require a separate contract"
        )


class PriorHeatmap(nn.Module):
    def __init__(self, H: int = 256, W: int = 192, num_kpt: int = _POSE_K):
        super().__init__()
        self.H, self.W, self.K = H, W, num_kpt
        ys = (torch.arange(H, dtype=torch.float32) + 0.5).view(1, 1, H, 1) / H
        xs = (torch.arange(W, dtype=torch.float32) + 0.5).view(1, 1, 1, W) / W
        self.register_buffer("ys_grid", ys, persistent=False)
        self.register_buffer("xs_grid", xs, persistent=False)

    def forward(self, prior_kpt: torch.Tensor, prior_cnf: torch.Tensor) -> torch.Tensor:
        kx = prior_kpt[:, :, 0:1].unsqueeze(-1)
        ky = prior_kpt[:, :, 1:2].unsqueeze(-1)
        cnf = prior_cnf.to(dtype=prior_kpt.dtype).clamp(0.0, 1.0)
        sigma = (0.015 + 0.08 * (1.0 - cnf)).unsqueeze(-1).unsqueeze(-1)
        dx = self.xs_grid.to(dtype=prior_kpt.dtype) - kx
        dy = self.ys_grid.to(dtype=prior_kpt.dtype) - ky
        heat = torch.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
        return heat * cnf.unsqueeze(-1).unsqueeze(-1)


class RepViTFeat(nn.Module):

    def __init__(self, in_chans: int = 28, variant: str = _DEFAULT_REPVIT_VARIANT,
                 pretrained: bool = True):
        super().__init__()
        resolved_variant = (
            _DEFAULT_REPVIT_VARIANT if variant == "repvit_m1_1" else variant
        )
        try:
            net = timm.create_model(
                resolved_variant, pretrained=pretrained, num_classes=0, features_only=True,
                out_indices=(1, 2, 3),
            )
        except Exception as exc:
            raise RuntimeError(
                f"failed to build {resolved_variant} with pretrained={pretrained}: {exc}. "
                "Pass pretrained=False explicitly if you genuinely want random weights "
                "(shape tests only) — do not let this fall back silently."
            ) from exc
        if pretrained:
            log_kv(_log, "backbone.pretrained", variant=resolved_variant,
                   weights="dist_450e_in1k",
                   in_chans=in_chans)
        else:
            log_kv(_log, "backbone.random_init", level=logging.WARNING,
                   variant=resolved_variant,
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
        self.variant = resolved_variant
        self.register_buffer(
            "imagenet_mean",
            torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.out_channels = net.feature_info.channels()

    def forward(self, x):
        mean = self.imagenet_mean.to(dtype=x.dtype)
        std = self.imagenet_std.to(dtype=x.dtype)
        x = torch.cat(((x[:, :3] - mean) / std, x[:, 3:]), dim=1)
        f2, f3, f4 = self.net(x)
        return f2, f3, f4


class Neck(nn.Module):
    def __init__(self, c2: int, c3: int, c4: int, out: int = 192):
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
        self.n = num_token
        self.e = dim * expansion
        self.s = s
        self.ln = nn.LayerNorm(dim)
        self.uv = nn.Linear(dim, 2 * self.e + s)
        self.gamma = nn.Parameter(torch.rand(2, s))
        self.beta = nn.Parameter(torch.rand(2, s))
        self.o = nn.Linear(self.e, dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.ln(x)
        uv = self.act(self.uv(x))
        u = uv[..., : self.e]
        v = uv[..., self.e : 2 * self.e]
        base = uv[..., 2 * self.e :]
        q = base * self.gamma[0] + self.beta[0]
        k = base * self.gamma[1] + self.beta[1]
        qk = torch.matmul(q, k.transpose(-1, -2)) / (float(self.s) ** 0.5)
        kernel = torch.relu(qk) ** 2
        vv = torch.matmul(kernel, v)
        return res + self.o(u * vv)
class SimCCHead(nn.Module):
    def __init__(self, in_ch: int, num_kpt: int, feat_h: int, feat_w: int,
                 Bx: int = 384, By: int = 512, Bz: int = 256, hidden: int = 256):
        super().__init__()
        if not all(0 <= j < num_kpt for j in POSE_Z_ROOT_JOINTS):
            raise ValueError(f"POSE_Z_ROOT_JOINTS must index {num_kpt} pose joints, "
                             f"got {POSE_Z_ROOT_JOINTS}")
        if not math.isfinite(POSE_Z_RANGE) or POSE_Z_RANGE <= 0:
            raise ValueError(f"POSE_Z_RANGE must be finite and positive, got {POSE_Z_RANGE}")
        self.K = num_kpt
        self.Bx, self.By, self.Bz = Bx, By, Bz
        self.conv = nn.Conv2d(in_ch, num_kpt, 1)
        self.fc_expand = nn.Linear(feat_h * feat_w, hidden)
        self.gau = GAU(num_kpt, hidden)
        self.fc_x = nn.Linear(hidden, Bx)
        self.fc_y = nn.Linear(hidden, By)
        self.fc_z = nn.Linear(hidden, Bz)
        self.fc_logsigma = nn.Linear(hidden, 3)
        self.register_buffer("cx", (torch.arange(Bx, dtype=torch.float32) + 0.5) / Bx, persistent=False)
        self.register_buffer("cy", (torch.arange(By, dtype=torch.float32) + 0.5) / By, persistent=False)
        self.register_buffer("cz", (torch.arange(Bz, dtype=torch.float32) + 0.5) / Bz, persistent=False)
        l, r = POSE_Z_ROOT_JOINTS
        _A = torch.eye(num_kpt, dtype=torch.float32)
        _A[:, l] -= 0.5
        _A[:, r] -= 0.5
        self.register_buffer("z_root_coef2", _A * _A, persistent=False)

    def forward(self, feat: torch.Tensor, return_logits: bool = False):
        v = self.conv(feat).flatten(2)
        v = self.fc_expand(v)
        v = self.gau(v)
        xl = self.fc_x(v); yl = self.fc_y(v); zl = self.fc_z(v)
        px = xl.softmax(-1); py = yl.softmax(-1); pz = zl.softmax(-1)
        x = (px * self.cx).sum(-1)
        y = (py * self.cy).sum(-1)
        z_norm = (pz * self.cz).sum(-1)
        z = (2.0 * z_norm - 1.0) * POSE_Z_RANGE
        z = z - pose_z_root(z, dim=1)
        kpt = torch.stack([x, y, z], dim=-1)
        cnf = (px.amax(-1) + py.amax(-1) + pz.amax(-1)) / 3.0
        sigma_norm = _staxpose_softplus(self.fc_logsigma(v), eps=1e-3)
        sigma_z_abs = sigma_norm[..., 2:3] * (2.0 * POSE_Z_RANGE)
        var_z = torch.matmul(self.z_root_coef2, sigma_z_abs * sigma_z_abs)
        sigma_z = torch.sqrt(var_z)
        sigma = torch.cat([sigma_norm[..., :2], sigma_z], dim=-1)
        if return_logits:
            return kpt, cnf, sigma, (xl, yl, zl)
        return kpt, cnf, sigma


class PoseHead(nn.Module):
    def __init__(self, in_ch: int = 192, num_kpt: int = _POSE_K, feat_hw=(32, 24), upsample: int = 2,
                 Bx: int = 384, By: int = 512, Bz: int = 256, oks_detach: bool = True):
        super().__init__()
        self.K = num_kpt
        self.up = upsample
        self.oks_detach = bool(oks_detach)
        self.Hf = feat_hw[0] * upsample
        self.Wf = feat_hw[1] * upsample
        self.heatmap = nn.Conv2d(in_ch, num_kpt, 1, bias=False)
        self.simcc = SimCCHead(in_ch, num_kpt, feat_hw[0], feat_hw[1], Bx, By, Bz)
        self.vis_conv = nn.Conv2d(in_ch, num_kpt * 3, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.oks_head = nn.Sequential(nn.Linear(in_ch, in_ch // 4), nn.ReLU(inplace=True),
                                      nn.Linear(in_ch // 4, 1))

    def forward(self, feat: torch.Tensor, return_aux: bool = False):
        if return_aux:
            kpt, cnf, sigma, simcc_logits = self.simcc(feat, return_logits=True)
        else:
            kpt, cnf, sigma = self.simcc(feat)
        feat_hr = F.interpolate(feat, scale_factor=float(self.up), mode="bilinear", align_corners=False)
        heat = self.heatmap(feat_hr)
        e = torch.exp(heat - heat.amax(dim=(2, 3), keepdim=True))
        heat_sm = e / e.sum(dim=(2, 3), keepdim=True)
        b, c = feat_hr.shape[0], feat_hr.shape[1]
        joint_feat = torch.bmm(
            heat_sm.reshape(b, self.K, -1),
            feat_hr.reshape(b, c, -1).transpose(1, 2),
        )
        vis = self.pool(self.vis_conv(feat_hr)).view(-1, self.K, 3).softmax(-1)
        oks_in = joint_feat
        if self.oks_detach and self.training and joint_feat.requires_grad:
            oks_in = joint_feat.detach()
        oks = torch.sigmoid(self.oks_head(oks_in)).squeeze(-1)
        if return_aux:
            aux = {
                "simcc_logits": simcc_logits,
                "neck_feat": feat,
                "heat_sm": heat_sm,
                "joint_feat": joint_feat,
            }
            return (kpt, cnf, sigma, vis, oks, joint_feat), aux
        return kpt, cnf, sigma, vis, oks, joint_feat


class StaxposePoseS(nn.Module):
    def __init__(self, H: int = 256, W: int = 192, num_kpt: int = _POSE_K,
                 variant: str = _DEFAULT_REPVIT_VARIANT,
                 pretrained: bool = True):
        _require_contract_shape(H, W, num_kpt)
        super().__init__()
        self.H, self.W, self.K = H, W, num_kpt
        self.prior = PriorHeatmap(H=H, W=W, num_kpt=num_kpt)
        self.backbone = RepViTFeat(in_chans=3 + num_kpt, variant=variant, pretrained=pretrained)
        c2, c3, c4 = self.backbone.out_channels
        self.neck = Neck(c2=c2, c3=c3, c4=c4, out=192)
        self.head = PoseHead(in_ch=192, num_kpt=num_kpt, feat_hw=(H // 8, W // 8),
                             Bx=_POSE_BX, By=_POSE_BY, Bz=_POSE_BZ)

    def forward(self, image, prior_kpt, prior_cnf, return_aux: bool = False):
        heat = self.prior(prior_kpt, prior_cnf)
        x = torch.cat([image, heat], dim=1)
        f2, f3, f4 = self.backbone(x)
        feat = self.neck(f2, f3, f4)
        return self.head(feat, return_aux=return_aux)


def export(out_path: Path, H: int = 256, W: int = 192, num_kpt: int = _POSE_K,
           variant: str = _DEFAULT_REPVIT_VARIANT, ios_target: int = 17,
           pretrained: bool = True, checkpoint: str | None = None):
    _require_contract_shape(H, W, num_kpt)
    torch.manual_seed(0)
    import staxpose_factory as _factory
    overrides = {}
    arch_kw = _factory.ARCH["pose"].resolved()
    if (H, W, num_kpt) != (arch_kw["H"], arch_kw["W"], arch_kw["num_kpt"]):
        overrides.update(H=H, W=W, num_kpt=num_kpt)
    def _canon_variant(v: str) -> str:
        return _DEFAULT_REPVIT_VARIANT if v == "repvit_m1_1" else v
    if _canon_variant(variant) != _canon_variant(arch_kw["variant"]):
        overrides["variant"] = variant
    model = _factory.build("pose", "ane", pretrained=pretrained,
                           checkpoint=checkpoint, **overrides).eval()
    weights_digest = _factory.weights_fp32_std_digest(model)
    import timm.utils as _tu
    n_fusable = sum(1 for _, m in model.backbone.net.named_modules()
                    if hasattr(m, "fuse") or hasattr(m, "reparameterize"))
    model.backbone.net = _tu.reparameterize_model(model.backbone.net)
    left = sum(1 for _, m in model.backbone.net.named_modules()
               if hasattr(m, "fuse") or hasattr(m, "reparameterize"))
    assert left == 0, f"RepViT fusion incomplete: {left} fusable submodules remain"
    log_kv(_log, "export.fused", model="pose", blocks=n_fusable, remaining=left, variant=variant)
    img = torch.randn(1, 3, H, W); pk = torch.rand(1, num_kpt, 3); pc = torch.rand(1, num_kpt)
    with torch.no_grad():
        out = model(img, pk, pc)
    names = _contract.MODELS["pose"].output_names()
    _contract.assert_outputs("pose", names)
    source_shapes = {n_: tuple(t.shape) for n_, t in zip(names, out)}
    _contract.assert_shapes("pose", source_shapes)
    n = sum(p.numel() for p in model.parameters()) / 1e6
    log_kv(_log, "export.pose", variant=variant, params_m=round(n, 2), pretrained=pretrained,
           contract=_contract.CONTRACT_VERSION, contract_hash=_contract.contract_hash(),
           shapes=";".join(f"{n_}{tuple(t.shape)}" for n_, t in zip(names, out)))
    traced = torch.jit.trace(model, (img, pk, pc), strict=False)
    inputs = [ct.TensorType(name="image", shape=(1, 3, H, W), dtype=np.float16),
              ct.TensorType(name="prior_kpt", shape=(1, num_kpt, 3), dtype=np.float16),
              ct.TensorType(name="prior_cnf", shape=(1, num_kpt), dtype=np.float16)]
    outputs = [ct.TensorType(name=n2, dtype=np.float16) for n2 in names]
    m = ct.convert(traced, inputs=inputs, outputs=outputs, convert_to="mlprogram",
                   compute_units=ct.ComputeUnit.CPU_AND_NE, compute_precision=ct.precision.FLOAT16,
                   minimum_deployment_target=getattr(ct.target, f"iOS{ios_target}"))
    m.short_description = "StaxposePose-S (RepViT + 3-level neck + 64x48 + SimCC dual-head + GAU)"
    m.author = "staxpose"
    m.save(str(out_path))
    _contract.assert_shapes("pose", source_shapes, artifact_path=str(out_path))
    stamp = _contract.export_stamp("pose", artifact_path=str(out_path))
    pre_stamp_digest = stamp.pop("staxpose.artifact_digest")
    stamp["staxpose.pre_stamp_artifact_digest"] = pre_stamp_digest
    stamp["staxpose.pre_stamp_artifact_digest_note"] = (
        "digest before metadata insertion; final shipped digest is in .contract.json"
    )
    stamp["staxpose.weights_fp32_std_digest"] = weights_digest
    for k_, v_ in stamp.items():
        m.user_defined_metadata[k_] = v_
    m.save(str(out_path))
    _contract.assert_shapes("pose", source_shapes, artifact_path=str(out_path))
    weight_extra = {"weights_fp32_std_digest": weights_digest}
    if checkpoint:
        import hashlib as _hashlib
        weight_extra["weights_sha256"] = _hashlib.sha256(
            Path(checkpoint).read_bytes()).hexdigest()
    sidecar = _contract.write_sidecar(
        "pose", str(out_path), backend="coreml", variant=variant,
        pretrained=pretrained, params_m=round(n, 3),
        pre_stamp_artifact_digest=pre_stamp_digest,
        **weight_extra,
    )
    log_kv(_log, "export.saved", path=str(out_path), sidecar=sidecar, model="pose")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/tmp/StaxposePose_dual.mlpackage"))
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--kpt", type=int, default=_contract.Shapes().K,
                    help="contract-locked; noncanonical values are rejected")
    ap.add_argument("--variant", type=str, default=_DEFAULT_REPVIT_VARIANT)
    ap.add_argument("--ios", type=int, default=17)
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false",
                    help="export with RANDOM backbone weights (shape/latency tests only)")
    ap.set_defaults(pretrained=True)
    ap.add_argument("--weights", type=str, default=None,
                    help="factory checkpoint (staxpose_factory.save_checkpoint format-2 "
                         "pose.pt); loaded via staxpose_factory.build, same as the "
                         "ExecuTorch exporter's --weights")
    args = ap.parse_args()
    if args.weights is None and args.pretrained:
        _canon = Path(__file__).resolve().parent.parent / "export" / "canonical_ckpts" / "pose.pt"
        if _canon.exists():
            args.weights = str(_canon)
            print(f"[weights] defaulting to canonical {_canon}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    export(args.out, H=args.height, W=args.width, num_kpt=args.kpt, variant=args.variant,
           ios_target=args.ios, pretrained=args.pretrained, checkpoint=args.weights)
