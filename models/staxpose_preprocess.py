from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn.functional as F

import staxpose_contract as _contract


_SHAPES = _contract.Shapes()
_BODY_KPT_INDEX = {name: index for index, name in enumerate(_contract.BODY25_KPT_NAMES)}
_WRIST_ANCHOR_NAMES = ("left_wrist", "right_wrist")
_HAND_ANCHOR_NAMES = tuple(
    tuple(_contract.BODY25_KPT_NAMES[body_i]
          for body_i, _ in _contract.HAND_ANCHOR_BODY_SLOTS[side])
    for side in _contract.HAND_SIDE_ORDER
)

IMAGE_STORAGE_DTYPE = torch.uint8
IMAGE_MODEL_DTYPE = torch.float16
BGRA8_UNORM_MAX = 255.0


@dataclass(frozen=True)
class PreprocSpec:
    T: int = _SHAPES.T
    body_J: int = _SHAPES.K
    hand_J: int = _SHAPES.HAND_J
    hand_batch: int = _SHAPES.HAND_BATCH

    body_pose_w: int = _SHAPES.W
    body_pose_h: int = _SHAPES.H
    hand_pose_w: int = _SHAPES.HAND_HW
    hand_pose_h: int = _SHAPES.HAND_HW
    yolo_size: int = 640

    anchor_idx: Tuple[int, ...] = tuple(
        _BODY_KPT_INDEX[name] for name in _WRIST_ANCHOR_NAMES)
    hand_size_frac: float = 0.35
    hand_pad_ratio_bootstrap: float = _contract.HAND_CROP_PAD_RATIO_BOOTSTRAP
    hand_pad_ratio_tracked: float = _contract.HAND_CROP_PAD_RATIO_TRACKED
    yolo_pad_frac: float = 0.125
    body_aspect: float = 3.0 / 4.0
    default_hfov_deg: float = 69.0


SPEC = PreprocSpec()


def _validate_size(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _validate_source_size(src_w: int, src_h: int) -> None:
    _validate_size("src_w", src_w)
    _validate_size("src_h", src_h)


def _validate_bbox_xywh(bbox_xywh: torch.Tensor, name: str) -> None:
    if not torch.is_tensor(bbox_xywh):
        raise TypeError(f"{name} must be a torch.Tensor")
    if bbox_xywh.ndim == 0 or bbox_xywh.shape[-1] != 4:
        raise ValueError(f"{name} must have shape (..., 4), got {tuple(bbox_xywh.shape)}")
    if bbox_xywh.numel() == 0:
        raise ValueError(f"{name} must contain at least one box")
    if not bbox_xywh.is_floating_point():
        raise TypeError(f"{name} must have a floating-point dtype, got {bbox_xywh.dtype}")
    if not bool(torch.isfinite(bbox_xywh).all()):
        raise ValueError(f"{name} must contain only finite values")
    if not bool((bbox_xywh[..., 2:] > 0).all()):
        raise ValueError(f"{name} widths and heights must be positive")


def focal_px(hfov_deg: torch.Tensor | float, src_w: int, src_h: int) -> torch.Tensor:
    _validate_source_size(src_w, src_h)
    if not torch.is_tensor(hfov_deg):
        hfov_deg = torch.tensor(float(hfov_deg))
    if hfov_deg.numel() == 0:
        raise ValueError("hfov_deg must contain at least one value")
    valid = torch.isfinite(hfov_deg) & (hfov_deg > 0) & (hfov_deg < 180)
    if not bool(valid.all()):
        raise ValueError("hfov_deg must be finite and satisfy 0 < hfov_deg < 180")
    half = hfov_deg * math.pi / 180.0 / 2.0
    return (max(src_w, src_h) / 2.0) / torch.tan(half)


def angular_bbox(bbox_xywh: torch.Tensor, f_px: torch.Tensor,
                 src_w: int, src_h: int) -> torch.Tensor:
    _validate_source_size(src_w, src_h)
    _validate_bbox_xywh(bbox_xywh, "bbox_xywh")
    if not torch.is_tensor(f_px):
        f_px = torch.as_tensor(f_px, dtype=bbox_xywh.dtype, device=bbox_xywh.device)
    else:
        f_px = f_px.to(dtype=bbox_xywh.dtype, device=bbox_xywh.device)
    if f_px.numel() == 0 or not bool(torch.isfinite(f_px).all()) or not bool((f_px > 0).all()):
        raise ValueError("f_px must contain finite positive values")
    if f_px.ndim == 1 and bbox_xywh.ndim > 2:
        if f_px.shape[0] != bbox_xywh.shape[0]:
            raise ValueError(
                f"per-batch f_px has length {f_px.shape[0]}, expected {bbox_xywh.shape[0]}")
        f_px = f_px.reshape((f_px.shape[0],) + (1,) * (bbox_xywh.ndim - 2))
    x, y, w, h = bbox_xywh.unbind(-1)
    mid_x = x + w / 2.0
    mid_y = y + h / 2.0
    cx = (mid_x - src_w / 2.0) / f_px
    cy = (mid_y - src_h / 2.0) / f_px
    aw = w / f_px
    ah = h / f_px
    return torch.stack([cx, cy, aw, ah], dim=-1)


def cxcywh_norm_to_xywh_px(bbox_cxcywh_norm: torch.Tensor,
                           src_w: int, src_h: int) -> torch.Tensor:
    _validate_source_size(src_w, src_h)
    _validate_bbox_xywh(bbox_cxcywh_norm, "bbox_cxcywh_norm")
    cx, cy, w, h = bbox_cxcywh_norm.unbind(-1)
    return torch.stack([
        (cx - w / 2.0) * src_w,
        (cy - h / 2.0) * src_h,
        w * src_w,
        h * src_h,
    ], dim=-1)


def xywh_px_to_cxcywh_norm(bbox_xywh_px: torch.Tensor,
                           src_w: int, src_h: int) -> torch.Tensor:
    _validate_source_size(src_w, src_h)
    _validate_bbox_xywh(bbox_xywh_px, "bbox_xywh_px")
    x, y, w, h = bbox_xywh_px.unbind(-1)
    return torch.stack([
        (x + w / 2.0) / src_w,
        (y + h / 2.0) / src_h,
        w / src_w,
        h / src_h,
    ], dim=-1)


def pad_and_aspect(bbox_xywh: torch.Tensor, src_w: int, src_h: int,
                   spec: PreprocSpec = SPEC, validate: bool = True) -> torch.Tensor:
    if validate:
        _validate_source_size(src_w, src_h)
        _validate_bbox_xywh(bbox_xywh, "bbox_xywh")
    x, y, w, h = bbox_xywh.unbind(-1)
    pad_x = w * spec.yolo_pad_frac
    pad_y = h * spec.yolo_pad_frac
    x = x - pad_x
    y = y - pad_y
    w = w + 2 * pad_x
    h = h + 2 * pad_y
    ar = spec.body_aspect
    wide = (w / h) > ar
    new_h = torch.where(wide, w / ar, h)
    y = torch.where(wide, y - (new_h - h) / 2, y)
    h = torch.where(wide, new_h, h)
    new_w = torch.where(~wide, h * ar, w)
    x = torch.where(~wide, x - (new_w - w) / 2, x)
    w = torch.where(~wide, new_w, w)
    return torch.stack([x, y, w, h], dim=-1)


def crop_grid(bbox_xywh: torch.Tensor, out_h: int, out_w: int,
              src_w: torch.Tensor, src_h: torch.Tensor) -> torch.Tensor:
    x, y, w, h = bbox_xywh.unbind(-1)
    dev, dt = bbox_xywh.device, bbox_xywh.dtype
    ys = (torch.arange(out_h, device=dev, dtype=dt) + 0.5) / out_h
    xs = (torch.arange(out_w, device=dev, dtype=dt) + 0.5) / out_w
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    sx = x[:, None, None] + gx[None] * w[:, None, None]
    sy = y[:, None, None] + gy[None] * h[:, None, None]
    nx = 2 * sx / src_w[:, None, None] - 1
    ny = 2 * sy / src_h[:, None, None] - 1
    return torch.stack([nx, ny], dim=-1)


def grid_crop(image: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros",
                         align_corners=False)


def crop_resize(image: torch.Tensor, bbox_xywh: torch.Tensor,
                out_h: int, out_w: int) -> torch.Tensor:
    _validate_size("out_h", out_h)
    _validate_size("out_w", out_w)
    _validate_bbox_xywh(bbox_xywh, "bbox_xywh")
    if bbox_xywh.ndim != 2:
        raise ValueError(
            f"bbox_xywh must have shape (B, 4), got {tuple(bbox_xywh.shape)}")
    if not torch.is_tensor(image):
        raise TypeError("image must be a torch.Tensor")
    if image.ndim != 4:
        raise ValueError(f"image must have shape (B, C, H, W), got {tuple(image.shape)}")
    if not image.is_floating_point():
        raise TypeError(f"image must have a floating-point dtype, got {image.dtype}")
    B, C, H, W = image.shape
    if bbox_xywh.shape[0] != B:
        raise ValueError(
            f"bbox_xywh batch size {bbox_xywh.shape[0]} must match image batch size {B}")
    bbox_xywh = bbox_xywh.to(device=image.device, dtype=image.dtype)
    x, y, w, h = bbox_xywh.unbind(-1)
    ys = (torch.arange(out_h, device=image.device, dtype=image.dtype) + 0.5) / out_h
    xs = (torch.arange(out_w, device=image.device, dtype=image.dtype) + 0.5) / out_w
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gx = gx[None].expand(B, -1, -1)
    gy = gy[None].expand(B, -1, -1)
    sx = (x[:, None, None] + gx * w[:, None, None])
    sy = (y[:, None, None] + gy * h[:, None, None])
    nx = 2 * sx / W - 1
    ny = 2 * sy / H - 1
    grid = torch.stack([nx, ny], dim=-1)
    return F.grid_sample(image, grid, mode="bilinear",
                         padding_mode="zeros", align_corners=False)


def hand_bboxes(body_kpt_norm: torch.Tensor, body_bbox_xywh: torch.Tensor,
                src_w: int, src_h: int,
                wrist_zcam_m: torch.Tensor, hand_len_cm: torch.Tensor,
                f_px: torch.Tensor, spec: PreprocSpec = SPEC,
                return_meta: bool = False):
    _validate_source_size(src_w, src_h)
    _validate_bbox_xywh(body_bbox_xywh, "body_bbox_xywh")
    B = body_kpt_norm.shape[0]
    dt = body_kpt_norm.dtype
    dev = body_kpt_norm.device
    n_hands = len(_contract.HAND_SIDE_ORDER)
    bx, by, bw, bh = body_bbox_xywh.unbind(-1)

    def body_px(name: str) -> torch.Tensor:
        j = _BODY_KPT_INDEX[name]
        return torch.stack([bx + body_kpt_norm[:, j, 0] * bw,
                            by + body_kpt_norm[:, j, 1] * bh], dim=-1)

    def rect_to_out(cx_px, cy_px, w_px, h_px):
        return torch.stack([cx_px / src_w, cy_px / src_h,
                            w_px / src_w, h_px / src_h], dim=-1)

    size_px = spec.hand_size_frac * torch.minimum(bw, bh)
    idx = torch.tensor(spec.anchor_idx, device=dev)
    ox = body_kpt_norm[:, idx, 0]
    oy = body_kpt_norm[:, idx, 1]
    legacy = torch.stack([
        (bx[:, None] + ox * bw[:, None]) / src_w,
        (by[:, None] + oy * bh[:, None]) / src_h,
        (size_px / src_w)[:, None].expand_as(ox),
        (size_px / src_h)[:, None].expand_as(oy),
    ], dim=-1)

    f_px_t = torch.as_tensor(f_px, dtype=dt, device=dev).expand(B)
    wrist_z_cm = wrist_zcam_m.to(dtype=dt, device=dev) * 100.0
    hand_len = hand_len_cm.to(dtype=dt, device=dev)
    out = []
    pads = []
    sides = []
    for side_i in range(n_hands):
        pts = torch.stack([body_px(n) for n in _HAND_ANCHOR_NAMES[side_i]], dim=1)
        lo = pts.amin(dim=1)
        hi = pts.amax(dim=1)
        center = (lo + hi) / 2.0
        extent = (hi - lo).amax(dim=-1)
        pad = (spec.hand_pad_ratio_bootstrap * hand_len[:, side_i]
               * f_px_t / wrist_z_cm[:, side_i])
        side = extent + 2.0 * pad
        box = rect_to_out(center[:, 0], center[:, 1], side, side)
        finite = (torch.isfinite(pts).flatten(1).all(dim=1)
                  & torch.isfinite(side) & (pad > 0))
        out.append(torch.where(finite[:, None], box, legacy[:, side_i]))
        pads.append(pad)
        sides.append(side)
    boxes = torch.stack(out, dim=1)
    if return_meta:
        return boxes, {"pad_px": torch.stack(pads, dim=1),
                       "side_px": torch.stack(sides, dim=1)}
    return boxes


def hand_bboxes_tracked(hand_kpt_px: torch.Tensor, wrist_zcam_m: torch.Tensor,
                        hand_len_cm: torch.Tensor, f_px: torch.Tensor,
                        src_w: int, src_h: int, spec: PreprocSpec = SPEC,
                        return_meta: bool = False):
    _validate_source_size(src_w, src_h)
    B = hand_kpt_px.shape[0]
    dt = hand_kpt_px.dtype
    dev = hand_kpt_px.device
    f_px_t = torch.as_tensor(f_px, dtype=dt, device=dev).expand(B)
    wrist_z_cm = wrist_zcam_m.to(dtype=dt, device=dev) * 100.0
    hand_len = hand_len_cm.to(dtype=dt, device=dev)
    lo = hand_kpt_px.amin(dim=2)
    hi = hand_kpt_px.amax(dim=2)
    center = (lo + hi) / 2.0
    extent = (hi - lo).amax(dim=-1)
    pad = (spec.hand_pad_ratio_tracked * hand_len
           * f_px_t[:, None] / wrist_z_cm)
    side = extent + 2.0 * pad
    boxes = torch.stack([center[..., 0] / src_w, center[..., 1] / src_h,
                         side / src_w, side / src_h], dim=-1)
    finite = (torch.isfinite(hand_kpt_px).flatten(2).all(dim=2)
              & torch.isfinite(side) & (pad > 0))
    boxes = torch.where(finite[..., None], boxes,
                        torch.full_like(boxes, float("nan")))
    if return_meta:
        return boxes, {"pad_px": pad, "side_px": side}
    return boxes


def normalize_image(image_u8: torch.Tensor) -> torch.Tensor:
    if image_u8.dtype != IMAGE_STORAGE_DTYPE:
        raise TypeError(
            f"image_u8 must contain BGRA8Unorm bytes ({IMAGE_STORAGE_DTYPE}), "
            f"got {image_u8.dtype}")
    return (image_u8.to(dtype=torch.float32) / BGRA8_UNORM_MAX).to(
        dtype=IMAGE_MODEL_DTYPE)


__all__ = [
    "PreprocSpec", "SPEC", "IMAGE_STORAGE_DTYPE", "IMAGE_MODEL_DTYPE",
    "BGRA8_UNORM_MAX", "focal_px", "angular_bbox",
    "cxcywh_norm_to_xywh_px", "xywh_px_to_cxcywh_norm", "pad_and_aspect",
    "crop_resize", "hand_bboxes", "hand_bboxes_tracked", "normalize_image",
]
