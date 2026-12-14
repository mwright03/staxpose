from __future__ import annotations

import torch


def _max_abs_component(v: torch.Tensor) -> torch.Tensor:
    return torch.maximum(
        torch.maximum(v[..., 0:1].abs(), v[..., 1:2].abs()),
        v[..., 2:3].abs(),
    )


def rot6d_to_matrix(r6: torch.Tensor) -> torch.Tensor:
    if r6.shape[-1] != 6:
        raise ValueError(f"expected (..., 6) rotation tensor, got {tuple(r6.shape)}")

    a1 = r6[..., 0:3]
    a2 = r6[..., 3:6]

    _eps = 1e-6
    _collinear_eps = 1e-3
    z = torch.zeros_like(a1[..., 0:1])
    o = torch.ones_like(a1[..., 0:1])
    e1 = torch.cat([o, z, z], dim=-1)
    e2 = torch.cat([z, o, z], dim=-1)
    e3 = torch.cat([z, z, o], dim=-1)

    scale1 = _max_abs_component(a1)
    a1_scaled = a1 / scale1.clamp_min(_eps)
    norm1_sq = (a1_scaled * a1_scaled).sum(-1, keepdim=True)
    b1_candidate = a1_scaled * torch.rsqrt(norm1_sq.clamp_min(_eps))
    b1 = torch.where(scale1 > _eps, b1_candidate, e1)

    scale2 = _max_abs_component(a2)
    a2_scaled = a2 / scale2.clamp_min(_eps)
    u2 = a2_scaled - (b1 * a2_scaled).sum(-1, keepdim=True) * b1
    u2_scale = _max_abs_component(u2)
    u2_scaled = u2 / u2_scale.clamp_min(_eps)
    norm2_sq = (u2_scaled * u2_scaled).sum(-1, keepdim=True)
    b2_candidate = u2_scaled * torch.rsqrt(norm2_sq.clamp_min(_eps))

    ax, ay, az = b1[..., 0:1].abs(), b1[..., 1:2].abs(), b1[..., 2:3].abs()
    axis_xy = torch.where(ax <= ay, e1, e2)
    fallback_axis = torch.where(torch.minimum(ax, ay) <= az, axis_xy, e3)
    fallback_u2 = fallback_axis - (b1 * fallback_axis).sum(-1, keepdim=True) * b1
    fallback_scale = _max_abs_component(fallback_u2)
    fallback_scaled = fallback_u2 / fallback_scale.clamp_min(_eps)
    fallback_norm_sq = (fallback_scaled * fallback_scaled).sum(-1, keepdim=True)
    b2_fallback = fallback_scaled * torch.rsqrt(fallback_norm_sq.clamp_min(_eps))
    b2 = torch.where(u2_scale > _collinear_eps, b2_candidate, b2_fallback)
    b2 = b2 - (b1 * b2).sum(-1, keepdim=True) * b1
    b2_scale = _max_abs_component(b2)
    b2_scaled = b2 / b2_scale.clamp_min(_eps)
    b2 = b2_scaled * torch.rsqrt(
        (b2_scaled * b2_scaled).sum(-1, keepdim=True).clamp_min(_eps)
    )

    b3 = torch.cat([
        b1[..., 1:2] * b2[..., 2:3] - b1[..., 2:3] * b2[..., 1:2],
        b1[..., 2:3] * b2[..., 0:1] - b1[..., 0:1] * b2[..., 2:3],
        b1[..., 0:1] * b2[..., 1:2] - b1[..., 1:2] * b2[..., 0:1],
    ], dim=-1)
    b3_scale = _max_abs_component(b3)
    b3_scaled = b3 / b3_scale.clamp_min(_eps)
    b3 = b3_scaled * torch.rsqrt(
        (b3_scaled * b3_scaled).sum(-1, keepdim=True).clamp_min(_eps)
    )
    return torch.cat([b1.unsqueeze(-1), b2.unsqueeze(-1), b3.unsqueeze(-1)], dim=-1)


def staxpose_softplus(x: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    positive = 0.5 * x + 0.5 * x.abs()
    return positive + torch.log1p(torch.exp(-x.abs())) + eps


def matrix_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    if R.shape[-2:] != (3, 3):
        raise ValueError(f"expected (..., 3, 3) rotation matrix, got {tuple(R.shape)}")
    return torch.cat([R[..., 0], R[..., 1]], dim=-1)


def slerp_rot6(prev_rot6: torch.Tensor, new_rot6: torch.Tensor,
               alpha: torch.Tensor | float) -> torch.Tensor:
    if prev_rot6.shape[-1] != 6 or new_rot6.shape[-1] != 6:
        raise ValueError(
            f"expected 6D rotations, got {tuple(prev_rot6.shape)} and "
            f"{tuple(new_rot6.shape)}")
    R_prev = rot6d_to_matrix(prev_rot6)
    R_new = rot6d_to_matrix(new_rot6)
    if not torch.is_tensor(alpha):
        alpha = torch.as_tensor(alpha, dtype=R_prev.dtype, device=R_prev.device)
    alpha = alpha.to(dtype=R_prev.dtype, device=R_prev.device)

    R_rel = R_prev.transpose(-1, -2) @ R_new
    w, v = _matrix_to_quaternion(R_rel)

    sgn = torch.where(w < 0, -torch.ones_like(w), torch.ones_like(w))
    w = w * sgn
    v = v * sgn[..., None]

    n2 = (v * v).sum(-1)
    n = torch.sqrt(n2.clamp_min(1e-30))
    half_theta = torch.atan2(n, w)

    axis = v / n.clamp_min(1e-15)[..., None]

    at = alpha * half_theta
    w_t = torch.cos(at)
    v_t = torch.sin(at)[..., None] * axis
    R_step = _quaternion_to_matrix(w_t, v_t)
    return matrix_to_rot6d(R_prev @ R_step)


def _matrix_to_quaternion(R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]

    t0 = 1.0 + m00 + m11 + m22
    t1 = 1.0 + m00 - m11 - m22
    t2 = 1.0 - m00 + m11 - m22
    t3 = 1.0 - m00 - m11 + m22

    s0 = 2.0 * torch.sqrt(t0.clamp_min(1e-12))
    s1 = 2.0 * torch.sqrt(t1.clamp_min(1e-12))
    s2 = 2.0 * torch.sqrt(t2.clamp_min(1e-12))
    s3 = 2.0 * torch.sqrt(t3.clamp_min(1e-12))

    q0 = torch.stack([0.25 * s0, (m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0], -1)
    q1 = torch.stack([(m21 - m12) / s1, 0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1], -1)
    q2 = torch.stack([(m02 - m20) / s2, (m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2], -1)
    q3 = torch.stack([(m10 - m01) / s3, (m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3], -1)

    t12 = torch.where((t1 >= t2)[..., None], q1, q2)
    t123 = torch.where((torch.maximum(t1, t2) >= t3)[..., None], t12, q3)
    q = torch.where((t0 >= torch.maximum(torch.maximum(t1, t2), t3))[..., None], q0, t123)

    q = q / torch.sqrt((q * q).sum(-1, keepdim=True).clamp_min(1e-30))
    return q[..., 0], q[..., 1:4]


def _quaternion_to_matrix(w: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], -1)
    row1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], -1)
    row2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], -1)
    return torch.stack([row0, row1, row2], -2)


def hand_rotation_ema(prev_rot6: torch.Tensor, new_rot6: torch.Tensor,
                      visibility: torch.Tensor) -> torch.Tensor:
    import staxpose_contract as _contract
    if visibility.shape[-1] != 3:
        raise ValueError(
            f"visibility must be (..., S, 3), got {tuple(visibility.shape)}")
    if visibility.shape[:-1] != new_rot6.shape[:-1]:
        raise ValueError(
            f"visibility slots {tuple(visibility.shape[:-1])} do not match rotations "
            f"{tuple(new_rot6.shape[:-1])}")
    alphas = torch.tensor(
        [_contract.HAND_ROT_EMA_ALPHA_VISIBLE,
         _contract.HAND_ROT_EMA_ALPHA_OCCLUDED,
         _contract.HAND_ROT_EMA_ALPHA_OUT_OF_FRAME],
        dtype=new_rot6.dtype, device=new_rot6.device)
    alpha = alphas[visibility.argmax(dim=-1)]
    return slerp_rot6(prev_rot6, new_rot6, alpha)


ROT6_IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


def init_rotation_head_(head, weight_std: float = 1e-3) -> None:
    import torch.nn as nn
    if not hasattr(head, "weight") or head.weight.shape[0] != 6:
        raise ValueError(
            f"init_rotation_head_ expects a head with 6 output channels, got "
            f"{tuple(head.weight.shape) if hasattr(head, 'weight') else type(head)}")
    with torch.no_grad():
        nn.init.normal_(head.weight, mean=0.0, std=weight_std)
        if head.bias is None:
            raise ValueError("rotation head must have a bias to carry the identity")
        head.bias.copy_(torch.tensor(ROT6_IDENTITY, dtype=head.bias.dtype))
