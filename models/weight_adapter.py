from __future__ import annotations

from typing import Dict
import torch


def _conv1x1_to_linear(w: torch.Tensor) -> torch.Tensor:
    assert w.dim() == 4 and w.shape[2] == 1 and w.shape[3] == 1
    return w.squeeze(-1).squeeze(-1).contiguous()


def _linear_to_conv1x1(w: torch.Tensor) -> torch.Tensor:
    assert w.dim() == 2
    return w.unsqueeze(-1).unsqueeze(-1).contiguous()


def _layernorm_ane_to_std_param(p: torch.Tensor) -> torch.Tensor:
    assert p.dim() == 4 and p.shape[0] == 1 and p.shape[2] == 1 and p.shape[3] == 1
    return p.view(-1).contiguous()


def _std_to_layernorm_ane_param(p: torch.Tensor) -> torch.Tensor:
    assert p.dim() == 1
    return p.view(1, -1, 1, 1).contiguous()


def _pe_t_ane_to_std(p: torch.Tensor) -> torch.Tensor:
    assert p.dim() == 4 and p.shape[0] == 1 and p.shape[3] == 1
    return p.permute(0, 2, 3, 1).contiguous()


def _pe_t_std_to_ane(p: torch.Tensor) -> torch.Tensor:
    assert p.dim() == 4 and p.shape[0] == 1 and p.shape[2] == 1
    return p.permute(0, 3, 1, 2).contiguous()


def _pe_j_ane_to_std(p: torch.Tensor) -> torch.Tensor:
    assert p.dim() == 4 and p.shape[0] == 1 and p.shape[2] == 1
    return p.permute(0, 2, 3, 1).contiguous()


def _pe_j_std_to_ane(p: torch.Tensor) -> torch.Tensor:
    assert p.dim() == 4 and p.shape[0] == 1 and p.shape[1] == 1
    return p.permute(0, 3, 1, 2).contiguous()


def _type_emb_ane_to_std(p: torch.Tensor) -> torch.Tensor:
    assert p.dim() == 4 and p.shape[0] == 1 and p.shape[2] == 1 and p.shape[3] == 1
    return p.permute(0, 2, 3, 1).contiguous()


def _type_emb_std_to_ane(p: torch.Tensor) -> torch.Tensor:
    assert p.dim() == 4 and p.shape[0] == 1 and p.shape[1] == 1 and p.shape[2] == 1
    return p.permute(0, 3, 1, 2).contiguous()


_BODY_CONV1X1_KEYS_TOPLEVEL = [
    "in_proj",
    "bbox_proj",
    "img_proj",
    "tail_proj",
    "hist_proj",
    "final_proj",
    "head_kpt", "head_vel", "head_rot",
    "head_trans",
    "head_sigma", "head_vis", "head_hand_box",
]


def ane_to_std(ane_sd: Dict[str, torch.Tensor], variant: str) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}

    if variant == "body":
        toplevel_conv = _BODY_CONV1X1_KEYS_TOPLEVEL
    else:
        raise ValueError(f"unknown variant: {variant}")

    for k, v in ane_sd.items():
        is_toplevel_conv_w = any(k == f"{name}.weight" for name in toplevel_conv)
        is_toplevel_conv_b = any(k == f"{name}.bias" for name in toplevel_conv)
        if is_toplevel_conv_w:
            out[k] = _conv1x1_to_linear(v)
            continue
        if is_toplevel_conv_b:
            out[k] = v.contiguous()
            continue

        if k.endswith(".weight") and any(
            f".{sub}." in k or k.endswith(f".{sub}.weight")
            for sub in ("q", "k", "v", "o", "fc1", "fc2", "fuse_a", "fuse_b")
        ):
            if v.dim() == 4 and v.shape[2] == 1 and v.shape[3] == 1:
                out[k] = _conv1x1_to_linear(v)
                continue
        if k.endswith(".bias") and any(
            f".{sub}." in k or k.endswith(f".{sub}.bias")
            for sub in ("q", "k", "v", "o", "fc1", "fc2", "fuse_a", "fuse_b")
        ):
            if v.dim() == 1:
                out[k] = v.contiguous()
                continue

        if k.endswith(".weight") or k.endswith(".bias"):
            if (".n1." in k or ".n2." in k or "final_norm." in k) and v.dim() == 4:
                out[k] = _layernorm_ane_to_std_param(v)
                continue

        if k == "pe_t":
            out[k] = _pe_t_ane_to_std(v); continue
        if k == "pe_j":
            out[k] = _pe_j_ane_to_std(v); continue
        if k in ("type_body", "type_ext", "type_tail"):
            out[k] = _type_emb_ane_to_std(v); continue

        out[k] = v.contiguous()

    return out


def std_to_ane(std_sd: Dict[str, torch.Tensor], variant: str) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}

    if variant == "body":
        toplevel_conv = _BODY_CONV1X1_KEYS_TOPLEVEL
    else:
        raise ValueError(f"unknown variant: {variant}")

    for k, v in std_sd.items():
        is_toplevel_conv_w = any(k == f"{name}.weight" for name in toplevel_conv)
        is_toplevel_conv_b = any(k == f"{name}.bias" for name in toplevel_conv)
        if is_toplevel_conv_w:
            out[k] = _linear_to_conv1x1(v); continue
        if is_toplevel_conv_b:
            out[k] = v.contiguous(); continue

        if k.endswith(".weight") and any(
            f".{sub}." in k or k.endswith(f".{sub}.weight")
            for sub in ("q", "k", "v", "o", "fc1", "fc2", "fuse_a", "fuse_b")
        ):
            if v.dim() == 2:
                out[k] = _linear_to_conv1x1(v); continue
        if k.endswith(".bias") and any(
            f".{sub}." in k or k.endswith(f".{sub}.bias")
            for sub in ("q", "k", "v", "o", "fc1", "fc2", "fuse_a", "fuse_b")
        ):
            if v.dim() == 1:
                out[k] = v.contiguous(); continue

        if k.endswith(".weight") or k.endswith(".bias"):
            if (".n1." in k or ".n2." in k or "final_norm." in k) and v.dim() == 1:
                out[k] = _std_to_layernorm_ane_param(v); continue

        if k == "pe_t":
            out[k] = _pe_t_std_to_ane(v); continue
        if k == "pe_j":
            out[k] = _pe_j_std_to_ane(v); continue
        if k in ("type_body", "type_ext", "type_tail"):
            out[k] = _type_emb_std_to_ane(v); continue

        out[k] = v.contiguous()

    return out
