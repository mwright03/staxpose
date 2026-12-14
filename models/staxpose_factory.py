from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import staxpose_contract as contract
from staxpose_logging import get_logger, log_kv

log = get_logger(__name__)
S = contract.Shapes

Form = Literal["ane", "std"]
_VALID_FORMS = frozenset(("ane", "std"))
_IDENTITY_ATTR = "_staxpose_factory_identity"
_BUILD_FORM_ATTR = "_staxpose_factory_build_form"


def _freeze_identity_value(value: Any, path: str) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} keys must be strings, got {type(key).__name__}")
            frozen[key] = _freeze_identity_value(item, f"{path}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_identity_value(item, f"{path}[{i}]")
                     for i, item in enumerate(value))
    raise TypeError(
        f"{path} must contain only checkpoint-safe immutable values, got "
        f"{type(value).__name__}")


def _freeze_mapping(value: Mapping[str, Any], path: str) -> Mapping[str, Any]:
    frozen = _freeze_identity_value(value, path)
    if not isinstance(frozen, MappingProxyType):
        raise TypeError(f"{path} must be a mapping")
    return frozen


def _plain_identity_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_identity_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_plain_identity_value(item) for item in value)
    return value


@dataclass(frozen=True)
class Arch:
    key: str
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    has_std_form: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "kwargs", _freeze_mapping(self.kwargs, f"ARCH[{self.key!r}].kwargs"))

    def resolved(self) -> dict[str, Any]:
        return _plain_identity_value(self.kwargs)


@dataclass(frozen=True)
class ModelIdentity:
    key: str
    form: Form
    kwargs: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"identity key must be a string, got {type(self.key).__name__}")
        if not isinstance(self.form, str) or self.form not in _VALID_FORMS:
            raise ValueError(f"invalid identity form {self.form!r}")
        object.__setattr__(self, "kwargs",
                           _freeze_mapping(self.kwargs, f"identity[{self.key!r}].kwargs"))

    def canonical(self) -> dict[str, Any]:
        return {"key": self.key, "form": self.form,
                "kwargs": _plain_identity_value(self.kwargs)}


ARCH: dict[str, Arch] = {
    "pose": Arch(
        key="pose",
        kwargs=dict(H=S.H, W=S.W, num_kpt=S.K, variant="repvit_m1_1"),
        has_std_form=False,
    ),
    "hand": Arch(
        key="hand",
        kwargs=dict(H=S.HAND_HW, W=S.HAND_HW, num_kpt=S.HAND_J, num_rot=S.HAND_ROT,
                    variant="repvit_m0_9", d_summary=S.D, temporal="none"),
        has_std_form=False,
    ),
    "body_transformer": Arch(
        key="body_transformer",
        kwargs=dict(T=S.T, J=S.K, d=S.D, depth=5, heads=4, mlp_ratio=2,
                    num_rot=S.BODY_ROT, num_ext=S.NUM_HANDS, n_hops=3,
                    sigma=contract.SIGMA, use_img_feat=True),
    ),
}


def _normalize_form(key: str, form: str) -> Form:
    if not isinstance(form, str) or form not in _VALID_FORMS:
        raise ValueError(f"invalid form {form!r}; expected one of {sorted(_VALID_FORMS)}")
    if form == "std" and not ARCH[key].has_std_form:
        return "ane"
    return form


def _identity_form(key: str) -> Form:
    return "std" if ARCH[key].has_std_form else "ane"


def _attach_identity(model, key: str, build_form: Form,
                     kwargs: Mapping[str, Any]) -> ModelIdentity:
    identity = ModelIdentity(key=key, form=_identity_form(key), kwargs=kwargs)
    setattr(model, _IDENTITY_ATTR, identity)
    setattr(model, _BUILD_FORM_ATTR, build_form)
    return identity


def _model_identity(model) -> tuple[ModelIdentity, Form]:
    identity = getattr(model, _IDENTITY_ATTR, None)
    build_form = getattr(model, _BUILD_FORM_ATTR, None)
    if (not isinstance(identity, ModelIdentity) or not isinstance(build_form, str)
            or build_form not in _VALID_FORMS):
        raise ValueError(
            "model has no validated factory identity; construct it with "
            "staxpose_factory.build() before saving or loading a checkpoint")
    if identity.key not in ARCH:
        raise ValueError(f"model identity has unknown key {identity.key!r}")
    if identity.form != _identity_form(identity.key):
        raise ValueError(
            f"model identity form {identity.form!r} is not canonical for {identity.key!r}")
    if _normalize_form(identity.key, build_form) != build_form:
        raise ValueError(
            f"model build form {build_form!r} is not normalized for {identity.key!r}")
    missing = set(ARCH[identity.key].kwargs) - set(identity.kwargs)
    if missing:
        raise ValueError(
            f"model identity is not fully resolved; missing kwargs {sorted(missing)}")
    return identity, build_form


def build(key: str, form: Form = "ane", *, pretrained: bool | None = None,
          checkpoint: str | None = None, **overrides):
    if key not in ARCH:
        raise KeyError(f"unknown model {key!r}; known: {sorted(ARCH)}")
    form = _normalize_form(key, form)
    arch = ARCH[key]
    kw = arch.resolved()
    if overrides:
        unknown = set(overrides) - set(kw) - {"pretrained"}
        if unknown and key in ("pose", "hand"):
            pass
        kw.update(overrides)
        log_kv(log, "factory.override", level=30, model=key, form=form,
               overrides={k: overrides[k] for k in sorted(overrides)},
               note="an override that reaches an export changes the shipped network")

    if pretrained is None:
        pretrained = key in ("pose", "hand")

    if key == "pose":
        from staxpose_pose import StaxposePoseS
        m = StaxposePoseS(pretrained=pretrained, **kw)
    elif key == "hand":
        from staxpose_hand_pose import StaxposeHandPose
        m = StaxposeHandPose(pretrained=pretrained, **kw)
    elif key == "body_transformer":
        if form == "std":
            from staxpose_transformer_std import StaxposeTransformerStd as M
        else:
            from staxpose_transformer import StaxposeTransformer as M
        m = M(**kw)
    else:
        raise KeyError(key)

    _attach_identity(m, key, form, kw)
    if checkpoint:
        load_checkpoint(m, key, form, checkpoint)
    n = sum(p.numel() for p in m.parameters())
    log_kv(log, "factory.built", model=key, form=form, params=n,
           contract=contract.CONTRACT_VERSION, checkpoint=checkpoint or "none")
    return m


def fingerprint(key: str, form: Form = "ane", **overrides) -> dict[str, Any]:
    m = build(key, form, pretrained=False, **overrides)
    identity, build_form = _model_identity(m)
    sd = m.state_dict()
    return {
        "key": identity.key,
        "form": build_form,
        "arch": _plain_identity_value(identity.kwargs),
        "identity": identity.canonical(),
        "n_params": sum(p.numel() for p in m.parameters()),
        "n_tensors": len(sd),
        "n_elements": sum(v.numel() for v in sd.values()),
        "keys": sorted(sd),
        "shapes": {k: tuple(v.shape) for k, v in sorted(sd.items())},
    }


if __name__ == "__main__":
    import json
    print(f"contract {contract.CONTRACT_VERSION}  hash={contract.contract_hash()}\n")
    for k, a in ARCH.items():
        forms = ["ane", "std"] if a.has_std_form else ["ane"]
        line = []
        for f in forms:
            fp = fingerprint(k, f)
            line.append(f"{f}: {fp['n_params']:,} params / {fp['n_tensors']} tensors")
        print(f"{k:20s} {'   |   '.join(line)}")
        print(f"{'':20s} {json.dumps(a.resolved(), sort_keys=True)}")


CHECKPOINT_FORMAT = 2
_CHECKPOINT_FIELDS = frozenset({
    "format", "model_key", "stored_form", "contract_version", "contract_hash",
    "identity", "arch", "n_params", "n_tensors", "n_elements", "state_dict", "extra",
})
_RESERVED_CHECKPOINT_KEYS = _CHECKPOINT_FIELDS

_VARIANT = {"body_transformer": "body"}


def _validate_safe_metadata(value: Any, path: str) -> None:
    import torch
    if value is None or isinstance(value, (bool, int, float, str, bytes, torch.Tensor)):
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} keys must be strings, got {type(key).__name__}")
            _validate_safe_metadata(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _validate_safe_metadata(item, f"{path}[{i}]")
        return
    raise TypeError(
        f"{path} contains unsupported checkpoint metadata type {type(value).__name__}")


def _parse_checkpoint_identity(value: Any, path) -> ModelIdentity:
    fields = {"key", "form", "kwargs"}
    if not isinstance(value, dict) or set(value) != fields:
        got = set(value) if isinstance(value, dict) else type(value).__name__
        raise ValueError(f"{path} has invalid identity fields {got!r}; expected {sorted(fields)}")
    identity = ModelIdentity(key=value["key"], form=value["form"], kwargs=value["kwargs"])
    if value != identity.canonical():
        raise ValueError(f"{path} identity is not in canonical form")
    return identity


def _require_int(value: Any, name: str, path) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{path} field {name!r} must be a non-negative integer")
    return value


def save_checkpoint(model, key: str, form: Form, path, **extra) -> str:
    import torch
    if key not in ARCH:
        raise KeyError(f"unknown model {key!r}; known: {sorted(ARCH)}")
    form = _normalize_form(key, form)
    identity, build_form = _model_identity(model)
    if identity.key != key or build_form != form:
        raise ValueError(
            f"model identity is {identity.key!r}/{build_form!r}, not requested "
            f"{key!r}/{form!r}")
    collisions = set(extra) & _RESERVED_CHECKPOINT_KEYS
    if collisions:
        raise ValueError(f"checkpoint metadata uses reserved keys: {sorted(collisions)}")
    _validate_safe_metadata(extra, "extra")

    if form == "ane" and ARCH[key].has_std_form:
        from weight_adapter import ane_to_std
        sd = ane_to_std(model.state_dict(), variant=_VARIANT[key])
    else:
        sd = model.state_dict()
    n_params = sum(p.numel() for p in model.parameters())
    n_tensors = len(sd)
    n_elements = sum(value.numel() for value in sd.values())
    canonical_identity = identity.canonical()
    payload = {
        "format": CHECKPOINT_FORMAT,
        "model_key": key,
        "stored_form": identity.form,
        "contract_version": contract.CONTRACT_VERSION,
        "contract_hash": contract.contract_hash(),
        "identity": canonical_identity,
        "arch": canonical_identity["kwargs"],
        "n_params": n_params,
        "n_tensors": n_tensors,
        "n_elements": n_elements,
        "state_dict": sd,
        "extra": dict(extra),
    }
    torch.save(payload, path)
    log_kv(log, "factory.checkpoint.saved", model=key, path=str(path),
           params=n_params, contract=contract.CONTRACT_VERSION)
    return str(path)


def load_checkpoint(model, key: str, form: Form, path):
    import torch
    if key not in ARCH:
        raise KeyError(f"unknown model {key!r}; known: {sorted(ARCH)}")
    form = _normalize_form(key, form)
    target_identity, build_form = _model_identity(model)
    if target_identity.key != key or build_form != form:
        raise ValueError(
            f"target model identity is {target_identity.key!r}/{build_form!r}, not "
            f"requested {key!r}/{form!r}")

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(
            f"{path} is a bare state_dict with no identity. Save with "
            f"staxpose_factory.save_checkpoint so the architecture and contract travel "
            f"with the weights.")
    fields = set(payload)
    if fields != _CHECKPOINT_FIELDS:
        missing = sorted(_CHECKPOINT_FIELDS - fields)
        unknown = sorted(fields - _CHECKPOINT_FIELDS)
        raise ValueError(
            f"{path} has invalid checkpoint fields; missing={missing}, unknown={unknown}")
    if type(payload["format"]) is not int or payload["format"] != CHECKPOINT_FORMAT:
        raise ValueError(
            f"{path} has checkpoint format {payload['format']!r}; "
            f"expected exactly {CHECKPOINT_FORMAT}")
    if payload["model_key"] != key:
        raise ValueError(f"{path} holds {payload['model_key']!r}, not {key!r}")
    if payload["stored_form"] != target_identity.form:
        raise ValueError(
            f"{path} stores form {payload['stored_form']!r}; expected canonical "
            f"form {target_identity.form!r} for {key!r}")
    live = contract.contract_hash()
    if (payload["contract_version"] != contract.CONTRACT_VERSION
            or payload["contract_hash"] != live):
        raise contract.ContractViolation(
            f"{path} was trained against contract {payload['contract_version']} / "
            f"{payload['contract_hash']}; live is {contract.CONTRACT_VERSION} / "
            f"{live}. The topology changed under this checkpoint.")

    checkpoint_identity = _parse_checkpoint_identity(payload["identity"], path)
    if checkpoint_identity != target_identity:
        raise ValueError(
            f"{path} was trained on a DIFFERENT model identity: "
            f"checkpoint={checkpoint_identity.canonical()!r}, "
            f"target={target_identity.canonical()!r}")
    expected_arch = target_identity.canonical()["kwargs"]
    if not isinstance(payload["arch"], dict) or payload["arch"] != expected_arch:
        raise ValueError(f"{path} architecture is not the exact validated model identity")
    if not isinstance(payload["extra"], dict):
        raise ValueError(f"{path} extra metadata must be a dictionary")
    _validate_safe_metadata(payload["extra"], "extra")

    sd = payload["state_dict"]
    if (not isinstance(sd, Mapping)
            or any(not isinstance(name, str) or not isinstance(value, torch.Tensor)
                   for name, value in sd.items())):
        raise ValueError(f"{path} state_dict must map string names to tensors")
    actual_tensors = len(sd)
    actual_elements = sum(value.numel() for value in sd.values())
    saved_params = _require_int(payload["n_params"], "n_params", path)
    saved_tensors = _require_int(payload["n_tensors"], "n_tensors", path)
    saved_elements = _require_int(payload["n_elements"], "n_elements", path)
    target_params = sum(p.numel() for p in model.parameters())
    if saved_params != target_params:
        raise ValueError(
            f"{path} parameter count {saved_params} != target model {target_params}")
    if saved_tensors != actual_tensors or saved_elements != actual_elements:
        raise ValueError(
            f"{path} state counts do not match its payload: "
            f"declared {saved_tensors} tensors/{saved_elements} elements, "
            f"actual {actual_tensors}/{actual_elements}")
    if form == "ane" and ARCH[key].has_std_form:
        from weight_adapter import std_to_ane
        sd = std_to_ane(sd, variant=_VARIANT[key])
    model.load_state_dict(sd, strict=True)
    log_kv(log, "factory.checkpoint.loaded", model=key, form=form, path=str(path),
           tensors=len(sd))
    return model


def weights_fp32_std_digest(model, key: str | None = None,
                            form: Form | None = None) -> str:
    import hashlib
    import torch
    identity = getattr(model, _IDENTITY_ATTR, None)
    if isinstance(identity, ModelIdentity):
        identity, build_form = _model_identity(model)
        if key is not None and identity.key != key:
            raise ValueError(
                f"model identity is {identity.key!r}, caller claims {key!r}")
        if form is not None and _normalize_form(identity.key, form) != build_form:
            raise ValueError(
                f"model build form is {build_form!r}, caller claims {form!r}")
        key, form = identity.key, build_form
    else:
        if key is None or form is None:
            raise ValueError(
                "model has no factory identity; pass key= and form= explicitly "
                "(or build it with staxpose_factory.build)")
        if key not in ARCH:
            raise KeyError(f"unknown model {key!r}; known: {sorted(ARCH)}")
        form = _normalize_form(key, form)

    sd = model.state_dict()
    if form == "ane" and ARCH[key].has_std_form:
        from weight_adapter import ane_to_std
        sd = ane_to_std(sd, variant=_VARIANT[key])
    h = hashlib.sha256()
    for name in sorted(sd):
        value = sd[name].detach().cpu()
        if value.is_floating_point() and value.dtype != torch.float32:
            raise ValueError(
                f"{key} state tensor {name!r} is {value.dtype}; the canonical "
                "weight digest is defined on the pre-cast fp32 state_dict — "
                "compute it before any half()/fusion/quantization")
        h.update(name.encode())
        h.update(value.contiguous().numpy().tobytes())
    return h.hexdigest()
