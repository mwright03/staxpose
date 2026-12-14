from __future__ import annotations

import hashlib
import json
import math
import os
import sys as _sys
import threading as _threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal


class ContractViolation(RuntimeError):
    pass


CONTRACT_VERSION = "v9.1.0-j31h21"
BODY25_KPT_NAMES: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_mid_tip", "left_thumb_tip", "right_mid_tip", "right_thumb_tip",
    "left_heel", "left_big_toe", "right_heel", "right_big_toe",
    "left_pinky_mcp", "right_pinky_mcp", "left_small_toe", "right_small_toe",
    "spine_mid", "spine_upper",
)

POSE_Z_ROOT_JOINTS: tuple[int, int] = (BODY25_KPT_NAMES.index("left_hip"),
                                       BODY25_KPT_NAMES.index("right_hip"))
POSE_Z_ROOT_NAME = "mid_hip"

def _flip_index(names: tuple[str, ...]) -> tuple[int, ...]:
    idx = {n: i for i, n in enumerate(names)}
    out = []
    for n in names:
        m = ("right_" + n[5:] if n.startswith("left_")
             else "left_" + n[6:] if n.startswith("right_") else n)
        if m not in idx:
            raise ContractViolation(f"flip map: {n!r} has no partner {m!r}")
        out.append(idx[m])
    perm = tuple(out)
    if any(perm[j] != i for i, j in enumerate(perm)):
        raise ContractViolation("flip map is not an involution")
    return perm


BODY31_FLIP_INDEX: tuple[int, ...] = _flip_index(BODY25_KPT_NAMES)
POSE_Z_RANGE: float = 1.0


def pose_z_root(z, dim: int = -1):
    l, r = POSE_Z_ROOT_JOINTS
    _torch = _sys.modules.get("torch")
    if _torch is not None and isinstance(z, _torch.Tensor):
        return 0.5 * (z.narrow(dim, l, 1) + z.narrow(dim, r, 1))
    import numpy as _np
    return 0.5 * (_np.take(z, [l], axis=dim) + _np.take(z, [r], axis=dim))

HAND21_KPT_NAMES: tuple[str, ...] = (
    "wrist",
    "thumb_mcp", "thumb_pip", "thumb_dip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
)

HAND_SIDE_ORDER: tuple[str, ...] = ("left_hand", "right_hand")

BODY24_ROT: tuple[tuple[str, int], ...] = (
    ("Root", 0), ("Hips", 1), ("Spine1", 2), ("Spine2", 3), ("Chest", 4),
    ("Neck1", 5), ("Neck2", 6), ("Head", 7),
    ("LeftShoulder", 12), ("LeftArm", 13), ("LeftForeArm", 14), ("LeftHand", 15),
    ("RightShoulder", 40), ("RightArm", 41), ("RightForeArm", 42), ("RightHand", 43),
    ("LeftLeg", 68), ("LeftShin", 69), ("LeftFoot", 70),
    ("RightLeg", 73), ("RightShin", 74), ("RightFoot", 75),
    ("LeftToeBase", 71), ("RightToeBase", 76),
)

_FINGERS_4 = ("Index", "Middle", "Ring", "Pinky")
HAND19_ROT_LEFT: tuple[str, ...] = (
    "LeftHandThumb1", "LeftHandThumb2", "LeftHandThumb3",
    *[f"LeftHand{f}{i}" for f in _FINGERS_4 for i in (1, 2, 3, 4)],
)
HAND19_ROT_RIGHT: tuple[str, ...] = (
    "RightHandThumb1", "RightHandThumb2", "RightHandThumb3",
    *[f"RightHand{f}{i}" for f in _FINGERS_4 for i in (1, 2, 3, 4)],
)
if not (len(HAND19_ROT_LEFT) == len(HAND19_ROT_RIGHT) == 19):
    raise ContractViolation(
        f"hand rotation slots must be 19 per side, got L={len(HAND19_ROT_LEFT)} "
        f"R={len(HAND19_ROT_RIGHT)}")

HAND19_ROT_ANATOMY: tuple[str, ...] = (
    "thumb_cmc", "thumb_mcp", "thumb_ip",
    *[f"{f}_{j}" for f in ("index", "middle", "ring", "pinky")
      for j in ("metacarpal", "mcp", "pip", "dip")],
)
if len(HAND19_ROT_ANATOMY) != 19:
    raise ContractViolation(
        f"HAND19_ROT_ANATOMY must describe all 19 slots, got {len(HAND19_ROT_ANATOMY)}")

HAND19_ROT_OBSERVABLE: tuple[bool, ...] = (True,) * len(HAND19_ROT_LEFT)
if not all(HAND19_ROT_OBSERVABLE) or len(HAND19_ROT_OBSERVABLE) != 19:
    raise ContractViolation(
        f"all 19 hand slots are observable from J={len(HAND21_KPT_NAMES)} keypoints, got "
        f"{sum(HAND19_ROT_OBSERVABLE)} of {len(HAND19_ROT_OBSERVABLE)}")


def rotation_observable_mask() -> tuple[bool, ...]:
    return (
        (True,) * len(BODY24_ROT)
        + HAND19_ROT_OBSERVABLE + HAND19_ROT_OBSERVABLE
    )


HAND15_ROT_LEFT = HAND19_ROT_LEFT
HAND15_ROT_RIGHT = HAND19_ROT_RIGHT
HAND15_ROT_ANATOMY = HAND19_ROT_ANATOMY

ROTATION_6D_LAYOUT = "first_two_columns_column_major"
ROTATION_CHANNEL_LAYOUT = "slot_major: channel = slot*6 + component"

ROTATION_SLOT_NAMES: tuple[str, ...] = (
    tuple(n for n, _ in BODY24_ROT)
    + HAND19_ROT_LEFT + HAND19_ROT_RIGHT
)
if len(ROTATION_SLOT_NAMES) != 62:
    raise ContractViolation(
        f"total rotation slots must be 62 (24 body + 19x2 hand), got "
        f"{len(ROTATION_SLOT_NAMES)}")

ROTATION_TOPOLOGY_OF_RECORD_SHA256 = (
    "d0a32d5a1e84819e799b33693ef079141e6c7341ca68a3711694e7dd62be544f")


def rotation_topology_record() -> list[tuple[str, int, str]]:
    n_body = len(BODY24_ROT)
    body = [("body_transformer", i, n)
            for i, n in enumerate(ROTATION_SLOT_NAMES[:n_body])]
    hand = [("hand", i, n)
            for i, n in enumerate(ROTATION_SLOT_NAMES[n_body:])]
    return body + hand


def rotation_topology_sha256() -> str:
    import hashlib as _hl
    import json as _js
    return _hl.sha256(_js.dumps(rotation_topology_record()).encode()).hexdigest()

ROTATION_TEMPORAL_FUSION = "geodesic_slerp_ema_per_slot"
HAND_ROT_EMA_TAU_VISIBLE_SEC: float = 0.036380
HAND_ROT_EMA_TAU_OCCLUDED_SEC: float = 0.205125
HAND_ROT_EMA_TAU_OUT_OF_FRAME_SEC: float = 0.649887
HAND_ROT_EMA_ALPHA_RULE: str = "alpha = 1 - exp(-dt_sec / tau_sec)"


def hand_rot_ema_alpha(dt_sec: float, tau_sec: float) -> float:
    import math as _m
    if not (dt_sec > 0.0) or not (tau_sec > 0.0):
        return 0.0
    return 1.0 - _m.exp(-float(dt_sec) / float(tau_sec))


def _alpha_at_30(tau: float) -> float:
    return hand_rot_ema_alpha(1.0 / 30.0, tau)
HAND_ROT_EMA_ALPHA_VISIBLE: float = _alpha_at_30(HAND_ROT_EMA_TAU_VISIBLE_SEC)
HAND_ROT_EMA_ALPHA_OCCLUDED: float = _alpha_at_30(HAND_ROT_EMA_TAU_OCCLUDED_SEC)
HAND_ROT_EMA_ALPHA_OUT_OF_FRAME: float = _alpha_at_30(HAND_ROT_EMA_TAU_OUT_OF_FRAME_SEC)

HAND_CROP_PAD_RATIO_BOOTSTRAP: float = 0.1737
HAND_CROP_PAD_RATIO_TRACKED: float = 0.1088
HAND_CROP_RULE_BOOTSTRAP = (
    "side = extent(4 body hand anchors) + 2 * HAND_CROP_PAD_RATIO_BOOTSTRAP"
    " * hand_length_cm * f_px / wrist_depth_cm, squared about centre")
HAND_CROP_RULE_TRACKED = (
    "side = extent(21 hand keypoints) + 2 * HAND_CROP_PAD_RATIO_TRACKED"
    " * hand_length_cm * f_px / wrist_depth_cm, squared about centre")

HAND_ANCHOR_OVERWRITE_RULE: str = (
    "per_anchor_blend: body = w*hand + (1-w)*body, w = hand joint confidence")
HAND_ANCHOR_OVERWRITE_STALENESS_FRAMES: int = 1

HAND_CROP_TIER_RULE: str = (
    "P2 = body transformer hand_box_next (newest slot) on every frame with a "
    "previous hand result; P1 = bootstrap from body anchors only when there is no "
    "previous hand result or every joint of it has argmax(visibility) != visible")

HAND_BOX_NEXT_LAYOUT: str = (
    "channels (cx, cy, side) in the predicting frame's body-crop frame: cx,cy = "
    "centre / body crop (w,h); side = square side / body crop width; hands in "
    "HAND_SIDE_ORDER; slot t = the box for the frame after slot t")
HAND_BOX_NEXT_TARGET_RULE: str = (
    "next frame's HAND_CROP_RULE_TRACKED box expressed in the predicting frame's "
    "body crop; valid iff the next frame's hand has >= 1 visible joint")

HAND_PRIOR_RULE: str = (
    "prior = previous frame's 21 keypoints re-expressed in this frame's crop box; "
    "cnf = sigma-inversion of the hand model's own sigma (out_of_frame argmax -> 0); "
    "lost hand -> zeros; no synthetic corruption")
HAND_PRIOR_SIGMA_MIN: float = 0.02
HAND_PRIOR_SIGMA_SPAN: float = 0.10
HIST_STATE_CONFIDENT_RULE: str = "argmax(visibility) == visible"
HIST_STATE_CONFIDENT_SOURCE: str = "visibility"
HAND_ANCHOR_BODY_SLOTS: dict[str, tuple[tuple[int, int], ...]] = {
    "left_hand": (
        (BODY25_KPT_NAMES.index("left_wrist"), HAND21_KPT_NAMES.index("wrist")),
        (BODY25_KPT_NAMES.index("left_mid_tip"), HAND21_KPT_NAMES.index("middle_tip")),
        (BODY25_KPT_NAMES.index("left_thumb_tip"), HAND21_KPT_NAMES.index("thumb_tip")),
        (BODY25_KPT_NAMES.index("left_pinky_mcp"), HAND21_KPT_NAMES.index("pinky_mcp")),
    ),
    "right_hand": (
        (BODY25_KPT_NAMES.index("right_wrist"), HAND21_KPT_NAMES.index("wrist")),
        (BODY25_KPT_NAMES.index("right_mid_tip"), HAND21_KPT_NAMES.index("middle_tip")),
        (BODY25_KPT_NAMES.index("right_thumb_tip"), HAND21_KPT_NAMES.index("thumb_tip")),
        (BODY25_KPT_NAMES.index("right_pinky_mcp"), HAND21_KPT_NAMES.index("pinky_mcp")),
    ),
}
if tuple(HAND_ANCHOR_BODY_SLOTS) != HAND_SIDE_ORDER:
    raise ContractViolation(
        "HAND_ANCHOR_BODY_SLOTS must be keyed by HAND_SIDE_ORDER, got "
        f"{tuple(HAND_ANCHOR_BODY_SLOTS)}")

BODY25_BONES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 11), (6, 12), (11, 12),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (9, 17), (9, 18), (10, 19), (10, 20),
    (15, 21), (15, 22), (16, 23), (16, 24),
    (9, 25), (10, 26),
    (15, 27), (16, 28),
    (11, 29), (12, 29), (29, 30), (30, 5), (30, 6),
)
HAND21_BONES: tuple[tuple[int, int], ...] = tuple(
    edge
    for base in range(1, len(HAND21_KPT_NAMES), 4)
    for edge in ((0, base), (base, base + 1), (base + 1, base + 2), (base + 2, base + 3))
)


RIG_ASSET_NAME = "rig_neutral.npz"
RIG_ASSET_DIGEST_EXPECTED = (
    "515f7d5bb74be4e370e9adf5e779760ec3581556374c0b33212a32d13ab3b53f"
)
RIG_UNITS_EXPECTED = "centimeters"
RIG_NORMALIZATION_SCALE = 168.3994140625
_EXPECTED_RIG_PARENTS: tuple[int, ...] = (
    0, 0, 1, 2, 3, 4, 5, 6, 7, 7, 7, 7, 4, 12, 13, 14, 15, 16, 17, 18,
    15, 20, 21, 22, 23, 15, 25, 26, 27, 28, 15, 30, 31, 32, 33, 15, 35,
    36, 37, 38, 4, 40, 41, 42, 43, 44, 45, 46, 43, 48, 49, 50, 51, 43,
    53, 54, 55, 56, 43, 58, 59, 60, 61, 43, 63, 64, 65, 66, 1, 68, 69,
    70, 71, 1, 73, 74, 75, 76,
)
_FK_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "body22_fk.json")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _nested_shape(value: Any) -> tuple[int, ...]:
    shape: list[int] = []
    while isinstance(value, list):
        shape.append(len(value))
        if not value:
            break
        first = value[0]
        if any(isinstance(x, list) != isinstance(first, list) for x in value):
            return ()
        if isinstance(first, list) and any(len(x) != len(first) for x in value):
            return ()
        value = first
    return tuple(shape)


def _fk_config() -> dict[str, Any]:
    try:
        with open(_FK_CONFIG_PATH, encoding="utf-8") as fh:
            cfg = json.load(fh)
    except Exception as exc:
        raise ContractViolation(
            f"cannot read the FK configuration at {_FK_CONFIG_PATH}: {exc!r}. It is "
            "hashed topology, so the contract cannot certify a model without it.") from exc

    expected_shapes = {
        "parents": (len(BODY24_ROT),),
        "rig_indices": (len(BODY24_ROT),),
        "rest_local_offset": (len(BODY24_ROT), 3),
        "orient": (len(BODY24_ROT), 3, 3),
        "orient_parent_T": (len(BODY24_ROT), 3, 3),
    }
    problems = []
    for key, expected in expected_shapes.items():
        if key not in cfg:
            problems.append(f"missing {key}")
        elif _nested_shape(cfg[key]) != expected:
            problems.append(
                f"{key} shape {_nested_shape(cfg[key])}, expected {expected}")
    if problems:
        raise ContractViolation(
            f"FK configuration {_FK_CONFIG_PATH} is structurally invalid: "
            + "; ".join(problems))

    parents = tuple(int(x) for x in cfg["parents"])
    indices = tuple(int(x) for x in cfg["rig_indices"])
    if parents[0] != -1 or any(p < 0 or p >= i for i, p in enumerate(parents[1:], 1)):
        raise ContractViolation(
            f"FK parents must be a root-first closed hierarchy, got {parents}")
    expected_indices = tuple(i for _, i in BODY24_ROT)
    if indices != expected_indices:
        raise ContractViolation(
            f"FK rig_indices disagree with BODY24_ROT: {indices} != {expected_indices}")
    if "body_height_cm" in cfg and float(cfg["body_height_cm"]) != RIG_NORMALIZATION_SCALE:
        raise ContractViolation(
            f"FK body_height_cm={cfg['body_height_cm']} disagrees with contract "
            f"normalization scale {RIG_NORMALIZATION_SCALE}")
    return cfg


def _fk_hierarchy() -> dict[str, list[int]]:
    cfg = _fk_config()
    return {"parents": [int(x) for x in cfg["parents"]],
            "rig_indices": [int(x) for x in cfg["rig_indices"]]}


def assert_bones(name: str, local, expected) -> None:
    if tuple(tuple(b) for b in local) != tuple(tuple(b) for b in expected):
        raise ContractViolation(
            f"{name} in the model module disagrees with the contract:\n"
            f"  module:   {[tuple(b) for b in local]}\n"
            f"  contract: {[tuple(b) for b in expected]}")


@dataclass(frozen=True)
class _RigInfo:
    names: tuple[str, ...]
    parents: tuple[int, ...]
    source: str
    digest: str | None
    units: str
    validated: bool
    errors: tuple[str, ...] = ()


def _load_rig() -> _RigInfo:
    explicit = os.environ.get("STAXPOSE_RIG_NPZ")
    candidates = (explicit,) if explicit else ()
    path = next((os.path.realpath(os.path.expanduser(p)) for p in candidates
                 if os.path.isfile(os.path.expanduser(p))), None)
    if path is None:
        return _RigInfo((), (), "rig_unavailable", None, RIG_UNITS_EXPECTED,
                        False, ("asset_not_found",))

    try:
        digest = _sha256_file(path)
    except OSError as exc:
        return _RigInfo((), (), "rig_unavailable", None, RIG_UNITS_EXPECTED,
                        False, (f"asset_unreadable:{type(exc).__name__}",))
    if digest != RIG_ASSET_DIGEST_EXPECTED:
        raise ContractViolation(
            f"rig asset digest mismatch at {path}: expected "
            f"{RIG_ASSET_DIGEST_EXPECTED}, got {digest}")
    try:
        import numpy as _np
        with _np.load(path, allow_pickle=False) as asset:
            required_shapes = {
                "joint_names": (len(_EXPECTED_RIG_PARENTS),),
                "joint_parent_ids": (len(_EXPECTED_RIG_PARENTS),),
                "bind_pose_local": (len(_EXPECTED_RIG_PARENTS), 4, 4),
                "bind_pose_world": (len(_EXPECTED_RIG_PARENTS), 4, 4),
                "t_pose_local": (len(_EXPECTED_RIG_PARENTS), 4, 4),
                "t_pose_world": (len(_EXPECTED_RIG_PARENTS), 4, 4),
            }
            bad_shapes = [
                f"{key}={tuple(asset[key].shape) if key in asset else 'MISSING'}"
                for key, expected in required_shapes.items()
                if key not in asset or tuple(asset[key].shape) != expected
            ]
            if bad_shapes:
                raise ContractViolation(
                    f"rig asset at {path} has invalid topology/orientation shapes: "
                    + ", ".join(bad_shapes))
            names = tuple(str(x) for x in asset["joint_names"].tolist())
            parents = tuple(int(x) for x in asset["joint_parent_ids"].tolist())
            if parents != _EXPECTED_RIG_PARENTS:
                mismatch = next(i for i, pair in enumerate(zip(
                    parents, _EXPECTED_RIG_PARENTS)) if pair[0] != pair[1])
                raise ContractViolation(
                    f"rig parent topology mismatch at joint {mismatch} ({names[mismatch]}): "
                    f"expected {_EXPECTED_RIG_PARENTS[mismatch]}, got {parents[mismatch]}")
            try:
                metadata = json.loads(str(asset["metadata"].item()))
            except Exception as exc:
                raise ContractViolation(
                    f"rig metadata at {path} is missing or invalid JSON: {exc!r}") from exc
            units = str(metadata.get("units", ""))
            if units != RIG_UNITS_EXPECTED:
                raise ContractViolation(
                    f"rig units mismatch at {path}: expected {RIG_UNITS_EXPECTED!r}, "
                    f"got {units!r}")
    except ContractViolation:
        raise
    except Exception as exc:
        raise ContractViolation(f"rig asset at {path} is unreadable: {exc!r}") from exc

    hierarchy = _fk_hierarchy()
    selected = tuple(hierarchy["rig_indices"])
    for local_i, (name, rig_i) in enumerate(BODY24_ROT):
        if rig_i >= len(names) or names[rig_i] != name:
            actual = names[rig_i] if 0 <= rig_i < len(names) else "OUT OF RANGE"
            raise ContractViolation(
                f"BODY24_ROT {name}->{rig_i} resolves to {actual!r} in {path}")
        local_parent = hierarchy["parents"][local_i]
        expected_parent = rig_i if local_parent < 0 else selected[local_parent]
        if parents[rig_i] != expected_parent:
            raise ContractViolation(
                f"selected BODY24 hierarchy is not closed at {name}: rig parent "
                f"{parents[rig_i]}, expected selected joint {expected_parent}")
    rig_bones = set(names)
    unmapped = tuple(
        name for name in ROTATION_SLOT_NAMES
        if name.startswith("UNMAPPED_") or name not in rig_bones)
    if unmapped:
        raise ContractViolation(
            f"{len(unmapped)} rotation slot(s) name no bone in {os.path.basename(path)}: "
            f"{list(unmapped)[:8]}" + ("..." if len(unmapped) > 8 else ""))

    return _RigInfo(names, parents, os.path.basename(path), digest, units, True)


_RIG_INFO: _RigInfo | None = None
_RIG_INFO_LOCK = _threading.Lock()


def _rig_info() -> _RigInfo:
    global _RIG_INFO
    if _RIG_INFO is None:
        with _RIG_INFO_LOCK:
            if _RIG_INFO is None:
                _RIG_INFO = _load_rig()
                globals().update({
                    "RIG_VALIDATED": _RIG_INFO.validated,
                    "RIG_SOURCE": _RIG_INFO.source,
                    "RIG_DIGEST": _RIG_INFO.digest,
                    "RIG_UNITS": _RIG_INFO.units,
                    "RIG_ERRORS": _RIG_INFO.errors,
                })
    return _RIG_INFO


def __getattr__(name: str) -> Any:
    if name in {"RIG_VALIDATED", "RIG_SOURCE", "RIG_DIGEST", "RIG_UNITS", "RIG_ERRORS"}:
        _rig_info()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_DECLARED_RIG_BONES = (
    {n for n, _ in BODY24_ROT} | set(HAND19_ROT_LEFT) | set(HAND19_ROT_RIGHT))
UNMAPPED_ROTATION_SLOTS: tuple[str, ...] = tuple(
    n for n in ROTATION_SLOT_NAMES
    if n.startswith("UNMAPPED_") or n not in _DECLARED_RIG_BONES
)
if UNMAPPED_ROTATION_SLOTS:
    raise ContractViolation(
        f"{len(UNMAPPED_ROTATION_SLOTS)} rotation slot(s) name no declared rig bone: "
        f"{list(UNMAPPED_ROTATION_SLOTS)[:8]}"
        + ("..." if len(UNMAPPED_ROTATION_SLOTS) > 8 else "")
        + ". Either the slot names are wrong or the contract rig mapping is stale.")


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    dtype: Literal["fp16", "fp32", "int8"]
    doc: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "semantics": self.doc,
        }


@dataclass(frozen=True)
class ModelIO:
    key: str
    inputs: tuple[Tensor, ...]
    outputs: tuple[Tensor, ...]
    doc: str = ""

    def output_names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.outputs)

    def input_names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.inputs)

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "semantics": self.doc,
            "inputs": [t.as_dict() for t in self.inputs],
            "outputs": [t.as_dict() for t in self.outputs],
        }


@dataclass(frozen=True)
class Shapes:
    H: int = 256
    W: int = 192
    K: int = 31
    T: int = 54
    D: int = 192
    HAND_HW: int = 192
    HAND_BATCH: int = 2
    HAND_J: int = 21
    BODY_ROT: int = 24
    HAND_ROT: int = 19
    NUM_HANDS: int = 2
    HAND_IN_CH: int = 24
    WINDOW_SEC: float = 1.8
    TAIL_SEC: float = 5.4
    TAIL_F: int = 162
    TAIL_N: int = 17
    T_EXPORTS: tuple[int, ...] = (27, 54, 81)

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if name in ("WINDOW_SEC", "TAIL_SEC"):
                if not isinstance(value, float) or value <= 0:
                    raise ContractViolation(
                        f"Shapes.{name} must be a positive float, got {value!r}")
                continue
            if name == "T_EXPORTS":
                if (not isinstance(value, tuple) or not value
                        or any(not isinstance(t, int) or isinstance(t, bool) or t <= 0
                               for t in value)
                        or tuple(sorted(set(value))) != value):
                    raise ContractViolation(
                        f"Shapes.T_EXPORTS must be a strictly ascending tuple of "
                        f"positive integers, got {value!r}")
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ContractViolation(
                    f"Shapes.{name} must be a positive integer, got {value!r}")
        if self.T not in self.T_EXPORTS:
            raise ContractViolation(
                f"Shapes.T={self.T} must be one of the legal static exports "
                f"{self.T_EXPORTS}")
        locked = {
            "K": len(BODY25_KPT_NAMES),
            "HAND_J": len(HAND21_KPT_NAMES),
            "BODY_ROT": len(BODY24_ROT),
            "HAND_ROT": len(HAND19_ROT_LEFT),
            "HAND_BATCH": len(HAND_SIDE_ORDER),
            "NUM_HANDS": len(HAND_SIDE_ORDER),
            "HAND_IN_CH": 3 + len(HAND21_KPT_NAMES),
        }
        for name, expected in locked.items():
            actual = getattr(self, name)
            if actual != expected:
                raise ContractViolation(
                    f"Shapes.{name}={actual} disagrees with locked topology count "
                    f"{expected}")


SIGMA: float = 0.75


DETECT_EVERY_SEC: float = 20.0 / 30.0


def detect_every_grid() -> int:
    s = Shapes()
    return max(1, int(round(DETECT_EVERY_SEC * s.TAIL_F / s.TAIL_SEC)))


DETECT_EVERY: int = detect_every_grid()

TEMPORAL_TOKENS: int = 50


def sct_f(T: int | None = None) -> int:
    t = Shapes().T if T is None else T
    if not isinstance(t, int) or isinstance(t, bool) or t <= 0:
        raise ContractViolation(f"sct_f: T must be a positive integer, got {t!r}")
    return math.ceil(SIGMA * t)


REFERENCE_FPS: float = 30.0


def sct_cutoff_hz(T: int | None = None, fps: float = REFERENCE_FPS) -> float:
    t = Shapes().T if T is None else T
    if not (fps > 0):
        raise ContractViolation(f"sct_cutoff_hz: fps must be positive, got {fps!r}")
    return (sct_f(t) - 1) * float(fps) / (2 * t)


def tail_grid_dt() -> float:
    s = Shapes()
    return s.TAIL_SEC / s.TAIL_F


def _validate_topology() -> None:
    named = (
        ("BODY25", BODY25_KPT_NAMES, BODY25_BONES),
        ("HAND21", HAND21_KPT_NAMES, HAND21_BONES),
    )
    for label, names, bones in named:
        if len(set(names)) != len(names):
            raise ContractViolation(f"{label} contains duplicate keypoint names")
        if len(set(bones)) != len(bones):
            raise ContractViolation(f"{label}_BONES contains duplicate edges")
        invalid = [(a, b) for a, b in bones
                   if a == b or not (0 <= a < len(names) and 0 <= b < len(names))]
        if invalid:
            raise ContractViolation(
                f"{label}_BONES has invalid edges for {len(names)} nodes: {invalid}")
    if {b for _, b in HAND21_BONES} != set(range(1, len(HAND21_KPT_NAMES))):
        raise ContractViolation(
            "HAND21_BONES must reach every non-wrist keypoint exactly once")

    duplicates = sorted({n for n in ROTATION_SLOT_NAMES
                         if ROTATION_SLOT_NAMES.count(n) > 1})
    if duplicates:
        raise ContractViolation(
            f"every rotation slot must have exactly one producer; these names are "
            f"emitted twice: {duplicates}")
    if len(rotation_observable_mask()) != len(ROTATION_SLOT_NAMES):
        raise ContractViolation(
            f"rotation_observable_mask() has {len(rotation_observable_mask())} entries "
            f"for {len(ROTATION_SLOT_NAMES)} slots")
    got = rotation_topology_sha256()
    if got != ROTATION_TOPOLOGY_OF_RECORD_SHA256:
        raise ContractViolation(
            f"rotation topology of record changed: sha256 {got[:16]}… != pinned "
            f"{ROTATION_TOPOLOGY_OF_RECORD_SHA256[:16]}… — if this is a deliberate "
            f"slot/producer change, update ROTATION_TOPOLOGY_OF_RECORD_SHA256 in the same change")
    s = Shapes()
    if s.K + s.NUM_HANDS + s.TAIL_N != TEMPORAL_TOKENS:
        raise ContractViolation(
            f"TEMPORAL_TOKENS={TEMPORAL_TOKENS} must equal K + NUM_HANDS + TAIL_N = "
            f"{s.K} + {s.NUM_HANDS} + {s.TAIL_N} = {s.K + s.NUM_HANDS + s.TAIL_N}")


_validate_topology()


def build_models(s: Shapes = Shapes(), layout: str = "ane",
                 use_img_feat: bool = True,
                 include_fk: bool = True) -> dict[str, ModelIO]:
    if layout not in ("ane", "std"):
        raise ContractViolation(f"layout must be 'ane' or 'std', got {layout!r}")
    if not isinstance(use_img_feat, bool) or not isinstance(include_fk, bool):
        raise ContractViolation("use_img_feat and include_fk must be bool")
    if layout == "std" and not include_fk:
        raise ContractViolation(
            "include_fk=False is only valid for the ANE/Core ML deploy signature; "
            "std/QNN/HTP retains the 7-output training surface")
    pose = ModelIO(
        key="pose",
        doc="StaxposePose-S — body crop + prior heatmaps -> 25 keypoints and per-joint quality.",
        inputs=(
            Tensor("image", (1, 3, s.H, s.W), "fp16", "RGB crop in [0,1]"),
            Tensor("prior_kpt", (1, s.K, 3), "fp16", "last frame's refined keypoints, normalised"),
            Tensor("prior_cnf", (1, s.K), "fp16", "prior confidence -> Gaussian width"),
        ),
        outputs=(
            Tensor("keypoints", (1, s.K, 3), "fp16", "x,y in [0,1] crop coords; z root-relative"),
            Tensor("confidence", (1, s.K), "fp16", "SimCC peak height (ad-hoc fallback)"),
            Tensor("sigma", (1, s.K, 3), "fp16", "RLE per-joint per-axis uncertainty"),
            Tensor("visibility", (1, s.K, 3), "fp16", "softmax [visible, occluded, out-of-frame]"),
            Tensor("oks_conf", (1, s.K), "fp16", "CCNet OKS-calibrated confidence"),
            Tensor("joint_feat", (1, s.K, s.D), "fp16", "heatmap-pooled per-joint image feature"),
        ),
    )
    hand = ModelIO(
        key="hand",
        doc=(f"StaxposeHandPose — batch of 2 hand crops at {s.HAND_HW}x{s.HAND_HW}, row 0 "
             f"left hand, row 1 right hand, each processed as itself. Emits the HAND21 "
             f"keypoints AND the {s.HAND_ROT} finger rotations of that hand directly: "
             f"there is no hand temporal stage between this model and the rig."),
        inputs=(
            Tensor("image", (s.HAND_BATCH, 3, s.HAND_HW, s.HAND_HW), "fp16",
                   "RGB crop in [0,1]; row order = HAND_SIDE_ORDER"),
            Tensor("prior_kpt", (s.HAND_BATCH, s.HAND_J, 3), "fp16",
                   "last frame's HAND21 keypoints, crop-normalised; rendered in-graph to "
                   f"{s.HAND_J} prior heatmap channels, so the stem takes {s.HAND_IN_CH}"),
            Tensor("prior_cnf", (s.HAND_BATCH, s.HAND_J), "fp16",
                   "prior confidence -> Gaussian width"),
        ),
        outputs=(
            Tensor("keypoints", (s.HAND_BATCH, s.HAND_J, 3), "fp16",
                   "HAND21 topology; x,y in [0,1] crop coords, z wrist-relative"),
            Tensor("confidence", (s.HAND_BATCH, s.HAND_J), "fp16",
                   "SimCC peak height (ad-hoc fallback)"),
            Tensor("sigma", (s.HAND_BATCH, s.HAND_J, 3), "fp16",
                   "RLE per-joint per-axis uncertainty"),
            Tensor("visibility", (s.HAND_BATCH, s.HAND_J, 3), "fp16",
                   "softmax [visible, occluded, out-of-frame]"),
            Tensor("oks_conf", (s.HAND_BATCH, s.HAND_J), "fp16",
                   "CCNet OKS-calibrated confidence"),
            Tensor("rotations", (s.HAND_BATCH, s.HAND_ROT, 6), "fp16",
                   "bone-local 6D per slot; slot order = HAND19_ROT_LEFT for row 0, "
                   "HAND19_ROT_RIGHT for row 1. Absolute, single-producer — the wrist "
                   "(LeftHand/RightHand) is body-owned and is NOT here. Stabilise with "
                   "the geodesic EMA (ROTATION_TEMPORAL_FUSION), never a lerp"),
            Tensor("summary", (s.HAND_BATCH, s.D), "fp16",
                   "per-hand token fed back into the body transformer; the runtime "
                   "stacks T of these into ext_summaries"),
        ),
    )
    body_tf = ModelIO(
        key="body_transformer",
        doc=(f"StaxposeTransformer — dual-stream + SCT over T frames; "
             f"{TEMPORAL_TOKENS} temporal tokens ({s.K} body + {s.NUM_HANDS} hand "
             f"summaries + {s.TAIL_N} tail); emits the animation contract. "
             f"layout={layout}, img_feat={'yes' if use_img_feat else 'no'}, "
             f"fk={'yes' if include_fk else 'deploy-omitted'}."),
        inputs=(
            Tensor("hist_kpt", (1, s.T, s.K, 3), "fp16",
                   "body keypoint history; the four hand-anchor slots per side may carry "
                   "the hand model's t-1 estimates (HAND_ANCHOR_BODY_SLOTS)"),
            Tensor("hist_cnf", (1, s.T, s.K), "fp16", ""),
            Tensor("hist_bbox", (1, s.T, 4), "fp16",
                   "cx, cy, w, h in the camera-stable ANGULAR frame (centre offset / "
                   "f_px, signed, ~0-centred; v7 math audit 2026-08-19)"),
            Tensor("ext_summaries",
                   (1, s.D, s.T, s.NUM_HANDS) if layout == "ane" else (1, s.T, s.NUM_HANDS, s.D),
                   "fp16",
                   f"hand summary tokens in HAND_SIDE_ORDER, "
                   f"{'NCHW (ANE)' if layout == 'ane' else 'std (QNN/LiteRT)'} layout"),
            *((Tensor("img_feat",
                      (1, s.D, s.T, s.K) if layout == "ane" else (1, s.T, s.K, s.D),
                      "fp16", "per-joint image feature from the pose model"),)
              if use_img_feat else ()),
            Tensor("tail_dct", (1, 129, 1, s.TAIL_N), "fp16",
                   "orthonormal DCT-II coeffs k=0..N-1 over the TAIL_F-sample resample "
                   "grid spanning the last TAIL_SEC seconds of raw hist (zero-order "
                   "hold, v8); artifact consumes RAW coefficients — the per-(channel,coeff) "
                   "standardization is baked into the graph as (x−μ)·inv_s constant "
                   "elementwise pre-ops before tail_proj (per-coeff stats cannot fold "
                   "into the shared 1x1 kernel; producers must NOT standardize); "
                   "ch 0..92=31 joints×xyz, 93..123=31 cnf, 124..127=bbox cxcywh "
                   "(un-normalized to camera-stable angular frame BEFORE DCT), "
                   "128=tail_age∈[0,1] RAW scalar broadcast into all TAIL_N slots "
                   "(NOT DCT'd)"),
            Tensor("hist_state", (1, s.T, s.K, 2), "fp16",
                   "per-joint (age_norm, reset_flag); "
                   "age_norm=min(seconds_since_confident,WINDOW_SEC)/WINDOW_SEC (v8)"),
            Tensor("hist_dt", (1, s.T, 1), "fp16",
                   "v8.0.0 frame-rate independence: seconds between history slot t-1 "
                   "and slot t (slot 0 carries slot 1's value); every temporal "
                   "position, velocity unit and Hz label in the graph derives from "
                   "it. Any rate, any spacing, dropped frames = a larger dt"),
        ),
        outputs=(
            Tensor("refined", (1, 3, s.T, s.K), "fp16", ""),
            Tensor("rotations", (1, 6 * s.BODY_ROT, s.T, 1), "fp16",
                   "6D per slot, slot order = ROTATION_SLOT_NAMES[:24]; absolute "
                   "bone-local, single-producer, feet (Foot + ToeBase) included"),
            Tensor("translation", (1, 3, s.T, 1), "fp16", "root, body-height normalised"),
            Tensor("velocity", (1, 3, s.T, s.K), "fp16",
                   "crop-normalised units PER SECOND (v8.0.0; was per frame)"),
            *((Tensor("fk_joints", (1, 3, s.T, s.BODY_ROT), "fp16",
                      "FK(rotations) — derived, not independent"),)
              if include_fk else ()),
            Tensor("hand_box_next", (1, 3, s.T, s.NUM_HANDS), "fp16",
                   "v9.0.0: per slot, per hand, the crop box for the NEXT frame — "
                   "(cx, cy, side) in this frame's body-crop frame "
                   "(HAND_BOX_NEXT_LAYOUT); the runtime reads the newest slot"),
            Tensor("refined_sigma", (1, 3, s.T, s.K), "fp16", ""),
            Tensor("refined_vis", (1, 3, s.T, s.K), "fp16", ""),
        ),
    )
    return {m.key: m for m in (pose, hand, body_tf)}


MODELS: dict[str, ModelIO] = build_models()

MODEL_VARIANTS: dict[str, dict[str, ModelIO]] = {
    f"{layout}{'+imgfeat' if imf else ''}": build_models(layout=layout, use_img_feat=imf)
    for layout in ("ane", "std") for imf in (True, False)
}
MODEL_VARIANTS.update({
    f"ane{'+imgfeat' if imf else ''}+deploy": build_models(
        layout="ane", use_img_feat=imf, include_fk=False
    )
    for imf in (True, False)
})


def variant(layout: str = "ane", use_img_feat: bool = True,
            include_fk: bool = True) -> dict[str, ModelIO]:
    if (layout not in ("ane", "std") or not isinstance(use_img_feat, bool)
            or not isinstance(include_fk, bool)):
        raise ContractViolation(
            f"invalid physical variant layout={layout!r}, use_img_feat={use_img_feat!r}, "
            f"include_fk={include_fk!r}")
    if layout == "std" and not include_fk:
        raise ContractViolation(
            "std/QNN/HTP has no FK-free deploy variant; measured performance permits "
            "the 7-output training surface")
    key = f"{layout}{'+imgfeat' if use_img_feat else ''}{'+deploy' if not include_fk else ''}"
    return MODEL_VARIANTS[key]


def _physical_io_dict(io: ModelIO) -> dict[str, Any]:
    def tensor(t: Tensor) -> dict[str, Any]:
        return {"name": t.name, "shape": list(t.shape), "dtype": t.dtype}

    return {
        "inputs": [tensor(t) for t in io.inputs],
        "outputs": [tensor(t) for t in io.outputs],
    }


def signature_hash(model_key: str, layout: str = "ane", use_img_feat: bool = True,
                   include_fk: bool = True) -> str:
    io = variant(layout, use_img_feat, include_fk)[model_key]
    blob = json.dumps({"v": CONTRACT_VERSION, "model_key": model_key,
                       "layout": layout, "use_img_feat": use_img_feat,
                       "include_fk": include_fk,
                       "io": _physical_io_dict(io)},
                      sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def assert_inputs(model_key: str, names: list[str] | tuple[str, ...],
                  layout: str = "ane", use_img_feat: bool = True,
                  include_fk: bool = True) -> None:
    expected = variant(layout, use_img_feat, include_fk)[model_key].input_names()
    if tuple(names) != expected:
        raise ContractViolation(
            f"[{model_key}] input names/order do not match variant "
            f"layout={layout} img_feat={use_img_feat} include_fk={include_fk}\n"
            f"  expected: {list(expected)}\n  actual:   {list(names)}"
        )


def canonical() -> dict[str, Any]:
    model_variants = {}
    for variant_key, models in sorted(MODEL_VARIANTS.items()):
        layout = "ane" if variant_key.startswith("ane") else "std"
        use_img_feat = "+imgfeat" in variant_key
        include_fk = not variant_key.endswith("+deploy")
        model_variants[variant_key] = {
            key: {
                **io.as_dict(),
                "signature_hash": signature_hash(
                    key, layout, use_img_feat, include_fk=include_fk),
            }
            for key, io in sorted(models.items())
        }
    return {
        "contract_version": CONTRACT_VERSION,
        "rig": {
            "source": RIG_ASSET_NAME,
            "expected_digest": RIG_ASSET_DIGEST_EXPECTED,
            "units": RIG_UNITS_EXPECTED,
            "normalization_scale": RIG_NORMALIZATION_SCALE,
            "normalized_units": "body_height_normalized",
            "fk_config_digest": _sha256_file(_FK_CONFIG_PATH),
        },
        "topology": {
            "body25": list(BODY25_KPT_NAMES),
            "hand21": list(HAND21_KPT_NAMES),
            "hand_side_order": list(HAND_SIDE_ORDER),
            "pose_z": {
                "root": POSE_Z_ROOT_NAME,
                "root_indices": list(POSE_Z_ROOT_JOINTS),
                "root_joints": [BODY25_KPT_NAMES[i] for i in POSE_Z_ROOT_JOINTS],
                "root_rule": "z_j - 0.5*(z[root_indices[0]] + z[root_indices[1]])",
                "decode_range": [-POSE_Z_RANGE, POSE_Z_RANGE],
                "range_semantics": "pre-root-subtraction normalized depth interval",
                "reference": "root_relative_mid_hip",
            },
            "rotation_slots": list(ROTATION_SLOT_NAMES),
            "body24_rig_indices": [i for _, i in BODY24_ROT],
            "hand19_anatomy": list(HAND19_ROT_ANATOMY),
            "rotation_6d_layout": ROTATION_6D_LAYOUT,
            "rotation_channel_layout": ROTATION_CHANNEL_LAYOUT,
            "single_producer_per_slot": True,
            "hand19_left": list(HAND19_ROT_LEFT),
            "hand19_right": list(HAND19_ROT_RIGHT),
            "hand19_observable": list(HAND19_ROT_OBSERVABLE),
            "observable_mask": [int(b) for b in rotation_observable_mask()],
            "n_rotation_slots": len(ROTATION_SLOT_NAMES),
            "body25_bones": [list(b) for b in BODY25_BONES],
            "hand21_bones": [list(b) for b in HAND21_BONES],
            "fk_hierarchy": _fk_hierarchy(),
        },
        "runtime": {
            "hand_crop": {
                "placement": "predicted_next_box_p2__body_anchor_bootstrap_p1",
                "tier_rule": HAND_CROP_TIER_RULE,
                "box_next_layout": HAND_BOX_NEXT_LAYOUT,
                "box_next_target_rule": HAND_BOX_NEXT_TARGET_RULE,
                "pad_ratio_bootstrap": HAND_CROP_PAD_RATIO_BOOTSTRAP,
                "pad_ratio_tracked": HAND_CROP_PAD_RATIO_TRACKED,
                "rule_bootstrap": HAND_CROP_RULE_BOOTSTRAP,
                "rule_tracked": HAND_CROP_RULE_TRACKED,
                "size": [Shapes().HAND_HW, Shapes().HAND_HW],
            },
            "hand_prior": {
                "rule": HAND_PRIOR_RULE,
                "sigma_min": HAND_PRIOR_SIGMA_MIN,
                "sigma_span": HAND_PRIOR_SIGMA_SPAN,
            },
            "hand_anchor_overwrite": {
                "rule": HAND_ANCHOR_OVERWRITE_RULE,
                "staleness_frames": HAND_ANCHOR_OVERWRITE_STALENESS_FRAMES,
                "slots": {side: [list(pair) for pair in pairs]
                          for side, pairs in HAND_ANCHOR_BODY_SLOTS.items()},
            },
            "rotation_fusion": {
                "rule": ROTATION_TEMPORAL_FUSION,
                "alpha_rule": HAND_ROT_EMA_ALPHA_RULE,
                "tau_visible_sec": HAND_ROT_EMA_TAU_VISIBLE_SEC,
                "tau_occluded_sec": HAND_ROT_EMA_TAU_OCCLUDED_SEC,
                "tau_out_of_frame_sec": HAND_ROT_EMA_TAU_OUT_OF_FRAME_SEC,
            },
            "detect_every_sec": DETECT_EVERY_SEC,
        },
        "temporal": {
            "T": Shapes().T,
            "t_exports": list(Shapes().T_EXPORTS),
            "frame_rate": "independent — the graph reads hist_dt (v8.0.0)",
            "window_sec": Shapes().WINDOW_SEC,
            "tail_sec": Shapes().TAIL_SEC,
            "tail_grid_dt_sec": tail_grid_dt(),
            "sigma": SIGMA,
            "f_rule": "f = ceil(SIGMA * T)",
            "cutoff_rule": "cutoff_hz = (f - 1) / (2 * T * dt_mean)",
            "per_export": {
                str(t): {"f": sct_f(t),
                         "cutoff_hz_at_30fps": sct_cutoff_hz(t, REFERENCE_FPS)}
                for t in Shapes().T_EXPORTS
            },
            "f": sct_f(),
            "cutoff_hz_at_30fps": sct_cutoff_hz(),
            "tail_f": Shapes().TAIL_F,
            "tail_n": Shapes().TAIL_N,
            "temporal_tokens": TEMPORAL_TOKENS,
            "pe_semantics": "continuous_time",
            "velocity_units": "per_second",
            "hist_state_age_units": "seconds / WINDOW_SEC",
            "detect_every_sec": DETECT_EVERY_SEC,
            "ema_rule": HAND_ROT_EMA_ALPHA_RULE,
        },
        "models": {k: v.as_dict() for k, v in sorted(MODELS.items())},
        "model_variants": model_variants,
    }


def contract_hash() -> str:
    blob = json.dumps(canonical(), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def assert_outputs(model_key: str, names: list[str] | tuple[str, ...],
                   layout: str = "ane", use_img_feat: bool = True,
                   include_fk: bool = True) -> None:
    expected = variant(layout, use_img_feat, include_fk)[model_key].output_names()
    if tuple(names) != expected:
        raise ContractViolation(
            f"[{model_key}] output names/order do not match contract {CONTRACT_VERSION}\n"
            f"  expected: {list(expected)}\n  actual:   {list(names)}"
        )


_VALIDATED_LOCK = _threading.Lock()


@dataclass(frozen=True)
class _PhysicalTensor:
    name: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class _ArtifactIO:
    inputs: tuple[_PhysicalTensor, ...]
    outputs: tuple[_PhysicalTensor, ...]
    carries_semantic_names: bool


@dataclass(frozen=True)
class _ValidationLicence:
    model_key: str
    artifact_path: str
    artifact_digest: str
    signature_hash: str
    artifact_io: _ArtifactIO


_VALIDATED: dict[tuple[str, str, str, str, str], _ValidationLicence] = {}


def artifact_digest(artifact_path: str) -> str:
    path = os.path.realpath(artifact_path)
    if not os.path.exists(path):
        raise ContractViolation(f"artifact does not exist: {artifact_path}")
    h = hashlib.sha256()
    if os.path.isfile(path):
        h.update(b"file\0")
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    if not os.path.isdir(path):
        raise ContractViolation(f"artifact is neither a file nor directory: {artifact_path}")
    h.update(b"directory\0")
    files: list[tuple[str, str]] = []
    for root, dirs, names in os.walk(path):
        dirs.sort()
        for name in sorted(names):
            full = os.path.join(root, name)
            rel = os.path.relpath(full, path).replace(os.sep, "/")
            files.append((rel, full))
    if not files:
        raise ContractViolation(f"artifact directory is empty: {artifact_path}")
    for rel, full in files:
        rel_bytes = rel.encode("utf-8")
        h.update(len(rel_bytes).to_bytes(8, "big"))
        h.update(rel_bytes)
        with open(full, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


def _normalise_dtype(dtype: Any) -> str:
    raw = str(dtype).lower().replace("torch.", "").replace("numpy.", "")
    if "float16" in raw or raw in {"half", "fp16"}:
        return "fp16"
    if "float32" in raw or raw in {"float", "fp32"}:
        return "fp32"
    if "int8" in raw or "qint8" in raw or raw in {"char", "byte"}:
        return "int8"
    return raw


def _inspect_coreml(path: str) -> _ArtifactIO:
    try:
        import coremltools as ct
        from coremltools.proto import FeatureTypes_pb2 as _ft
        spec = ct.models.utils.load_spec(path)
    except Exception as exc:
        raise ContractViolation(f"cannot inspect Core ML artifact {path}: {exc!r}") from exc

    dtype_map = {"FLOAT16": "fp16", "FLOAT32": "fp32", "INT8": "int8"}

    def convert(feature: Any) -> _PhysicalTensor:
        kind = feature.type.WhichOneof("Type")
        if kind != "multiArrayType":
            raise ContractViolation(
                f"Core ML feature {feature.name!r} is {kind}, expected a static multi-array")
        array = feature.type.multiArrayType
        try:
            dtype_name = _ft.ArrayFeatureType.ArrayDataType.Name(array.dataType)
        except Exception:
            dtype_name = str(array.dataType)
        dtype = dtype_map.get(dtype_name, dtype_name.lower())
        return _PhysicalTensor(feature.name, tuple(int(x) for x in array.shape), dtype)

    return _ArtifactIO(
        tuple(convert(x) for x in spec.description.input),
        tuple(convert(x) for x in spec.description.output),
        True,
    )


def _inspect_pte(path: str) -> _ArtifactIO:
    try:
        from executorch.exir._serialize import _deserialize_pte_binary
        with open(path, "rb") as fh:
            program = _deserialize_pte_binary(fh.read()).program
        if len(program.execution_plan) != 1:
            raise ContractViolation(
                f"ExecuTorch artifact must have one execution plan, got "
                f"{len(program.execution_plan)}")
        plan = program.execution_plan[0]

        def convert(index: int, label: str) -> _PhysicalTensor:
            value = plan.values[index].val
            if not hasattr(value, "sizes") or not hasattr(value, "scalar_type"):
                raise ContractViolation(
                    f"ExecuTorch {label} value {index} is not a tensor")
            scalar_name = getattr(value.scalar_type, "name", str(value.scalar_type)).lower()
            dtype = {
                "half": "fp16", "float": "fp32", "char": "int8",
                "byte": "int8", "qint8": "int8",
            }.get(scalar_name, scalar_name)
            return _PhysicalTensor(
                f"{label}[{index}]", tuple(int(x) for x in value.sizes), dtype)

        return _ArtifactIO(
            tuple(convert(i, "input") for i in plan.inputs),
            tuple(convert(i, "output") for i in plan.outputs),
            False,
        )
    except ContractViolation:
        raise
    except Exception as exc:
        raise ContractViolation(f"cannot inspect ExecuTorch artifact {path}: {exc!r}") from exc


def _inspect_onnx(path: str) -> _ArtifactIO:
    try:
        import onnx
        from onnx import TensorProto
        model = onnx.load(path, load_external_data=False)
    except Exception as exc:
        raise ContractViolation(f"cannot inspect ONNX artifact {path}: {exc!r}") from exc

    dtype_map = {
        TensorProto.FLOAT16: "fp16",
        TensorProto.FLOAT: "fp32",
        TensorProto.DOUBLE: "fp64",
        TensorProto.INT8: "int8",
        TensorProto.UINT8: "int8",
        TensorProto.INT32: "int32",
        TensorProto.INT64: "int64",
    }
    initializers = {t.name for t in model.graph.initializer}

    def convert(value: Any) -> _PhysicalTensor:
        ttype = value.type.tensor_type
        dims: list[int] = []
        for d in ttype.shape.dim:
            if d.HasField("dim_value"):
                dims.append(int(d.dim_value))
            else:
                raise ContractViolation(
                    f"ONNX tensor {value.name!r} has a dynamic dimension "
                    f"({d.dim_param!r}); the Staxpose contract is fully static")
        return _PhysicalTensor(
            value.name, tuple(dims),
            dtype_map.get(ttype.elem_type, str(ttype.elem_type)))

    return _ArtifactIO(
        tuple(convert(v) for v in model.graph.input if v.name not in initializers),
        tuple(convert(v) for v in model.graph.output),
        True,
    )


def _inspect_artifact(artifact_path: str) -> _ArtifactIO:
    path = os.path.realpath(artifact_path)
    if not os.path.exists(path):
        raise ContractViolation(f"artifact does not exist: {artifact_path}")
    lower = path.lower()
    if lower.endswith((".mlpackage", ".mlmodel")):
        return _inspect_coreml(path)
    if lower.endswith(".pte"):
        return _inspect_pte(path)
    if lower.endswith(".onnx"):
        return _inspect_onnx(path)
    raise ContractViolation(
        f"cannot inspect artifact format for {artifact_path}; supported suffixes are "
        ".mlpackage, .mlmodel, .pte, and .onnx")


def _inspect_stable_artifact(artifact_path: str) -> tuple[_ArtifactIO, str]:
    digest_before = artifact_digest(artifact_path)
    inspected = _inspect_artifact(artifact_path)
    digest_after = artifact_digest(artifact_path)
    if digest_before != digest_after:
        raise ContractViolation(
            f"artifact changed while it was being inspected: {artifact_path}")
    return inspected, digest_after


_FLOAT_DTYPES = ("fp16", "fp32")


def _expected_dtype(declared: str, io_dtype: str | None) -> str:
    if io_dtype is None or declared not in _FLOAT_DTYPES:
        return declared
    if io_dtype not in _FLOAT_DTYPES:
        raise ContractViolation(
            f"io_dtype must be one of {list(_FLOAT_DTYPES)}, got {io_dtype!r}")
    return io_dtype


def _compare_io(model_key: str, spec: ModelIO, actual: _ArtifactIO,
                io_dtype: str | None = None) -> list[str]:
    problems: list[str] = []
    for direction, expected, got in (
            ("input", spec.inputs, actual.inputs),
            ("output", spec.outputs, actual.outputs)):
        if len(got) != len(expected):
            problems.append(
                f"{direction} arity: expected {len(expected)}, got {len(got)}")
        for index, (decl, physical) in enumerate(zip(expected, got)):
            if actual.carries_semantic_names and physical.name != decl.name:
                problems.append(
                    f"{direction}[{index}] name: expected {decl.name!r}, "
                    f"got {physical.name!r}")
            if physical.shape != tuple(decl.shape):
                problems.append(
                    f"{direction}[{index}] {decl.name} shape: expected "
                    f"{tuple(decl.shape)}, got {physical.shape}")
            want = _expected_dtype(decl.dtype, io_dtype)
            if physical.dtype != want:
                problems.append(
                    f"{direction}[{index}] {decl.name} dtype: expected "
                    f"{want}, got {physical.dtype}"
                    + ("" if io_dtype is None
                       else f" (io_dtype={io_dtype!r}; contract declares {decl.dtype})"))
    return problems


def _source_output_problems(spec: ModelIO,
                            actual: dict[str, tuple[int, ...]] | None) -> list[str]:
    if actual is None:
        return []
    problems = []
    expected_names = set(spec.output_names())
    actual_names = set(actual)
    missing = expected_names - actual_names
    extra = actual_names - expected_names
    if missing:
        problems.append(f"missing outputs: {sorted(missing)}")
    if extra:
        problems.append(f"undeclared outputs: {sorted(extra)}")
    for tensor in spec.outputs:
        if tensor.name not in actual:
            continue
        value = actual[tensor.name]
        shape = tuple(value.shape) if hasattr(value, "shape") else tuple(value)
        if shape != tuple(tensor.shape):
            problems.append(
                f"{tensor.name}: expected {tuple(tensor.shape)}, got {shape}")
        if hasattr(value, "dtype"):
            dtype = _normalise_dtype(value.dtype)
            if dtype != tensor.dtype:
                problems.append(
                    f"{tensor.name} dtype: expected {tensor.dtype}, got {dtype}")
    return problems


def assert_shapes(model_key: str, actual: dict[str, tuple[int, ...]] | None = None,
                  artifact_path: str | None = None,
                  layout: str = "ane", use_img_feat: bool = True,
                  include_fk: bool = True, io_dtype: str | None = None) -> None:
    try:
        spec = variant(layout, use_img_feat, include_fk)[model_key]
    except KeyError as exc:
        raise ContractViolation(
            f"unknown model/variant: model={model_key!r}, layout={layout!r}, "
            f"use_img_feat={use_img_feat!r}, include_fk={include_fk!r}") from exc
    problems = _source_output_problems(spec, actual)
    inspected = None
    digest = None
    real_path = None
    if artifact_path is not None:
        real_path = os.path.realpath(artifact_path)
        try:
            inspected, digest = _inspect_stable_artifact(real_path)
            problems.extend(_compare_io(model_key, spec, inspected, io_dtype))
        except ContractViolation as exc:
            problems.append(str(exc))
    sig = signature_hash(model_key, layout, use_img_feat, include_fk)
    if problems:
        if real_path is not None:
            with _VALIDATED_LOCK:
                stale = [k for k in _VALIDATED
                         if k[:3] == (model_key, real_path, sig)]
                for key in stale:
                    _VALIDATED.pop(key, None)
        raise ContractViolation(
            f"[{model_key}] physical IO mismatch vs contract {CONTRACT_VERSION}:\n  "
            + "\n  ".join(problems)
        )
    if real_path is None:
        return
    if inspected is None or digest is None:
        raise ContractViolation("internal error: artifact validation produced no identity")
    licence = _ValidationLicence(model_key, real_path, digest, sig, inspected)
    key = (model_key, real_path, sig, digest, io_dtype or "")
    with _VALIDATED_LOCK:
        _VALIDATED[key] = licence


def _validate_artifact_now(model_key: str, artifact_path: str,
                           layout: str, use_img_feat: bool,
                           include_fk: bool,
                           io_dtype: str | None = None) -> _ValidationLicence:
    real_path = os.path.realpath(artifact_path)
    spec = variant(layout, use_img_feat, include_fk)[model_key]
    inspected, digest = _inspect_stable_artifact(real_path)
    problems = _compare_io(model_key, spec, inspected, io_dtype)
    if problems:
        raise ContractViolation(
            f"[{model_key}] physical IO mismatch vs contract {CONTRACT_VERSION}:\n  "
            + "\n  ".join(problems))
    sig = signature_hash(model_key, layout, use_img_feat, include_fk)
    return _ValidationLicence(
        model_key, real_path, digest, sig, inspected)


@contextmanager
def _licence(model_key: str, artifact_path: str | None,
             layout: str, use_img_feat: bool, include_fk: bool, what: str,
             io_dtype: str | None = None):
    if artifact_path is None:
        raise ContractViolation(
            f"[{model_key}] refusing to {what} without a finished artifact path")
    current = _validate_artifact_now(
        model_key, artifact_path, layout, use_img_feat, include_fk, io_dtype)
    key = (model_key, current.artifact_path, current.signature_hash,
           current.artifact_digest, io_dtype or "")
    override = os.environ.get("STAXPOSE_ALLOW_UNVALIDATED_STAMP") == "1"
    _VALIDATED_LOCK.acquire()
    try:
        licence = current if override else _VALIDATED.get(key)
        if licence is None:
            raise ContractViolation(
                f"[{model_key}] refusing to {what} contract {CONTRACT_VERSION} onto "
                f"{artifact_path}: no validation licence for signature "
                f"{current.signature_hash} and artifact digest "
                f"{current.artifact_digest}. Call assert_shapes({model_key!r}, ..., "
                "artifact_path=...) after writing the finished artifact.")
        yield licence
    except Exception:
        raise
    else:
        if not override:
            _VALIDATED.pop(key, None)
    finally:
        _VALIDATED_LOCK.release()


def export_stamp(model_key: str, layout: str = "ane",
                 use_img_feat: bool = True, artifact_path: str | None = None,
                 include_fk: bool = True) -> dict[str, str]:
    io = variant(layout, use_img_feat, include_fk)[model_key]
    rig = _rig_info()
    with _licence(
            model_key, artifact_path, layout, use_img_feat, include_fk,
            "stamp") as licence:
        payload = {
            "staxpose.contract_version": CONTRACT_VERSION,
            "staxpose.contract_hash": contract_hash(),
            "staxpose.signature_hash": licence.signature_hash,
            "staxpose.artifact_digest": licence.artifact_digest,
            "staxpose.model_key": model_key,
            "staxpose.layout": layout,
            "staxpose.img_feat": str(use_img_feat),
            "staxpose.include_fk": str(include_fk),
            "staxpose.rig_validated": str(rig.validated),
            "staxpose.rig_source": rig.source,
            "staxpose.rig_digest": rig.digest or "UNVALIDATED",
            "staxpose.rig_expected_digest": RIG_ASSET_DIGEST_EXPECTED,
            "staxpose.rig_units": rig.units,
            "staxpose.rig_normalization_scale": str(RIG_NORMALIZATION_SCALE),
            "staxpose.rig_errors": ",".join(rig.errors),
            "staxpose.unmapped_rotation_slots": ",".join(UNMAPPED_ROTATION_SLOTS),
            "staxpose.inputs": ",".join(io.input_names()),
            "staxpose.outputs": ",".join(io.output_names()),
            "staxpose.T": str(Shapes().T),
            "staxpose.f": str(sct_f()),
            "staxpose.frame_rate": "independent",
            "staxpose.window_sec": str(Shapes().WINDOW_SEC),
            "staxpose.tail_sec": str(Shapes().TAIL_SEC),
            "staxpose.cutoff_hz_at_30fps": str(sct_cutoff_hz()),
            "staxpose.tail_f": str(Shapes().TAIL_F),
            "staxpose.tail_n": str(Shapes().TAIL_N),
            "staxpose.pe_semantics": "continuous_time",
        }
    return payload


ARTIFACT_TO_KEY: dict[str, str] = {
    "staxpose_pose": "pose",
    "staxpose_hand_pose": "hand",
    "staxpose_transformer": "body_transformer",
}


def write_sidecar(model_key: str, artifact_path: str, **extra: Any) -> str:
    _RESERVED = {"contract_version", "contract_hash", "signature_hash", "model_key",
                 "inputs", "outputs", "output_order", "input_order", "declared_dtypes",
                 "declared_input_dtypes", "actual_dtypes", "actual_input_dtypes",
                 "artifact_input_names", "artifact_output_names", "img_feat", "include_fk",
                 "artifact",
                 "artifact_digest", "rig_validated", "rig_source", "rig_digest",
                 "rig_expected_digest", "rig_units", "rig_normalization_scale",
                 "rig_errors", "unmapped_rotation_slots", "extra", "io_dtype",
                 "temporal"}
    caller = dict(extra)
    _layout = caller.pop("layout", "ane")
    _imf = caller.pop("use_img_feat", True)
    _include_fk = caller.pop("include_fk", True)
    _io_dtype = caller.pop("io_dtype", None)
    clash = _RESERVED & set(caller)
    if clash:
        raise ContractViolation(
            f"write_sidecar: refusing caller overrides of authoritative fields {sorted(clash)}. "
            "These are derived from the contract; a sidecar that can be told what to say is "
            "not an identity."
        )
    spec = variant(_layout, _imf, _include_fk)[model_key]
    path = f"{artifact_path}.contract.json"
    rig = _rig_info()
    with _licence(
            model_key, artifact_path, _layout, _imf, _include_fk,
            "write sidecar", _io_dtype) as licence:
        payload = {
            "contract_version": CONTRACT_VERSION,
            "contract_hash": contract_hash(),
            "signature_hash": licence.signature_hash,
            "layout": _layout,
            "img_feat": _imf,
            "include_fk": _include_fk,
            "io_dtype": _io_dtype,
            "rig_validated": rig.validated,
            "rig_source": rig.source,
            "rig_digest": rig.digest,
            "rig_expected_digest": RIG_ASSET_DIGEST_EXPECTED,
            "rig_units": rig.units,
            "rig_normalization_scale": RIG_NORMALIZATION_SCALE,
            "rig_errors": list(rig.errors),
            "unmapped_rotation_slots": list(UNMAPPED_ROTATION_SLOTS),
            "temporal": {
                "T": Shapes().T,
                "f": sct_f(),
                "frame_rate": "independent",
                "window_sec": Shapes().WINDOW_SEC,
                "tail_sec": Shapes().TAIL_SEC,
                "cutoff_hz_at_30fps": sct_cutoff_hz(),
                "tail_f": Shapes().TAIL_F,
                "tail_n": Shapes().TAIL_N,
                "pe_semantics": "continuous_time",
            },
            "input_order": list(spec.input_names()),
            "declared_input_dtypes": {tt.name: tt.dtype for tt in spec.inputs},
            "declared_dtypes": {tt.name: tt.dtype for tt in spec.outputs},
            "actual_input_dtypes": {
                declared.name: physical.dtype
                for declared, physical in zip(spec.inputs, licence.artifact_io.inputs)
            },
            "actual_dtypes": {
                declared.name: physical.dtype
                for declared, physical in zip(spec.outputs, licence.artifact_io.outputs)
            },
            "artifact_input_names": [t.name for t in licence.artifact_io.inputs],
            "artifact_output_names": [t.name for t in licence.artifact_io.outputs],
            "model_key": model_key,
            "artifact": os.path.basename(artifact_path),
            "artifact_digest": licence.artifact_digest,
            "inputs": [t.as_dict() for t in spec.inputs],
            "outputs": [t.as_dict() for t in spec.outputs],
            "output_order": list(spec.output_names()),
            "extra": caller,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
    return path


def write_json(path: str) -> str:
    rig = _rig_info()
    payload = canonical()
    payload["contract_hash"] = contract_hash()
    payload["unmapped_rotation_slots"] = list(UNMAPPED_ROTATION_SLOTS)
    payload["rig_validated"] = rig.validated
    payload["rig_source"] = rig.source
    payload["rig_digest"] = rig.digest
    payload["rig_units"] = rig.units
    payload["rig_normalization_scale"] = RIG_NORMALIZATION_SCALE
    payload["rig_errors"] = list(rig.errors)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    return path


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="StaxPose IO contract")
    ap.add_argument("--json", type=str, default=None, help="write contract JSON to this path")
    a = ap.parse_args()

    print(f"contract {CONTRACT_VERSION}  hash={contract_hash()}")
    for key, m in MODELS.items():
        print(f"\n[{key}] {m.doc}")
        for t in m.inputs:
            print(f"  in   {t.name:16s} {str(tuple(t.shape)):22s} {t.dtype}")
        for t in m.outputs:
            print(f"  out  {t.name:16s} {str(tuple(t.shape)):22s} {t.dtype}")
    if UNMAPPED_ROTATION_SLOTS:
        print(f"\nOPEN: {len(UNMAPPED_ROTATION_SLOTS)} rotation slot(s) have no rig target: "
              f"{list(UNMAPPED_ROTATION_SLOTS)}")
    if a.json:
        print(f"\nwrote {write_json(a.json)}")
