from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).parent
MODELS_DIR = THIS_DIR.parent / "models"
sys.path.insert(0, str(MODELS_DIR))

import staxpose_contract as contract
import staxpose_factory as factory
from staxpose_logging import get_logger, log_kv

log = get_logger(__name__)
FIXTURES = THIS_DIR / "parity_inputs.npz"
ANDROID_ARTIFACTS = Path.home() / "executorch_models"

TOLERANCES: dict[str, float] = {
    "torchscript": 1e-6,
    "coreml": 4e-3,
    "executorch": 6e-3,
}
RELATIVE_OUTPUTS = {"joint_feat", "summary", "fk_joints"}
RELATIVE_TOL = 2e-2


@dataclass
class Result:
    model: str
    backend: str
    status: str
    detail: str = ""
    worst: dict[str, float] = field(default_factory=dict)


WEIGHTS: str | None = None


def build_reference(key: str, weights: str | None = None, *,
                    layout: str = "ane", use_img_feat: bool = True,
                    include_fk: bool = True):
    weights = weights or WEIGHTS
    wp: str | None = None
    if weights:
        import os
        wp = weights
        if os.path.isdir(wp):
            cand = [os.path.join(wp, f) for f in os.listdir(wp)
                    if key in f and f.endswith((".pt", ".pth", ".ckpt", ".safetensors"))]
            if len(cand) != 1:
                raise SystemExit(
                    f"--weights {wp} is a directory with {len(cand)} candidates for "
                    f"{key!r}: {cand}. Point at one file.")
            wp = cand[0]
    torch.manual_seed(0)
    overrides = ({"use_img_feat": False}
                 if key == "body_transformer" and not use_img_feat else {})
    m = factory.build(key, layout, pretrained=False, checkpoint=wp, **overrides).eval()
    if key == "body_transformer" and layout == "ane":
        m.include_fk = include_fk
    names = contract.variant(layout, use_img_feat, include_fk)[key].input_names()
    return m, names


def make_inputs(path: Path = FIXTURES) -> Path:
    rng = np.random.default_rng(20260809)
    canonical: dict[tuple[str, str], np.ndarray] = {}
    for key, spec in contract.variant("ane", True).items():
        for t in spec.inputs:
            arr = rng.standard_normal(t.shape).astype(np.float32)
            if t.name in ("prior_cnf", "hist_cnf"):
                arr = np.abs(arr).clip(0, 1)
            if t.name == "hist_state":
                arr = np.abs(arr).clip(0, 1)
            if t.name == "hist_dt":
                arr = np.full(t.shape, 1.0 / 30.0, np.float32)
            canonical[key, t.name] = arr

    blob: dict[str, np.ndarray] = {}
    for layout in ("ane", "std"):
        for use_img_feat in (False, True):
            for key, spec in contract.variant(layout, use_img_feat).items():
                for t in spec.inputs:
                    arr = canonical[key, t.name]
                    if key == "body_transformer" and layout == "std" \
                            and t.name in ("ext_summaries", "img_feat"):
                        arr = arr.transpose(0, 2, 3, 1)
                    assert tuple(arr.shape) == t.shape
                    blob[f"{layout}/img_feat_{int(use_img_feat)}/{key}/{t.name}"] = arr
    np.savez(path, **blob)
    log_kv(log, "parity.fixtures.written", path=str(path), arrays=len(blob))
    return path


def load_inputs(key: str, names: tuple[str, ...], *, layout: str = "ane",
                use_img_feat: bool = True) -> list[torch.Tensor]:
    if not FIXTURES.exists():
        make_inputs()
    spec = contract.variant(layout, use_img_feat)[key]
    expected = spec.input_names()
    if names != expected:
        raise contract.ContractViolation(
            f"[{key}] requested fixture order {names} != {layout}/img_feat={use_img_feat} "
            f"contract order {expected}")
    prefix = f"{layout}/img_feat_{int(use_img_feat)}/{key}"
    with np.load(FIXTURES) as blob:
        arrays = [blob[f"{prefix}/{n}"] for n in names]
    for tensor, arr in zip(spec.inputs, arrays):
        if tuple(arr.shape) != tensor.shape:
            raise contract.ContractViolation(
                f"fixture {prefix}/{tensor.name} has shape {arr.shape}, expected "
                f"{tensor.shape}; rerun --make-inputs")
    return [torch.from_numpy(arr) for arr in arrays]


def reference_outputs(key: str, *, layout: str = "ane",
                      use_img_feat: bool = True,
                      include_fk: bool = True) -> dict[str, np.ndarray]:
    m, in_names = build_reference(
        key, layout=layout, use_img_feat=use_img_feat, include_fk=include_fk)
    args = load_inputs(key, in_names, layout=layout, use_img_feat=use_img_feat)
    with torch.no_grad():
        out = m(*args)
    names = contract.variant(layout, use_img_feat, include_fk)[key].output_names()
    contract.assert_shapes(key, {n: tuple(t.shape) for n, t in zip(names, out)},
                           layout=layout, use_img_feat=use_img_feat,
                           include_fk=include_fk)
    return {n: t.detach().cpu().numpy() for n, t in zip(names, out)}


def compare(key: str, backend: str, ref: dict[str, np.ndarray],
            got: dict[str, np.ndarray], *, include_fk: bool = True) -> Result:
    spec = contract.variant("ane", True, include_fk)[key]
    expected = list(spec.output_names())

    if list(got.keys()) != expected:
        return Result(key, backend, "FAIL",
                      f"output names/order differ: {list(got.keys())} != {expected}")

    tol = TOLERANCES[backend]
    worst: dict[str, float] = {}
    problems: list[str] = []
    for name in expected:
        a, b = ref[name], got[name].astype(np.float32)
        if a.shape != b.shape:
            problems.append(f"{name}: shape {b.shape} != {a.shape}")
            continue
        if name in RELATIVE_OUTPUTS:
            denom = max(float(np.abs(a).max()), 1e-6)
            err = float(np.abs(a - b).max() / denom)
            limit = RELATIVE_TOL
        else:
            err = float(np.abs(a - b).max())
            limit = tol
        worst[name] = err
        if not np.isfinite(err) or err > limit:
            problems.append(f"{name}: max err {err:.3e} > {limit:.3e}")

    if problems:
        return Result(key, backend, "FAIL", "; ".join(problems), worst)
    return Result(key, backend, "PASS", "", worst)


def _sidecar_variant(
        key: str, meta: dict) -> tuple[tuple[str, bool, bool] | None, str]:
    if meta.get("model_key") != key:
        return None, f"sidecar model_key {meta.get('model_key')!r} != requested {key!r}"
    layout = meta.get("layout")
    use_img_feat = meta.get("img_feat")
    include_fk = meta.get("include_fk")
    if (layout not in ("ane", "std") or type(use_img_feat) is not bool
            or type(include_fk) is not bool):
        return None, (
            f"sidecar has invalid variant layout={layout!r}, img_feat={use_img_feat!r}, "
            f"include_fk={include_fk!r}; re-export")
    try:
        contract.variant(layout, use_img_feat, include_fk)
    except contract.ContractViolation as exc:
        return None, str(exc)
    return (layout, use_img_feat, include_fk), ""


def _cast_sidecar_inputs(args: list[torch.Tensor], names: tuple[str, ...],
                         meta: dict) -> list[torch.Tensor]:
    dtypes = meta.get("actual_input_dtypes", {})
    cast = {"fp16": torch.float16, "fp32": torch.float32}
    return [tensor.to(cast.get(dtypes.get(name), tensor.dtype))
            for name, tensor in zip(names, args)]


def run_torchscript(key: str, _artifact: Path) -> tuple[dict[str, np.ndarray] | None, str]:
    m, in_names = build_reference(key)
    args = load_inputs(key, in_names, layout="ane", use_img_feat=True)
    traced = torch.jit.trace(m, tuple(args), strict=False)
    with torch.no_grad():
        out = traced(*args)
    names = contract.MODELS[key].output_names()
    if len(out) != len(names):
        return None, f"traced graph returned {len(out)} outputs, contract declares {len(names)}"
    return {n: t.detach().cpu().numpy() for n, t in zip(names, out)}, ""


def run_coreml(key: str, artifact: Path) -> tuple[dict[str, np.ndarray] | None, str]:
    try:
        import coremltools as ct
    except ImportError:
        return None, "coremltools not installed"
    if not artifact.exists():
        return None, f"artifact missing: {artifact}"
    try:
        model = ct.models.MLModel(str(artifact))
    except Exception as exc:
        return None, f"cannot load MLModel here ({type(exc).__name__}); macOS only"

    stamped = (model.user_defined_metadata or {}).get("staxpose.contract_hash")
    if stamped and stamped != contract.contract_hash():
        return None, (f"contract hash mismatch: artifact {stamped} vs current "
                      f"{contract.contract_hash()} — re-export")

    include_fk = key != "body_transformer"
    _, in_names = build_reference(key, include_fk=include_fk)
    args = load_inputs(key, in_names, layout="ane", use_img_feat=True)
    feed = {n: t.numpy().astype(np.float16) for n, t in zip(in_names, args)}
    try:
        pred = model.predict(feed)
    except Exception as exc:
        return None, (f"SKIP: Core ML prediction unavailable on this host ({exc}). "
                      "Artifact identity (contract hash) verified; run numeric parity on the Mac.")
    names = contract.variant("ane", True, include_fk)[key].output_names()
    missing = [n for n in names if n not in pred]
    if missing:
        return None, f"artifact is missing contract outputs: {missing}"
    return {n: np.asarray(pred[n]) for n in names}, ""


def run_executorch(key: str, artifact: Path) -> tuple[dict[str, np.ndarray] | None, str]:
    try:
        from executorch.runtime import Runtime
    except ImportError:
        return None, "executorch runtime not installed"
    if not artifact.exists():
        return None, f"artifact missing: {artifact}"

    sidecar = Path(f"{artifact}.contract.json")
    if sidecar.exists():
        try:
            meta = json.loads(sidecar.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            return None, f"cannot read contract sidecar ({type(exc).__name__}: {exc})"
        if meta.get("contract_hash") != contract.contract_hash():
            return None, (f"contract hash mismatch: sidecar {meta.get('contract_hash')} "
                          f"vs current {contract.contract_hash()} — re-export")
    else:
        return None, f"no contract sidecar beside {artifact.name}; re-export to generate it"

    variant, why = _sidecar_variant(key, meta)
    if variant is None:
        return None, why
    layout, use_img_feat, include_fk = variant
    in_names = contract.variant(layout, use_img_feat, include_fk)[key].input_names()
    args = load_inputs(key, in_names, layout=layout, use_img_feat=use_img_feat)
    args = _cast_sidecar_inputs(args, in_names, meta)
    try:
        program = Runtime.get().load_program(str(artifact))
        out = program.load_method("forward").execute(list(args))
    except Exception as exc:
        return None, (
            "QNN delegate not executable on this host — libQnnHtp.so/target runtime "
            "unavailable; run on-device or export an XNNPACK variant for host numerics "
            f"({type(exc).__name__}: {exc})")
    names = contract.variant(layout, use_img_feat, include_fk)[key].output_names()
    if len(out) != len(names):
        return None, f"artifact returned {len(out)} outputs, contract declares {len(names)}"
    return {n: np.asarray(t) for n, t in zip(names, out)}, ""


BACKENDS = {
    "torchscript": (run_torchscript, lambda k: Path("/dev/null")),
    "coreml": (run_coreml, lambda k: Path.home() / "coreml_models" / f"{_COREML_NAME[k]}.mlpackage"),
    "executorch": (run_executorch, lambda k: ANDROID_ARTIFACTS /
                   f"{_ARTIFACT_NAME[k]}.pte"),
}
_ARTIFACT_NAME = {v: k for k, v in contract.ARTIFACT_TO_KEY.items()}
_COREML_NAME = {
    "pose": "StaxposePose",
    "hand": "StaxposeHandPose",
    "body_transformer": "StaxposeTransformer",
}


def main() -> int:
    global ANDROID_ARTIFACTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-inputs", action="store_true", help="regenerate fixtures and exit")
    ap.add_argument("--models", default=",".join(contract.MODELS))
    ap.add_argument("--backends", default=",".join(BACKENDS))
    ap.add_argument("--require", default="", help="comma-separated backends that must not SKIP")
    ap.add_argument("--weights", default=None,
                    help="checkpoint the artifacts were exported from. REQUIRED to compare "
                         "any real backend: the reference is seed-0 random otherwise, which "
                         "shares no weights with the artifact and can never agree.")
    ap.add_argument("--android-artifacts", type=Path, default=ANDROID_ARTIFACTS,
                    help="directory containing the Android .pte artifacts and sidecars")
    ap.add_argument("--allow-no-backends", action="store_true",
                    help="exit 0 even when only torchscript ran (CI on a box with no runtimes)")
    a = ap.parse_args()
    globals()['WEIGHTS'] = a.weights
    ANDROID_ARTIFACTS = a.android_artifacts

    if a.make_inputs:
        make_inputs()
        return 0

    print(f"contract {contract.CONTRACT_VERSION}  hash={contract.contract_hash()}")
    print("contract identity: enforced exactly | numerics: tolerance-gated per backend\n")

    required = {b for b in a.require.split(",") if b}
    results: list[Result] = []
    for key in a.models.split(","):
        for backend in a.backends.split(","):
            fn, artifact_of = BACKENDS[backend]
            artifact = artifact_of(key)
            got, why = fn(key, artifact)
            if got is None:
                results.append(Result(key, backend, "SKIP", why))
                continue
            if backend != "torchscript" and a.weights is None:
                results.append(Result(
                    key, backend, "FAIL",
                    "artifact present but --weights not given: the reference model here is "
                    "seed-0 RANDOM and shares no weights with it, so any comparison would be "
                    "meaningless. Pass the checkpoint both were built from."))
                continue
            layout, use_img_feat = ("ane", True)
            include_fk = not (backend == "coreml" and key == "body_transformer")
            if backend == "executorch":
                meta = json.loads(Path(f"{artifact}.contract.json").read_text())
                variant, why = _sidecar_variant(key, meta)
                if variant is None:
                    results.append(Result(key, backend, "SKIP", why))
                    continue
                layout, use_img_feat, include_fk = variant
            ref = reference_outputs(
                key, layout=layout, use_img_feat=use_img_feat,
                include_fk=include_fk)
            results.append(compare(key, backend, ref, got, include_fk=include_fk))

    width = max(len(r.model) for r in results) + 2
    for r in results:
        line = f"[{r.status:4s}] {r.model:<{width}} {r.backend:<11}"
        if r.worst:
            line += " worst=" + ", ".join(f"{k}:{v:.2e}" for k, v in
                                          sorted(r.worst.items(), key=lambda kv: -kv[1])[:3])
        if r.detail:
            line += f"  {r.detail}"
        print(line)
        log_kv(log, "parity.result", model=r.model, backend=r.backend, status=r.status,
               detail=r.detail or "-")

    failed = [r for r in results if r.status == "FAIL"]
    skipped_required = [r for r in results if r.status == "SKIP" and r.backend in required]
    real = [r for r in results if r.backend != "torchscript" and r.status == "PASS"]

    if skipped_required:
        print(f"\n{len(skipped_required)} required backend run(s) were skipped.")
    if failed:
        print(f"\n{len(failed)} parity failure(s).")
    if not real:
        print("\nNO REAL BACKEND WAS COMPARED. torchscript only re-runs PyTorch; it "
              "exercises this harness, it does not validate an export.\n"
              "This run has NOT verified Core ML or ExecuTorch. Do not quote it "
              "as evidence that the exports match.")
        if not a.allow_no_backends:
            return 1
    if failed or skipped_required:
        return 1
    print(f"\nParity OK: {len(real)} real backend comparison(s) passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
