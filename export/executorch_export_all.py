from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent / "models"))
sys.path.insert(0, str(THIS_DIR))

import staxpose_contract as _contract
import staxpose_factory as _factory

_CKPT: dict[str, str] = {}

def _state_digest(model) -> str:
    import hashlib
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def _load_ckpts(spec) -> None:
    import os
    for item in (spec if isinstance(spec, (list, tuple)) else ([spec] if spec else [])):
        item = str(item)
        if "=" in item:
            k, v = item.split("=", 1)
            _CKPT[k] = os.path.expanduser(v)
            continue
        d = os.path.expanduser(item)
        if not os.path.isdir(d):
            raise SystemExit(f"--weights {d} is neither a directory nor key=path")
        import staxpose_factory as _f
        for k in _f.ARCH:
            for ext in (".pt", ".pth", ".ckpt"):
                p = os.path.join(d, k + ext)
                if os.path.exists(p):
                    _CKPT[k] = p
                    break
    import staxpose_factory as _f
    canonical = Path(__file__).resolve().parent / "canonical_ckpts"
    for k in _f.ARCH:
        p = canonical / f"{k}.pt"
        if k not in _CKPT and p.exists():
            _CKPT[k] = str(p)
            print(f"[weights] {k}: defaulting to canonical {p}")
    if _CKPT:
        print(f"[weights] {len(_CKPT)} checkpoint(s): "
              + ", ".join(f"{k}" for k in sorted(_CKPT)))
    else:
        print("[weights] WARNING none matched — exporting RANDOM models")

from staxpose_pose import StaxposePoseS
from staxpose_hand_pose import StaxposeHandPose

from staxpose_transformer_std import StaxposeTransformerStd as StaxposeTransformer

from executorch.backends.qualcomm.utils.utils import (
    generate_htp_compiler_spec,
    generate_gpu_compiler_spec,
    generate_qnn_executorch_compiler_spec,
    QcomChipset,
    to_edge_transform_and_lower_to_qnn,
)


def _ensure_env():
    if not os.environ.get("QNN_SDK_ROOT"):
        raise RuntimeError(
            "QNN_SDK_ROOT not set. Run: source export/android_env.sh"
        )


_QUANT_OP_MARKERS = ("quantize_per_tensor", "quantize_per_channel",
                     "dequantize_per_tensor", "dequantize_per_channel",
                     "quantized_decomposed", "fake_quant")


def _assert_no_quantization(graph_module, name: str) -> None:
    found: dict[str, int] = {}
    for node in graph_module.graph.nodes:
        target = str(getattr(node, "target", ""))
        for marker in _QUANT_OP_MARKERS:
            if marker in target:
                found[marker] = found.get(marker, 0) + 1
    if found:
        raise _contract.ContractViolation(
            f"[{name}] QUANTIZATION node(s) present in the lowered graph: "
            + ", ".join(f"{m} x{c}" for m, c in sorted(found.items()))
            + ". Staxpose ships fp16 on HTP and fp32 on web/CUDA only: INT8 collapses "
              "the SimCC heads, whose keypoint IS an expectation over a 384-bin "
              "softmax. Fix the export, not this check.")
    print(f"[{name}] INT8 ban: OK (0 quantization nodes in the lowered graph)")


def _prepare_precision(model: torch.nn.Module, sample, use_fp16: bool):
    model = model.eval()
    if use_fp16:
        model = model.half()
        sample = tuple(x.half() if x.is_floating_point() else x for x in sample)
    return model, sample


def _contract_dtype(dtype: torch.dtype) -> str:
    return {
        torch.float16: "fp16",
        torch.float32: "fp32",
        torch.int8: "int8",
    }.get(dtype, str(dtype).replace("torch.", ""))


def _check_declared_dtypes(key: str, sample, outputs, layout: str,
                           use_img_feat: bool, allow_mismatch: bool) -> bool:
    spec = _contract.variant(layout, use_img_feat)[key]
    actual_inputs = tuple(_contract_dtype(x.dtype) for x in sample)
    actual_outputs = tuple(_contract_dtype(x.dtype) for x in outputs)
    problems = [
        f"input {decl.name}: declared {decl.dtype}, actual {actual}"
        for decl, actual in zip(spec.inputs, actual_inputs)
        if decl.dtype != actual
    ]
    problems.extend(
        f"output {decl.name}: declared {decl.dtype}, actual {actual}"
        for decl, actual in zip(spec.outputs, actual_outputs)
        if decl.dtype != actual
    )
    if not problems:
        return False
    message = f"[{key}] declared-vs-actual dtype mismatch: " + "; ".join(problems)
    if not allow_mismatch:
        raise _contract.ContractViolation(
            message + ". Refusing QNN lowering; pass --allow-dtype-mismatch only for diagnostics."
        )
    print(f"WARNING: {message} (--allow-dtype-mismatch)")
    return True


def _convert(model: torch.nn.Module, sample, out: Path, name: str,
             use_fp16: bool, soc: QcomChipset, backend: str = "htp",
             allow_dtype_mismatch: bool = False):
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n[{name}] {n_params:.2f}M params, backend={backend}, fp16={use_fp16}, soc={soc.name}")

    weights_fp32_std_digest = _factory.weights_fp32_std_digest(model)

    backbone = getattr(model, "backbone", None)
    if backbone is not None and hasattr(backbone, "net"):
        import timm.utils as _tu
        n_fusable = sum(1 for _, mm in backbone.net.named_modules()
                        if hasattr(mm, "fuse") or hasattr(mm, "reparameterize"))
        if n_fusable:
            backbone.net = _tu.reparameterize_model(backbone.net)
            left = sum(1 for _, mm in backbone.net.named_modules()
                       if hasattr(mm, "fuse") or hasattr(mm, "reparameterize"))
            assert left == 0, f"{name}: RepViT fusion incomplete, {left} fusable modules remain"
            print(f"[{name}] RepViT FUSED ({n_fusable} blocks -> 0 remaining)")

    model, sample = _prepare_precision(model, sample, use_fp16)

    with torch.no_grad():
        out_tensors = model(*sample)
        out_tensors = tuple(out_tensors) if isinstance(out_tensors, (tuple, list)) \
            else (out_tensors,)
        shapes = [tuple(t.shape) for t in out_tensors]
        print(f"[{name}] output shapes: {shapes}")

    key = _contract.ARTIFACT_TO_KEY[name]
    layout, imf = ("std", True) if key.endswith("transformer") else ("ane", True)
    spec_names = _contract.variant(layout, imf)[key].output_names()
    if len(shapes) != len(spec_names):
        raise _contract.ContractViolation(
            f"[{name}] model returns {len(shapes)} outputs, contract {key} declares "
            f"{len(spec_names)}: {list(spec_names)}"
        )
    out_path = out / f"{name}.pte"
    source_shapes = dict(zip(spec_names, shapes))
    _contract.assert_shapes(key, source_shapes, layout=layout, use_img_feat=imf)
    dtype_mismatch = _check_declared_dtypes(
        key, sample, out_tensors, layout, imf, allow_dtype_mismatch)

    if backend == "gpu":
        backend_opts = generate_gpu_compiler_spec()
    else:
        backend_opts = generate_htp_compiler_spec(use_fp16=use_fp16)
    compile_spec = generate_qnn_executorch_compiler_spec(
        soc_model=soc, backend_options=backend_opts
    )

    print(f"[{name}] lowering to edge IR + QNN partitioner...")
    delegated = to_edge_transform_and_lower_to_qnn(
        module=model,
        inputs=sample,
        compiler_specs=compile_spec,
    )

    try:
        from executorch.devtools.backend_debug import get_delegation_info
        info = get_delegation_info(delegated.exported_program().graph_module)
        print(f"[{name}] delegation: {info.get_summary()}")
    except Exception as e:
        try:
            from executorch.exir.backend.utils import print_delegation_info
            print_delegation_info(delegated.exported_program().graph_module)
        except Exception as e2:
            print(f"[{name}] WARNING could not read delegation info "
                  f"({type(e).__name__}: {e} / {type(e2).__name__}: {e2}) — "
                  f"the HTP/CPU split for this artifact is UNKNOWN")

    _assert_no_quantization(delegated.exported_program().graph_module, name)

    et_program = delegated.to_executorch()

    out_path = out / f"{name}.pte"
    with open(out_path, "wb") as f:
        f.write(et_program.buffer)
    size_mb = out_path.stat().st_size / 1e6
    if dtype_mismatch:
        print(f"[{name}] -> {out_path} ({size_mb:.1f} MB), DIAGNOSTIC ONLY")
        print(f"[{name}] no contract sidecar written: physical IO was built from "
              "source tensors that do not satisfy the declared contract")
        return
    _contract.assert_shapes(key, source_shapes, artifact_path=str(out_path),
                            layout=layout, use_img_feat=imf)
    sidecar = _contract.write_sidecar(key, str(out_path),
                                      layout=layout, use_img_feat=imf,
                                      backend=backend, fp16=use_fp16, soc=soc.name,
                                      params_m=round(n_params, 3),
                                      weights_fp32_std_digest=weights_fp32_std_digest,
                                      **({"weights_sha256": __import__("hashlib").sha256(
                                          Path(_CKPT[key]).read_bytes()).hexdigest()}
                                         if key in _CKPT else
                                         {"weights": "factory-default (seed-0 heads; CNN "
                                                     "backbones load ImageNet-pretrained "
                                                     "weights via factory.build default)",
                                          "weights_state_digest": _state_digest(model)}))
    print(f"[{name}] -> {out_path} ({size_mb:.1f} MB)")
    print(f"[{name}] contract {_contract.CONTRACT_VERSION} "
          f"hash={_contract.contract_hash()} -> {sidecar}")


def export_pose(out: Path, **kw):
    model = _factory.build("pose", "std", checkpoint=_CKPT.get("pose"))
    sample = tuple(
        (torch.randn if t.name == "image" else torch.rand)(*t.shape)
        for t in _contract.variant("ane", True)["pose"].inputs
    )
    _convert(model, sample, out, "staxpose_pose", **kw)


def export_transformer_probe(out: Path, T: int, use_fp16: bool,
                             soc: QcomChipset) -> None:
    import t_export as _t

    ckpt = _CKPT.get("body_transformer")
    model = _t.build_body_at_T("std", T, ckpt)
    weights_fp32_std_digest = _factory.weights_fp32_std_digest(model)
    _t.assert_t_invariant_state(model, "std")
    _t.assert_mixer_has_no_size(model, "std")
    name = f"staxpose_transformer_T{T}"
    spec = _t.probe_spec(T, "std")
    sample = _t.probe_sample(spec)
    with torch.no_grad():
        live = tuple(model(*sample))
    model.fold_export_constants()
    with torch.no_grad():
        folded = tuple(model(*sample))
    fold_exact = True
    for i, (a, b) in enumerate(zip(live, folded)):
        if not torch.equal(a, b):
            fold_exact = False
            mx = (a - b).abs().max().item()
            assert mx < 1e-6, f"[{name}] fold_export_constants numeric drift out[{i}]: {mx}"
    print(f"[{name}] fold_export_constants: outputs "
          f"{'bit-stable (torch.equal)' if fold_exact else 'within 1e-6 (NOT bit-exact)'}"
          f" vs live path")
    from staxpose_transformer import bake_and_assert_tail_standardization
    bake_and_assert_tail_standardization(model, sample,
                                         list(spec.input_names()), name=name)
    model, sample = _prepare_precision(model, sample, use_fp16)
    with torch.no_grad():
        outs = tuple(model(*sample))
    got = {n: tuple(o.shape) for n, o in zip(spec.output_names(), outs)}
    want = {t.name: tuple(t.shape) for t in spec.outputs}
    if got != want:
        raise _contract.ContractViolation(
            f"[{name}] probe output shapes {got} != per-T contract declaration {want}")
    compile_spec = generate_qnn_executorch_compiler_spec(
        soc_model=soc, backend_options=generate_htp_compiler_spec(use_fp16=use_fp16))
    print(f"\n[{name}] per-T probe lowering (T={T}, f={_contract.sct_f(T)}, "
          f"cutoff {_contract.sct_cutoff_hz(T):.3f} Hz, fp16={use_fp16}, "
          f"soc={soc.name})...")
    delegated = to_edge_transform_and_lower_to_qnn(
        module=model, inputs=sample, compiler_specs=compile_spec)
    try:
        from executorch.devtools.backend_debug import get_delegation_info
        info = get_delegation_info(delegated.exported_program().graph_module)
        print(f"[{name}] delegation: {info.get_summary()}")
    except Exception as e:
        print(f"[{name}] WARNING could not read delegation info "
              f"({type(e).__name__}: {e})")
    _assert_no_quantization(delegated.exported_program().graph_module, name)
    et_program = delegated.to_executorch()
    probe_dir = out / "t_probes"
    probe_dir.mkdir(parents=True, exist_ok=True)
    out_path = probe_dir / f"{name}.pte"
    out_path.write_bytes(et_program.buffer)
    manifest = _t.write_probe_manifest(
        spec, out_path, T=T, layout="std", backend="qnn-htp",
        weights_fp32_std_digest=weights_fp32_std_digest, checkpoint=ckpt,
        fp16=use_fp16, soc=soc.name)
    print(f"[{name}] -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) "
          f"manifest {manifest}")


def export_transformer(out: Path, **kw):
    model = _factory.build("body_transformer", "std", checkpoint=_CKPT.get("body_transformer"))
    import t_export as _t
    _t.assert_t_invariant_state(model, "std")
    _t.assert_mixer_has_no_size(model, "std")
    sample = tuple(
        (torch.full(tuple(t.shape), 1.0 / 30.0) if t.name == "hist_dt"
         else torch.randn(*t.shape)) for t in
        _contract.variant("std", True)["body_transformer"].inputs
    )
    with torch.no_grad():
        live = tuple(model(*sample))
    model.fold_export_constants()
    with torch.no_grad():
        folded = tuple(model(*sample))
    fold_exact = True
    for i, (a, b) in enumerate(zip(live, folded)):
        if not torch.equal(a, b):
            fold_exact = False
            mx = (a - b).abs().max().item()
            assert mx < 1e-6, f"fold_export_constants numeric drift out[{i}]: {mx}"
    print("[staxpose_transformer] fold_export_constants: outputs "
          f"{'bit-stable (torch.equal)' if fold_exact else 'within 1e-6 (NOT bit-exact)'}"
          " vs live path")
    from staxpose_transformer import bake_and_assert_tail_standardization
    bake_and_assert_tail_standardization(
        model, sample,
        [t.name for t in _contract.variant("std", True)["body_transformer"].inputs],
        name="staxpose_transformer")
    _convert(model, sample, out, "staxpose_transformer", **kw)


def export_hand_pose(out: Path, **kw):
    model = _factory.build("hand", "std", checkpoint=_CKPT.get("hand"))
    sample = tuple(
        (torch.randn if t.name == "image" else torch.rand)(*t.shape)
        for t in _contract.variant("ane", True)["hand"].inputs
    )
    _convert(model, sample, out, "staxpose_hand_pose", **kw)


def main():
    _ensure_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="*", default=None,
                    help="a directory of factory checkpoints, or key=path pairs. Without it a RANDOM model is exported and every parity number is meaningless.")
    ap.add_argument("--out", type=Path,
                    default=THIS_DIR.parent / "android_models")
    ap.add_argument("--soc", type=str, default="SM8650",
                    help="SM8650 (SD8 Gen 3), SM8750 (SD8 Gen 4), etc.")
    ap.add_argument("--quant", choices=["fp16", "int8"], default="fp16",
                    help="fp16 = direct HTP fp16 (no QAT); int8 = needs QAT (not impl yet)")
    ap.add_argument("--backend", choices=["htp", "gpu"], default="htp",
                    help="htp = Hexagon NPU (needs OEM signing on retail Samsung); "
                         "gpu = Adreno GPU (works on retail Samsung, slower)")
    ap.add_argument("--allow-dtype-mismatch", action="store_true",
                    help="diagnostic only: allow source IO dtypes to differ from the contract; the resulting artifact is left unstamped")
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--body-T", type=str, default=None,
                    help="M1 probe lane: comma list of T values from "
                         "Shapes.T_EXPORTS at which to ALSO export the body "
                         "transformer from the same checkpoint (static per-T .pte "
                         "into <out>/t_probes/ with .t_probe.json manifests). The "
                         "default shipping flow is unchanged.")
    args = ap.parse_args()

    _load_ckpts(args.weights)
    args.out.mkdir(parents=True, exist_ok=True)
    soc = getattr(QcomChipset, args.soc)
    use_fp16 = (args.quant == "fp16")

    if args.quant == "int8":
        raise NotImplementedError(
            "INT8 path requires QAT calibration. Implement after fp16 baseline."
        )

    all_exporters = {
        "pose": export_pose,
        "transformer": export_transformer,
        "hand_pose": export_hand_pose,
    }
    if args.only:
        names = [n.strip() for n in args.only.split(",")]
        exporters = {k: v for k, v in all_exporters.items() if k in names}
    else:
        exporters = all_exporters

    print(f"Out dir: {args.out.resolve()}")
    print(f"SoC: {soc.name}, fp16={use_fp16}")
    print(f"Models: {list(exporters.keys())}")

    failures = []
    for name, fn in exporters.items():
        try:
            torch.manual_seed(0)
            fn(args.out, use_fp16=use_fp16, soc=soc, backend=args.backend,
               allow_dtype_mismatch=args.allow_dtype_mismatch)
        except Exception as e:
            print(f"\n[{name}] FAILED: {type(e).__name__}: {e}")
            import traceback; traceback.print_exc()
            failures.append(name)
    if args.body_T:
        for t_str in args.body_T.split(","):
            t_val = int(t_str.strip())
            try:
                torch.manual_seed(0)
                export_transformer_probe(args.out, t_val, use_fp16=use_fp16, soc=soc)
            except Exception as e:
                print(f"\n[transformer_T{t_val}] FAILED: {type(e).__name__}: {e}")
                import traceback; traceback.print_exc()
                failures.append(f"transformer_T{t_val}")
    if failures:
        print(f"\n{len(failures)} export(s) FAILED: {failures}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
