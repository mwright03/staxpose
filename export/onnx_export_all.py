from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import warnings
from collections import Counter
from pathlib import Path

import torch

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="torch.onnx")

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent / "models"))
sys.path.insert(0, str(THIS_DIR))

import staxpose_contract as _contract
import staxpose_factory as _factory
from staxpose_transformer_std import StaxposeTransformerStd

OPSET = 17
IO_DTYPE = "fp32"

PORTABILITY_BANNED_OPS = ("GridSample",)

QUANTIZATION_BANNED_OPS = (
    "QuantizeLinear", "DequantizeLinear", "QLinearConv", "QLinearMatMul",
    "MatMulInteger", "ConvInteger", "DynamicQuantizeLinear",
)

BANNED_OPS = PORTABILITY_BANNED_OPS + QUANTIZATION_BANNED_OPS

SIMPLIFY = False
SIMPLIFY_TOL = 1e-4

MAX_CONCAT_INPUTS = 7

_CKPT: dict[str, str] = {}


def _state_digest(model) -> str:
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def _load_ckpts(spec) -> None:
    for item in (spec if isinstance(spec, (list, tuple)) else ([spec] if spec else [])):
        item = str(item)
        if "=" in item:
            k, v = item.split("=", 1)
            _CKPT[k] = os.path.expanduser(v)
            continue
        d = os.path.expanduser(item)
        if not os.path.isdir(d):
            raise SystemExit(f"--weights {d} is neither a directory nor key=path")
        for k in _factory.ARCH:
            for ext in (".pt", ".pth", ".ckpt"):
                p = os.path.join(d, k + ext)
                if os.path.exists(p):
                    _CKPT[k] = p
                    break
    canonical = THIS_DIR / "canonical_ckpts"
    for k in _factory.ARCH:
        p = canonical / f"{k}.pt"
        if k not in _CKPT and p.exists():
            _CKPT[k] = str(p)
            print(f"[weights] {k}: defaulting to canonical {p}")
    if _CKPT:
        print(f"[weights] {len(_CKPT)} checkpoint(s): " + ", ".join(sorted(_CKPT)))
    else:
        print("[weights] WARNING none matched — exporting RANDOM models")


def _contract_dtype(dtype: torch.dtype) -> str:
    return {torch.float16: "fp16", torch.float32: "fp32",
            torch.int8: "int8"}.get(dtype, str(dtype).replace("torch.", ""))


def _check_declared_dtypes(key: str, sample, outputs, layout: str,
                           use_img_feat: bool) -> None:
    spec = _contract.variant(layout, use_img_feat)[key]
    problems = []
    for decl, tensor in zip(spec.inputs, sample):
        want = _contract._expected_dtype(decl.dtype, IO_DTYPE)
        got = _contract_dtype(tensor.dtype)
        if want != got:
            problems.append(f"input {decl.name}: expected {want}, actual {got}")
    for decl, tensor in zip(spec.outputs, outputs):
        want = _contract._expected_dtype(decl.dtype, IO_DTYPE)
        got = _contract_dtype(tensor.dtype)
        if want != got:
            problems.append(f"output {decl.name}: expected {want}, actual {got}")
    if problems:
        raise _contract.ContractViolation(
            f"[{key}] io_dtype={IO_DTYPE} boundary violated: " + "; ".join(problems))


def _lower_wide_concat(path: Path, name: str, max_inputs: int = MAX_CONCAT_INPUTS) -> int:
    import onnx
    from onnx import helper

    model = onnx.load(str(path))
    graph = model.graph
    rewritten = 0
    new_nodes = []
    uid = 0
    for node in graph.node:
        if node.op_type != "Concat" or len(node.input) <= max_inputs:
            new_nodes.append(node)
            continue
        axis = next(a.i for a in node.attribute if a.name == "axis")
        level = list(node.input)
        original = len(level)
        while len(level) > max_inputs:
            nxt = []
            for i in range(0, len(level), max_inputs):
                chunk = level[i:i + max_inputs]
                if len(chunk) == 1:
                    nxt.append(chunk[0])
                    continue
                uid += 1
                out = f"{node.name or 'concat'}__fanin{uid}"
                new_nodes.append(helper.make_node(
                    "Concat", chunk, [out], name=out, axis=axis))
                nxt.append(out)
            level = nxt
        final = helper.make_node("Concat", level, list(node.output),
                                 name=node.name or None, axis=axis)
        new_nodes.append(final)
        rewritten += 1
        print(f"[{name}] Concat {node.name!r}: {original} inputs -> tree of "
              f"<= {max_inputs} (WebGPU storage-buffer limit)")
    if not rewritten:
        return 0
    del graph.node[:]
    graph.node.extend(new_nodes)
    onnx.save(model, str(path))
    return rewritten


def _simplify_onnx(path: Path, name: str) -> dict | None:
    if not SIMPLIFY:
        return None
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxsim import simplify as _sim

    original = onnx.load(str(path))
    before = sum(1 for _ in original.graph.node)
    simplified, check_ok = _sim(original)
    after = sum(1 for _ in simplified.graph.node)
    if not check_ok:
        raise _contract.ContractViolation(
            f"[{name}] onnx-simplifier's own validation FAILED; refusing to ship the "
            f"simplified graph. Re-run without --simplify.")

    del simplified.graph.value_info[:]
    simplified = onnx.shape_inference.infer_shapes(simplified, strict_mode=True)

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s_before = ort.InferenceSession(original.SerializeToString(), so,
                                    providers=["CPUExecutionProvider"])
    s_after = ort.InferenceSession(simplified.SerializeToString(), so,
                                   providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    feed = {i.name: rng.standard_normal(i.shape).astype(np.float32)
            for i in s_before.get_inputs()}
    names = [o.name for o in s_before.get_outputs()]
    max_abs = {n: float(np.abs(a - b).max()) for n, a, b in
               zip(names, s_before.run(None, feed), s_after.run(None, feed))}
    worst_name, worst = max(max_abs.items(), key=lambda kv: kv[1])
    if worst > SIMPLIFY_TOL:
        raise _contract.ContractViolation(
            f"[{name}] --simplify changed the numbers: {worst_name} max-abs {worst:.3e} "
            f"> {SIMPLIFY_TOL:g}. The un-simplified graph on disk is untouched.")

    onnx.save(simplified, str(path))
    onnx.checker.check_model(str(path), full_check=True)
    print(f"[{name}] onnxsim: {before} -> {after} nodes ({after - before:+d}), "
          f"worst max-abs {worst:.3e} ({worst_name}) <= {SIMPLIFY_TOL:g}")
    return {"onnxsim": True, "onnxsim_nodes_before": before,
            "onnxsim_nodes_after": after, "onnxsim_tol": SIMPLIFY_TOL,
            "onnxsim_max_abs_vs_unsimplified": max_abs}


def _scan_ops(path: Path, name: str) -> Counter:
    import onnx
    model = onnx.load(str(path))
    ops: Counter = Counter()

    def walk(graph):
        for node in graph.node:
            ops[node.op_type] += 1
            for attr in node.attribute:
                if attr.HasField("g"):
                    walk(attr.g)
                for sub in attr.graphs:
                    walk(sub)

    walk(model.graph)
    wide = [(n.name, len(n.input)) for n in model.graph.node
            if n.op_type == "Concat" and len(n.input) > MAX_CONCAT_INPUTS]
    if wide:
        raise _contract.ContractViolation(
            f"[{name}] Concat fan-in exceeds the WebGPU storage-buffer budget after "
            f"lowering: {wide} (limit {MAX_CONCAT_INPUTS}). The WebGPU EP returns "
            "garbage for these, silently.")
    portability = sorted(op for op in PORTABILITY_BANNED_OPS if ops.get(op))
    quantized = sorted(op for op in QUANTIZATION_BANNED_OPS if ops.get(op))
    if portability:
        raise _contract.ContractViolation(
            f"[{name}] WebNN-banned op(s) present in the exported graph: "
            + ", ".join(f"{op} x{ops[op]}" for op in portability)
            + ". WebNN has no GridSample; a graph containing one cannot be delegated "
              "and strands the model on the WASM fallback. Fix the model, not this check.")
    if quantized:
        raise _contract.ContractViolation(
            f"[{name}] QUANTIZATION op(s) present in the exported graph: "
            + ", ".join(f"{op} x{ops[op]}" for op in quantized)
            + ". Staxpose ships fp16 and fp32 only: INT8 collapses the SimCC heads, "
              "whose keypoint IS an expectation over a 384-bin softmax, so quantized "
              "logits quantize the decoded coordinate. Fix the export, not this check.")
    return ops


def _convert(model: torch.nn.Module, sample, out: Path, name: str,
             web_out: Path | None = None, opset: int = OPSET):
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n[{name}] {n_params:.2f}M params, opset={opset}, io_dtype={IO_DTYPE}")

    weights_fp32_std_digest = _factory.weights_fp32_std_digest(model)

    model = model.eval()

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

    with torch.no_grad():
        out_tensors = model(*sample)
        out_tensors = tuple(out_tensors) if isinstance(out_tensors, (tuple, list)) \
            else (out_tensors,)
        shapes = [tuple(t.shape) for t in out_tensors]
        print(f"[{name}] output shapes: {shapes}")

    key = _contract.ARTIFACT_TO_KEY[name]
    layout, imf = ("std", True) if key.endswith("transformer") else ("ane", True)
    spec = _contract.variant(layout, imf)[key]
    spec_names = spec.output_names()
    if len(shapes) != len(spec_names):
        raise _contract.ContractViolation(
            f"[{name}] model returns {len(shapes)} outputs, contract {key} declares "
            f"{len(spec_names)}: {list(spec_names)}")

    source_shapes = dict(zip(spec_names, shapes))
    _contract.assert_shapes(key, source_shapes, layout=layout, use_img_feat=imf)
    _check_declared_dtypes(key, sample, out_tensors, layout, imf)

    out.mkdir(parents=True, exist_ok=True)
    out_path = out / f"{name}.onnx"

    print(f"[{name}] torch.onnx.export -> opset {opset}...")
    torch.onnx.export(
        model,
        tuple(sample),
        str(out_path),
        input_names=list(spec.input_names()),
        output_names=list(spec_names),
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )

    import onnx
    onnx.checker.check_model(str(out_path), full_check=True)
    simplify_meta = _simplify_onnx(out_path, name)
    n_lowered = _lower_wide_concat(out_path, name)
    if n_lowered:
        onnx.checker.check_model(str(out_path), full_check=True)
    ops = _scan_ops(out_path, name)
    print(f"[{name}] {sum(ops.values())} nodes, {len(ops)} distinct ops")
    print(f"[{name}] ops: " + ", ".join(f"{k}x{v}" for k, v in ops.most_common()))
    print(f"[{name}] GridSample + INT8 bans: OK (0 occurrences)")

    size_mb = out_path.stat().st_size / 1e6

    _contract.assert_shapes(key, source_shapes, artifact_path=str(out_path),
                            layout=layout, use_img_feat=imf, io_dtype=IO_DTYPE)
    sidecar = _contract.write_sidecar(
        key, str(out_path), layout=layout, use_img_feat=imf, io_dtype=IO_DTYPE,
        backend="onnx", opset=opset, params_m=round(n_params, 3),
        onnx_ops=dict(sorted(ops.items())),
        onnx_node_count=sum(ops.values()),
        webnn_banned_ops_checked=list(PORTABILITY_BANNED_OPS),
        quantization_banned_ops_checked=list(QUANTIZATION_BANNED_OPS),
        weights_fp32_std_digest=weights_fp32_std_digest,
        **(simplify_meta or {}),
        **({"weights_sha256": hashlib.sha256(Path(_CKPT[key]).read_bytes()).hexdigest()}
           if key in _CKPT else
           {"weights": "factory-default (seed-0 heads; CNN backbones load ImageNet-"
                       "pretrained weights via factory.build default)",
            "weights_state_digest": _state_digest(model)}))
    print(f"[{name}] -> {out_path} ({size_mb:.1f} MB)")
    print(f"[{name}] contract {_contract.CONTRACT_VERSION} "
          f"hash={_contract.contract_hash()} -> {sidecar}")

    if web_out is not None:
        web_out.mkdir(parents=True, exist_ok=True)
        for src in (out_path, Path(sidecar)):
            shutil.copy2(src, web_out / src.name)
        print(f"[{name}] copied to {web_out}")


def _ulp_fp16_local(x: float) -> float:
    import numpy as np
    x = min(abs(float(x)), 60000.0)
    return float(np.spacing(np.float16(x)))


def _fp16_convert_graph(src: Path, dst: Path, name: str) -> None:
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    model = onnx.load(str(src))
    model16 = convert_float_to_float16(model, keep_io_types=True)
    from onnxruntime.transformers.onnx_model import OnnxModel
    wrapper = OnnxModel(model16)
    wrapper.topological_sort()
    onnx.save(wrapper.model, str(dst))
    onnx.checker.check_model(str(dst), full_check=True)
    ops = _scan_ops(dst, name)
    print(f"[{name}] fp16 graph: {sum(ops.values())} nodes, {len(ops)} distinct "
          f"ops (Cast x{ops.get('Cast', 0)} added at the kept-fp32 boundary)")
    print(f"[{name}] GridSample + INT8 bans + Concat budget re-checked on fp16 "
          "graph: OK")


WEB_FP16_BASELINE = THIS_DIR / "web_fp16_parity_baseline.json"


def _load_web_fp16_baseline() -> dict:
    import json
    if not WEB_FP16_BASELINE.exists():
        return {"headroom": 1.0, "entries": {}}
    payload = json.loads(WEB_FP16_BASELINE.read_text())
    headroom = float(payload["headroom"])
    entries = payload["entries"]
    if headroom < 1.0 or not isinstance(entries, dict):
        raise SystemExit(f"malformed baseline {WEB_FP16_BASELINE}")
    for k, v in entries.items():
        if v.get("metric") not in ("abs", "nrmse") or not (float(v["measured"]) > 0):
            raise SystemExit(f"malformed baseline entry {k!r}")
        dg = v.get("weights_fp32_std_digest")
        if not (isinstance(dg, str) and len(dg) == 64):
            raise SystemExit(f"baseline entry {k!r} lacks a 64-hex "
                             "weights_fp32_std_digest binding")
    return {"headroom": headroom, "entries": entries}


def _fp16_verify_vs_reference(name: str, ref_key: str, layout: str,
                              fp16_path: Path,
                              weights_fp32_std_digest: str) -> dict:
    import numpy as np
    import onnxruntime as ort

    ref_dir = THIS_DIR / "reference" / f"{ref_key}__{layout}"
    meta_p = ref_dir / "meta.json"
    import json
    meta = json.loads(meta_p.read_text())
    if meta["weights_fp32_std_digest"] != weights_fp32_std_digest:
        raise _contract.ContractViolation(
            f"[{name}] weights_fp32_std_digest {weights_fp32_std_digest} != "
            f"reference {meta['weights_fp32_std_digest']} — the fp16 variant was "
            "NOT built from the reference state_dict; refusing to grade")
    baseline = _load_web_fp16_baseline()
    sess = ort.InferenceSession(str(fp16_path),
                                providers=["CPUExecutionProvider"])
    inputs = np.load(ref_dir / "inputs.npz")
    refs = np.load(ref_dir / "outputs_pytorch.npz")
    feed = {n: inputs[n].astype(np.float32) for n in meta["input_order"]}
    got = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feed)))

    rel_outputs = set(meta["relative_outputs"])
    rel_tol = float(meta["relative_tol"])
    flat = float(meta["tolerances"].get("onnx", FP16_FLAT_TOL))
    results, failures = {}, 0

    def _known(out_name: str, metric: str, value: float) -> bool:
        e = baseline["entries"].get(f"{ref_key}/{out_name}")
        if not e or e["metric"] != metric:
            return False
        if e["weights_fp32_std_digest"] != weights_fp32_std_digest:
            return False
        return value <= float(e["measured"]) * baseline["headroom"]

    print(f"[{name}] fp16 vs fp32 PyTorch reference (CPU EP, per-node fp16 "
          f"rounding) — scheme: nrmse<= {rel_tol} for {sorted(rel_outputs)}; else "
          f"abs<= max({flat}, {FP16_K_ULP}*ulp_fp16(max|ref|)) + wide-range guard; "
          f"KNOWN pins from {WEB_FP16_BASELINE.name} "
          f"(x{len(baseline['entries'])}, headroom {baseline['headroom']})")
    for out_name in meta["output_order"]:
        ref = refs[out_name].astype(np.float64)
        cur = got[out_name].astype(np.float64)
        amax = float(np.abs(ref - cur).max())
        rms = float(np.sqrt(np.mean(ref ** 2)))
        nrmse = amax / max(rms, 1e-6)
        if out_name in rel_outputs:
            ok = nrmse <= rel_tol
            verdict = "PASS" if ok else ("KNOWN" if _known(out_name, "nrmse",
                                                           nrmse) else "FAIL")
            detail = f"nrmse={nrmse:.3e} (tol {rel_tol:.0e})  abs={amax:.3e}"
            results[out_name] = {"metric": "nrmse", "nrmse": nrmse, "abs": amax,
                                 "tol": rel_tol, "verdict": verdict}
        else:
            floor = FP16_K_ULP * _ulp_fp16_local(float(np.abs(ref).max()))
            eff = max(flat, floor)
            ok = amax <= eff
            note = f"  [fp16 floor {FP16_K_ULP}ulp={floor:.3e}]" if floor > flat else ""
            if ok and floor > 2.0 * flat:
                ok = nrmse <= rel_tol
                note += f"  [wide-range guard nrmse={nrmse:.3e} vs {rel_tol:.0e}]"
            verdict = "PASS" if ok else ("KNOWN" if _known(out_name, "abs",
                                                           amax) else "FAIL")
            detail = f"abs={amax:.3e} (tol {eff:.3e}){note}"
            results[out_name] = {"metric": "abs", "abs": amax, "nrmse": nrmse,
                                 "tol": eff, "verdict": verdict}
        failures += 0 if verdict in ("PASS", "KNOWN") else 1
        print(f"    [{verdict}] {out_name:16s} {detail}")
    if failures:
        raise _contract.ContractViolation(
            f"[{name}] fp16 variant FAILED verification: {failures} tensor(s) out "
            "of fp16 tolerance vs the fp32 PyTorch reference")
    return results


def _fp32_sidecar_digest_gate(name: str, out: Path, sidecar_name: str,
                              digest: str) -> None:
    import json
    p = out / sidecar_name
    if not p.exists():
        raise _contract.ContractViolation(
            f"[{name}] shipped fp32 sidecar {p} missing — export the fp32 lane "
            "first; the fp16 variant is derived FROM that same checkpoint")
    side = json.loads(p.read_text())
    got = (side.get("extra") or {}).get("weights_fp32_std_digest")
    if got != digest:
        raise _contract.ContractViolation(
            f"[{name}] fp32 sidecar weights_fp32_std_digest {got} != freshly "
            f"computed {digest} — one-checkpoint origin cannot be proven")


def _export_web_fp16_mobile(exporter_key: str, out: Path,
                            web_out: Path | None, opset: int = OPSET) -> None:
    build = {
        "pose": ("pose", "staxpose_pose"),
        "transformer": ("body_transformer", "staxpose_transformer"),
        "hand_pose": ("hand", "staxpose_hand_pose"),
    }
    key, name = build[exporter_key]
    torch.manual_seed(0)
    model = _factory.build(key, "std", checkpoint=_CKPT.get(key))
    if exporter_key == "transformer":
        sample = tuple((torch.full(tuple(t.shape), 1.0 / 30.0) if t.name == "hist_dt"
                        else torch.randn(*t.shape)) for t in
                       _contract.variant("std", True)["body_transformer"].inputs)
    else:
        sample = tuple((torch.randn if t.name == "image" else torch.rand)(*t.shape)
                       for t in _contract.variant("ane", True)[key].inputs)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n[{name}] web-fp16 variant: {n_params:.2f}M params, opset={opset}")
    digest = _factory.weights_fp32_std_digest(model)
    model = model.eval()
    backbone = getattr(model, "backbone", None)
    if backbone is not None and hasattr(backbone, "net"):
        import timm.utils as _tu
        n_fusable = sum(1 for _, mm in backbone.net.named_modules()
                        if hasattr(mm, "fuse") or hasattr(mm, "reparameterize"))
        if n_fusable:
            backbone.net = _tu.reparameterize_model(backbone.net)
            left = sum(1 for _, mm in backbone.net.named_modules()
                       if hasattr(mm, "fuse") or hasattr(mm, "reparameterize"))
            assert left == 0, f"{name}: RepViT fusion incomplete"
            print(f"[{name}] RepViT FUSED ({n_fusable} blocks -> 0 remaining)")
    if exporter_key == "transformer":
        from staxpose_transformer import bake_and_assert_tail_standardization
        bake_and_assert_tail_standardization(
            model, sample,
            [t.name for t in
             _contract.variant("std", True)["body_transformer"].inputs],
            name=f"{name}.web_fp16")
    with torch.no_grad():
        out_tensors = model(*sample)
        out_tensors = tuple(out_tensors) if isinstance(out_tensors, (tuple, list)) \
            else (out_tensors,)
    layout, imf = ("std", True) if key.endswith("transformer") else ("ane", True)
    spec = _contract.variant(layout, imf)[key]
    source_shapes = dict(zip(spec.output_names(),
                             [tuple(t.shape) for t in out_tensors]))
    _contract.assert_shapes(key, source_shapes, layout=layout, use_img_feat=imf)
    _check_declared_dtypes(key, sample, out_tensors, layout, imf)

    out.mkdir(parents=True, exist_ok=True)
    tmp32 = out / f"{name}.tmp_fp32.onnx"
    fp16_path = out / f"{name}.web_fp16.onnx"
    torch.onnx.export(model, tuple(sample), str(tmp32),
                      input_names=list(spec.input_names()),
                      output_names=list(spec.output_names()),
                      opset_version=opset, do_constant_folding=True, dynamo=False)
    import onnx
    onnx.checker.check_model(str(tmp32), full_check=True)
    if _lower_wide_concat(tmp32, name):
        onnx.checker.check_model(str(tmp32), full_check=True)
    _scan_ops(tmp32, name)
    _fp16_convert_graph(tmp32, fp16_path, name)
    tmp32.unlink()

    _fp32_sidecar_digest_gate(name, out.parent, f"{name}.onnx.contract.json", digest)
    ref_key = _contract.ARTIFACT_TO_KEY[name]
    _fp16_verify_vs_reference(name, ref_key, layout, fp16_path, digest)
    _contract.assert_shapes(key, source_shapes, artifact_path=str(fp16_path),
                            layout=layout, use_img_feat=imf, io_dtype=IO_DTYPE)
    sidecar = _contract.write_sidecar(
        key, str(fp16_path), layout=layout, use_img_feat=imf, io_dtype=IO_DTYPE,
        backend="onnx", opset=opset, params_m=round(n_params, 3),
        fp16_variant=True,
        fp16_internals="convert_float_to_float16(keep_io_types=True) via "
                       "onnxruntime.transformers.float16 — weights/compute fp16, "
                       "declared fp32 IO boundary preserved",
        fp16_digest_note="weights_fp32_std_digest computed pre-fusion/pre-half on "
                         "the canonical fp32 state_dict (Core ML lane scheme)",
        weights_fp32_std_digest=digest,
        **({"weights_sha256":
                hashlib.sha256(Path(_CKPT[key]).read_bytes()).hexdigest()}
           if key in _CKPT else {}))
    size_mb = fp16_path.stat().st_size / 1e6
    print(f"[{name}] -> {fp16_path} ({size_mb:.1f} MB) sidecar {sidecar}")
    if web_out is not None:
        web_out.mkdir(parents=True, exist_ok=True)
        for src in (fp16_path, Path(sidecar)):
            shutil.copy2(src, web_out / src.name)
        print(f"[{name}] copied to {web_out}")


def _rewrite_max_min_jsep(path: Path, name: str) -> int:
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(path))
    g = model.graph
    targets = [n for n in g.node if n.op_type in ("Max", "Min")]
    if not targets:
        return 0
    bad = [(n.name, len(n.input)) for n in targets if len(n.input) != 2]
    if bad:
        raise _contract.ContractViolation(
            f"[{name}] web-opt Max/Min rewrite only handles 2-input nodes; "
            f"found {bad}. Extend the rewrite deliberately, do not skip.")
    half_name = "__web_opt_half"
    g.initializer.append(
        numpy_helper.from_array(np.array(0.5, dtype=np.float32), half_name))
    new_nodes, n_rw = [], 0
    for n in g.node:
        if n.op_type not in ("Max", "Min"):
            new_nodes.append(n)
            continue
        a, b = n.input
        base = (n.name or f"maxmin{n_rw}").replace("/", "_")
        s, d, ad, pm = (f"{base}__sum", f"{base}__diff",
                        f"{base}__absdiff", f"{base}__pm")
        new_nodes.append(helper.make_node("Add", [a, b], [s], name=f"{base}__Add"))
        new_nodes.append(helper.make_node("Sub", [a, b], [d], name=f"{base}__Sub"))
        new_nodes.append(helper.make_node("Abs", [d], [ad], name=f"{base}__Abs"))
        op2 = "Add" if n.op_type == "Max" else "Sub"
        new_nodes.append(helper.make_node(op2, [s, ad], [pm], name=f"{base}__{op2}2"))
        new_nodes.append(helper.make_node("Mul", [pm, half_name], list(n.output),
                                          name=f"{base}__Half"))
        n_rw += 1
    del g.node[:]
    g.node.extend(new_nodes)
    onnx.save(model, str(path))
    onnx.checker.check_model(str(path), full_check=True)
    left = sum(1 for n in onnx.load(str(path)).graph.node
               if n.op_type in ("Max", "Min"))
    assert left == 0, f"{name}: {left} Max/Min nodes remain after rewrite"
    print(f"[{name}] web-opt: {n_rw} Max/Min -> Add/Sub/Abs/Mul (JSEP has no "
          "Max/Min kernel; this removes the CPU-EP island that vetoed capture)")
    return n_rw


def _fuse_web_opt(path: Path, name: str) -> None:
    import onnx
    from onnxruntime.transformers import optimizer as _ort_opt

    before = sum(1 for _ in onnx.load(str(path)).graph.node)
    opt = _ort_opt.optimize_model(str(path), model_type="bert",
                                  num_heads=0, hidden_size=0, opt_level=0)
    opt.save_model_to_file(str(path))
    model = onnx.load(str(path))
    onnx.checker.check_model(str(path), full_check=True)
    contrib = sorted({n.op_type for n in model.graph.node
                      if n.domain == "com.microsoft"})
    unsupported = [op for op in contrib if op not in JSEP_SUPPORTED_CONTRIB]
    if unsupported:
        raise _contract.ContractViolation(
            f"[{name}] fusion produced contrib op(s) with no ort-web WebGPU "
            f"kernel: {unsupported} (allowlist {sorted(JSEP_SUPPORTED_CONTRIB)})."
            " These fall to the CPU EP in the browser — slower AND capture-"
            "blocking. Extend the allowlist only with a measured browser run.")
    after = sum(1 for _ in model.graph.node)
    ops = _scan_ops(path, name)
    print(f"[{name}] web-opt fusion: {before} -> {after} nodes "
          f"(contrib: {', '.join(contrib) or 'none'}); bans re-checked OK; "
          f"ops: " + ", ".join(f"{k}x{v}" for k, v in ops.most_common(8)) + ", ...")


def _web_opt_verify_vs_reference(name: str, ref_key: str, layout: str,
                                 opt_path: Path, digest: str) -> None:
    import json
    import numpy as np
    import onnxruntime as ort

    ref_dir = THIS_DIR / "reference" / f"{ref_key}__{layout}"
    meta = json.loads((ref_dir / "meta.json").read_text())
    if meta["weights_fp32_std_digest"] != digest:
        raise _contract.ContractViolation(
            f"[{name}] weights_fp32_std_digest {digest} != reference "
            f"{meta['weights_fp32_std_digest']} — the web-opt variant was NOT "
            "built from the reference state_dict; refusing to grade")
    sess = ort.InferenceSession(str(opt_path),
                                providers=["CPUExecutionProvider"])
    inputs = np.load(ref_dir / "inputs.npz")
    refs = np.load(ref_dir / "outputs_pytorch.npz")
    feed = {n: inputs[n].astype(np.float32) for n in meta["input_order"]}
    got = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feed)))
    rel_outputs = set(meta["relative_outputs"])
    rel_tol = float(meta["relative_tol"])
    flat = float(meta["tolerances"]["onnx"])
    failures = 0
    print(f"[{name}] web-opt vs fp32 PyTorch reference (CPU EP) — scheme: "
          f"nrmse<={rel_tol} for {sorted(rel_outputs)}; else abs<={flat}")
    for out_name in meta["output_order"]:
        ref = refs[out_name].astype(np.float64)
        cur = got[out_name].astype(np.float64)
        amax = float(np.abs(ref - cur).max())
        nrmse = amax / max(float(np.sqrt(np.mean(ref ** 2))), 1e-6)
        if out_name in rel_outputs:
            ok = nrmse <= rel_tol
            detail = f"nrmse={nrmse:.3e} (tol {rel_tol:.0e})  abs={amax:.3e}"
        else:
            ok = amax <= flat
            detail = f"abs={amax:.3e} (tol {flat:.0e})"
        failures += 0 if ok else 1
        print(f"    [{'PASS' if ok else 'FAIL'}] {out_name:16s} {detail}")
    if failures:
        raise _contract.ContractViolation(
            f"[{name}] web-opt variant FAILED verification: {failures} tensor(s) "
            "out of tolerance vs the fp32 PyTorch reference")


def _export_web_opt_transformer(out: Path, web_out: Path | None,
                                opset: int = OPSET) -> None:
    key, name = "body_transformer", "staxpose_transformer"
    torch.manual_seed(0)
    model = _factory.build(key, "std", checkpoint=_CKPT.get(key))
    digest = _factory.weights_fp32_std_digest(model)
    model = model.eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n[{name}] web-opt variant: {n_params:.2f}M params, opset={opset}")
    spec = _contract.variant("std", True)[key]
    sample = tuple(torch.randn(*t.shape) for t in spec.inputs)
    from staxpose_transformer import bake_and_assert_tail_standardization
    bake_and_assert_tail_standardization(model, sample,
                                         list(spec.input_names()),
                                         name=f"{name}.web_opt")
    with torch.no_grad():
        out_tensors = tuple(model(*sample))
    source_shapes = dict(zip(spec.output_names(),
                             [tuple(t.shape) for t in out_tensors]))
    _contract.assert_shapes(key, source_shapes, layout="std", use_img_feat=True)
    _check_declared_dtypes(key, sample, out_tensors, "std", True)

    out.mkdir(parents=True, exist_ok=True)
    opt_path = out / f"{name}.web_opt.onnx"
    torch.onnx.export(model, sample, str(opt_path),
                      input_names=list(spec.input_names()),
                      output_names=list(spec.output_names()),
                      opset_version=opset, do_constant_folding=True, dynamo=False)
    import onnx
    onnx.checker.check_model(str(opt_path), full_check=True)
    if _lower_wide_concat(opt_path, name):
        onnx.checker.check_model(str(opt_path), full_check=True)
    _scan_ops(opt_path, name)
    _rewrite_max_min_jsep(opt_path, name)
    _fuse_web_opt(opt_path, name)

    _fp32_sidecar_digest_gate(name, out.parent, f"{name}.onnx.contract.json",
                              digest)
    _web_opt_verify_vs_reference(name, key, "std", opt_path, digest)
    _contract.assert_shapes(key, source_shapes, artifact_path=str(opt_path),
                            layout="std", use_img_feat=True, io_dtype=IO_DTYPE)
    sidecar = _contract.write_sidecar(
        key, str(opt_path), layout="std", use_img_feat=True, io_dtype=IO_DTYPE,
        backend="onnx", opset=opset, params_m=round(n_params, 3),
        web_opt_variant=True,
        web_opt_transforms="max_min_arith_rewrite(0.5*((a+b)±|a-b|), JSEP has "
                           "no Max/Min kernel) + ort transformers optimizer "
                           "bert/opt_level=0 (FastGelu fusion, Identity/"
                           "Constant/Cast cleanup); fp32 graph, same declared "
                           "fp32 IO boundary",
        weights_fp32_std_digest=digest,
        **({"weights_sha256":
                hashlib.sha256(Path(_CKPT[key]).read_bytes()).hexdigest()}
           if key in _CKPT else {}))
    print(f"[{name}] -> {opt_path} ({opt_path.stat().st_size / 1e6:.1f} MB) "
          f"sidecar {sidecar}")
    if web_out is not None:
        web_out.mkdir(parents=True, exist_ok=True)
        for src in (opt_path, Path(sidecar)):
            shutil.copy2(src, web_out / src.name)
        print(f"[{name}] copied to {web_out}")


def export_pose(out: Path, **kw):
    model = _factory.build("pose", "std", checkpoint=_CKPT.get("pose"))
    sample = tuple(
        (torch.randn if t.name == "image" else torch.rand)(*t.shape)
        for t in _contract.variant("ane", True)["pose"].inputs
    )
    _convert(model, sample, out, "staxpose_pose", **kw)


def export_transformer(out: Path, **kw):
    model = _factory.build("body_transformer", "std",
                           checkpoint=_CKPT.get("body_transformer"))
    import t_export as _t
    _t.assert_t_invariant_state(model, "std")
    _t.assert_mixer_has_no_size(model, "std")
    sample = tuple(
        torch.randn(*t.shape)
        for t in _contract.variant("std", True)["body_transformer"].inputs
    )
    from staxpose_transformer import bake_and_assert_tail_standardization
    bake_and_assert_tail_standardization(
        model, sample,
        [t.name for t in _contract.variant("std", True)["body_transformer"].inputs],
        name="staxpose_transformer")
    _convert(model, sample, out, "staxpose_transformer", **kw)


def export_transformer_probe(out: Path, T: int, opset: int = OPSET) -> None:
    import onnx
    import t_export as _t

    ckpt = _CKPT.get("body_transformer")
    model = _t.build_body_at_T("std", T, ckpt)
    weights_fp32_std_digest = _factory.weights_fp32_std_digest(model)
    _t.assert_t_invariant_state(model, "std")
    _t.assert_mixer_has_no_size(model, "std")
    model = model.eval()
    name = f"staxpose_transformer_T{T}"
    spec = _t.probe_spec(T, "std")
    sample = _t.probe_sample(spec)
    from staxpose_transformer import bake_and_assert_tail_standardization
    bake_and_assert_tail_standardization(model, sample,
                                         list(spec.input_names()), name=name)
    with torch.no_grad():
        out_tensors = tuple(model(*sample))
    got = {n: tuple(o.shape) for n, o in zip(spec.output_names(), out_tensors)}
    want = {t.name: tuple(t.shape) for t in spec.outputs}
    if got != want:
        raise _contract.ContractViolation(
            f"[{name}] probe output shapes {got} != per-T contract declaration {want}")

    probe_dir = out / "t_probes"
    probe_dir.mkdir(parents=True, exist_ok=True)
    out_path = probe_dir / f"{name}.onnx"
    print(f"\n[{name}] per-T probe export (T={T}, f={_contract.sct_f(T)}, "
          f"cutoff {_contract.sct_cutoff_hz(T):.3f} Hz) -> opset {opset}")
    torch.onnx.export(
        model, tuple(sample), str(out_path),
        input_names=list(spec.input_names()),
        output_names=list(spec.output_names()),
        opset_version=opset, do_constant_folding=True, dynamo=False)
    onnx.checker.check_model(str(out_path), full_check=True)
    if _lower_wide_concat(out_path, name):
        onnx.checker.check_model(str(out_path), full_check=True)
    ops = _scan_ops(out_path, name)

    import numpy as np
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    feed = {n: s_.numpy().astype(np.float32)
            for n, s_ in zip(spec.input_names(), sample)}
    onnx_out = sess.run(None, feed)
    parity = {}
    worst_abs = worst_rel = 0.0
    for n, ref, gotten in zip(spec.output_names(), out_tensors, onnx_out):
        r = ref.numpy().astype(np.float64)
        amax = float(np.abs(r - np.asarray(gotten, dtype=np.float64)).max())
        if n == "fk_joints":
            rms = float(np.sqrt(np.mean(r ** 2)))
            nrmse = amax / max(rms, 1e-6)
            ok = nrmse <= 2e-2
            parity[n] = {"metric": "nrmse", "value": nrmse, "tol": 2e-2, "abs": amax}
            worst_rel = max(worst_rel, nrmse)
        else:
            ok = amax <= 6e-3
            parity[n] = {"metric": "abs", "value": amax, "tol": 6e-3}
            worst_abs = max(worst_abs, amax)
        if not ok:
            raise _contract.ContractViolation(
                f"[{name}] probe ONNX<->PyTorch parity FAILED on {n}: {parity[n]}")
    print(f"[{name}] probe parity (ORT CPU EP): worst abs {worst_abs:.3e} "
          f"(tol 6e-3), fk_joints nrmse {worst_rel:.3e} (tol 2e-2)")
    manifest = _t.write_probe_manifest(
        spec, out_path, T=T, layout="std", backend="onnx",
        weights_fp32_std_digest=weights_fp32_std_digest, checkpoint=ckpt,
        opset=opset, onnx_ops=dict(sorted(ops.items())),
        onnx_node_count=sum(ops.values()),
        parity_vs_pytorch=parity)
    print(f"[{name}] -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) "
          f"manifest {manifest}")


def export_hand_pose(out: Path, **kw):
    model = _factory.build("hand", "std", checkpoint=_CKPT.get("hand"))
    sample = tuple(
        (torch.randn if t.name == "image" else torch.rand)(*t.shape)
        for t in _contract.variant("ane", True)["hand"].inputs
    )
    _convert(model, sample, out, "staxpose_hand_pose", **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="*", default=None,
                    help="a directory of factory checkpoints, or key=path pairs. "
                         "Without it a RANDOM model is exported and every parity "
                         "number is meaningless.")
    ap.add_argument("--out", type=Path, default=Path.home() / "onnx_models")
    ap.add_argument("--web-out", type=str, default="",
                    help="optional second output directory for the browser builds")
    ap.add_argument("--opset", type=int, default=OPSET, choices=(17, 18))
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--simplify", action="store_true",
                    help="Run onnx-simplifier on the fp32 mobile ONNX artifacts "
                         "(constant folding + MatMul/Add->Gemm), gated on a "
                         f"max-abs <= {SIMPLIFY_TOL:g} CPU-EP comparison against the "
                         "un-simplified graph and recorded in the sidecar. ONNX lane "
                         "only — the Core ML and ExecuTorch exporters never read a "
                         ".onnx file, so no device numeric can move. Default OFF.")
    ap.add_argument("--web-fp16", action="store_true",
                    help="Export ONLY the fp16-internal web variants "
                         "(<name>.web_fp16.onnx into <out>/web_fp16/) from the "
                         "SAME canonical fp32 state_dicts, with "
                         "the pre-half weights_fp32_std_digest stamped and an "
                         "fp16-tolerance verification vs the fp32 PyTorch "
                         "reference. The fp32 artifacts and their sidecars are "
                         "NOT touched. --only filters as usual.")
    ap.add_argument("--body-T", type=str, default=None,
                    help="M1 probe lane: comma list of T values from "
                         f"Shapes.T_EXPORTS {_contract.Shapes().T_EXPORTS} at which "
                         "to ALSO export the body transformer from the same "
                         "checkpoint (static per-T graphs into <out>/t_probes/ with "
                         ".t_probe.json manifests; T=Shapes().T probes are legal "
                         "too). The default shipping flow is unchanged.")
    ap.add_argument("--web-opt", action="store_true",
                    help="Export ONLY the web-opt fp32 browser variants of the "
                         "two dispatch-bound transformers "
                         "(staxpose_transformer.web_opt.onnx into <out>/web_opt/). "
                         "Same canonical fp32 state_dict, same "
                         "pre-fusion weights_fp32_std_digest, graph-side "
                         "Max/Min rewrite + FastGelu fusion so the ort-web "
                         "WebGPU EP can graph-capture. The fp32 artifacts and "
                         "their sidecars are NOT touched.")
    args = ap.parse_args()
    if args.web_fp16 and args.web_opt:
        raise SystemExit("--web-fp16 and --web-opt are separate variant lanes; "
                         "run them one at a time")
    if args.body_T and (args.web_fp16 or args.web_opt):
        raise SystemExit("--body-T is the fp32 probe lane; it does not combine with "
                         "the web variant lanes (run it separately)")

    if args.simplify:
        global SIMPLIFY
        SIMPLIFY = True
        print(f"[simplify] onnx-simplifier ENABLED (gate: max-abs <= {SIMPLIFY_TOL:g} "
              f"vs the un-simplified graph on the ONNX CPU EP)")

    _load_ckpts(args.weights)
    args.out.mkdir(parents=True, exist_ok=True)
    web_out = Path(args.web_out) if args.web_out.strip() else None

    if args.web_opt:
        opt_out = args.out / "web_opt"
        jobs = [("transformer", lambda: _export_web_opt_transformer(
            opt_out, web_out, opset=args.opset))]
        if args.only:
            names = {n.strip() for n in args.only.split(",")}
            jobs = [(k, fn) for k, fn in jobs if k in names]
        print(f"contract {_contract.CONTRACT_VERSION} "
              f"hash={_contract.contract_hash()}")
        print(f"web-opt out dir: {opt_out.resolve()}  web dir: "
              f"{web_out.resolve() if web_out else '(skipped)'}")
        failures = []
        for k, fn in jobs:
            try:
                fn()
            except Exception as e:
                print(f"\n[{k}] web-opt FAILED: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()
                failures.append(k)
        if failures:
            print(f"\n{len(failures)} web-opt export(s) FAILED: {failures}")
            raise SystemExit(1)
        print(f"\nAll {len(jobs)} web-opt variant(s) exported, stamped, and "
              "verified vs the fp32 PyTorch reference.")
        return

    if args.web_fp16:
        fp16_out = args.out / "web_fp16"
        mobile_keys = ["pose", "transformer", "hand_pose"]
        if args.only:
            names = {n.strip() for n in args.only.split(",")}
            mobile_keys = [k for k in mobile_keys if k in names]
        print(f"contract {_contract.CONTRACT_VERSION} "
              f"hash={_contract.contract_hash()}")
        print(f"web-fp16 out dir: {fp16_out.resolve()}  web dir: "
              f"{web_out.resolve() if web_out else '(skipped)'}")
        failures = []
        for k in mobile_keys:
            try:
                _export_web_fp16_mobile(k, fp16_out, web_out, opset=args.opset)
            except Exception as e:
                print(f"\n[{k}] web-fp16 FAILED: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()
                failures.append(k)
        if failures:
            print(f"\n{len(failures)} web-fp16 export(s) FAILED: {failures}")
            raise SystemExit(1)
        print(f"\nAll {len(mobile_keys)} web-fp16 variants "
              "exported, stamped, and verified vs the fp32 PyTorch reference.")
        return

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

    print(f"contract {_contract.CONTRACT_VERSION} hash={_contract.contract_hash()}")
    print(f"Out dir: {args.out.resolve()}")
    print(f"Web dir: {web_out.resolve() if web_out else '(skipped)'}")
    print(f"Models: {list(exporters.keys())}")

    failures = []
    for name, fn in exporters.items():
        try:
            torch.manual_seed(0)
            fn(args.out, web_out=web_out, opset=args.opset)
        except Exception as e:
            print(f"\n[{name}] FAILED: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            failures.append(name)
    if args.body_T:
        for t_str in args.body_T.split(","):
            t_val = int(t_str.strip())
            try:
                torch.manual_seed(0)
                export_transformer_probe(args.out, t_val, opset=args.opset)
            except Exception as e:
                print(f"\n[transformer_T{t_val}] FAILED: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()
                failures.append(f"transformer_T{t_val}")

    if failures:
        print(f"\n{len(failures)} export(s) FAILED: {failures}")
        raise SystemExit(1)
    print(f"\nAll {len(exporters)} ONNX artifacts exported and stamped."
          + (f" Probes: {args.body_T} -> {args.out / 't_probes'}"
             if args.body_T else ""))


if __name__ == "__main__":
    main()
