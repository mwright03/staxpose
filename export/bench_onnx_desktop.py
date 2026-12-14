from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
REF_DIR = THIS_DIR / "reference"
DEFAULT_MODELS_DIR = Path.home() / "onnx_models"

from run_onnx_parity import preload_cuda_deps, _providers_from_profile
from make_reference_dumps import RELATIVE_OUTPUTS
MODELS = {
    "pose":               ("staxpose_pose.onnx",             "pose__ane",              "contract"),
    "hand":               ("staxpose_hand_pose.onnx",        "hand__ane",              "contract"),
    "body_transformer":   ("staxpose_transformer.onnx",      "body_transformer__std",  "contract"),
}

CONFIGS: dict[str, tuple[dict, dict]] = {
    "base":            ({}, {}),
    "tf32_on":         ({}, {"use_tf32": "1"}),
    "conv_heuristic":  ({}, {"cudnn_conv_algo_search": "HEURISTIC"}),
    "opt_basic":       ({"graph_optimization_level": "basic"}, {}),
    "opt_extended":    ({"graph_optimization_level": "extended"}, {}),
    "arena_req":       ({}, {"arena_extend_strategy": "kSameAsRequested"}),
    "cuda_graph":      ({}, {"enable_cuda_graph": "1"}),
    "cuda_graph_heur": ({}, {"enable_cuda_graph": "1",
                             "cudnn_conv_algo_search": "HEURISTIC"}),
}

_OPT_LEVELS = {}


def _session_options(ort, cfg_so: dict, profiling: bool, key: str):
    so = ort.SessionOptions()
    so.enable_profiling = profiling
    if profiling:
        so.profile_file_prefix = str(THIS_DIR / f".ortprof_bench_{key}")
    level = cfg_so.get("graph_optimization_level", "all")
    so.graph_optimization_level = {
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }[level]
    return so


def _provider_list(provider: str, cfg_po: dict) -> list:
    opts = {"use_tf32": "0"}
    opts.update(cfg_po)
    return [(provider, opts)]


def check_provenance(key: str, model_path: Path, d: Path, suffix: str) -> dict:
    meta = json.loads((d / "meta.json").read_text())
    sidecar = json.loads((model_path.parent /
                          f"{model_path.name}.{suffix}.json").read_text())
    if sidecar["contract_hash"] != meta["contract_hash"]:
        raise SystemExit(f"[{key}] artifact contract {sidecar['contract_hash']} != "
                         f"reference {meta['contract_hash']} — re-export")
    if sidecar["signature_hash"] != meta["signature_hash"]:
        raise SystemExit(f"[{key}] artifact signature {sidecar['signature_hash']} != "
                         f"reference {meta['signature_hash']} — different variant")
    art_w = (sidecar.get("extra") or {}).get("weights_fp32_std_digest")
    ref_w = meta.get("weights_fp32_std_digest")
    if not art_w or not ref_w:
        raise SystemExit(f"[{key}] missing weights_fp32_std_digest "
                         f"(artifact: {bool(art_w)}, reference: {bool(ref_w)})")
    if art_w != ref_w:
        raise SystemExit(f"[{key}] artifact weights {art_w} != reference {ref_w} — "
                         f"NOT the state_dict the reference was dumped from")
    return {"meta": meta, "sidecar": sidecar, "weights_fp32_std_digest": art_w}


def grade(key: str, names, outs_cpu, ref_npz, meta: dict, tol_key: str) -> dict:
    tol = float(meta["tolerances"][tol_key])
    rel_tol = float(meta.get("relative_tol", 0.02))
    max_abs, nrmse_map, failures = {}, {}, []
    for n, o in zip(names, outs_cpu):
        r64 = ref_npz[n].astype(np.float64)
        o64 = np.asarray(o, dtype=np.float64).reshape(r64.shape)
        max_abs[n] = float(np.abs(r64 - o64).max())
        if not np.isfinite(o64).all():
            failures.append(f"{n}: {int((~np.isfinite(o64)).sum())} non-finite "
                            f"value(s) — NaN/Inf is an automatic fail")
            continue
        if n in RELATIVE_OUTPUTS:
            denom = float(np.sqrt(np.mean(r64 ** 2))) or 1.0
            nrmse_map[n] = float(np.sqrt(np.mean((r64 - o64) ** 2))) / denom
            if nrmse_map[n] > rel_tol:
                failures.append(f"{n}: nrmse {nrmse_map[n]:.3e} > {rel_tol:g}")
        elif max_abs[n] > tol:
            failures.append(f"{n}: max-abs {max_abs[n]:.3e} > {tol:g}")
    return {"tol_key": tol_key, "tol": tol, "relative_tol": rel_tol,
            "max_abs": max_abs, "nrmse": nrmse_map,
            "pass": not failures, "failures": failures}


def audit_placement(ort, key: str, model_source, cfg_so: dict, cfg_po: dict,
                    provider: str, feed: dict) -> dict:
    po = {k: v for k, v in cfg_po.items() if k != "enable_cuda_graph"}
    so = _session_options(ort, cfg_so, profiling=True, key=key)
    sess = ort.InferenceSession(model_source, so,
                                providers=_provider_list(provider, po))
    if provider not in sess.get_providers():
        raise RuntimeError(f"{provider} not registered (got {sess.get_providers()})")
    sess.run(None, feed)
    prof = Path(sess.end_profiling())
    eps = _providers_from_profile(prof)
    prof.unlink(missing_ok=True)
    del sess
    return dict(eps)


def bench_config(ort, key: str, model_source, meta: dict, ins, cfg_name: str,
                 cfg_so: dict, cfg_po: dict, provider: str, warmup: int,
                 runs: int, device_id: int = 0):
    so = _session_options(ort, cfg_so, profiling=False, key=key)
    sess = ort.InferenceSession(model_source, so,
                                providers=_provider_list(provider, cfg_po))
    if provider not in sess.get_providers():
        raise RuntimeError(f"{provider} not registered (got {sess.get_providers()})")

    names = [o.name for o in sess.get_outputs()]
    if names != list(meta["output_order"]):
        raise RuntimeError(f"graph outputs {names} != contract order "
                           f"{meta['output_order']}")

    io = sess.io_binding()
    dev = "cuda"
    in_vals = {}
    for n in meta["input_order"]:
        v = ort.OrtValue.ortvalue_from_numpy(
            np.ascontiguousarray(ins[n].astype(np.float32)), dev, device_id)
        in_vals[n] = v
        io.bind_ortvalue_input(n, v)
    out_vals = []
    for n in names:
        v = ort.OrtValue.ortvalue_from_shape_and_type(
            list(meta["output_shapes"][n]), np.float32, dev, device_id)
        out_vals.append(v)
        io.bind_ortvalue_output(n, v)

    for _ in range(warmup):
        sess.run_with_iobinding(io)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run_with_iobinding(io)
        ts.append((time.perf_counter() - t0) * 1e3)

    outs_cpu = [v.numpy() for v in out_vals]
    a = np.array(ts)
    stats = {"warmup": warmup, "runs": runs,
             "mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)),
             "p95_ms": float(np.percentile(a, 95)),
             "min_ms": float(a.min()), "max_ms": float(a.max())}
    return stats, names, outs_cpu, sess


FP16_OP_BLOCK_EXTRA = ["ReduceMean", "ReduceSum", "GlobalAveragePool"]


def to_fp16_bytes(model_path: Path) -> tuple[bytes, str, str]:
    import collections

    import onnx
    from onnxruntime.transformers import float16
    src = model_path.read_bytes()
    m = onnx.load_model_from_string(src)
    m16 = float16.convert_float_to_float16(
        m, keep_io_types=True,
        op_block_list=float16.DEFAULT_OP_BLOCK_LIST + FP16_OP_BLOCK_EXTRA)
    seen: collections.Counter = collections.Counter()
    for n in m16.graph.node:
        if n.name:
            seen[n.name] += 1
            if seen[n.name] > 1:
                n.name = f"{n.name}__dedup{seen[n.name]}"
    b16 = m16.SerializeToString()
    return b16, hashlib.sha256(src).hexdigest(), hashlib.sha256(b16).hexdigest()


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, default=DEFAULT_MODELS_DIR)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--provider", default="CUDAExecutionProvider")
    ap.add_argument("--only", default=None, help="comma-sep model keys")
    ap.add_argument("--configs", default=None, help="comma-sep config names")
    ap.add_argument("--fp16", action="store_true",
                    help="add the fp16 lane (base + cuda_graph configs)")
    ap.add_argument("--trt", action="store_true",
                    help="TensorRT EP probe (bounded; use with --only)")
    ap.add_argument("--out", type=Path, default=REF_DIR / "onnx_desktop_bench.json")
    args = ap.parse_args(argv)

    preload_cuda_deps()
    import onnxruntime as ort
    print(f"onnxruntime {ort.__version__}  available: {ort.get_available_providers()}")
    if args.provider not in ort.get_available_providers():
        raise SystemExit(f"{args.provider} missing from this build")

    cfg_names = (args.configs.split(",") if args.configs else list(CONFIGS))
    for c in cfg_names:
        if c not in CONFIGS:
            raise SystemExit(f"unknown config {c!r}; known: {list(CONFIGS)}")

    all_results = []
    keys = [k for k in MODELS if not args.only or k in args.only.split(",")]
    for key in keys:
        artifact, ref_name, suffix = MODELS[key]
        model_path = args.models / artifact
        d = REF_DIR / ref_name
        if not model_path.exists() or not d.is_dir():
            raise SystemExit(f"[{key}] missing {model_path} or {d}")
        prov = check_provenance(key, model_path, d, suffix)
        meta = prov["meta"]
        ins = np.load(d / "inputs.npz")
        feed = {n: ins[n].astype(np.float32) for n in meta["input_order"]}
        ref_npz = np.load(d / "outputs_pytorch.npz")
        w_digest = prov["weights_fp32_std_digest"]

        lanes: list[tuple[str, str, object, str, dict]] = []
        for c in cfg_names:
            lanes.append(("fp32", c, str(model_path), "onnx", {}))
        if args.fp16:
            b16, src_sha, fp16_sha = to_fp16_bytes(model_path)
            chain = {"fp16_source_file_sha256": src_sha,
                     "fp16_graph_sha256": fp16_sha,
                     "fp16_conversion": "onnxruntime.transformers.float16."
                                        "convert_float_to_float16(keep_io_types=True, "
                                        "op_block_list=DEFAULT+"
                                        f"{FP16_OP_BLOCK_EXTRA})"}
            for c in ("base", "cuda_graph"):
                if c in CONFIGS:
                    lanes.append(("fp16", c, b16, "coreml", chain))

        for lane, cfg_name, source, tol_key, extra in lanes:
            cfg_so, cfg_po = CONFIGS[cfg_name]
            label = f"{key} {lane}/{cfg_name}"
            rec = {"key": key, "lane": lane, "config": cfg_name,
                   "provider": args.provider,
                   "session_options": cfg_so, "provider_options": cfg_po,
                   "weights_fp32_std_digest": w_digest, **extra}
            try:
                eps = audit_placement(ort, key, source, cfg_so, cfg_po,
                                      args.provider, feed)
                cpu_nodes = eps.get("CPUExecutionProvider", 0)
                tgt_nodes = eps.get(args.provider, 0)
                rec["nodes_on_ep"], rec["nodes_on_cpu"] = tgt_nodes, cpu_nodes
                if tgt_nodes == 0 or cpu_nodes:
                    rec["status"] = "DISQUALIFIED"
                    rec["reason"] = f"EP placement: {eps}"
                    print(f"[{label}] DISQUALIFIED — {rec['reason']}")
                    all_results.append(rec)
                    continue
                stats, names, outs_cpu, sess = bench_config(
                    ort, key, source, meta, ins, cfg_name, cfg_so, cfg_po,
                    args.provider, args.warmup, args.runs)
                del sess
                g = grade(key, names, outs_cpu, ref_npz, meta, tol_key)
                rec.update(stats)
                rec["parity"] = g
                rec["status"] = "OK" if g["pass"] else "DISQUALIFIED"
                if not g["pass"]:
                    rec["reason"] = "; ".join(g["failures"])
                worst = max(g["max_abs"].values())
                print(f"[{label}] {rec['status']:12s} mean {stats['mean_ms']:7.3f} ms  "
                      f"p50 {stats['p50_ms']:7.3f}  p95 {stats['p95_ms']:7.3f}  "
                      f"worst max-abs {worst:.3e}"
                      + (f"  FAIL: {rec['reason']}" if not g["pass"] else ""))
            except Exception as e:
                rec["status"] = "ERROR"
                rec["reason"] = f"{type(e).__name__}: {e}"
                print(f"[{label}] ERROR — {rec['reason']}")
            all_results.append(rec)

        if args.trt:
            rec = {"key": key, "lane": "fp32", "config": "trt",
                   "provider": "TensorrtExecutionProvider",
                   "weights_fp32_std_digest": w_digest}
            try:
                t0 = time.perf_counter()
                so = ort.SessionOptions()
                trt_po = {"trt_fp16_enable": False,
                          "trt_engine_cache_enable": True,
                          "trt_engine_cache_path": str(THIS_DIR / ".trt_cache"),
                          "trt_timing_cache_enable": True,
                          "trt_timing_cache_path": str(THIS_DIR / ".trt_cache")}
                sess = ort.InferenceSession(
                    str(model_path), so,
                    providers=[("TensorrtExecutionProvider", trt_po),
                               (args.provider, {"use_tf32": "0"})])
                if "TensorrtExecutionProvider" not in sess.get_providers():
                    raise RuntimeError(
                        f"TensorRT EP did not register (got {sess.get_providers()}) "
                        f"— onnxruntime silently fell back to a default-option CUDA "
                        f"session; not a TRT number")
                rec["build_s"] = time.perf_counter() - t0
                names = [o.name for o in sess.get_outputs()]
                io = sess.io_binding()
                for n in meta["input_order"]:
                    io.bind_ortvalue_input(n, ort.OrtValue.ortvalue_from_numpy(
                        np.ascontiguousarray(feed[n]), "cuda", 0))
                out_vals = []
                for n in names:
                    v = ort.OrtValue.ortvalue_from_shape_and_type(
                        list(meta["output_shapes"][n]), np.float32, "cuda", 0)
                    out_vals.append(v)
                    io.bind_ortvalue_output(n, v)
                for _ in range(args.warmup):
                    sess.run_with_iobinding(io)
                ts = []
                for _ in range(args.runs):
                    t1 = time.perf_counter()
                    sess.run_with_iobinding(io)
                    ts.append((time.perf_counter() - t1) * 1e3)
                a = np.array(ts)
                g = grade(key, names, [v.numpy() for v in out_vals], ref_npz,
                          meta, "onnx")
                rec.update({"mean_ms": float(a.mean()),
                            "p50_ms": float(np.percentile(a, 50)),
                            "p95_ms": float(np.percentile(a, 95)),
                            "min_ms": float(a.min()), "max_ms": float(a.max()),
                            "runs": args.runs, "warmup": args.warmup,
                            "parity": g,
                            "status": "OK" if g["pass"] else "DISQUALIFIED"})
                if not g["pass"]:
                    rec["reason"] = "; ".join(g["failures"])
                print(f"[{key} trt] {rec['status']} build {rec['build_s']:.1f}s "
                      f"mean {rec['mean_ms']:.3f} ms p95 {rec['p95_ms']:.3f} "
                      f"worst max-abs {max(g['max_abs'].values()):.3e}")
                del sess
            except Exception as e:
                rec["status"] = "ERROR"
                rec["reason"] = f"{type(e).__name__}: {e}"
                print(f"[{key} trt] ERROR — {rec['reason']}")
            all_results.append(rec)

    print("\n" + "=" * 100)
    print(f"{'model':20s} {'lane':5s} {'config':16s} {'status':12s} "
          f"{'mean ms':>9s} {'p50 ms':>9s} {'p95 ms':>9s} {'worst max-abs':>14s}")
    for r in all_results:
        wa = max(r["parity"]["max_abs"].values()) if "parity" in r else float("nan")
        print(f"{r['key']:20s} {r['lane']:5s} {r['config']:16s} {r['status']:12s} "
              f"{r.get('mean_ms', float('nan')):9.3f} "
              f"{r.get('p50_ms', float('nan')):9.3f} "
              f"{r.get('p95_ms', float('nan')):9.3f} {wa:14.3e}")

    payload = {"tool": "bench_onnx_desktop.py", "argv": argv,
               "onnxruntime": ort.__version__,
               "note": "profiling OFF, io_binding GPU tensors, warmup excluded; "
                       "parity graded per config at meta tolerances "
                       "(fp32: tolerances.onnx; fp16: tolerances.coreml)",
               "results": all_results}
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
