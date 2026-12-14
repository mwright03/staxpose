from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REF_DIR = THIS_DIR / "reference"
DEFAULT_MODELS_DIR = Path.home() / "onnx_models"

ARTIFACT = {
    "pose": "staxpose_pose.onnx",
    "hand": "staxpose_hand_pose.onnx",
    "body_transformer": "staxpose_transformer.onnx",
}
LAYOUT = {
    "pose": "ane", "hand": "ane", "body_transformer": "std",
}


def preload_cuda_deps() -> None:
    import ctypes
    import glob
    import site
    roots = {p for p in site.getsitepackages() + [site.getusersitepackages()] if p}
    for root in sorted(roots):
        for pat in ("nvidia/*/lib/libcudnn.so.*", "nvidia/*/lib/libcublasLt.so.*",
                    "nvidia/*/lib/libcublas.so.*"):
            for lib in sorted(glob.glob(str(Path(root) / pat))):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def _providers_from_profile(profile_path: Path) -> Counter:
    events = json.loads(Path(profile_path).read_text())
    counts: Counter = Counter()
    for e in events:
        if e.get("cat") != "Node":
            continue
        if not e.get("name", "").endswith("_kernel_time"):
            continue
        provider = (e.get("args") or {}).get("provider")
        if provider:
            counts[provider] += 1
    return counts


def run_one(key: str, model_path: Path, d: Path, runs: int, provider: str,
            tf32: bool) -> dict:
    import onnxruntime as ort

    meta = json.loads((d / "meta.json").read_text())
    sidecar = json.loads((model_path.parent /
                          f"{model_path.name}.contract.json").read_text())
    if sidecar["contract_hash"] != meta["contract_hash"]:
        raise SystemExit(
            f"[{key}] artifact contract {sidecar['contract_hash']} != reference "
            f"{meta['contract_hash']} — re-export before comparing")
    if sidecar["signature_hash"] != meta["signature_hash"]:
        raise SystemExit(
            f"[{key}] artifact signature {sidecar['signature_hash']} != reference "
            f"{meta['signature_hash']} — the artifact is a different physical variant "
            f"than the reference dump ({d.name})")
    art_w = (sidecar.get("extra") or {}).get("weights_fp32_std_digest")
    ref_w = meta.get("weights_fp32_std_digest")
    if not art_w:
        raise SystemExit(
            f"[{key}] artifact sidecar carries no extra.weights_fp32_std_digest — "
            f"re-export with the digest-stamping exporter; weights are unverifiable")
    if not ref_w:
        raise SystemExit(
            f"[{key}] reference {d.name}/meta.json carries no weights_fp32_std_digest — "
            f"re-run export/make_reference_dumps.py")
    if art_w != ref_w:
        raise SystemExit(
            f"[{key}] artifact weights {art_w} != reference {ref_w} — the .onnx was NOT "
            f"exported from the state_dict the reference was dumped from; re-export "
            f"(python export/onnx_export_all.py) or regenerate the reference")

    so = ort.SessionOptions()
    so.enable_profiling = True
    so.profile_file_prefix = str(THIS_DIR / f".ortprof_{key}")
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts = {} if tf32 else {"use_tf32": "0"}
    sess = ort.InferenceSession(str(model_path), so,
                                providers=[(provider, opts)] if opts else [provider])
    registered = sess.get_providers()
    if provider not in registered:
        raise SystemExit(
            f"[{key}] {provider} was NOT registered (got {registered}) — onnxruntime "
            f"fell back. Install a build with this EP; do not report a CPU number.")

    ins = np.load(d / "inputs.npz")
    feed = {n: ins[n].astype(np.float32) for n in meta["input_order"]}

    outs = sess.run(None, feed)
    names = [o.name for o in sess.get_outputs()]
    if names != list(meta["output_order"]):
        raise SystemExit(
            f"[{key}] graph output names {names} != contract order "
            f"{meta['output_order']}")

    for _ in range(10):
        sess.run(None, feed)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, feed)
        ts.append((time.perf_counter() - t0) * 1e3)
    prof = Path(sess.end_profiling())
    eps = _providers_from_profile(prof)
    prof.unlink(missing_ok=True)

    cpu_nodes = eps.get("CPUExecutionProvider", 0)
    tgt_nodes = eps.get(provider, 0)
    if tgt_nodes == 0:
        raise SystemExit(
            f"[{key}] ZERO nodes executed on {provider} (profile: {dict(eps)}) — "
            "onnxruntime silently ran the whole graph on the CPU EP.")
    if cpu_nodes:
        raise SystemExit(
            f"[{key}] {cpu_nodes} node(s) fell back to CPUExecutionProvider "
            f"({tgt_nodes} on {provider}) — this is not a GPU-only run. "
            f"profile: {dict(eps)}")

    if tf32:
        print(f"  [{key}] TF32 run: outputs_onnx.npz NOT written (throughput lane; "
              "re-run with --tf32 0 to refresh the parity dump)")
    else:
        np.savez(d / "outputs_onnx.npz",
                 **{n: np.asarray(v, dtype=np.float32) for n, v in zip(names, outs)})
        from parity_provenance import write_provenance
        write_provenance(
            d, "onnx", meta=meta, tool="run_onnx_parity.py", args=sys.argv[1:],
            weights_fp32_std_digest=art_w,
            artifact_digest=sidecar.get("artifact_digest"),
            artifact_pre_stamp_digest=(sidecar.get("extra") or {}).get(
                "pre_stamp_artifact_digest"))

    ref = np.load(d / "outputs_pytorch.npz")
    worst = {n: float(np.abs(ref[n].astype(np.float64)
                             - np.asarray(o, dtype=np.float64).reshape(ref[n].shape)).max())
             for n, o in zip(names, outs)}
    a = np.array(ts)
    return {
        "key": key, "dir": d.name, "provider": provider,
        "nodes_on_ep": tgt_nodes, "nodes_on_cpu": cpu_nodes,
        "mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "min_ms": float(a.min()), "max_ms": float(a.max()),
        "max_abs": worst,
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, default=DEFAULT_MODELS_DIR)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--provider", default="CUDAExecutionProvider")
    ap.add_argument("--tf32", type=int, default=0, choices=(0, 1),
                    help="1 = allow TF32 tensor-core fp32 (faster, ~1e-2 drift); "
                         "0 = true fp32, the parity setting")
    ap.add_argument("--only", default=None)
    args = ap.parse_args(argv)

    preload_cuda_deps()
    import onnxruntime as ort
    print(f"onnxruntime {ort.__version__}  available: {ort.get_available_providers()}")
    print(f"TF32: {'ENABLED' if args.tf32 else 'DISABLED (true fp32)'}")
    if args.provider not in ort.get_available_providers():
        raise SystemExit(
            f"{args.provider} is not in this onnxruntime build. Install onnxruntime-gpu. "
            "CPU is not an acceptable substitute for the desktop verification.")

    results = []
    for key, artifact in ARTIFACT.items():
        if args.only and key not in args.only.split(","):
            continue
        d = REF_DIR / f"{key}__{LAYOUT[key]}"
        model_path = args.models / artifact
        if not model_path.exists():
            raise SystemExit(f"[{key}] missing artifact {model_path}")
        if not d.is_dir():
            raise SystemExit(f"[{key}] missing reference dir {d}")
        r = run_one(key, model_path, d, args.runs, args.provider, bool(args.tf32))
        results.append(r)
        print(f"\n[{key}] {d.name}  {r['provider']}  "
              f"nodes: {r['nodes_on_ep']} on EP / {r['nodes_on_cpu']} on CPU")
        print(f"  latency over {args.runs} runs: mean {r['mean_ms']:.3f} ms  "
              f"p50 {r['p50_ms']:.3f}  p95 {r['p95_ms']:.3f}  "
              f"min {r['min_ms']:.3f}  max {r['max_ms']:.3f}")
        for n, v in r["max_abs"].items():
            print(f"    max|onnx-pytorch| {n:16s} {v:.3e}")

    print("\n" + "=" * 72)
    print(f"{'model':20s} {'mean ms':>10s} {'p95 ms':>10s} {'worst max-abs':>15s}")
    for r in results:
        print(f"{r['key']:20s} {r['mean_ms']:10.3f} {r['p95_ms']:10.3f} "
              f"{max(r['max_abs'].values()):15.3e}")
    name = "onnx_desktop_latency%s.json" % ("_tf32" if args.tf32 else "")
    (THIS_DIR / "reference" / name).write_text(
        json.dumps({"tf32": bool(args.tf32), "runs": args.runs,
                    "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
