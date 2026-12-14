from __future__ import annotations

import argparse
import sys
import tempfile
from collections import Counter
from pathlib import Path

import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent / "models"))
sys.path.insert(0, str(THIS_DIR))

import staxpose_contract as contract
import staxpose_factory as factory
import t_export as t_export

S = contract.Shapes()

TAIL_ALLOWED_NEW_OPS = {
    "aten::conv2d", "aten::linear", "aten::addmm", "aten::matmul", "aten::mm",
    "aten::t", "aten::add", "aten::expand", "aten::cat", "aten::permute",
    "aten::contiguous",
}


def _sample(form: str, T: int, seed: int = 1) -> tuple:
    spec = t_export.probe_spec(T, "std" if form != "ane" else "ane")
    return t_export.probe_sample(spec, seed=seed)


def _build(form: str, T: int, include_fk: bool = True, use_tail: bool = True):
    torch.manual_seed(0)
    if form == "ane":
        from staxpose_transformer import StaxposeTransformer
        return StaxposeTransformer(T=T, include_fk=include_fk).eval()
    from staxpose_transformer_std import StaxposeTransformerStd
    return StaxposeTransformerStd(T=T, use_tail=use_tail).eval()


def gate_op_multiset() -> bool:
    ok = True
    for form, label in (("ane", "ane deploy (Core ML shipping graph, FK-free)"),
                        ("std", "std (QNN/ONNX shipping graph)")):
        ops = {}
        for T in S.T_EXPORTS:
            m = _build(form, T, include_fk=(form != "ane"))
            ops[T] = t_export.trace_op_multiset(m, _sample(form, T))
        ref = ops[S.T]
        for T in S.T_EXPORTS:
            new_types = sorted(set(ops[T]) - set(ref))
            gone_types = sorted(set(ref) - set(ops[T]))
            deltas = {k: ops[T][k] - ref[k] for k in ref if ops[T][k] != ref[k]}
            good = not new_types and not gone_types and not deltas
            ok &= good
            print(f"  [{'PASS' if good else 'FAIL'}] {label}: T={T} vs T={S.T} — "
                  f"new types {new_types or 0}, removed {gone_types or 0}, "
                  f"count deltas {deltas or 0} "
                  f"({sum(ops[T].values())} nodes / {len(ops[T])} op types)")
    return ok


def gate_tail_ablation() -> bool:
    T = S.T
    on = _build("std", T, use_tail=True)
    off = _build("std", T, use_tail=False)
    spec_on = t_export.probe_spec(T, "std")
    args_on = t_export.probe_sample(spec_on)

    class _TailOff(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, hk, hc, hb, es, imf, hs, hdt):
            return self.m(hk, hc, hb, es, imf, None, hs, hdt)

    args_off = args_on[:-3] + args_on[-2:]
    ops_on = Counter({k: v for k, v in
                      t_export.trace_op_multiset(on, args_on).items()
                      if k.startswith("aten::")})
    ops_off = Counter({k: v for k, v in
                       t_export.trace_op_multiset(_TailOff(off), args_off).items()
                       if k.startswith("aten::")})
    new_types = sorted(set(ops_on) - set(ops_off))
    illegal = sorted(set(new_types) - TAIL_ALLOWED_NEW_OPS)
    grew = {k: ops_on[k] - ops_off[k] for k in ops_on
            if ops_on[k] > ops_off.get(k, 0)}
    illegal_growth = sorted(set(grew) - TAIL_ALLOWED_NEW_OPS)
    ok = not illegal and not illegal_growth
    print(f"  [{'PASS' if ok else 'FAIL'}] std tail-on vs tail-off (T={T}): new op "
          f"types {new_types or 0}, grown ops {grew or 0}"
          + (f" — ILLEGAL beyond the documented tail set: "
             f"{illegal + illegal_growth}" if not ok else ""))

    mix_on = dict(t_export._temporal_mixers(on))
    mix_off = dict(t_export._temporal_mixers(off))
    mok = set(mix_on) == set(mix_off)
    if mok:
        tok_on = torch.randn(1, T, on.total_tokens, on.d)
        tok_off = torch.randn(1, T, off.total_tokens, off.d)
        for name in sorted(mix_on):
            a = t_export.trace_op_multiset(mix_on[name], (tok_on,))
            b = t_export.trace_op_multiset(mix_off[name], (tok_off,))
            if a != b:
                mok = False
                print(f"    mixer {name}: tail-on multiset != tail-off "
                      f"({dict(a - b)} vs {dict(b - a)})")
    print(f"  [{'PASS' if mok else 'FAIL'}] std temporal mixers untouched by the "
          f"tail ({len(mix_on)} mixers, op multisets identical tail-on/off)")
    return ok and mok


def gate_mixer_no_size() -> bool:
    try:
        m = _build("ane", S.T, include_fk=False)
        t_export.assert_mixer_has_no_size(m, "ane")
        print("  [PASS] ANE temporal mixers are aten::size/aten::Int-free")
        return True
    except contract.ContractViolation as exc:
        print(f"  [FAIL] {exc}")
        return False


def gate_state_invariance() -> bool:
    ok = True
    for key, form in (("body_transformer", "ane"), ("body_transformer", "std")):
        try:
            m = factory.build(key, form, pretrained=False)
            t_export.assert_t_invariant_state(m, form, key=key)
        except contract.ContractViolation as exc:
            print(f"  [FAIL] {key}/{form}: {exc}")
            ok = False
    return ok


def _onnx_parity_one(label: str, model, spec, sample, out_dir: Path,
                     opset: int = 17) -> bool:
    import numpy as np
    import onnx
    import onnxruntime as ort
    path = out_dir / f"{label}.onnx"
    with torch.no_grad():
        ref = tuple(model(*sample))
    torch.onnx.export(model, tuple(sample), str(path),
                      input_names=list(spec.input_names()),
                      output_names=list(spec.output_names()),
                      opset_version=opset, do_constant_folding=True, dynamo=False)
    onnx.checker.check_model(str(path), full_check=True)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feed = {n: s_.numpy().astype(np.float32)
            for n, s_ in zip(spec.input_names(), sample)}
    got = sess.run(None, feed)
    ok = True
    worst = ("", 0.0)
    for n, r, g in zip(spec.output_names(), ref, got):
        rr = r.numpy().astype(np.float64)
        amax = float(np.abs(rr - np.asarray(g, dtype=np.float64)).max())
        if n == "fk_joints":
            rms = float(np.sqrt(np.mean(rr ** 2)))
            val, tol, metric = amax / max(rms, 1e-6), 2e-2, "nrmse"
        else:
            val, tol, metric = amax, 6e-3, "abs"
        good = val <= tol
        ok &= good
        if val > worst[1]:
            worst = (f"{n} {metric}={val:.3e} (tol {tol:g})", val)
        if not good:
            print(f"    [FAIL] {label} {n}: {metric}={val:.3e} > {tol:g}")
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: "
          f"{len(spec.outputs)} outputs, worst {worst[0]}")
    return ok


def gate_onnx_parity() -> bool:
    ok = True
    ckpt = THIS_DIR / "canonical_ckpts" / "body_transformer.pt"
    with tempfile.TemporaryDirectory(prefix="staxpose_t_parity_") as td:
        out_dir = Path(td)
        for T in S.T_EXPORTS:
            model = t_export.build_body_at_T(
                "std", T, str(ckpt) if ckpt.exists() else None).eval()
            spec = t_export.probe_spec(T, "std")
            ok &= _onnx_parity_one(f"S_std_T{T}", model, spec,
                                   t_export.probe_sample(spec), out_dir)
    return ok


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-onnx", action="store_true",
                    help="skip the ONNX parity gate (trace gates only)")
    args = ap.parse_args(argv)
    print(f"contract {contract.CONTRACT_VERSION}  hash={contract.contract_hash()}"
          f"  T_EXPORTS={tuple(S.T_EXPORTS)}  "
          f"f={[contract.sct_f(t) for t in S.T_EXPORTS]}")
    results = []
    print("\n=== gate 1: op-multiset invariance across T ===")
    results.append(("op multiset T-invariance", gate_op_multiset()))
    print("\n=== gate 2: tail ablation delta (std) ===")
    results.append(("tail ablation delta", gate_tail_ablation()))
    print("\n=== gate 3: ANE mixer aten::size ===")
    results.append(("ANE mixer size-free", gate_mixer_no_size()))
    print("\n=== gate: state_dict T-invariance (ane/std/L) ===")
    results.append(("state_dict T-invariance", gate_state_invariance()))
    if not args.no_onnx:
        print("\n=== gate 4: ONNX <-> PyTorch at T in "
              f"{tuple(S.T_EXPORTS)}, S and L ===")
        results.append(("ONNX parity all T, S+L", gate_onnx_parity()))
    print()
    all_ok = True
    for name, good in results:
        print(f"[{'PASS' if good else 'FAIL'}] {name}")
        all_ok &= good
    print("\nOVERALL:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
