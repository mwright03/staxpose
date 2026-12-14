from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent / "models"))

import staxpose_contract as _contract
import staxpose_factory as _factory

PROBE_SCHEMA = "staxpose-t-probe/1"


def build_body_at_T(form: str, T: int, checkpoint: str | None,
                    key: str = "body_transformer"):
    s = _contract.Shapes()
    if T not in s.T_EXPORTS:
        raise _contract.ContractViolation(
            f"T={T} is not in the legal static export set {s.T_EXPORTS}")
    base = _factory.build(key, form, checkpoint=checkpoint)
    if T == base.T:
        return base
    model = _factory.build(key, form, T=T)
    model.load_state_dict(base.state_dict(), strict=True)
    return model


def assert_t_invariant_state(model, form: str, key: str = "body_transformer") -> None:
    s = _contract.Shapes()
    sig = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    for other_t in s.T_EXPORTS:
        if other_t == model.T:
            continue
        twin = _factory.build(key, form, T=other_t, pretrained=False)
        other = {k: tuple(v.shape) for k, v in twin.state_dict().items()}
        if other.keys() != sig.keys():
            raise _contract.ContractViolation(
                f"[{key}/{form}] state_dict key set moves between T={model.T} and "
                f"T={other_t} — the checkpoint is T-forked")
        moved = sorted(k for k in sig if sig[k] != other[k])
        if moved:
            raise _contract.ContractViolation(
                f"[{key}/{form}] (T,f)-shaped checkpointed state detected — shapes "
                f"move between T={model.T} and T={other_t}: {moved[:8]}")
    print(f"[{key}] T-shape gate: state_dict shape signature identical across "
          f"T_EXPORTS {tuple(s.T_EXPORTS)} (0 T/f-shaped tensors)")


def _temporal_mixers(model) -> list[tuple[str, torch.nn.Module]]:
    out = []
    for name, mod in model.named_modules():
        if type(mod).__name__ in ("SpectralTemporalMix", "SpectralTemporalMixStd"):
            out.append((name, mod))
    return out


def trace_op_multiset(module: torch.nn.Module, args: tuple) -> Counter:
    with torch.no_grad():
        traced = torch.jit.trace(module, args, strict=False, check_trace=False)
    ops: Counter = Counter()
    for node in traced.inlined_graph.nodes():
        ops[node.kind()] += 1
    return ops


def assert_mixer_has_no_size(model, form: str,
                             key: str = "body_transformer") -> None:
    mixers = _temporal_mixers(model)
    if not mixers:
        raise _contract.ContractViolation(
            f"[{key}/{form}] no SpectralTemporalMix modules found — the SCT "
            "temporal path is missing, nothing to gate")
    if form != "ane":
        return
    d, f = model.d, mixers[0][1].C.shape[0]
    x = torch.randn(1, d, model.T, _contract.TEMPORAL_TOKENS)
    offenders = []
    for name, mix in mixers:
        ops = trace_op_multiset(mix, (x,))
        if ops.get("aten::size") or ops.get("aten::Int"):
            offenders.append((name, ops.get("aten::size", 0), ops.get("aten::Int", 0)))
    if offenders:
        raise _contract.ContractViolation(
            f"[{key}/ane] aten::size/aten::Int inside the temporal mixer(s) "
            f"{offenders} — kill-list violation (coefficient-axis tail signature; "
            "also breaks Core ML conversion)")
    print(f"[{key}] mixer gate: {len(mixers)} SpectralTemporalMix traces, "
          f"0 aten::size / 0 aten::Int (f={f})")


def probe_spec(T: int, layout: str, use_img_feat: bool = True,
               include_fk: bool = True, key: str = "body_transformer"):
    s = _contract.Shapes()
    if T not in s.T_EXPORTS:
        raise _contract.ContractViolation(
            f"T={T} is not in the legal static export set {s.T_EXPORTS}")
    models = _contract.build_models(
        _contract.Shapes(T=T), layout=layout, use_img_feat=use_img_feat,
        include_fk=include_fk)
    return models[key]


def probe_sample(spec, seed: int = 0) -> tuple:
    torch.manual_seed(seed)
    unit = ("hist_cnf", "hist_bbox", "hist_state", "prior_cnf")
    out = []
    for t in spec.inputs:
        if t.name == "hist_dt":
            out.append(torch.full(tuple(t.shape), 1.0 / 30.0))
        else:
            out.append((torch.rand if t.name in unit else torch.randn)(*t.shape))
    return tuple(out)


def write_probe_manifest(spec, artifact_path: Path, *, T: int, layout: str,
                         backend: str, weights_fp32_std_digest: str,
                         checkpoint: str | None,
                         key: str = "body_transformer",
                         **extra) -> str:
    payload = {
        "schema": PROBE_SCHEMA,
        "probe": True,
        "note": ("M1 per-T probe artifact — NOT a shipping artifact; carries no "
                 ".contract.json licence by design (the shipping signature is "
                 f"T={_contract.Shapes().T})."),
        "model_key": key,
        "layout": layout,
        "backend": backend,
        "contract_version": _contract.CONTRACT_VERSION,
        "contract_hash": _contract.contract_hash(),
        "temporal": {
            "T": T,
            "f": _contract.sct_f(T),
            "frame_rate": "independent",
            "window_sec": _contract.Shapes().WINDOW_SEC,
            "tail_sec": _contract.Shapes().TAIL_SEC,
            "cutoff_hz_at_30fps": _contract.sct_cutoff_hz(T),
            "tail_f": _contract.Shapes().TAIL_F,
            "tail_n": _contract.Shapes().TAIL_N,
            "pe_semantics": "continuous_time",
        },
        "input_order": list(spec.input_names()),
        "output_order": list(spec.output_names()),
        "inputs": [t.as_dict() for t in spec.inputs],
        "outputs": [t.as_dict() for t in spec.outputs],
        "artifact": Path(artifact_path).name,
        "artifact_digest": _contract.artifact_digest(str(artifact_path)),
        "weights_fp32_std_digest": weights_fp32_std_digest,
        "weights_sha256": (hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
                           if checkpoint else None),
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "extra": dict(extra),
    }
    p = f"{artifact_path}.t_probe.json"
    Path(p).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return p
