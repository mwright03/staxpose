from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import json
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
import staxpose_contract as contract

THIS_DIR = Path(__file__).parent
PTE_DIR = THIS_DIR.parent / "android_models"
ARTIFACTS = tuple(sorted(contract.ARTIFACT_TO_KEY))

_DTYPE = {"fp16": torch.float16, "fp32": torch.float32}

try:
    from executorch.runtime import Runtime
except ImportError:
    print("SKIP: ExecuTorch portable runtime not importable — this test verified "
          "NOTHING. Exiting 77 (skip), not 0, so CI cannot read it as a pass.")
    if __name__ == "__main__":
        sys.exit(77)
    import pytest
    pytest.skip("ExecuTorch portable runtime not importable", allow_module_level=True)


def sidecar(name: str) -> dict:
    p = PTE_DIR / f"{name}.pte.contract.json"
    if not p.exists():
        raise SystemExit(
            f"no contract sidecar beside {name}.pte — re-export with "
            "export/executorch_export_all.py; a positional .pte with no sidecar "
            "cannot be checked against anything")
    meta = json.loads(p.read_text())
    live = contract.contract_hash()
    if meta["contract_hash"] != live:
        raise SystemExit(
            f"[{name}] artifact contract {meta['contract_hash']} != live {live} — "
            "re-export before running this smoke test")
    return meta


def build_inputs(meta: dict) -> list[torch.Tensor]:
    spec = contract.variant(meta["layout"], meta["img_feat"],
                            meta["include_fk"])[meta["model_key"]]
    dtypes = meta.get("actual_input_dtypes", {})
    args = []
    for t in spec.inputs:
        gen = torch.rand if t.name.endswith("cnf") or t.name == "hist_bbox" else torch.randn
        args.append(gen(*t.shape).to(_DTYPE.get(dtypes.get(t.name), torch.float32)))
    return args


def check_static(name: str, key: str, meta: dict) -> None:
    contract.assert_shapes(key, artifact_path=str(PTE_DIR / f"{name}.pte"),
                           layout=meta["layout"], use_img_feat=meta["img_feat"],
                           include_fk=meta["include_fk"])


def run(name: str, meta: dict) -> tuple[list[torch.Tensor] | None, str]:
    program = Runtime.get().load_program(str(PTE_DIR / f"{name}.pte"))
    try:
        method = program.load_method("forward")
    except RuntimeError as exc:
        return None, (f"QNN backend not initialisable on this host ({exc}); the "
                      ".pte is fully delegated, so execution needs libQnnHtp and a "
                      "Hexagon target — run this on the device")
    return method.execute(build_inputs(meta)), ""


def main() -> int:
    print(f"Loading .pte files from: {PTE_DIR}")
    print(f"contract {contract.CONTRACT_VERSION}  hash={contract.contract_hash()}\n")

    failures: list[str] = []
    skipped: list[str] = []
    executed = 0
    for i, name in enumerate(ARTIFACTS, start=1):
        key = contract.ARTIFACT_TO_KEY[name]
        print(f"[{i}/{len(ARTIFACTS)}] {name}  ({key})")
        meta = sidecar(name)
        spec = contract.variant(meta["layout"], meta["img_feat"],
                                meta["include_fk"])[key]
        try:
            check_static(name, key, meta)
        except contract.ContractViolation as exc:
            failures.append(f"{name}: physical IO — {exc}")
            continue
        print(f"  static: {len(spec.inputs)} inputs / {len(spec.outputs)} outputs "
              f"match layout={meta['layout']} img_feat={meta['img_feat']} "
              f"include_fk={meta['include_fk']}")

        out, why = run(name, meta)
        if out is None:
            print(f"  SKIP execution: {why}")
            skipped.append(name)
            continue
        names = spec.output_names()
        if len(out) != len(names):
            failures.append(
                f"{name}: returned {len(out)} outputs, contract declares "
                f"{len(names)}: {list(names)}")
            continue
        shapes = {n: tuple(o.shape) for n, o in zip(names, out)}
        try:
            contract.assert_shapes(key, shapes, layout=meta["layout"],
                                   use_img_feat=meta["img_feat"],
                                   include_fk=meta["include_fk"])
        except contract.ContractViolation as exc:
            failures.append(f"{name}: {exc}")
            continue
        executed += 1
        print("  " + "  ".join(f"{n}={s}" for n, s in shapes.items()))

    print()
    if failures:
        for f in failures:
            print(f"FAIL {f}")
        print(f"\n{len(failures)} of {len(ARTIFACTS)} .pte file(s) FAILED.")
        return 1
    print(f"STATIC: all {len(ARTIFACTS)} .pte artifacts carry the physical signature "
          "their sidecar declares.")
    if executed:
        print(f"EXECUTION: {executed} of {len(ARTIFACTS)} ran end-to-end.")
    if skipped:
        print(f"EXECUTION SKIPPED for {skipped}: this host has no QNN runtime. "
              "Exiting 77 (skip), not 0, so CI cannot read it as a full pass.")
        return 77
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
