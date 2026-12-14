from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from parity_provenance import write_provenance

THIS_DIR = Path(__file__).parent
REF_DIR = THIS_DIR / "reference"
MODELS_DIR = Path.home() / "coreml_models"

ARTIFACT = {
    "pose": "StaxposePose.mlpackage",
    "hand": "StaxposeHandPose.mlpackage",
    "body_transformer": "StaxposeTransformer.mlpackage",
}
EXPECTED_MODELS = len(ARTIFACT)


def check_artifact_binding(key: str, meta: dict, sidecar: dict,
                           stamped_contract: str) -> list[str]:
    problems: list[str] = []
    if stamped_contract and stamped_contract != meta["contract_hash"]:
        problems.append(f"artifact contract {stamped_contract} != reference "
                        f"{meta['contract_hash']} — re-export before comparing")
    art_w = (sidecar.get("extra") or {}).get("weights_fp32_std_digest")
    ref_w = meta.get("weights_fp32_std_digest")
    if not art_w:
        problems.append("artifact sidecar carries no extra.weights_fp32_std_digest — "
                        "re-export with the digest-stamping exporter; weights are "
                        "unverifiable")
    if not ref_w:
        problems.append(f"reference meta.json carries no weights_fp32_std_digest — "
                        "re-run export/make_reference_dumps.py")
    if art_w and ref_w and art_w != ref_w:
        problems.append(f"artifact weights {art_w} != reference {ref_w} — the "
                        ".mlpackage was NOT exported from the state_dict the "
                        "reference was dumped from")
    return problems


def main() -> int:
    import coremltools as ct

    done = 0
    failures = 0
    for d in sorted(p for p in REF_DIR.iterdir() if p.is_dir()):
        meta = json.loads((d / "meta.json").read_text())
        if meta["layout"] != "ane":
            continue
        key = meta["model_key"]
        if key not in ARTIFACT:
            print(f"[SKIP] {key}: no Core ML artifact is declared for this key")
            continue
        pkg = MODELS_DIR / ARTIFACT[key]
        if not pkg.exists():
            print(f"[FAIL] {key}: {pkg} not found — a missing artifact is not a skip")
            failures += 1
            continue
        sidecar_path = MODELS_DIR / f"{ARTIFACT[key]}.contract.json"
        if not sidecar_path.exists():
            print(f"[FAIL] {key}: no sidecar {sidecar_path.name} — unverifiable "
                  "artifact; not dumping")
            failures += 1
            continue
        sidecar = json.loads(sidecar_path.read_text())

        model = ct.models.MLModel(str(pkg))
        stamped = model.user_defined_metadata.get("staxpose.contract_hash", "")
        problems = check_artifact_binding(key, meta, sidecar, stamped)
        if problems:
            for prob in problems:
                print(f"[FAIL] {key}: {prob}")
            failures += len(problems)
            continue

        ins = np.load(d / "inputs_fp16.npz")
        feed = {n: ins[n].astype(np.float16) for n in meta["input_order"]}
        pred = model.predict(feed)
        out = {}
        missing_outputs = 0
        for name in meta["output_order"]:
            if name not in pred:
                print(f"[FAIL] {key}: artifact did not return {name}")
                missing_outputs += 1
                continue
            out[name] = np.asarray(pred[name], dtype=np.float32)
        if missing_outputs:
            failures += missing_outputs
            continue
        np.savez(d / "outputs_coreml.npz", **out)
        write_provenance(
            d, "coreml", meta=meta, tool="run_coreml_parity.py", args=sys.argv[1:],
            weights_fp32_std_digest=meta["weights_fp32_std_digest"],
            artifact_digest=sidecar.get("artifact_digest"),
            artifact_pre_stamp_digest=(sidecar.get("extra") or {}).get(
                "pre_stamp_artifact_digest"),
            note="predicted on this Mac from the shipped .mlpackage; sidecar weight "
                 "digest verified == reference meta before prediction")
        print(f"[OK] {key}: wrote {len(out)} tensors + provenance -> "
              f"{d/'outputs_coreml.npz'}")
        done += 1

    print(f"\n{done}/{EXPECTED_MODELS} model(s) dumped, {failures} failure(s). "
          "Now run: python3 export/compare_dumps.py")
    if failures or done != EXPECTED_MODELS:
        print(f"FAIL: all {EXPECTED_MODELS} models must dump cleanly — a partial "
              "Core ML parity run is not a pass")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
