from __future__ import annotations

import json
import sys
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
SEED = 20260811
REF_DIR = THIS_DIR / "reference"

CANONICAL_CKPTS = THIS_DIR / "canonical_ckpts"


def _canonical_ckpt(key: str) -> str | None:
    p = CANONICAL_CKPTS / f"{key}.pt"
    return str(p) if p.exists() else None

TOLERANCES = {"coreml": 4e-3, "executorch": 6e-3, "onnx": 6e-3}
RELATIVE_OUTPUTS = {"joint_feat", "summary", "fk_joints"}
RELATIVE_TOL = 2e-2


def build_inputs(key: str, layout: str, use_img_feat: bool) -> dict[str, np.ndarray]:
    spec = contract.variant(layout, use_img_feat)[key]
    rng = np.random.default_rng(SEED)
    out: dict[str, np.ndarray] = {}
    for t in spec.inputs:
        arr = rng.standard_normal(t.shape).astype(np.float32)
        if t.name in ("prior_cnf", "hist_cnf"):
            arr = np.abs(arr).clip(0, 1)
        if t.name == "hist_state":
            arr = np.abs(arr).clip(0, 1)
        if t.name == "hist_dt":
            arr = np.full(t.shape, 1.0 / 30.0, np.float32)
        if t.name == "image":
            arr = np.abs(arr).clip(0, 1)
        out[t.name] = arr
    return out


def main(argv: list[str]) -> int:
    layout = "ane"
    use_img_feat = True
    REF_DIR.mkdir(exist_ok=True)
    written = []
    for key in contract.MODELS:
        layouts = ("ane", "std") if key.endswith("transformer") else ("ane",)
        for lay in layouts:
            include_fk = not (key == "body_transformer" and lay == "ane")
            spec = contract.variant(lay, use_img_feat, include_fk=include_fk)[key]
            torch.manual_seed(0)
            model = factory.build(key, lay, checkpoint=_canonical_ckpt(key)).eval()
            if key == "body_transformer" and not include_fk and hasattr(model, "include_fk"):
                model.include_fk = False
            inputs = build_inputs(key, lay, use_img_feat)
            args = tuple(torch.from_numpy(inputs[t.name]) for t in spec.inputs)
            if key == "body_transformer":
                from staxpose_transformer import bake_and_assert_tail_standardization
                bake_and_assert_tail_standardization(
                    model, args, [t.name for t in spec.inputs],
                    name=f"reference[{key}__{lay}]")
            with torch.no_grad():
                outs = model(*args)
            if not isinstance(outs, (tuple, list)):
                outs = (outs,)
            names = spec.output_names()
            if len(names) != len(outs):
                raise SystemExit(
                    f"{key}/{lay}: model returned {len(outs)} tensors, contract declares "
                    f"{len(names)} — refusing to write a reference that cannot be compared")

            d = REF_DIR / f"{key}__{lay}"
            d.mkdir(exist_ok=True)
            np.savez(d / "inputs.npz", **inputs)
            np.savez(d / "inputs_fp16.npz",
                     **{k: v.astype(np.float16) for k, v in inputs.items()})
            np.savez(d / "outputs_pytorch.npz",
                     **{n: o.detach().float().numpy() for n, o in zip(names, outs)})
            import hashlib
            h = hashlib.sha256()
            for k in sorted(model.state_dict()):
                h.update(k.encode())
                h.update(model.state_dict()[k].detach().cpu().numpy().tobytes())
            weights_digest = h.hexdigest()[:16]
            ckpt = _canonical_ckpt(key)
            meta = {
                "weights_digest": weights_digest,
                "weights_ckpt": (str(Path(ckpt).relative_to(THIS_DIR.parent))
                                 if ckpt else None),
                "weights_fp32_std_digest": factory.weights_fp32_std_digest(model),
                "model_key": key,
                "layout": lay,
                "use_img_feat": use_img_feat,
                "seed": SEED,
                "contract_version": contract.CONTRACT_VERSION,
                "contract_hash": contract.contract_hash(),
                "signature_hash": contract.signature_hash(key, lay, use_img_feat,
                                                          include_fk=include_fk),
                "input_order": [t.name for t in spec.inputs],
                "output_order": list(names),
                "input_shapes": {t.name: list(t.shape) for t in spec.inputs},
                "output_shapes": {n: list(o.shape) for n, o in zip(names, outs)},
                "tolerances": TOLERANCES,
                "relative_outputs": sorted(RELATIVE_OUTPUTS),
                "relative_tol": RELATIVE_TOL,
                "note": ("PyTorch is the reference. Platforms load inputs*.npz, run their "
                         "own artifact, and write outputs_<platform>.npz here; "
                         "compare_dumps.py does the 3-way diff."),
            }
            (d / "meta.json").write_text(json.dumps(meta, indent=2))
            written.append(str(d))
            log_kv(log, "reference.written", model=key, layout=lay,
                   inputs=len(inputs), outputs=len(names))
    print(f"\nwrote {len(written)} reference sets under {REF_DIR}")
    for w in written:
        print("  ", w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
