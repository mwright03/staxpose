import sys, warnings, contextlib, io
from pathlib import Path
warnings.filterwarnings("ignore")
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "models")); sys.path.insert(0, str(_HERE))
import torch
from executorch.backends.qualcomm.utils.utils import (generate_htp_compiler_spec,
    generate_qnn_executorch_compiler_spec, QcomChipset, to_edge_transform_and_lower_to_qnn)
OUT=_HERE.parent / "android_models"; OUT.mkdir(exist_ok=True)
spec=generate_qnn_executorch_compiler_spec(soc_model=QcomChipset.SM8650, backend_options=generate_htp_compiler_spec(use_fp16=True))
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
    canonical = _HERE / "canonical_ckpts"
    for k in _factory.ARCH:
        p = canonical / f"{k}.pt"
        if k not in _CKPT and p.exists():
            _CKPT[k] = str(p)
            print(f"[weights] {k}: defaulting to canonical {p}")
    if _CKPT:
        print(f"[weights] {len(_CKPT)} checkpoint(s): "
              + ", ".join(f"{k}" for k in sorted(_CKPT)))
    else:
        print("[weights] WARNING none matched — exporting RANDOM models")


def export(name, model, inputs, layout="std", use_img_feat=False):
    model=model.eval()
    _bb = getattr(model, "backbone", None)
    if _bb is not None and hasattr(_bb, "net"):
        import timm.utils as _tu
        _n = sum(1 for _, mm in _bb.net.named_modules()
                 if hasattr(mm, "fuse") or hasattr(mm, "reparameterize"))
        if _n:
            _bb.net = _tu.reparameterize_model(_bb.net)
            _left = sum(1 for _, mm in _bb.net.named_modules()
                        if hasattr(mm, "fuse") or hasattr(mm, "reparameterize"))
            assert _left == 0, f"{name}: RepViT fusion incomplete, {_left} remain"
            print(f"[{name}] RepViT FUSED ({_n} blocks -> 0)")
    n=sum(p.numel() for p in model.parameters())/1e6
    key = _contract.ARTIFACT_TO_KEY[name]
    if hasattr(model, "fold_export_constants"):
        with torch.no_grad():
            live = tuple(model(*inputs))
        model.fold_export_constants()
        with torch.no_grad():
            folded = tuple(model(*inputs))
        fold_exact = True
        for i, (a, b) in enumerate(zip(live, folded)):
            if not torch.equal(a, b):
                fold_exact = False
                mx = (a - b).abs().max().item()
                assert mx < 1e-6, f"[{name}] fold_export_constants numeric drift out[{i}]: {mx}"
        print(f"[{name}] fold_export_constants: outputs "
              f"{'bit-stable (torch.equal)' if fold_exact else 'within 1e-6 (NOT bit-exact)'}"
              " vs live path")
        from staxpose_transformer import bake_and_assert_tail_standardization
        bake_and_assert_tail_standardization(
            model, tuple(inputs),
            [t.name for t in _contract.variant(layout, use_img_feat)[key].inputs],
            name=name)
    with torch.no_grad():
        outs = model(*inputs)
    outs = outs if isinstance(outs, (tuple, list)) else (outs,)
    names = _contract.variant(layout, use_img_feat)[key].output_names()
    if len(outs) != len(names):
        raise _contract.ContractViolation(
            f"[{name}] returns {len(outs)} outputs, contract {key} declares {len(names)}")
    p=OUT/f"{name}.pte"
    source_shapes = {k: tuple(v.shape) for k, v in zip(names, outs)}
    _contract.assert_shapes(key, source_shapes, layout=layout,
                            use_img_feat=use_img_feat)
    dtypes = {k: str(v.dtype).replace("torch.", "") for k, v in zip(names, outs)}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        dlg=to_edge_transform_and_lower_to_qnn(module=model,inputs=inputs,compiler_specs=spec); et=dlg.to_executorch()
    p=OUT/f"{name}.pte"; p.write_bytes(et.buffer)
    _contract.assert_shapes(key, source_shapes, artifact_path=str(p),
                            layout=layout, use_img_feat=use_img_feat)
    sc=_contract.write_sidecar(key, str(p), layout=layout, use_img_feat=use_img_feat,
                               source_output_dtypes=dtypes, params_m=round(n, 3),
                               backend="qnn-htp",
                               **({"weights_sha256": __import__("hashlib").sha256(
                                   Path(_CKPT[key]).read_bytes()).hexdigest()}
                                  if key in _CKPT else
                                  {"weights": "factory-default (seed-0 heads; CNN "
                                              "backbones load ImageNet-pretrained "
                                              "weights via factory.build default)",
                                   "weights_state_digest": _state_digest(model)}))
    print(f"[OK] {name}: {n:.2f}M -> {p.name} ({p.stat().st_size/1e6:.1f} MB) "
          f"contract={_contract.CONTRACT_VERSION} sig={_contract.signature_hash(key, layout, use_img_feat)}", flush=True)

from staxpose_pose import StaxposePoseS
from staxpose_hand_pose import StaxposeHandPose
def _contract_inputs(key, layout, use_img_feat):
    def one(t):
        if t.name == "hist_dt":
            return torch.full(tuple(t.shape), 1.0 / 30.0)
        return (torch.rand if t.name.endswith("cnf") or t.name in ("hist_bbox", "hist_state")
                else torch.randn)(*t.shape)
    return tuple(one(t) for t in _contract.variant(layout, use_img_feat)[key].inputs)


def main(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="*", default=None,
                    help="a directory of factory checkpoints, or key=path pairs. "
                         "Defaults to export/canonical_ckpts; without any checkpoint "
                         "a RANDOM model is exported and every parity number is "
                         "meaningless.")
    args = ap.parse_args(argv)
    _load_ckpts(args.weights)
    torch.manual_seed(0)
    export("staxpose_pose", _factory.build("pose", "ane", checkpoint=_CKPT.get("pose")), layout="ane", use_img_feat=True, inputs=_contract_inputs("pose", "ane", True))
    torch.manual_seed(0)
    export("staxpose_hand_pose", _factory.build("hand", "ane", checkpoint=_CKPT.get("hand")), layout="ane", use_img_feat=True, inputs=_contract_inputs("hand", "ane", True))
    torch.manual_seed(0)
    b=_factory.build("body_transformer", "std", checkpoint=_CKPT.get("body_transformer"))
    export("staxpose_transformer", b, _contract_inputs("body_transformer", "std", True),
           layout="std", use_img_feat=True)
    print("ALL DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
