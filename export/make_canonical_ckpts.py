from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent / "models"))

import staxpose_contract as contract
import staxpose_factory as factory

OUT_DIR = THIS_DIR / "canonical_ckpts"

KEYS = ("pose", "hand", "body_transformer")

CANONICAL_FORM = {"pose": "ane", "hand": "ane", "body_transformer": "ane"}

SEED = 0

_NOTE = (
    "canonical seed-0 factory init (ImageNet-pretrained backbones for the CNNs, "
    "seed-0 heads); pins WHICH weights every backend ships, not trained quality. "
    "Written by export/make_canonical_ckpts.py; every backend must export from "
    "these files (--weights export/canonical_ckpts)."
)

_DIGESTS_HEADER = """# canonical_ckpts/DIGESTS
#
# sha256 of every checkpoint in export/canonical_ckpts/, the ONE PyTorch state_dict per
# model that the reference dumps and all exporters (Core ML / ExecuTorch+QNN /
# ONNX) are built from. These files are contract-critical and ARE tracked by git
# (nothing in .gitignore excludes them) — a fresh clone without them cannot reproduce
# any digest in the tree.
#
# Each sha256 below is the same value the exporters stamp into
# <artifact>.contract.json -> extra.weights_sha256, and each checkpoint's canonical
# std-form weight digest is extra.weights_fp32_std_digest / the reference meta.json
# weights_fp32_std_digest. Verify with:
#
#     cd export/canonical_ckpts && sha256sum -c DIGESTS
#
# Provenance: written by export/make_canonical_ckpts.py, which is the seed-0 factory
# init for contract {version} ({hash}). The per-checkpoint std-form weight digests live
# in MANIFEST.json beside this file.

"""

_MANIFEST_COMMENT = [
    "Machine-readable companion to DIGESTS: per model, the canonical checkpoint",
    "file, its sha256 (MUST equal the DIGESTS line),",
    "and the canonical std-form weight digest the checkpoint yields",
    "(factory.weights_fp32_std_digest — MUST equal every shipped sidecar's",
    "extra.weights_fp32_std_digest and every reference meta.json's",
    "weights_fp32_std_digest). sha256 pins the FILE; weights_fp32_std_digest pins",
    "the WEIGHTS, so a sidecar that predates checkpoint-file stamping is still",
    "hard-gated through the weight digest.",
    "Regenerate with: python export/make_canonical_ckpts.py",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_one(key: str):
    form = CANONICAL_FORM[key]
    torch.manual_seed(SEED)
    model = factory.build(key, form)
    return model, form


def write(out_dir: Path) -> dict[str, dict[str, str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    models: dict[str, dict[str, str]] = {}
    for key in KEYS:
        model, form = build_one(key)
        weights_digest = factory.weights_fp32_std_digest(model)
        path = out_dir / f"{key}.pt"
        factory.save_checkpoint(model, key, form, path, note=_NOTE, seed=SEED)
        models[key] = {
            "file": path.name,
            "sha256": _sha256(path),
            "weights_fp32_std_digest": weights_digest,
        }
        print(f"[{key}] {path.name}  sha256 {models[key]['sha256'][:16]}…  "
              f"weights {weights_digest[:16]}…")

    digests = _DIGESTS_HEADER.format(version=contract.CONTRACT_VERSION,
                                     hash=contract.contract_hash())
    digests += "".join(f"{models[k]['sha256']}  {models[k]['file']}\n"
                       for k in KEYS)
    (out_dir / "DIGESTS").write_text(digests)
    (out_dir / "MANIFEST.json").write_text(json.dumps(
        {"_comment": _MANIFEST_COMMENT,
         "contract_version": contract.CONTRACT_VERSION,
         "contract_hash": contract.contract_hash(),
         "models": models},
        indent=2) + "\n")
    return models


def check(out_dir: Path) -> int:
    manifest_path = out_dir / "MANIFEST.json"
    if not manifest_path.exists():
        print(f"FAIL {manifest_path} is missing — run without --check to write it")
        return 1
    manifest = json.loads(manifest_path.read_text())
    problems: list[str] = []
    if manifest.get("contract_hash") != contract.contract_hash():
        problems.append(
            f"MANIFEST contract_hash {manifest.get('contract_hash')} != live "
            f"{contract.contract_hash()}")
    if sorted(manifest["models"]) != sorted(KEYS):
        problems.append(
            f"MANIFEST models {sorted(manifest['models'])} != {sorted(KEYS)}")
    stray = sorted(p.name for p in out_dir.glob("*.pt")
                   if p.stem not in KEYS)
    if stray:
        problems.append(
            f"stray checkpoint(s) for models that no longer exist: {stray}")
    for key in KEYS:
        entry = manifest["models"].get(key)
        if entry is None:
            continue
        path = out_dir / entry["file"]
        if not path.exists():
            problems.append(f"{entry['file']} is missing")
            continue
        actual = _sha256(path)
        if actual != entry["sha256"]:
            problems.append(f"{entry['file']} sha256 {actual} != MANIFEST "
                            f"{entry['sha256']}")
            continue
        model, form = build_one(key)
        factory.load_checkpoint(model, key, form, path)
        digest = factory.weights_fp32_std_digest(model)
        if digest != entry["weights_fp32_std_digest"]:
            problems.append(
                f"{entry['file']} weights_fp32_std_digest {digest} != MANIFEST "
                f"{entry['weights_fp32_std_digest']}")
        else:
            print(f"[{key}] ok  {entry['file']} loads, weights {digest[:16]}…")
    for p in problems:
        print(f"FAIL {p}")
    return 1 if problems else 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--check", action="store_true",
                    help="verify the existing files instead of rewriting them")
    args = ap.parse_args(argv)
    print(f"contract {contract.CONTRACT_VERSION}  hash={contract.contract_hash()}")
    if args.check:
        return check(args.out)
    models = write(args.out)
    print(f"\nwrote {len(models)} canonical checkpoint(s) + DIGESTS + MANIFEST.json "
          f"to {args.out}")
    return check(args.out)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
