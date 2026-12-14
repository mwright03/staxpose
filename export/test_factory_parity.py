from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import ast
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent / "models"))

import staxpose_contract as contract
import staxpose_factory as factory

SHIPPING_EXPORTERS = [
    "export/executorch_export_all.py",
    "export/export_qnn_all.py",
]

CTOR_TO_KEY = {
    "StaxposePoseS": "pose",
    "StaxposeHandPose": "hand",
    "StaxposeTransformer": "body_transformer",
    "StaxposeTransformerStd": "body_transformer",
}

LAYOUT_KWARGS = {"pretrained", "ios_target", "batch"}


def _literal(node: ast.AST):
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def audit_file(path: Path) -> list[str]:
    problems: list[str] = []
    tree = ast.parse(path.read_text())
    alias: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name in CTOR_TO_KEY:
                    alias[a.asname or a.name] = a.name

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        name = alias.get(node.func.id, node.func.id)
        key = CTOR_TO_KEY.get(name)
        if key is None:
            continue

        arch = factory.ARCH[key].resolved()
        line = node.lineno
        for kw in node.keywords:
            if kw.arg is None or kw.arg in LAYOUT_KWARGS:
                continue
            got = _literal(kw.value)
            if got is None:
                continue
            if kw.arg not in arch:
                continue
            want = arch[kw.arg]
            if got != want:
                problems.append(
                    f"{path.name}:{line} builds {key} with {kw.arg}={got!r}; the factory "
                    f"declares {kw.arg}={want!r}. This changes the NETWORK and no shape "
                    f"check can see it.")
        problems.append(
            f"__ADVISORY__ {path.name}:{line} constructs {key} directly instead of "
            f"calling staxpose_factory.build({key!r}, form=...). Direct construction with "
            f"literal hyperparameters is what produced the img_feat and depth=4 forks.")
    return problems


def check_forms_agree() -> list[str]:
    problems = []
    for key, arch in factory.ARCH.items():
        if not arch.has_std_form:
            continue
        a = factory.fingerprint(key, "ane")
        s = factory.fingerprint(key, "std")
        if a["n_params"] != s["n_params"]:
            problems.append(f"{key}: ANE {a['n_params']:,} params != std {s['n_params']:,}")
        if a["n_tensors"] != s["n_tensors"]:
            problems.append(f"{key}: ANE {a['n_tensors']} tensors != std {s['n_tensors']}")
    return problems


def main() -> int:
    print(f"contract {contract.CONTRACT_VERSION}  hash={contract.contract_hash()}")
    print("Proving every exporter builds the architecture the factory declares.\n")

    hard: list[str] = []
    advisory: list[str] = []
    for rel in SHIPPING_EXPORTERS:
        p = THIS_DIR.parent / rel
        if not p.exists():
            hard.append(f"missing exporter {rel}")
            continue
        for msg in audit_file(p):
            (advisory if msg.startswith("__ADVISORY__") else hard).append(
                msg.replace("__ADVISORY__ ", ""))

    print("=== exporter vs factory ===")
    if hard:
        for m in hard:
            print(f"  FAIL {m}")
    else:
        print("  ok  no exporter contradicts the factory's declared architecture")

    print("\n=== ANE vs std architecture ===")
    form_problems = check_forms_agree()
    for m in form_problems:
        print(f"  FAIL {m}")
    if not form_problems:
        for key, arch in factory.ARCH.items():
            if arch.has_std_form:
                fp = factory.fingerprint(key, "ane")
                print(f"  ok  {key:20s} {fp['n_params']:,} params, identical in both forms")

    if advisory:
        print(f"\n=== advisory: {len(advisory)} direct constructions "
              f"(migrate to staxpose_factory.build) ===")
        for m in advisory[:12]:
            print(f"  - {m}")
        if len(advisory) > 12:
            print(f"  ... and {len(advisory) - 12} more")

    failed = hard + form_problems
    print("\nOVERALL:", "PASS" if not failed else "FAIL")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
