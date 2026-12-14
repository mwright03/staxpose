from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import sys
from pathlib import Path

import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent / "models"))

import staxpose_contract as contract
from staxpose_hand_pose import StaxposeHandPose

S = contract.Shapes

HAND_ROW_ORDER = contract.HAND_SIDE_ORDER

EXCHANGE_TOL = 1e-6


def _model():
    torch.manual_seed(0)
    m = StaxposeHandPose(H=S.HAND_HW, W=S.HAND_HW, num_kpt=S.HAND_J,
                        num_rot=S.HAND_ROT, pretrained=False).eval()
    with torch.no_grad():
        stem = m.backbone.net.stem.conv1.c
        stem.weight[:, 3:].normal_(0.0, 0.5)
    return m


def _sample(B: int):
    torch.manual_seed(1)
    return (torch.randn(B, 3, S.HAND_HW, S.HAND_HW),
            torch.rand(B, S.HAND_J, 3),
            torch.rand(B, S.HAND_J))


def test_row_independence() -> bool:
    m = _model()
    B = S.HAND_BATCH
    img, pk, pc = _sample(B)
    names = contract.MODELS["hand"].output_names()
    with torch.no_grad():
        base = m(img, pk, pc)

    ok = True
    for row in range(B):
        pk2, pc2 = pk.clone(), pc.clone()
        pk2[row] += 5.0
        pc2[row] = 1.0
        img2 = img.clone()
        img2[row] += 3.0
        with torch.no_grad():
            out = m(img2, pk2, pc2)
        print(f"  row {row} ({HAND_ROW_ORDER[row]}) perturbed")
        for name, b, o in zip(names, base, out):
            moved = float((o[row] - b[row]).abs().max())
            other = max(float((o[r] - b[r]).abs().max())
                        for r in range(B) if r != row)
            good = moved > 0.0 and other == 0.0
            ok &= good
            print(f"    {'ok  ' if good else 'FAIL'} {name:<12} this row "
                  f"{moved:.4e}, other row(s) {other:.4e}")
    return ok


def test_row_exchange() -> bool:
    m = _model()
    B = S.HAND_BATCH
    if B != 2:
        print(f"  FAIL row exchange assumes a two-row batch, contract declares {B}")
        return False
    img, pk, pc = _sample(B)
    flip = torch.tensor([1, 0])
    names = contract.MODELS["hand"].output_names()
    with torch.no_grad():
        straight = m(img, pk, pc)
        swapped = m(img[flip], pk[flip], pc[flip])
    ok = True
    for name, a, b in zip(names, straight, swapped):
        delta = float((a[flip] - b).abs().max())
        good = delta <= EXCHANGE_TOL
        ok &= good
        print(f"  {'ok  ' if good else 'FAIL'} {name:<12} swap(inputs) -> swap(outputs) "
              f"max delta {delta:.4e} (tol {EXCHANGE_TOL:g})")
    return ok


def test_contract_agreement() -> bool:
    ok = True
    spec = contract.MODELS["hand"]
    declared_B = spec.inputs[0].shape[0]
    if declared_B != S.HAND_BATCH:
        print(f"  FAIL contract input batch {declared_B} != Shapes.HAND_BATCH "
              f"{S.HAND_BATCH}")
        ok = False
    if len(HAND_ROW_ORDER) != S.HAND_BATCH:
        print(f"  FAIL HAND_ROW_ORDER has {len(HAND_ROW_ORDER)} rows, "
              f"HAND_BATCH={S.HAND_BATCH}")
        ok = False
    if tuple(contract.HAND_ANCHOR_BODY_SLOTS) != HAND_ROW_ORDER:
        print("  FAIL HAND_ANCHOR_BODY_SLOTS is not keyed in HAND_SIDE_ORDER")
        ok = False

    body = len(contract.BODY24_ROT)
    R = S.HAND_ROT
    blocks = (contract.HAND19_ROT_LEFT, contract.HAND19_ROT_RIGHT)
    for row, block in enumerate(blocks):
        lo = body + row * R
        got = contract.ROTATION_SLOT_NAMES[lo:lo + R]
        if got != block:
            print(f"  FAIL rotation slots for row {row} ({HAND_ROW_ORDER[row]}) are "
                  f"{list(got)[:3]}…, expected {list(block)[:3]}…")
            ok = False
    if len(contract.ROTATION_SLOT_NAMES) != body + len(blocks) * R:
        print(f"  FAIL ROTATION_SLOT_NAMES has "
              f"{len(contract.ROTATION_SLOT_NAMES)} entries, expected "
              f"{body + len(blocks) * R}")
        ok = False

    body_names = tuple(n for n, _ in contract.BODY24_ROT)
    for wrist, block in zip(("LeftHand", "RightHand"), blocks):
        if wrist not in body_names or wrist in block:
            print(f"  FAIL {wrist} rotation must be body-owned and absent from the "
                  "hand model's slots")
            ok = False

    m = _model()
    if (m.K, m.R) != (S.HAND_J, S.HAND_ROT):
        print(f"  FAIL model emits K={m.K}/R={m.R}, contract declares "
              f"{S.HAND_J}/{S.HAND_ROT}")
        ok = False
    rot_shape = tuple(spec.outputs[spec.output_names().index("rotations")].shape)
    if rot_shape != (S.HAND_BATCH, S.HAND_ROT, 6):
        print(f"  FAIL contract rotations shape {rot_shape} != "
              f"{(S.HAND_BATCH, S.HAND_ROT, 6)}")
        ok = False
    if ok:
        print(f"  ok  contract batch {declared_B}, rows {list(HAND_ROW_ORDER)}, "
              f"{S.HAND_ROT} slots per row, wrists body-owned")
    return ok


def main() -> int:
    print(f"contract {contract.CONTRACT_VERSION}  hash={contract.contract_hash()}")
    print("Proving hand row identity behaviourally.\n")
    print("=== row independence ===")
    ok = all([test_row_independence()])
    print("\n=== row exchange ===")
    ok &= test_row_exchange()
    print("\n=== contract agreement ===")
    ok &= test_contract_agreement()
    print("\nOVERALL:", "PASS" if ok else "FAIL")
    if ok:
        print("NOTE: this proves the MODEL treats the two rows as independent, "
              "interchangeable crops, so row identity is decided entirely by the "
              "caller's packing (row 2i = sample i's left "
              "hand, row 2i+1 its right, HAND_SIDE_ORDER).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
