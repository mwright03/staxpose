import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "models"))
import torch
import staxpose_contract as C
import staxpose_preprocess as P

ok = True
def check(name, got, exp, tol=1e-3):
    global ok
    d = abs(float(got) - float(exp))
    p = "PASS" if d <= tol else "FAIL"
    if p == "FAIL": ok = False
    print(f"  {name:<34} got={float(got):.5f} exp={float(exp):.5f} {p}")

W, H, HFOV = 1920, 1080, 69.0

f = P.focal_px(HFOV, W, H)
exp_f = 960.0 / math.tan(math.radians(HFOV) / 2)
check("focal_px(69,1920,1080)", f, exp_f)

bb = torch.tensor([[760.0, 240.0, 400.0, 600.0]])
ab = P.angular_bbox(bb, f, W, H)[0]
check("angular cx (centered)", ab[0], 0.0)
check("angular cy (centered)", ab[1], 0.0)
check("angular w", ab[2], 400.0 / exp_f)
check("angular h", ab[3], 600.0 / exp_f)

pa = P.pad_and_aspect(torch.tensor([[700.0, 200.0, 500.0, 500.0]]), W, H)[0]
check("pad_and_aspect aspect (w/h)", pa[2] / pa[3], 0.75, tol=2e-3)

J = P.SPEC.body_J
body_bb = torch.tensor([[560.0, 60.0, 800.0, 960.0]])
bw, bh = 800.0, 960.0
F_PX = 1764.78
WZ = torch.tensor([[2.40, 2.60]])
HL = torch.tensor([[15.37, 15.37]])


def pad_px(side_i: int, ratio: float) -> float:
    return ratio * float(HL[0, side_i]) * F_PX / (float(WZ[0, side_i]) * 100.0)


check("hand pad ratio bootstrap == contract", P.SPEC.hand_pad_ratio_bootstrap,
      C.HAND_CROP_PAD_RATIO_BOOTSTRAP, tol=0.0)
check("hand pad ratio tracked == contract", P.SPEC.hand_pad_ratio_tracked,
      C.HAND_CROP_PAD_RATIO_TRACKED, tol=0.0)

body_kpt = torch.full((1, J, 3), float("nan"))
body_kpt[:, 9] = torch.tensor([0.5, 0.5, 0.0])
body_kpt[:, 10] = torch.tensor([0.5, 0.5, 0.0])
roi = P.hand_bboxes(body_kpt, body_bb, W, H, WZ, HL, F_PX)
exp_cx = (560.0 + 0.5 * bw) / W
exp_w = (P.SPEC.hand_size_frac * min(bw, bh)) / W
check("hand ROI fallback cx (anchor@center)", roi[0, 0, 0], exp_cx)
check("hand ROI fallback w", roi[0, 0, 2], exp_w)

open_hand = torch.full((1, J, 3), float("nan"))
open_hand[:, 9] = torch.tensor([0.30, 0.50, 0.0])
open_hand[:, 17] = torch.tensor([0.55, 0.50, 0.0])
open_hand[:, 18] = torch.tensor([0.40, 0.42, 0.0])
open_hand[:, 25] = torch.tensor([0.36, 0.49, 0.0])
open_hand[:, 10] = torch.tensor([0.70, 0.52, 0.0])
open_hand[:, 19] = torch.tensor([0.88, 0.46, 0.0])
open_hand[:, 20] = torch.tensor([0.78, 0.60, 0.0])
open_hand[:, 26] = torch.tensor([0.75, 0.54, 0.0])
roi, meta = P.hand_bboxes(open_hand, body_bb, W, H, WZ, HL, F_PX,
                          return_meta=True)
extent = 0.25 * bw
exp_pad = pad_px(0, P.SPEC.hand_pad_ratio_bootstrap)
exp_side = extent + 2.0 * exp_pad
check("hand ROI bootstrap w", roi[0, 0, 2], exp_side / W, tol=2e-3)
check("hand ROI bootstrap h", roi[0, 0, 3], exp_side / H, tol=2e-3)
check("hand ROI bootstrap cx", roi[0, 0, 0],
      (560.0 + 0.5 * (0.30 + 0.55) * bw) / W, tol=2e-3)
check("hand ROI pad_px meta", meta["pad_px"][0, 0], exp_pad, tol=1e-2)
check("hand ROI side_px meta", meta["side_px"][0, 0], exp_side, tol=1e-2)

roi_far = P.hand_bboxes(open_hand, body_bb, W, H, WZ * 2.0, HL, F_PX)
check("hand ROI pad halves at 2x depth", roi_far[0, 0, 2] * W,
      extent + exp_pad, tol=1e-2)
roi_big = P.hand_bboxes(open_hand, body_bb, W, H, WZ, HL * 1.2, F_PX)
check("hand ROI pad tracks hand length", roi_big[0, 0, 2] * W,
      extent + 2.0 * 1.2 * exp_pad, tol=1e-2)

fist = open_hand.clone()
fist[:, 9] = torch.tensor([0.50, 0.50, 0.0])
fist[:, 17] = torch.tensor([0.50, 0.50, 0.0])
fist[:, 18] = torch.tensor([0.50, 0.50, 0.0])
fist[:, 25] = torch.tensor([0.50, 0.50, 0.0])
roi = P.hand_bboxes(fist, body_bb, W, H, WZ, HL, F_PX)
check("hand ROI fist w == 2*pad", roi[0, 0, 2] * W, 2.0 * exp_pad, tol=1e-2)

roi = P.hand_bboxes(open_hand, body_bb, W, H, torch.zeros(1, 2), HL, F_PX)
check("hand ROI bad-depth fallback w", roi[0, 0, 2], exp_w)

roi = P.hand_bboxes(open_hand, body_bb, W, H, WZ, HL, F_PX)
check("hand ROI square in px", roi[0, 0, 2] * W, roi[0, 0, 3] * H, tol=1e-3)

check("hand ROI right-row cx", roi[0, 1, 0],
      (560.0 + 0.5 * (0.70 + 0.88) * bw) / W, tol=2e-3)
check("hand ROI row count", roi.shape[1], len(C.HAND_SIDE_ORDER), tol=0.0)

hand_kpt = torch.full((1, 2, 21, 2), float("nan"))
hand_kpt[0, 0, :, 0] = torch.linspace(600.0, 700.0, 21)
hand_kpt[0, 0, :, 1] = torch.linspace(400.0, 530.0, 21)
troi, tmeta = P.hand_bboxes_tracked(hand_kpt, WZ, HL, F_PX, W, H,
                                    return_meta=True)
tpad = pad_px(0, P.SPEC.hand_pad_ratio_tracked)
check("tracked ROI side", troi[0, 0, 2] * W, 130.0 + 2.0 * tpad, tol=1e-2)
check("tracked ROI cx", troi[0, 0, 0], 650.0 / W, tol=1e-3)
check("tracked ROI pad_px meta", tmeta["pad_px"][0, 0], tpad, tol=1e-2)
check("tracked ROI NaN row stays NaN",
      float(torch.isnan(troi[0, 1]).all()), 1.0, tol=0.0)
check("tracked pad < bootstrap pad", float(tpad < exp_pad), 1.0, tol=0.0)

try:
    P.hand_bboxes(open_hand, body_bb, W, H, WZ, HL, F_PX,
                  hand_cnf=torch.zeros(1, 2))
    print("  removed hand_cnf rejection        FAIL (accepted)")
    ok = False
except TypeError:
    print("  removed hand_cnf rejection        PASS")

print("PARITY_OVERALL:", "PASS" if ok else "FAIL")


def test_preprocess_parity_python_formulas():
    assert ok, "preprocess parity checks failed — see PARITY_OVERALL output"


if __name__ == "__main__":
    sys.exit(0 if ok else 1)
