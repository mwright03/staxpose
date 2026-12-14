from __future__ import annotations

import sys
from pathlib import Path

import torch

THIS_DIR = Path(__file__).parent
MODELS_DIR = THIS_DIR.parent / "models"
sys.path.insert(0, str(MODELS_DIR))

from staxpose_contract import (
    CONTRACT_VERSION, HAND21_KPT_NAMES, MODELS, POSE_Z_ROOT_JOINTS, Shapes,
    UNMAPPED_ROTATION_SLOTS, contract_hash,
    assert_inputs, assert_shapes, signature_hash, variant,
    ContractViolation,
)
from staxpose_logging import get_logger, log_kv

log = get_logger(__name__)
S = Shapes()


def _build_and_run(key: str):
    if key == "pose":
        from staxpose_pose import StaxposePoseS
        m = StaxposePoseS(H=S.H, W=S.W, num_kpt=S.K, pretrained=False).eval()
        args = (torch.randn(1, 3, S.H, S.W), torch.rand(1, S.K, 3), torch.rand(1, S.K))
    elif key == "hand":
        from staxpose_hand_pose import StaxposeHandPose
        m = StaxposeHandPose(H=S.HAND_HW, W=S.HAND_HW, num_kpt=S.HAND_J,
                            num_rot=S.HAND_ROT, pretrained=False).eval()
        args = (torch.randn(S.HAND_BATCH, 3, S.HAND_HW, S.HAND_HW),
                torch.rand(S.HAND_BATCH, S.HAND_J, 3),
                torch.rand(S.HAND_BATCH, S.HAND_J))
    elif key == "body_transformer":
        from staxpose_transformer import StaxposeTransformer
        m = StaxposeTransformer(T=S.T, J=S.K, d=S.D, use_img_feat=True).eval()
        args = (torch.randn(1, S.T, S.K, 3), torch.rand(1, S.T, S.K),
                torch.rand(1, S.T, 4), torch.randn(1, S.D, S.T, S.NUM_HANDS),
                torch.randn(1, S.D, S.T, S.K),
                torch.randn(1, 129, 1, S.TAIL_N), torch.rand(1, S.T, S.K, 2))
    else:
        raise KeyError(key)

    with torch.no_grad():
        out = m(*args)
    if isinstance(out, torch.Tensor):
        out = (out,)
    names = MODELS[key].output_names()
    return m, out, names, args


SIGMA_Z_ROOT = {"pose": None, "hand": HAND21_KPT_NAMES.index("wrist")}
POSE_MID_HIP = POSE_Z_ROOT_JOINTS


def _sigma_probe(t: torch.Tensor, key: str) -> bool:
    if t.ndim != 3 or t.shape[-1] != 3:
        return False
    if not bool((t[..., :2] > 0).all()):
        return False
    root = SIGMA_Z_ROOT.get(key)
    if root is None:
        return bool((t[..., 2] > 0).all())
    z = t[..., 2]
    off_root = torch.cat([z[:, :root], z[:, root + 1:]], dim=1)
    return bool((off_root > 0).all()) and bool((z[:, root] == 0).all())


SEMANTIC_PROBES = {
    "visibility":    ("rows sum to 1 (softmax over 3 states)",
                      lambda t: torch.allclose(t.sum(-1), torch.ones_like(t.sum(-1)), atol=1e-3)),
    "refined_vis":   ("sums to 1 over the state axis (dim 1)",
                      lambda t: torch.allclose(t.sum(1), torch.ones_like(t.sum(1)), atol=1e-3)),
    "sigma":         ("x,y strictly positive (softplus + 1e-3); z strictly positive "
                      "(body: mid-hip root, every joint has variance; hand: exactly 0 "
                      "at the wrist root)",
                      lambda t, key: _sigma_probe(t, key)),
    "refined_sigma": ("strictly positive (softplus + 1e-3)", lambda t: bool((t > 0).all())),
    "oks_conf":      ("in [0,1] (sigmoid)", lambda t: bool(((t >= 0) & (t <= 1)).all())),
    "confidence":    ("in [0,1] (softmax peak mean)", lambda t: bool(((t >= 0) & (t <= 1)).all())),
    "keypoints":     ("x,y in [0,1] crop coords (integral decode)",
                      lambda t: bool(((t[..., :2] >= 0) & (t[..., :2] <= 1)).all())),
}


def check(key: str) -> list[str]:
    spec = MODELS[key]
    problems: list[str] = []
    m, out, names, args = _build_and_run(key)

    n_declared = len(spec.inputs)
    if len(args) != n_declared:
        problems.append(
            f"input COUNT: contract declares {n_declared} inputs "
            f"{[i.name for i in spec.inputs]} but the test fed {len(args)}")
    else:
        try:
            with torch.no_grad():
                m(*args[:-1])
            problems.append(
                f"input ARITY: model accepted {n_declared - 1} inputs although the "
                f"contract declares {n_declared} — an input is optional or ignored")
        except Exception:
            pass
    try:
        assert_inputs(key, [i.name for i in spec.inputs],
                      layout="ane", use_img_feat=True)
    except ContractViolation as exc:
        problems.append(f"input names/order: {exc}")

    if len(out) != len(spec.outputs):
        problems.append(
            f"output COUNT: model returns {len(out)} tensors, contract declares "
            f"{len(spec.outputs)} ({list(names)})"
        )

    probed = 0
    for i, t in enumerate(spec.outputs):
        if i >= len(out):
            problems.append(f"{t.name}: missing (model returned only {len(out)} tensors)")
            continue
        got = tuple(out[i].shape)
        if got != tuple(t.shape):
            problems.append(f"{t.name}[{i}]: contract {tuple(t.shape)} != actual {got}")
            continue
        probe = SEMANTIC_PROBES.get(t.name)
        if probe is not None:
            why, fn = probe
            probed += 1
            try:
                ok = (fn(out[i].float(), key)
                      if fn.__code__.co_argcount == 2 else fn(out[i].float()))
            except Exception as exc:
                ok, why = False, f"{why} — probe raised {type(exc).__name__}: {exc}"
            if not ok:
                problems.append(
                    f"{t.name}[{i}]: SEMANTIC probe failed — expected {why}. Either the "
                    f"model changed, or this slot holds a different tensor than its name says."
                )

    if key == "body_transformer":
        problems += _head_binding_problems(m, out, names, args)

    params_m = sum(p.numel() for p in m.parameters()) / 1e6
    log_kv(log, "contract.check", model=key, outputs=len(out),
           declared=len(spec.outputs), semantic_probes=probed,
           params_m=round(params_m, 2), status="OK" if not problems else "DRIFT")
    return problems


_HEAD_BINDINGS = {
    "refined":       ("head_kpt",   lambda h: h),
    "velocity":      ("head_vel",   lambda h: h),
    "hand_box_next": ("head_hand_box", lambda h: h),
    "refined_sigma": ("head_sigma", None),
    "refined_vis":   ("head_vis",   lambda h: h.softmax(1)),
}


def _head_binding_problems(m, out, names, args) -> list[str]:
    from staxpose_transformer import _staxpose_softplus
    captured: dict[str, torch.Tensor] = {}
    missing = [attr for _, (attr, _p) in _HEAD_BINDINGS.items()
               if getattr(m, attr, None) is None]
    if missing:
        return [f"head binding: model has no module(s) {missing} — update "
                f"_HEAD_BINDINGS with the current head names"]
    hooks = []
    try:
        for _, (attr, _post) in _HEAD_BINDINGS.items():
            hooks.append(getattr(m, attr).register_forward_hook(
                lambda _mod, _inp, res, attr=attr: captured.__setitem__(attr, res)))
        with torch.no_grad():
            out2 = m(*args)
    finally:
        for h in hooks:
            h.remove()
    out2 = (out2,) if isinstance(out2, torch.Tensor) else tuple(out2)
    problems = []
    for i, nm in enumerate(names):
        if nm not in _HEAD_BINDINGS or i >= len(out2):
            continue
        attr, post = _HEAD_BINDINGS[nm]
        expect = (_staxpose_softplus(captured[attr], eps=1e-3) if post is None
                  else post(captured[attr]))
        if not torch.equal(out2[i], expect):
            problems.append(
                f"{nm}[{i}]: HEAD BINDING failed — slot {i} is not the output of "
                f"{attr} (same-shaped outputs swapped or re-ordered in forward())")
    return problems


def check_prior_is_wired() -> list[str]:
    problems: list[str] = []
    for key in ("pose", "hand"):
        m, _, _, _ = _build_and_run(key)
        m.train()
        if key == "pose":
            args = [torch.randn(1, 3, S.H, S.W), torch.rand(1, S.K, 3, requires_grad=True),
                    torch.rand(1, S.K, requires_grad=True)]
        else:
            args = [torch.randn(S.HAND_BATCH, 3, S.HAND_HW, S.HAND_HW),
                    torch.rand(S.HAND_BATCH, S.HAND_J, 3, requires_grad=True),
                    torch.rand(S.HAND_BATCH, S.HAND_J, requires_grad=True)]
        out = m(*args)
        out[0].sum().backward()

        stem = m.backbone.net.stem.conv1.c
        if stem.weight.grad is None:
            problems.append(f"{key}: stem weight has no gradient at all")
            continue
        prior_w_grad = float(stem.weight.grad[:, 3:].abs().sum())
        rgb_w_grad = float(stem.weight.grad[:, :3].abs().sum())
        if prior_w_grad == 0.0:
            problems.append(
                f"{key}: the prior-heatmap stem channels receive ZERO weight gradient — "
                f"the prior cannot be learned and the closed loop is structurally dead. "
                f"(RGB channels got {rgb_w_grad:.4g}, so the backward pass itself works.)"
            )
        log_kv(log, "contract.prior_wired", model=key,
               prior_weight_grad=round(prior_w_grad, 6), rgb_weight_grad=round(rgb_w_grad, 6),
               prior_input_grad_at_init=round(float(args[1].grad.abs().sum()), 8)
               if args[1].grad is not None else 0.0)
    return problems


def check_body_deploy_variant() -> list[str]:
    from staxpose_transformer import StaxposeTransformer

    problems: list[str] = []
    torch.manual_seed(7)
    training = StaxposeTransformer(
        T=S.T, J=S.K, d=S.D, use_img_feat=True, include_fk=True).eval()
    deploy = StaxposeTransformer(
        T=S.T, J=S.K, d=S.D, use_img_feat=True, include_fk=False).eval()
    try:
        deploy.load_state_dict(training.state_dict(), strict=True)
    except Exception as exc:
        problems.append(f"train/deploy state_dict incompatibility: {exc}")

    args = (torch.randn(1, S.T, S.K, 3), torch.rand(1, S.T, S.K),
            torch.rand(1, S.T, 4), torch.randn(1, S.D, S.T, S.NUM_HANDS),
            torch.randn(1, S.D, S.T, S.K),
            torch.randn(1, 129, 1, S.TAIL_N), torch.rand(1, S.T, S.K, 2))
    with torch.no_grad():
        train_out = training(*args)
        deploy_out = deploy(*args)
    train_names = MODELS["body_transformer"].output_names()
    deploy_names = variant(
        "ane", True, include_fk=False)["body_transformer"].output_names()
    if (len(train_out) != len(train_names) or len(deploy_out) != len(deploy_names)
            or "fk_joints" in deploy_names):
        problems.append(
            f"arity/names: train={len(train_out)}, deploy={len(deploy_out)}, "
            f"deploy_names={list(deploy_names)}")
    try:
        assert_shapes(
            "body_transformer",
            {name: tuple(tensor.shape)
             for name, tensor in zip(deploy_names, deploy_out)},
            layout="ane", use_img_feat=True, include_fk=False,
        )
    except ContractViolation as exc:
        problems.append(f"deploy contract: {exc}")

    shared_train = [tensor for name, tensor in zip(train_names, train_out)
                    if name != "fk_joints"]
    for name, full, slim in zip(deploy_names, shared_train, deploy_out):
        if not torch.equal(full, slim):
            problems.append(f"{name}: deploy output differs from training-form output")

    traced = torch.jit.trace(deploy, args, strict=False)
    graph = str(traced.inlined_graph)
    if "BodyFK" in graph or "__module.fk" in graph:
        problems.append("deploy trace still contains BodyFK/fk scope")
    if signature_hash("body_transformer", "ane", True, include_fk=True) == \
            signature_hash("body_transformer", "ane", True, include_fk=False):
        problems.append("training and deploy signature hashes collide")
    return problems


def main() -> int:
    print(f"contract {CONTRACT_VERSION}  hash={contract_hash()}\n")
    failed = {}
    for key in MODELS:
        try:
            problems = check(key)
        except Exception as exc:
            problems = [f"BUILD/RUN FAILED: {type(exc).__name__}: {exc}"]
        if problems:
            failed[key] = problems
        status = "PASS" if not problems else "FAIL"
        print(f"[{status}] {key}")
        for p in problems:
            print(f"        {p}")

    prior_problems = check_prior_is_wired()
    print(f"[{'PASS' if not prior_problems else 'FAIL'}] prior-heatmap gradient (train mode)")
    for p_ in prior_problems:
        print(f"        {p_}")
    if prior_problems:
        failed["prior_wiring"] = prior_problems

    deploy_problems = check_body_deploy_variant()
    n_deploy = len(variant("ane", True, include_fk=False)["body_transformer"].outputs)
    print(f"[{'PASS' if not deploy_problems else 'FAIL'}] body deploy variant "
          f"({n_deploy} outputs, FK-free trace, state_dict-compatible)")
    for p_ in deploy_problems:
        print(f"        {p_}")
    if deploy_problems:
        failed["body_deploy"] = deploy_problems

    if UNMAPPED_ROTATION_SLOTS:
        print(f"\nNOTE: {len(UNMAPPED_ROTATION_SLOTS)} rotation slot(s) declared but unmapped to a "
              f"rig bone: {list(UNMAPPED_ROTATION_SLOTS)} — see "
              "staxpose_contract.ROTATION_SLOT_NAMES.")

    if failed:
        print(f"\n{len(failed)} model(s) drifted from the contract.")
        return 1
    print("\nAll models match the contract.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
