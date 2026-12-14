from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

SCHEMA = "staxpose-parity-provenance/1"


def provenance_path(ref_dir: Path, platform: str) -> Path:
    return Path(ref_dir) / f"outputs_{platform}.provenance.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_provenance(ref_dir: Path, platform: str, *, meta: dict, tool: str,
                     args: list[str], weights_fp32_std_digest: str,
                     artifact_digest: str | None = None,
                     artifact_pre_stamp_digest: str | None = None,
                     backfilled: bool = False, note: str | None = None) -> Path:
    ref_dir = Path(ref_dir)
    npz = ref_dir / f"outputs_{platform}.npz"
    if not npz.exists():
        raise FileNotFoundError(f"cannot stamp provenance: {npz} does not exist")
    payload = {
        "schema": SCHEMA,
        "model_key": meta["model_key"],
        "reference_dir": ref_dir.name,
        "platform": platform,
        "contract_version": meta.get("contract_version"),
        "contract_hash": meta.get("contract_hash"),
        "weights_fp32_std_digest": weights_fp32_std_digest,
        "artifact_digest": artifact_digest,
        "artifact_pre_stamp_digest": artifact_pre_stamp_digest,
        "outputs_sha256": _sha256(npz),
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tool": tool,
        "args": list(args),
        "backfilled": bool(backfilled),
    }
    if note:
        payload["note"] = note
    p = provenance_path(ref_dir, platform)
    p.write_text(json.dumps(payload, indent=2) + "\n")
    return p


def check_provenance(ref_dir: Path, platform: str, meta: dict) -> list[str]:
    ref_dir = Path(ref_dir)
    npz = ref_dir / f"outputs_{platform}.npz"
    p = provenance_path(ref_dir, platform)
    if not p.exists():
        return [f"no provenance file {p.name} — dump is unattributed; regenerate the "
                f"dump with its stamping writer or run "
                f"export/ingest_device_dumps.py --backfill"]
    try:
        prov = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError) as e:
        return [f"unreadable provenance {p.name}: {e}"]

    problems: list[str] = []
    if prov.get("schema") != SCHEMA:
        problems.append(f"provenance schema {prov.get('schema')!r} != {SCHEMA!r}")
    if prov.get("model_key") != meta.get("model_key"):
        problems.append(f"provenance model_key {prov.get('model_key')!r} != reference "
                        f"{meta.get('model_key')!r}")
    if prov.get("platform") != platform:
        problems.append(f"provenance platform {prov.get('platform')!r} != {platform!r}")
    if prov.get("contract_hash") != meta.get("contract_hash"):
        problems.append(f"provenance contract_hash {prov.get('contract_hash')} != "
                        f"reference {meta.get('contract_hash')}")
    w_prov = prov.get("weights_fp32_std_digest")
    w_ref = meta.get("weights_fp32_std_digest")
    if not w_prov:
        problems.append("provenance carries NO weights_fp32_std_digest")
    elif w_prov != w_ref:
        problems.append(f"provenance weights {w_prov} != reference meta {w_ref} — the "
                        "dump was made from DIFFERENT weights than the answer key")
    want_sha = prov.get("outputs_sha256")
    if not want_sha:
        problems.append("provenance carries NO outputs_sha256 — nothing binds it to "
                        "the npz")
    elif npz.exists() and _sha256(npz) != want_sha:
        problems.append(f"outputs_{platform}.npz bytes do not match the provenance "
                        "outputs_sha256 — the dump changed after it was stamped")
    return problems
