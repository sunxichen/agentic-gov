"""Build the two distinct canonical receipts required by the P2 GPU-1 adapter.

The S2.4 receipt binds its immutable *legacy* S2.4 task packet.  The combined
receipt separately binds the combined packet and the exact SHA-256 of that child
receipt.  Receipt files contain identities only and this helper rejects
credential-like fields rather than storing them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from phase6 import plan030_p2_gpu1_adapter as adapter
from phase6 import plan030_p2_s3_probe_executor as s3_executor
from phase6 import plan030_p2_s3_probe_freeze as s3_freeze
from phase6 import plan030_s24_simulator_smoke_executor as s24_executor
from phase6.plan030_s24_simulator_smoke_freeze import DEFAULT_DATA_DIR as S24_DATA_DIR

REPO_ROOT = Path(__file__).resolve().parents[1]
S24_PACKET = REPO_ROOT / "phase6/cuda-packets/PLAN030-S24-SIMULATOR-SMOKE/task_packet.md"
COMBINED_PACKET = REPO_ROOT / "phase6/cuda-packets/PLAN030-P2-GPU1-S24-S3/task_packet.md"


class P2Gpu1ReceiptError(RuntimeError):
    """Receipt inputs are malformed, unsafe, or conflict with existing records."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise P2Gpu1ReceiptError(message)


def _sha_file(path: Path) -> str:
    _require(path.is_file() and not path.is_symlink(), f"required regular file missing: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _identity(value: Any, label: str) -> dict[str, Any]:
    _require(isinstance(value, dict), f"{label} must be an object")
    _require(isinstance(value.get("id"), str) and value["id"], f"{label}.id missing")
    _require(_is_sha(value.get("sha256")), f"{label}.sha256 malformed")
    return dict(value)


def _no_credentials(value: Any) -> None:
    forbidden = {"token", "secret", "api_key", "apikey", "password", "credential"}
    if isinstance(value, dict):
        _require(not any(str(key).lower() in forbidden for key in value), "receipt may not contain credentials")
        for item in value.values():
            _no_credentials(item)
    elif isinstance(value, list):
        for item in value:
            _no_credentials(item)


def _write_no_overwrite(path: Path, value: dict[str, Any]) -> str:
    _no_credentials(value)
    payload = s3_freeze.canonical(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        _require(path.is_file() and path.read_bytes() == payload, "refusing conflicting receipt overwrite")
    else:
        path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def build_receipts(
    *,
    s24_path: Path,
    combined_path: Path,
    implementation_commit: str,
    run_root: str,
    model_identity: dict[str, Any] | None = None,
    simulator_identity: dict[str, Any] | None = None,
    gpu_requirement: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Materialize both exact receipt schemas after the owner supplies identities.

    This only constructs deterministic canonical declaration files; authorization
    remains the owner's responsibility and no secret or credential is accepted.
    """

    _require(bool(re.fullmatch(r"[0-9a-f]{40}", implementation_commit)), "commit must be full lowercase SHA-1")
    _require(isinstance(run_root, str) and bool(run_root), "run root missing")
    contract = s3_executor.load_contract()
    combined = s3_executor._receipt_expected(
        contract, commit=implementation_commit, packet_sha256=_sha_file(COMBINED_PACKET)
    )
    canonical_identities = adapter.canonical_child_identities(combined)
    if model_identity is not None:
        _require(
            _identity(model_identity, "model identity") == canonical_identities["model_identity"],
            "model identity must be the canonical C15 served-tree identity",
        )
    if simulator_identity is not None:
        _require(
            _identity(simulator_identity, "simulator identity")
            == canonical_identities["simulator_identity"],
            "simulator identity must be the canonical frozen aggregate",
        )
    s24_freeze_path = S24_DATA_DIR / "smoke_freeze.json"
    s24_freeze = json.loads(s24_freeze_path.read_bytes())
    _require(isinstance(s24_freeze, dict), "S2.4 freeze malformed")
    s24_receipt = {
        "status": s24_executor.OWNER_STATUS,
        "commit": implementation_commit,
        "packet_sha256": _sha_file(S24_PACKET),
        "freeze_sha256": s24_freeze.get("freeze_sha256"),
        "task_count": 20,
        "scope": s24_executor.APPROVAL_SCOPE,
        **canonical_identities,
    }
    s24_sha = _write_no_overwrite(s24_path, s24_receipt)
    combined.update(
        {
            "s24_approval_receipt_sha256": s24_sha,
            "run_root": run_root,
            "resume_rule": "exact identity only; canonical per-episode rows; duplicates and mixed outputs fail closed",
            "stop_conditions": [
                "S2.4 strict report failure",
                "S2.4 residual GPU process",
                "S3 strict report failure",
                "S3 residual GPU process",
            ],
            "gpu_requirement": gpu_requirement or {"class": "two_rtx_4090_class"},
        }
    )
    combined_sha = _write_no_overwrite(combined_path, combined)
    return {"s24_receipt_sha256": s24_sha, "combined_receipt_sha256": combined_sha}


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s24-receipt", type=Path, required=True)
    parser.add_argument("--combined-receipt", type=Path, required=True)
    parser.add_argument("--implementation-commit", required=True)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--model-identity")
    parser.add_argument("--simulator-identity")
    parser.add_argument("--gpu-requirement", default='{"class":"two_rtx_4090_class"}')
    args = parser.parse_args(argv)
    try:
        model = None if args.model_identity is None else json.loads(args.model_identity)
        simulator = None if args.simulator_identity is None else json.loads(args.simulator_identity)
        gpu = json.loads(args.gpu_requirement)
    except json.JSONDecodeError as exc:
        raise P2Gpu1ReceiptError("identity arguments must be JSON objects") from exc
    _require(isinstance(gpu, dict), "GPU requirement must be an object")
    print(
        json.dumps(
            build_receipts(
                s24_path=args.s24_receipt,
                combined_path=args.combined_receipt,
                implementation_commit=args.implementation_commit,
                run_root=args.run_root,
                model_identity=model,
                simulator_identity=simulator,
                gpu_requirement=gpu,
            ),
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
