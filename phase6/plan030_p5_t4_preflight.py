"""P5-T4 GPU-E preflight (CPU-only): executed module manifest, packet/contract/
schedule verification, authorization boundaries, run-root prefix pins, and the
owner-receipt launch gate.

Nothing here authorizes CUDA, model load, GRPO training, provider calls, T5
holdout access, commit, or push. ``execution_authorized`` stays ``false`` in the
frozen request packet; any launch path additionally requires an owner receipt
whose file path and SHA-256 must both match, and which binds the packet self
hash, the executed module manifest, and the run-root prefix constraint.

Imports are stdlib + phase6 CPU modules only; no GPU/runtime code is imported
at module import time.

CLI::

    python -m phase6.plan030_p5_t4_preflight check
    python -m phase6.plan030_p5_t4_preflight write-manifest
    python -m phase6.plan030_p5_t4_preflight verify [--owner-receipt ... --owner-receipt-sha256 ...]

Exit codes: 0 = pass; 1 = failed preflight/verify; 2 = NOT_AUTHORIZED (launch
path refused without a valid owner receipt).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import phase6.plan030_p5_t4_contract as contract
import phase6.plan030_p5_t4_packet as packet
import phase6.plan030_p5_t4_schedule as schedule
from phase6.plan030_p3_t6_common import (
    P3T6Error,
    file_sha256,
    is_commit,
    is_sha256,
    sha256_bytes,
)
from phase6.plan030_receipt_binding import (
    compute_module_manifest,
    validate_run_root_fields,
    verify_module_manifest,
)

SCHEMA_VERSION = 1
TASK_ID = contract.TASK_ID
PACKET_ID = packet.PACKET_ID

NOT_AUTHORIZED = "NOT_AUTHORIZED"
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_NOT_AUTHORIZED = 2


class P5T4PreflightError(RuntimeError):
    """Fail-closed preflight error (also raised for NOT_AUTHORIZED refusals)."""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise P5T4PreflightError(message)


# Rule 15 / smoke ceiling: a sub-batch smoke must stay <= 8 episodes per shard.
SMOKE_CEILING_EPISODES_PER_SHARD = 8
# Phase C (rule15_episode_path_smoke) caps the whole smoke at 8 shards x 8 eps.
PHASE_C_EPISODES_MAX_ALLOWED = SMOKE_CEILING_EPISODES_PER_SHARD * 8

DEFAULT_EVIDENCE_DIR = contract.REPO_ROOT / "phase6/artifacts/plan030_p5_t4_preflight_evidence"
DEFAULT_MANIFEST_PATH = DEFAULT_EVIDENCE_DIR / "executed_module_manifest.json"

# Environment gates required by every launch path (mirrored in the launcher).
ENV_OWNER_APPROVAL = "PLAN030_P5_T4_OWNER_APPROVAL"
ENV_LAUNCH_APPROVAL = "PLAN030_P5_T4_LAUNCH_APPROVAL"

# ---------------------------------------------------------------------------
# Rule 2 — explicit executed module set for the P5-T4 CPU stack + runtime
# train path. Committed explicit list only. No globs. Fail closed if a listed
# path is missing. Includes train_driver + monitor (CPU contract layer);
# live GPU GRPO still requires owner receipt + dual env gates.
# ---------------------------------------------------------------------------

P5_T4_EXECUTED_MODULE_RELS: tuple[str, ...] = (
    # T4 CPU stack: contract / schedule / packet / train_driver / monitor / preflight
    "phase6/plan030_p5_t4_contract.py",
    "phase6/plan030_p5_t4_schedule.py",
    "phase6/plan030_p5_t4_packet.py",
    "phase6/plan030_p5_t4_train_driver.py",
    "phase6/plan030_p5_t4_monitor.py",
    "phase6/plan030_p5_t4_preflight.py",
    "phase6/plan030_receipt_binding.py",
    "phase6/plan030_p3_t6_common.py",
    # Runtime enforcement modules (identity / membership / receipt / runtime)
    "phase6/plan030_p2_corrected_identity.py",
    "phase6/plan030_p2_corrected_membership.py",
    "phase6/plan030_p2_corrected_receipt.py",
    "phase6/plan030_p2_corrected_runtime.py",
    # Phase D adapter: schedule-derived exact manifest + runtime gate (CPU)
    "phase6/plan030_p5_t4_phase_d.py",
    # Phase E1 adapter: formal wave steps 1–100 exact manifest + runtime gate
    "phase6/plan030_p5_t4_phase_e1.py",
    "phase6/plan030_p5_t4_phase_e2.py",
    "phase6/plan030_p5_t4_phase_e3.py",
    "phase6/plan030_p5_t4_phase_e4.py",
    "phase6/plan030_p5_t4_phase_e5.py",
    # Historical ART train path executed by Phase D/E1 (train_grpo / minloop
    # launcher / model config / simulator / sampler / stability layers).
    "phase6/art/minloop_launcher.py",
    "phase6/art/train_grpo.py",
    "phase6/art/model_config.py",
    "phase6/art/sim_server.py",
    "phase6/art/rollout.py",
    "phase6/art/rl_task_pool.py",
    "phase6/art/scenario_sampler.py",
    "phase6/art/tier0_stability.py",
    "phase6/art/adjudicator_telemetry.py",
    "phase6/art/monitoring.py",
    "phase6/art/stage_timing.py",
    "phase6/art/learnability_pool.py",
    "phase6/art/learnability_pool_v2.py",
    # Imported by the ART train path (SR6 exact-manifest loader + task corpus)
    "phase6/sr6_c0_range80_manifest_loader.py",
    "phase6/free_rollout_eval.py",
    "phase6/s4r2_sr5_readiness.py",
    "phase3/data/convert_stream1_to_llamafactory.py",
    "phase3/data/build_manifest.py",
    # Live reward/adjudicator modules on the train path
    "src/agentic_gov/reward/adjudicator_limiter.py",
    "src/agentic_gov/reward/cache.py",
    "src/agentic_gov/verifier/adjudicator.py",
    # Phase D / E1 launcher shells (gated entry)
    "phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_d.sh",
    "phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e1.sh",
    "phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e2.sh",
    "phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e3.sh",
    "phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e4.sh",
    "phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_e5.sh",
    "scripts/phase6_full_grpo.sh",
    # Shared runtime package (episode runner / simulator backends / reward glue)
    "src/agentic_gov/runtime/__init__.py",
    "src/agentic_gov/runtime/batch_generate_queue.py",
    "src/agentic_gov/runtime/episode_runner.py",
    "src/agentic_gov/runtime/frozen_simulator_backend.py",
    "src/agentic_gov/runtime/http_simulator_backend.py",
    "src/agentic_gov/runtime/reward_glue.py",
    "src/agentic_gov/runtime/simulator_leak_monitor.py",
    "src/agentic_gov/runtime/tokenizer_config.py",
    "src/agentic_gov/runtime/tool_observation.py",
    "src/agentic_gov/runtime/vllm_backend.py",
    # Reward / sandbox / task / verifier modules on the runtime train path
    "src/agentic_gov/reward/config.py",
    "src/agentic_gov/reward/schemas.py",
    "src/agentic_gov/reward/v3_config_binding.py",
    "src/agentic_gov/sandbox/__init__.py",
    "src/agentic_gov/schemas/task.py",
    "src/agentic_gov/task_types/registry.py",
    "src/agentic_gov/verifier/nli.py",
)


def _require_sha256(value: Any, what: str) -> str:
    require(is_sha256(value), f"{what} must be 64-hex sha256")
    assert isinstance(value, str)
    return value


def _module_rels(module_rels: Sequence[str] | None) -> tuple[str, ...]:
    if module_rels is None:
        return P5_T4_EXECUTED_MODULE_RELS
    rels = tuple(module_rels)
    require(len(rels) > 0, "executed module set must be non-empty")
    require(len(set(rels)) == len(rels), "executed module set has duplicate paths")
    for rel in rels:
        require(
            isinstance(rel, str) and bool(rel) and not rel.startswith("/"),
            f"bad module rel: {rel}",
        )
        require(".." not in Path(rel).parts, f"module rel must not contain ..: {rel}")
    return rels


def _load_packet(packet_dir: Path | None) -> dict[str, Any]:
    packet_dir = packet_dir or packet.DEFAULT_PACKET_DIR
    path = packet_dir / "request_packet.json"
    require(path.is_file() and not path.is_symlink(), f"missing packet: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise P5T4PreflightError("request packet must be a JSON object")
    return data


# ---------------------------------------------------------------------------
# Executed module digest manifest (Rule 2)
# ---------------------------------------------------------------------------


def compute_t4_module_manifest(
    repo_root: Path | None = None,
    *,
    module_rels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Digest manifest for the declared T4 executed module set (fail closed)."""
    rels = _module_rels(module_rels)
    root = Path(repo_root) if repo_root is not None else contract.REPO_ROOT
    manifest = compute_module_manifest(root, module_rels=rels)
    return {
        "module_count": manifest["module_count"],
        "executed_module_digests": manifest["executed_module_digests"],
        "manifest_sha256": manifest["manifest_sha256"],
        "code_identity_source": manifest["code_identity_source"],
    }


def write_t4_module_manifest(
    repo_root: Path | None = None,
    *,
    module_rels: Sequence[str] | None = None,
    evidence_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute + persist the executed module manifest into the evidence dir."""
    evidence_dir = evidence_dir or DEFAULT_EVIDENCE_DIR
    rels = _module_rels(module_rels)
    manifest = compute_t4_module_manifest(repo_root, module_rels=rels)
    doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "packet_id": PACKET_ID,
        "code_identity_source": manifest["code_identity_source"],
        "module_count": manifest["module_count"],
        "manifest_sha256": manifest["manifest_sha256"],
        "executed_module_digests": manifest["executed_module_digests"],
    }
    evidence_dir.mkdir(parents=True, exist_ok=True)
    path = evidence_dir / "executed_module_manifest.json"
    path.write_text(
        json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {**doc, "path": str(path)}


def verify_t4_module_manifest(
    repo_root: Path | None = None,
    *,
    module_rels: Sequence[str] | None = None,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Fail closed unless the persisted manifest matches the working tree."""
    rels = _module_rels(module_rels)
    path = manifest_path or DEFAULT_MANIFEST_PATH
    require(path.is_file() and not path.is_symlink(), f"missing manifest: {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(doc, dict), "manifest must be an object")
    require(doc.get("task_id") == TASK_ID, "manifest task_id mismatch")
    require(doc.get("packet_id") == PACKET_ID, "manifest packet_id mismatch")
    receipt_like = {
        "executed_module_manifest_sha256": doc.get("manifest_sha256"),
        "executed_module_digests": doc.get("executed_module_digests"),
    }
    root = Path(repo_root) if repo_root is not None else contract.REPO_ROOT
    verified = verify_module_manifest(receipt_like, root, module_rels=rels)
    return {
        "status": "PASS",
        "check": "executed_module_manifest",
        "module_count": verified["module_count"],
        "manifest_sha256": verified["manifest_sha256"],
        "code_identity_source": verified["code_identity_source"],
    }


# ---------------------------------------------------------------------------
# CPU preflight checks
# ---------------------------------------------------------------------------


def check_request_packet(packet_dir: Path | None = None) -> dict[str, Any]:
    """Packet self_sha verify + frozen pins + execution_authorized=false."""
    verified = packet.verify_packet(packet_dir=packet_dir)
    loaded = _load_packet(packet_dir)
    auth = loaded.get("authorization_boundaries", {})
    require(
        auth.get("execution_authorized") is False,
        "request packet must keep execution_authorized=false",
    )
    return {
        "status": "PASS",
        "check": "request_packet_self_sha",
        "self_sha256": verified["self_sha256"],
        "contract_self_sha256": verified["contract_self_sha256"],
        "schedule_sha256": verified["schedule_sha256"],
        "execution_authorized": False,
    }


def check_contract_and_schedule() -> dict[str, Any]:
    """Contract and schedule recompute verification via existing modules."""
    c = contract.verify_contract()
    s = schedule.verify_schedule()
    return {
        "status": "PASS",
        "check": "contract_and_schedule",
        "contract_self_sha256": c["self_sha256"],
        "schedule_sha256": s["schedule_sha256"],
        "schedule_n_groups": s["n_groups"],
    }


def check_membership_pins(repo_root: Path | None = None) -> dict[str, Any]:
    """Recompute membership data pins against frozen contract constants."""
    root = Path(repo_root) if repo_root is not None else contract.REPO_ROOT

    tasks_path = root / contract.MEMBERSHIP_TASKS_PATH
    require(tasks_path.is_file(), f"missing membership tasks: {tasks_path}")
    require(
        file_sha256(tasks_path) == contract.MEMBERSHIP_TASKS_SHA256,
        "membership tasks sha mismatch",
    )

    manifest_path = root / contract.MEMBERSHIP_MANIFEST_PATH
    require(manifest_path.is_file(), f"missing membership manifest: {manifest_path}")
    manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(isinstance(manifest_doc, dict), "membership manifest must be an object")
    declared = manifest_doc.get("self_sha256")
    body = {k: v for k, v in manifest_doc.items() if k != "self_sha256"}
    recomputed = sha256_bytes(
        json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    require(
        declared == recomputed == contract.MEMBERSHIP_MANIFEST_SELF_SHA256,
        "membership manifest self_sha mismatch",
    )

    classification_path = root / contract.CLASSIFICATION_MERGED_PATH
    require(classification_path.is_file(), f"missing classification: {classification_path}")
    require(
        file_sha256(classification_path) == contract.CLASSIFICATION_MERGED_SHA256,
        "classification sha mismatch",
    )

    b4_path = root / contract.B4_REPORT_PATH
    require(b4_path.is_file(), f"missing b4 report: {b4_path}")
    require(
        file_sha256(b4_path) == contract.B4_REPORT_SHA256,
        "b4 report sha mismatch",
    )
    return {
        "status": "PASS",
        "check": "membership_sha_pins",
        "membership_tasks_sha256": contract.MEMBERSHIP_TASKS_SHA256,
        "membership_manifest_self_sha256": contract.MEMBERSHIP_MANIFEST_SELF_SHA256,
        "classification_merged_sha256": contract.CLASSIFICATION_MERGED_SHA256,
        "b4_report_sha256": contract.B4_REPORT_SHA256,
    }


def check_run_root_prefix() -> dict[str, Any]:
    """Rule 3 — packet run_root_prefix must be a valid constraint."""
    loaded = _load_packet(None)
    prefix = loaded.get("identities", {}).get("run_root_prefix")
    require(
        isinstance(prefix, str) and prefix == contract.RUN_ROOT_PREFIX,
        f"packet run_root_prefix mismatch: got {prefix!r}, want {contract.RUN_ROOT_PREFIX!r}",
    )
    # Reuse the receipt_binding constraint validator on a one-field mapping.
    validate_run_root_fields({"run_root_prefix": prefix})
    return {
        "status": "PASS",
        "check": "run_root_prefix",
        "run_root_prefix": prefix,
    }


def check_smoke_ceiling() -> dict[str, Any]:
    """Smoke ceilings: <= 8 episodes/shard, phase C capped at 8 shards x 8."""
    auth = contract.AUTHORIZATION_CONTRACT
    per_shard = auth.get("smoke_episodes_per_shard_max")
    require(
        isinstance(per_shard, int) and per_shard <= SMOKE_CEILING_EPISODES_PER_SHARD,
        f"smoke_episodes_per_shard_max {per_shard!r} exceeds ceiling "
        f"{SMOKE_CEILING_EPISODES_PER_SHARD}",
    )
    loaded = _load_packet(None)
    phase_c: dict[str, Any] | None = next(
        (p for p in loaded.get("phase_ladder", []) if p.get("phase") == "C"),
        None,
    )
    if phase_c is None:
        raise P5T4PreflightError("phase C (rule15_episode_path_smoke) missing")
    max_episodes = phase_c.get("episodes_max")
    require(
        isinstance(max_episodes, int) and max_episodes <= PHASE_C_EPISODES_MAX_ALLOWED,
        f"phase C episodes_max {max_episodes!r} exceeds "
        f"{PHASE_C_EPISODES_MAX_ALLOWED} (8 shards x {SMOKE_CEILING_EPISODES_PER_SHARD})",
    )
    return {
        "status": "PASS",
        "check": "smoke_ceiling",
        "smoke_episodes_per_shard_max": per_shard,
        "phase_c_episodes_max": max_episodes,
    }


def run_preflight_check(
    packet_dir: Path | None = None,
    repo_root: Path | None = None,
    *,
    module_rels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run every CPU preflight check fail-closed; no launch is authorized here."""
    rels = _module_rels(module_rels)
    checks: list[dict[str, Any]] = [
        check_request_packet(packet_dir),
        check_contract_and_schedule(),
        check_membership_pins(repo_root),
        check_run_root_prefix(),
        check_smoke_ceiling(),
    ]
    manifest = compute_t4_module_manifest(repo_root, module_rels=rels)
    checks.append(
        {
            "status": "PASS",
            "check": "executed_module_set",
            "module_count": manifest["module_count"],
            "manifest_sha256": manifest["manifest_sha256"],
        }
    )
    return {
        "status": "PASS",
        "check": "plan030_p5_t4_preflight",
        "packet_self_sha256": checks[0]["self_sha256"],
        "execution_authorized": False,
        "launch_authorized": False,
        "launch_requires": "owner_receipt_path_and_sha",
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Owner receipt binding (launch gate)
# ---------------------------------------------------------------------------

# Fields a P5-T4 owner receipt must bind before any launch path proceeds.
REQUIRED_RECEIPT_FIELDS: tuple[str, ...] = (
    "schema_version",
    "task_id",
    "packet_id",
    "packet_self_sha256",
    "phase",
    "implementation_commit",
    "execution_authorized",
    "run_root_prefix",
    "executed_module_manifest_sha256",
    "executed_module_digests",
)


def _auth(message: str) -> P5T4PreflightError:
    """Wrap a launch-gate failure so the CLI maps it to NOT_AUTHORIZED (exit 2)."""
    return P5T4PreflightError(f"{NOT_AUTHORIZED}: {message}")


def verify_owner_receipt(
    receipt_path: Path | str,
    receipt_sha256: str,
    *,
    packet_dir: Path | None = None,
    repo_root: Path | None = None,
    module_rels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fail closed unless the receipt file exists, hashes correctly, and binds
    the packet self hash, the executed module manifest, and the run-root
    prefix constraint. ``execution_authorized`` must stay false in the packet;
    the receipt carries the owner's per-phase grant."""
    rels = _module_rels(module_rels)
    _require_sha256(receipt_sha256, "owner receipt sha256")
    path = Path(receipt_path)
    if not (path.is_file() and not path.is_symlink()):
        raise _auth(f"owner receipt must be a regular file: {path}")
    actual = file_sha256(path)
    if actual != receipt_sha256:
        raise _auth(f"owner receipt sha mismatch: got {actual}, want {receipt_sha256}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise _auth("owner receipt must be an object")
    missing = sorted(set(REQUIRED_RECEIPT_FIELDS) - set(doc))
    if missing:
        raise _auth(f"owner receipt missing fields: {missing}")

    if doc["task_id"] != TASK_ID:
        raise _auth("owner receipt task_id mismatch")
    if doc["packet_id"] != PACKET_ID:
        raise _auth("owner receipt packet_id mismatch")
    if not (isinstance(doc["execution_authorized"], bool) and doc["execution_authorized"] is True):
        raise _auth("owner receipt must grant execution_authorized=true for the phase")
    if not is_commit(doc["implementation_commit"]):
        raise _auth("implementation_commit must be 40-hex")

    verified_packet = packet.verify_packet(packet_dir=packet_dir)
    if doc["packet_self_sha256"] != verified_packet["self_sha256"]:
        raise _auth("owner receipt does not bind packet self_sha256")
    root = Path(repo_root) if repo_root is not None else contract.REPO_ROOT
    manifest_verified = verify_module_manifest(doc, root, module_rels=rels)
    if doc["run_root_prefix"] != contract.RUN_ROOT_PREFIX:
        raise _auth("owner receipt run_root_prefix mismatch vs contract")
    validate_run_root_fields({"run_root_prefix": doc["run_root_prefix"]})
    return {
        "status": "PASS",
        "check": "owner_receipt_binding",
        "receipt_path": str(path),
        "receipt_sha256": receipt_sha256,
        "packet_self_sha256": verified_packet["self_sha256"],
        "phase": doc["phase"],
        "manifest_sha256": manifest_verified["manifest_sha256"],
        "code_identity_source": manifest_verified["code_identity_source"],
        "run_root_prefix": doc["run_root_prefix"],
    }


def _env_gate(value: str | int, name: str) -> None:
    if not (isinstance(value, int) and value == 1) and str(value) != "1":
        raise P5T4PreflightError(f"{NOT_AUTHORIZED}: {name} != 1")


def launch_gate(
    *,
    owner_approval: str | int,
    launch_approval: str | int,
    i_have_owner_approval: bool,
    receipt_path: Path | str,
    receipt_sha256: str,
    packet_dir: Path | None = None,
    repo_root: Path | None = None,
    module_rels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Dual environment gate + owner flag + receipt binding, fail closed.

    Mirrors ``launch_p5_t4.sh``. Raises ``P5T4PreflightError`` carrying
    ``NOT_AUTHORIZED`` unless every gate passes.
    """
    _env_gate(owner_approval, ENV_OWNER_APPROVAL)
    _env_gate(launch_approval, ENV_LAUNCH_APPROVAL)
    if not i_have_owner_approval:
        raise P5T4PreflightError(f"{NOT_AUTHORIZED}: --i-have-owner-approval required")
    preflight = run_preflight_check(
        packet_dir=packet_dir, repo_root=repo_root, module_rels=module_rels
    )
    receipt_verified = verify_owner_receipt(
        receipt_path,
        receipt_sha256,
        packet_dir=packet_dir,
        repo_root=repo_root,
        module_rels=module_rels,
    )
    return {
        "status": "LAUNCH_AUTHORIZED_PREFLIGHT_ONLY",
        "check": "plan030_p5_t4_launch_gate",
        "packet_self_sha256": preflight["packet_self_sha256"],
        "execution_authorized": True,
        "receipt": receipt_verified,
    }


def _resolve_run_root_leaf(receipt_sha256: str, now_utc: datetime | str | None = None) -> str:
    """Deterministic Rule-3 leaf: <receipt_sha[:12]>-<UTC compact>."""
    dt = now_utc
    if isinstance(dt, str):
        parsed = datetime.fromisoformat(dt.replace("Z", "+00:00"))
        dt = parsed
    dt = (dt if dt is not None else datetime.now(UTC)).astimezone(UTC)
    return f"{receipt_sha256[:12]}-{dt.strftime('%Y%m%dT%H%M%SZ')}"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P5-T4 GPU-E preflight (CPU-only)")
    parser.add_argument("command", choices=["check", "write-manifest", "verify"])
    parser.add_argument("--packet-dir", type=Path, default=None)
    parser.add_argument("--evidence-dir", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--owner-receipt", type=Path, default=None)
    parser.add_argument("--owner-receipt-sha256", default=None)
    parser.add_argument("--now-utc", default=None, help="UTC compact/ISO for run-root leaf")
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "check":
            report = run_preflight_check(packet_dir=args.packet_dir, repo_root=args.repo_root)
            print(json.dumps(report, indent=2, sort_keys=True))
            return EXIT_OK
        if args.command == "write-manifest":
            result = write_t4_module_manifest(
                repo_root=args.repo_root, evidence_dir=args.evidence_dir
            )
            print(json.dumps(result, indent=2, sort_keys=True))
            return EXIT_OK
        # verify
        if args.owner_receipt is not None:
            if args.owner_receipt_sha256 is None:
                raise P5T4PreflightError(
                    f"{NOT_AUTHORIZED}: --owner-receipt requires --owner-receipt-sha256"
                )
            _require_sha256(args.owner_receipt_sha256, "owner receipt sha256")
            verified = verify_owner_receipt(
                args.owner_receipt,
                args.owner_receipt_sha256,
                packet_dir=args.packet_dir,
                repo_root=args.repo_root,
            )
            report = run_preflight_check(packet_dir=args.packet_dir, repo_root=args.repo_root)
            out = {
                "status": "PASS",
                "check": "plan030_p5_t4_verify",
                "preflight": report,
                "owner_receipt": verified,
                "run_root_leaf": _resolve_run_root_leaf(args.owner_receipt_sha256, args.now_utc),
            }
            print(json.dumps(out, indent=2, sort_keys=True))
            return EXIT_OK
        manifest_verified = verify_t4_module_manifest(
            repo_root=args.repo_root, manifest_path=args.manifest_path
        )
        report = run_preflight_check(packet_dir=args.packet_dir, repo_root=args.repo_root)
        out = {"status": "PASS", "check": "plan030_p5_t4_verify", "preflight": report}
        out.update(manifest_verified)
        print(json.dumps(out, indent=2, sort_keys=True))
        return EXIT_OK
    except P5T4PreflightError as exc:
        print(f"{NOT_AUTHORIZED}: {exc}" if NOT_AUTHORIZED in str(exc) else f"FAIL: {exc}")
        return EXIT_NOT_AUTHORIZED if NOT_AUTHORIZED in str(exc) else EXIT_FAILED
    except (
        P3T6Error,
        contract.P5T4ContractError,
        schedule.P5T4ScheduleError,
        packet.P5T4PacketError,
    ) as exc:
        print(f"FAIL: {exc}")
        return EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
