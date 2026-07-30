"""P3-T6 CPU-only receipt, preflight, and identity gates.

Hard-stops before any backend/CUDA/model import. Owner must supply an exact
receipt before GPU-A execution (separately gated; this module never launches).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p3_t6_common import (
    C15_CHECKPOINT_CONTENT_SHA256,
    C15_MERGED_AGENT_PATH,
    C15_SERVED_MERGED_TREE_SHA256,
    DEFAULT_DATA_DIR,
    DEFAULT_EVIDENCE_DIR,
    DEFAULT_PACKET_DIR,
    EPISODE_CEILING_NORMAL,
    FIXED_INTERPRETER,
    FREEZE_ID,
    LEARNING_RATE,
    LEARNING_RATE_MAX,
    NUM_EPOCHS,
    PATCH_ROW_COUNT,
    PROGRAM_ID,
    REPO_ROOT,
    REWARD_BINDING_ID,
    REWARD_CONFIG_SHA256,
    SIMULATOR_BASE,
    SIMULATOR_LORA,
    TASK_ID,
    P3T6Error,
    canonical,
    file_sha256,
    is_commit,
    is_sha256,
    read_json,
    require,
    sha256_bytes,
)

DEFAULT_EVIDENCE_HASHES = DEFAULT_EVIDENCE_DIR / "hashes.json"

# Exact packet-data paths that must match evidence digests before any GPU step.
REQUIRED_PACKET_DIGEST_RELS: tuple[str, ...] = (
    "training_composition_288.jsonl",
    "training_composition_meta.json",
    "lora_training_config.json",
    "reuse_audit.json",
    "identity_manifest.json",
    "schedule_manifest.json",
    "packet_freeze.json",
    "schedules/c15_fwrp_probe_k8_schedule.jsonl",
    "schedules/c15_fwrp_hardval_k8_schedule.jsonl",
    "schedules/c15_fwrp_surface_k8_schedule.jsonl",
    "schedules/c15_fwrp_absent_k8_schedule.jsonl",
    "schedules/c15_hardval_k8_schedule.jsonl",
    "schedules/c15_surface_k8_schedule.jsonl",
    "schedules/c15_absent_k8_schedule.jsonl",
)


def load_expected_packet_digests(hashes_path: Path) -> dict[str, str]:
    """Load expected digests from frozen evidence hashes.json (launch-time pin)."""
    path = Path(hashes_path)
    require(path.is_file() and not path.is_symlink(), f"evidence hashes missing: {path}")
    payload = read_json(path)
    files_raw = payload.get("files")
    require(isinstance(files_raw, Mapping), "evidence hashes.json missing files map")
    assert isinstance(files_raw, Mapping)
    expected: dict[str, str] = {}
    for rel in REQUIRED_PACKET_DIGEST_RELS:
        digest = files_raw.get(rel)
        require(is_sha256(digest), f"evidence hashes missing/invalid digest for {rel}")
        assert isinstance(digest, str)
        expected[rel] = digest
    return expected


def verify_packet_data_digests(
    *,
    data_dir: Path,
    expected_digests: Mapping[str, str],
) -> dict[str, str]:
    """Fail closed if any required packet-data file drifts from the expected SHA-256."""
    data_dir = Path(data_dir)
    require(data_dir.is_dir(), f"packet data dir missing: {data_dir}")
    verified: dict[str, str] = {}
    for rel in REQUIRED_PACKET_DIGEST_RELS:
        require(rel in expected_digests, f"expected digests missing entry: {rel}")
        path = data_dir / rel
        require(path.is_file() and not path.is_symlink(), f"required packet file missing: {rel}")
        actual = file_sha256(path)
        expected = expected_digests[rel]
        require(
            actual == expected,
            f"packet data digest mismatch for {rel}: expected {expected}, got {actual}",
        )
        verified[rel] = actual
    require(len(verified) == len(REQUIRED_PACKET_DIGEST_RELS), "digest verification count drift")
    return verified


def resolve_expected_packet_digests(
    *,
    receipt: Mapping[str, Any],
    evidence_hashes_path: Path,
) -> tuple[dict[str, str], str]:
    """Prefer receipt-bound digests when present; else freeze evidence hashes.json."""
    receipt_digests = receipt.get("packet_data_digests")
    if isinstance(receipt_digests, Mapping) and receipt_digests:
        expected: dict[str, str] = {}
        for rel in REQUIRED_PACKET_DIGEST_RELS:
            digest = receipt_digests.get(rel)
            require(is_sha256(digest), f"receipt packet_data_digests missing/invalid for {rel}")
            assert isinstance(digest, str)
            expected[rel] = digest
        return expected, "receipt.packet_data_digests"

    # Optional pin of the evidence ledger file itself.
    expected = load_expected_packet_digests(evidence_hashes_path)
    ledger_sha = file_sha256(Path(evidence_hashes_path))
    claimed = receipt.get("evidence_hashes_sha256")
    if claimed is not None:
        require(is_sha256(claimed), "receipt evidence_hashes_sha256 malformed")
        require(
            claimed == ledger_sha,
            f"evidence hashes.json digest mismatch: expected {claimed}, got {ledger_sha}",
        )
    return expected, f"evidence_hashes:{Path(evidence_hashes_path).as_posix()}"


def packet_sha256(*, packet_dir: Path = DEFAULT_PACKET_DIR) -> str:
    root = Path(packet_dir)
    require(root.is_dir(), f"packet dir missing: {root}")
    files = sorted(p for p in root.iterdir() if p.is_file() and not p.is_symlink())
    names = {p.name for p in files}
    require(
        {"task_packet.md", "launch_gpua_fwrp.sh", "sync_and_preflight.sh"}.issubset(names),
        f"packet inventory incomplete: {sorted(names)}",
    )
    return sha256_bytes(canonical({p.name: file_sha256(p) for p in files}))


def build_owner_receipt_template(
    *,
    implementation_commit: str = "TODO_OWNER_FULL_CLEAN_COMMIT",
    run_root: str = "TODO_OWNER_RUN_ROOT",
    data_dir: Path = DEFAULT_DATA_DIR,
) -> dict[str, Any]:
    freeze = read_json(Path(data_dir) / "packet_freeze.json")
    reuse = read_json(Path(data_dir) / "reuse_audit.json")
    composition_sha = file_sha256(Path(data_dir) / "training_composition_288.jsonl")
    core = {
        "schema_version": 1,
        "receipt_id": "PLAN030-P3-GPUA-FWRP-OWNER-RECEIPT-V1",
        "status": "TEMPLATE_NOT_OWNER_APPROVED",
        "owner_compute_approved": False,
        "execution_authorized": False,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "freeze_id": FREEZE_ID,
        "implementation_commit": implementation_commit,
        "run_root": run_root,
        "packet_dir": "phase6/cuda-packets/PLAN030-P3-GPUA-FWRP",
        "packet_sha256": "TODO_AFTER_PACKET_FILES_WRITTEN",
        "freeze_contract_sha256": freeze["freeze_contract_sha256"],
        "reuse_audit_sha256": reuse["audit_sha256"],
        "training_composition_sha256": composition_sha,
        "evidence_hashes_path": "phase6/artifacts/plan030_p3_t6_evidence/hashes.json",
        "evidence_hashes_sha256": (
            file_sha256(DEFAULT_EVIDENCE_HASHES)
            if DEFAULT_EVIDENCE_HASHES.is_file()
            else "TODO_AFTER_EVIDENCE_WRITTEN"
        ),
        "packet_data_digest_rels": list(REQUIRED_PACKET_DIGEST_RELS),
        "episode_ceiling": freeze["episode_ceiling"]["new_episode_ceiling"],
        "probe_c15_reuse": True,
        "training": {
            "row_count": PATCH_ROW_COUNT,
            "num_epochs": NUM_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "learning_rate_max": LEARNING_RATE_MAX,
            "starting_checkpoint": "C15",
            "output_checkpoint": "C15-FWRP",
        },
        "eval_budget": {
            "c15_fwrp_episodes": 1888,
            "c15_refresh_episodes": 1632,
            "probe_c15_new_episodes": 0,
            "total_new_episodes": EPISODE_CEILING_NORMAL,
        },
        "resource_gates": {
            "hardware_max": "up_to_2x_NVIDIA_GeForce_RTX_4090",
            "training_wall_clock_hours_max": 1.5,
            "evaluation_wall_clock_hours_max": 4.0,
            "total_wall_clock_hours_max": 5.5,
        },
        "c15_identity": {
            "adapter_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            "merged_agent_path": C15_MERGED_AGENT_PATH,
            "served_merged_tree_sha256": C15_SERVED_MERGED_TREE_SHA256,
            "tokenizer_identity_sha256": "TODO_OWNER_MEASURED",
            "tokenizer_chat_template_sha256": "TODO_OWNER_MEASURED",
        },
        "simulator_identity": {
            "base_path": SIMULATOR_BASE,
            "lora_path": SIMULATOR_LORA,
            "base_tree_sha256": "TODO_OWNER_MEASURED",
            "lora_tree_sha256": "TODO_OWNER_MEASURED",
        },
        "reward_v3": {
            "binding_id": REWARD_BINDING_ID,
            "config_sha256": REWARD_CONFIG_SHA256,
        },
        "interpreter_identity": {
            "resolved_path": FIXED_INTERPRETER,
            "sha256": "TODO_OWNER_MEASURED",
        },
        "external_provider_call_budget": 0,
        "provider_fallback": 0,
        "resume_rule": (
            "exact receipt SHA + run root + freeze + composition + schedule hashes; "
            "no overwrite or mixed resume"
        ),
        "hard_stop_conditions": [
            "policy_or_checkpoint_or_schedule_identity_drift",
            "eval_gradient_intersection",
            "surface_mislabeled_as_semantic_heldout",
            "provider_call_or_fallback",
            "gpu_not_idle_before_launch",
            "residual_gpu_process_after_exit",
            "wall_clock_exceeded",
            "episode_ceiling_exceeded",
        ],
        "authorization_scope": "PLAN030_P3_GPUA_C15_TO_C15_FWRP_TRAIN_AND_PATCH_EVAL_ONLY",
        "not_authorized": [
            "Bridge-32",
            "GRPO",
            "C20-FWRP",
            "C25-FWRP",
            "provider_calls",
            "full_hard_val_v2",
            "hyperparameter_search",
            "extra_patch_epoch_without_new_receipt",
        ],
    }
    return core


def validate_owner_receipt(receipt: Mapping[str, Any], *, packet_sha: str) -> None:
    require(receipt.get("status") == "OWNER_APPROVED", "receipt status is not OWNER_APPROVED")
    require(receipt.get("owner_compute_approved") is True, "owner_compute_approved must be true")
    require(receipt.get("execution_authorized") is True, "execution_authorized must be true")
    require(is_commit(receipt.get("implementation_commit")), "implementation_commit must be 40-hex")
    require(
        isinstance(receipt.get("run_root"), str) and receipt["run_root"].startswith("/"), "run_root"
    )
    require(receipt.get("packet_sha256") == packet_sha, "packet_sha256 mismatch")
    require(is_sha256(receipt.get("freeze_contract_sha256")), "freeze hash missing")
    require(receipt.get("episode_ceiling") == EPISODE_CEILING_NORMAL, "episode ceiling drift")
    training_raw = receipt.get("training")
    require(isinstance(training_raw, Mapping), "training block required")
    assert isinstance(training_raw, Mapping)
    training = dict(training_raw)
    require(training.get("row_count") == PATCH_ROW_COUNT, "row_count must be 288")
    require(training.get("num_epochs") == NUM_EPOCHS, "epochs must be 1")
    require(float(training.get("learning_rate", 99)) <= LEARNING_RATE_MAX, "LR exceeds cap")
    require(receipt.get("external_provider_call_budget") == 0, "provider budget must be 0")
    require(receipt.get("provider_fallback") == 0, "provider fallback must be 0")
    c15_raw = receipt.get("c15_identity")
    require(isinstance(c15_raw, Mapping), "c15_identity required")
    assert isinstance(c15_raw, Mapping)
    c15 = dict(c15_raw)
    require(is_sha256(c15.get("tokenizer_identity_sha256")), "tokenizer identity TODO")
    require(c15.get("adapter_content_sha256") == C15_CHECKPOINT_CONTENT_SHA256, "C15 adapter drift")
    sim_raw = receipt.get("simulator_identity")
    require(isinstance(sim_raw, Mapping), "simulator_identity required")
    assert isinstance(sim_raw, Mapping)
    sim = dict(sim_raw)
    require(is_sha256(sim.get("base_tree_sha256")), "simulator base tree TODO")
    require(is_sha256(sim.get("lora_tree_sha256")), "simulator lora tree TODO")
    interp_raw = receipt.get("interpreter_identity")
    require(isinstance(interp_raw, Mapping), "interpreter_identity required")
    assert isinstance(interp_raw, Mapping)
    interp = dict(interp_raw)
    require(interp.get("resolved_path") == FIXED_INTERPRETER, "interpreter path drift")
    require(is_sha256(interp.get("sha256")), "interpreter sha TODO")


def _git_clean_commit() -> str:
    head = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    require(is_commit(head), "HEAD is not a full commit")
    status = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=all"],
        text=True,
    )
    require(status.strip() == "", "working tree is not clean")
    return head


def assert_gpu_idle() -> dict[str, Any]:
    """Pre-launch / post-exit zero residual GPU compute check (no model import)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except FileNotFoundError as exc:
        raise P3T6Error("nvidia-smi unavailable for GPU idle check") from exc
    except subprocess.CalledProcessError as exc:
        raise P3T6Error(f"nvidia-smi failed: {exc.output}") from exc
    active = [line.strip() for line in out.splitlines() if line.strip()]
    require(not active, f"GPU not idle; residual compute PIDs: {active}")
    return {"status": "GPU_IDLE", "active_pids": []}


def cpu_preflight(
    *,
    receipt_path: Path,
    receipt_sha256: str,
    expected_run_root: Path,
    data_dir: Path = DEFAULT_DATA_DIR,
    packet_dir: Path = DEFAULT_PACKET_DIR,
    evidence_hashes_path: Path = DEFAULT_EVIDENCE_HASHES,
    require_clean_git: bool = True,
    check_gpu: bool = True,
) -> dict[str, Any]:
    """All gates before any backend import. Never loads models or CUDA libraries."""
    receipt_path = Path(receipt_path)
    require(
        receipt_path.is_file() and not receipt_path.is_symlink(), "receipt must be regular file"
    )
    actual_sha = file_sha256(receipt_path)
    require(actual_sha == receipt_sha256, "receipt SHA mismatch")
    receipt = json.loads(receipt_path.read_bytes())
    require(isinstance(receipt, dict), "receipt must be object")

    pkt = packet_sha256(packet_dir=packet_dir)
    validate_owner_receipt(receipt, packet_sha=pkt)

    freeze = read_json(Path(data_dir) / "packet_freeze.json")
    require(
        receipt["freeze_contract_sha256"] == freeze["freeze_contract_sha256"],
        "receipt freeze hash mismatch",
    )
    require(receipt["run_root"] == str(expected_run_root), "run_root mismatch")

    composition = Path(data_dir) / "training_composition_288.jsonl"
    require(composition.is_file(), "composition missing")
    lines = composition.read_bytes().splitlines()
    require(len(lines) == PATCH_ROW_COUNT, "composition not 288 rows")

    # F-T7-01: bind exact digests of composition/config/schedules before any GPU step.
    expected_digests, digest_source = resolve_expected_packet_digests(
        receipt=receipt,
        evidence_hashes_path=Path(evidence_hashes_path),
    )
    verified_digests = verify_packet_data_digests(
        data_dir=Path(data_dir),
        expected_digests=expected_digests,
    )
    # Cross-check receipt-level composition/reuse pins when present.
    if is_sha256(receipt.get("training_composition_sha256")):
        require(
            verified_digests["training_composition_288.jsonl"]
            == receipt["training_composition_sha256"],
            "receipt training_composition_sha256 mismatch vs data file",
        )
    if is_sha256(receipt.get("reuse_audit_sha256")):
        reuse = read_json(Path(data_dir) / "reuse_audit.json")
        require(
            receipt["reuse_audit_sha256"] == reuse["audit_sha256"],
            "receipt reuse_audit_sha256 mismatch vs reuse_audit.json audit_sha256 field",
        )
        require(
            verified_digests["reuse_audit.json"]
            == file_sha256(Path(data_dir) / "reuse_audit.json"),
            "reuse_audit file digest internal inconsistency",
        )

    head = _git_clean_commit() if require_clean_git else receipt["implementation_commit"]
    require(head == receipt["implementation_commit"], "implementation_commit does not match HEAD")

    gpu = assert_gpu_idle() if check_gpu else {"status": "GPU_CHECK_SKIPPED"}

    report = {
        "schema_version": 1,
        "status": "CPU_PREFLIGHT_PASS_EXECUTION_STILL_OWNER_GATED_BY_LAUNCHER",
        "program": PROGRAM_ID,
        "implementation_commit": head,
        "receipt_sha256": receipt_sha256,
        "packet_sha256": pkt,
        "freeze_contract_sha256": freeze["freeze_contract_sha256"],
        "episode_ceiling": receipt["episode_ceiling"],
        "packet_data_digest_source": digest_source,
        "packet_data_digests_verified": verified_digests,
        "packet_data_digest_count": len(verified_digests),
        "gpu_idle": gpu,
        "backend_import": False,
        "model_load": False,
        "cuda": False,
        "sft": False,
        "k8": False,
        "execution_authorized": False,
    }
    report["preflight_sha256"] = sha256_bytes(canonical(report))
    return report


def refuse_execution_without_owner() -> None:
    raise P3T6Error(
        "GPU-A execution is not authorized by the CPU packet alone. "
        "Owner must issue an exact receipt and set the launch environment gate."
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P3-T6 CPU preflight / receipt tools")
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("receipt-template")
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p = sub.add_parser("cpu-preflight")
    p.add_argument("--owner-receipt", type=Path, required=True)
    p.add_argument("--owner-receipt-sha256", required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--packet-dir", type=Path, default=DEFAULT_PACKET_DIR)
    p.add_argument(
        "--evidence-hashes",
        type=Path,
        default=DEFAULT_EVIDENCE_HASHES,
        help="Frozen evidence hashes.json used to bind packet-data digests (F-T7-01)",
    )
    p.add_argument("--skip-git", action="store_true")
    p.add_argument("--skip-gpu", action="store_true")
    v = sub.add_parser("verify-packet-digests")
    v.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    v.add_argument("--evidence-hashes", type=Path, default=DEFAULT_EVIDENCE_HASHES)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.cmd == "receipt-template":
        value = build_owner_receipt_template(data_dir=args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(canonical(value))
        print(file_sha256(args.output))
        return 0
    if args.cmd == "verify-packet-digests":
        expected = load_expected_packet_digests(args.evidence_hashes)
        verified = verify_packet_data_digests(data_dir=args.data_dir, expected_digests=expected)
        print(
            canonical(
                {
                    "status": "PACKET_DATA_DIGESTS_MATCH",
                    "count": len(verified),
                    "digests": verified,
                    "execution_authorized": False,
                }
            ).decode(),
            end="",
        )
        return 0
    if args.cmd == "cpu-preflight":
        report = cpu_preflight(
            receipt_path=args.owner_receipt,
            receipt_sha256=args.owner_receipt_sha256,
            expected_run_root=args.run_root,
            data_dir=args.data_dir,
            packet_dir=args.packet_dir,
            evidence_hashes_path=args.evidence_hashes,
            require_clean_git=not args.skip_git,
            check_gpu=not args.skip_gpu,
        )
        print(canonical(report).decode(), end="")
        return 0
    refuse_execution_without_owner()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
