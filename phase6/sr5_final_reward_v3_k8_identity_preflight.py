"""CPU-only owner packet builder for the final Reward-v3 390×K8 execution.

This module reads only immutable historical summaries and local source bytes.
It neither imports a CUDA backend nor executes a device/provider command.  The
packet it produces is deliberately BLOCKED: historical identities describe an
intended deployment and must be re-measured at the execution host.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from phase6.sr5_final_reward_v3_k8_runtime import (
    EXPECTED_BINDING_ID,
    EXPECTED_CONFIG_SHA256,
    EXPECTED_FREEZE_SHA256,
    OWNER_MONITORED_NO_TOTAL_CAP,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE0_MANIFEST = REPO_ROOT / (
    "phase6/artifacts/s4r2_sr5_combined_k8_stage0_evidence/"
    "stage0_v3_20260723_080323/remote_identity_manifest.json"
)
STAGE1_RECEIPT = REPO_ROOT / (
    "phase6/artifacts/s4r2_sr5_combined_k8_stage1_evidence/"
    "stage1_20260723_0808/owner_execution_receipt.json"
)
STAGE1_LEASE = REPO_ROOT / (
    "phase6/artifacts/s4r2_sr5_combined_k8_stage1_evidence/"
    "stage1_20260723_0808/gpu_lease.json"
)
STAGE1_SHARD0 = REPO_ROOT / (
    "phase6/artifacts/s4r2_sr5_combined_k8_stage1_evidence/"
    "stage1_20260723_0808/shard0/free_rollout_report.json"
)
STAGE1_SHARD1 = REPO_ROOT / (
    "phase6/artifacts/s4r2_sr5_combined_k8_stage1_evidence/"
    "stage1_20260723_0808/shard1/free_rollout_report.json"
)

HISTORICAL_EPISODES = 960
HISTORICAL_LEASE_SECONDS = 2_766  # 2026-07-23T08:12:56Z through 08:59:02Z
FINAL_EPISODES = 3_120
TURN_CEILING = 15
CHECKPOINT_INTERVAL_SECONDS = 900
RECOMMENDED_HARD_CAP_SECONDS = 14_400  # historical estimate only; not an authorization


class IdentityPreflightError(RuntimeError):
    """Historical evidence is malformed or cannot support a conservative packet."""


def _canonical(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_sha(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IdentityPreflightError(f"invalid historical evidence: {path}") from exc
    if not isinstance(value, dict):
        raise IdentityPreflightError(f"historical evidence is not an object: {path}")
    return value


def _parse_utc(value: Any) -> datetime:
    if not isinstance(value, str):
        raise IdentityPreflightError("historical lease timestamp is absent")
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def _code_hashes() -> dict[str, str]:
    paths = {
        "runner_adapter_sha256": REPO_ROOT / "phase6/sr5_final_reward_v3_k8_runtime.py",
        "analyzer_sha256": REPO_ROOT / "phase6/sr5_final_reward_v3_k8_analyzer.py",
        "identity_preflight_sha256": Path(__file__),
        "reward_terminal_sha256": REPO_ROOT / "src/agentic_gov/reward/terminal.py",
        "reward_complete_sha256": REPO_ROOT / "src/agentic_gov/reward/complete.py",
        "reward_v3_binding_sha256": REPO_ROOT / "src/agentic_gov/reward/v3_config_binding.py",
    }
    return {name: _file_sha(path) for name, path in paths.items()}


def historical_identity_facts() -> dict[str, Any]:
    """Return cited historical facts, not a reusable authorization/receipt."""
    stage0, receipt, lease = _read_json(STAGE0_MANIFEST), _read_json(STAGE1_RECEIPT), _read_json(STAGE1_LEASE)
    identities = stage0.get("identities")
    runtime = receipt.get("runtime")
    if not isinstance(identities, dict) or not isinstance(runtime, dict):
        raise IdentityPreflightError("stage0 identities or stage1 runtime are absent")
    required = ("agent_model", "agent_tokenizer", "simulator_model", "simulator_lora", "simulator_tokenizer", "stream1_dir")
    if any(not isinstance(identities.get(key), dict) for key in required):
        raise IdentityPreflightError("historical remote identity is incomplete")
    if lease.get("gpus") != [0, 1]:
        raise IdentityPreflightError("historical dual-GPU lease drifted")
    return {
        "classification": "HISTORICAL_IMMUTABLE_REFERENCE_ONLY_NOT_CURRENT_EXECUTION_IDENTITY",
        "stage0_manifest_path": str(STAGE0_MANIFEST.relative_to(REPO_ROOT)),
        "stage0_manifest_sha256": _file_sha(STAGE0_MANIFEST),
        "stage1_receipt_path": str(STAGE1_RECEIPT.relative_to(REPO_ROOT)),
        "stage1_receipt_sha256": _file_sha(STAGE1_RECEIPT),
        "stage1_lease_path": str(STAGE1_LEASE.relative_to(REPO_ROOT)),
        "stage1_lease_sha256": _file_sha(STAGE1_LEASE),
        "remote_host": stage0.get("remote_host"),
        "agent_model": identities["agent_model"],
        "agent_tokenizer": identities["agent_tokenizer"],
        "simulator_model": identities["simulator_model"],
        "simulator_lora": identities["simulator_lora"],
        "simulator_tokenizer": identities["simulator_tokenizer"],
        "stream1_dir": identities["stream1_dir"],
        "historical_runner": runtime.get("runner"),
        "historical_runner_config": runtime.get("runner_native_config"),
        "historical_dual_gpu_topology": {
            "physical_gpus": 2,
            "device_mapping": runtime.get("gpu_shards"),
            "execution_style": "two independent single-GPU vLLM shard processes",
            "historical_gpu_model": "NVIDIA GeForce RTX 4090",
            "historical_per_gpu_memory_mib": 49140,
        },
        "historical_stream_protocol": {
            "protocol_id": "offline_vllm_generate_microbatch_v1",
            "agent": "VllmAgentBackend.apply_chat_template; observation_to_tool; offline LLM.generate",
            "simulator": "FrozenSimulatorBackend.apply_chat_template; offline LLM.generate with simulator_sft LoRA",
            "batching": "one offline generate call per engine, max batch 8, wait 8ms",
            "external_provider_calls": 0,
        },
    }


def conservative_wallclock_estimate() -> dict[str, Any]:
    """Scale historical dual-GPU lease time by episodes and historical mean turns.

    The stage-one lease includes startup, two 480-episode shards, CPU analysis,
    and release.  Scaling it already overcounts one-time startup; multiplying by
    15/mean_turns then produces a deliberately conservative 15-turn ceiling
    estimate.  It is an estimate only, never a time authorization.
    """
    shard0, shard1, lease = _read_json(STAGE1_SHARD0), _read_json(STAGE1_SHARD1), _read_json(STAGE1_LEASE)
    try:
        turns0 = float(shard0["free_rollout"]["avg_turns"])
        turns1 = float(shard1["free_rollout"]["avg_turns"])
        n0 = int(shard0["free_rollout"]["n_evaluated"])
        n1 = int(shard1["free_rollout"]["n_evaluated"])
    except (KeyError, TypeError, ValueError) as exc:
        raise IdentityPreflightError("historical turn/episode summaries are incomplete") from exc
    elapsed = int((_parse_utc(lease["released_at"]) - _parse_utc(lease["acquired_at"])).total_seconds())
    if (n0, n1, elapsed) != (480, 480, HISTORICAL_LEASE_SECONDS):
        raise IdentityPreflightError("historical comparable wallclock facts drifted")
    avg_turns = (turns0 * n0 + turns1 * n1) / (n0 + n1)
    linear_seconds = elapsed * FINAL_EPISODES / HISTORICAL_EPISODES
    ceiling_seconds = linear_seconds * TURN_CEILING / avg_turns
    return {
        "status": "ESTIMATE_ONLY_NOT_AUTHORIZATION",
        "historical": {
            "episodes": HISTORICAL_EPISODES,
            "dual_gpu_lease_seconds": elapsed,
            "avg_turns": avg_turns,
            "source_paths": [str(STAGE1_SHARD0.relative_to(REPO_ROOT)), str(STAGE1_SHARD1.relative_to(REPO_ROOT)), str(STAGE1_LEASE.relative_to(REPO_ROOT))],
        },
        "formula": "historical_lease_seconds * (3120 / 960) * (15 / historical_weighted_avg_turns)",
        "linear_episode_scale_seconds": linear_seconds,
        "conservative_15_turn_estimate_seconds": ceiling_seconds,
        "conservative_15_turn_estimate_minutes": ceiling_seconds / 60,
        "hard_cap_options": [
            {"seconds": 10_800, "hours": 3, "disposition": "tight_not_recommended"},
            {"seconds": RECOMMENDED_HARD_CAP_SECONDS, "hours": 4, "disposition": "RECOMMENDED_MINIMUM_REASONABLE_SAFETY_CAP"},
            {"seconds": 18_000, "hours": 5, "disposition": "extra_buffer"},
        ],
        "recommendation": RECOMMENDED_HARD_CAP_SECONDS,
        "reason_not_unlimited": "historical estimate only; owner-authorized execution uses OWNER_MONITORED_NO_TOTAL_CAP with no total wallclock timer",
        "owner_authorized_wallclock_mode": OWNER_MONITORED_NO_TOTAL_CAP,
    }


def build_blocked_owner_packet() -> dict[str, Any]:
    """Build an exact but deliberately unsigned execution-authorization template."""
    historical = historical_identity_facts()
    estimate = conservative_wallclock_estimate()
    return {
        "schema_version": 1,
        "document_type": "FINAL_REWARD_V3_K8_CUDA_EXECUTION_AUTHORIZATION_RECEIPT_TEMPLATE_NOT_AUTHORIZATION",
        "status": "BLOCKED_PENDING_OWNER_SIGNATURE_AND_EXECUTION_TIME_IDENTITY_PREFLIGHT",
        "exact_freeze": {
            "sha256": EXPECTED_FREEZE_SHA256,
            "binding_id": EXPECTED_BINDING_ID,
            "config_sha256": EXPECTED_CONFIG_SHA256,
            "schedule_sha256": "06cfb2a99c4865a305f38e27edf432be7963cc82fa1f6a25dc750926b9e61332",
            "skeleton_sha256": "2a210c497c4bdcdcc5c9a057f9b76662c761188e3933633d6256bd5f413c290a",
            "candidate_ceiling": 390,
            "episode_ceiling": FINAL_EPISODES,
            "k": 8,
            "turn_ceiling": TURN_CEILING,
        },
        "orchestrator_agent_requirement": {
            "required": True,
            "orchestrator_only_not_rollout_model": True,
            "herdr_tab": "REQUIRED",
            "cli": "Grok CLI",
            "model": "grok-4.5",
            "reasoning": "medium",
        },
        "intended_runtime_reference": historical,
        "execution_time_identity_receipt": {
            "schema_version": 1,
            "status": "UNSET_BLOCKED_OWNER_AUTHORIZATION_REQUIRED",
            "remote_model": "UNSET_REHASH_HISTORICAL_AGENT_MODEL_TREE",
            "agent_tokenizer": "UNSET_REHASH_HISTORICAL_AGENT_TOKENIZER_TREE",
            "stream_protocol": "UNSET_REHASH_DEPLOYED_BACKEND_CODE_AND_RECORD_EFFECTIVE_PROTOCOL",
            "simulator": "UNSET_REHASH_HISTORICAL_SIMULATOR_BASE_LORA_AND_TOKENIZER_TREES",
            "gpu_topology": "UNSET_REMEASURE_VISIBLE_TWO_GPU_TOPOLOGY_AND_UUIDS",
            "code_hashes": _code_hashes(),
            "hard_wallclock_cap_seconds": OWNER_MONITORED_NO_TOTAL_CAP,
        },
        "required_execution_contract": {
            "gpu_count": 2,
            "topology": "two independent one-GPU vLLM worker processes; disjoint deterministic 1560-episode partitions; no tensor parallelism across GPUs",
            "checkpoint_interval_seconds": CHECKPOINT_INTERVAL_SECONDS,
            "checkpoint_policy": "atomically persist each hash-bound pair; checkpoint progress at least every 900 seconds",
            "resume_policy": "skip only schedule-hash verified, pair-hash verified, binding/config verified, and exact identity/code-hash matched pairs; all drift/orphan/duplicate fails closed without replay",
            "external_provider_calls": 0,
            "provider_calls_forbidden": True,
            "training": False,
            "admission": False,
            "ten_step_packet": False,
            "final_holdout": False,
            "final_eval": False,
            "hard_wallclock_cap_seconds": OWNER_MONITORED_NO_TOTAL_CAP,
            "total_wallclock_timer": False,
        },
        "wallclock": estimate,
        "execution_time_preflight_commands_NOT_EXECUTED": [
            "sha256-tree-v1 --reject-symlinks <agent-model> <agent-tokenizer> <simulator-base> <simulator-lora> <simulator-tokenizer>",
            "sha256sum phase6/sr5_final_reward_v3_k8_runtime.py phase6/sr5_final_reward_v3_k8_analyzer.py src/agentic_gov/reward/{terminal,complete,v3_config_binding}.py",
            "nvidia-smi --query-gpu=index,name,uuid,memory.total --format=csv,noheader && nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader",
            "ps -eo pid,ppid,user,pcpu,pmem,stat,comm,args --sort=pid",
            "python -m phase6.sr5_final_reward_v3_k8_identity_preflight --verify-local-freeze-and-receipt-inputs-only",
        ],
        "blockers": [
            "execution-time remote model/tokenizer/simulator tree hashes are not remeasured on host",
            "execution-time GPU UUID/topology/idle state is not remeasured on host",
            "deployment code hashes and the final two-worker partition manifest are not bound to the receipt",
        ],
        "owner_wallclock_authorization": {
            "mode": OWNER_MONITORED_NO_TOTAL_CAP,
            "total_wallclock_timer": False,
            "note": "owner monitors CUDA; no total hard wallclock cap is applied",
        },
    }


def write_blocked_owner_packet(path: Path) -> str:
    """Write canonical CPU-only evidence; no remote command or backend is touched."""
    packet = build_blocked_owner_packet()
    payload = _canonical(packet)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return _sha_bytes(payload)


def main(argv: list[str] | None = None) -> int:
    """Validate only local freeze/evidence/source bytes and print a blocked packet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-local-freeze-and-receipt-inputs-only", action="store_true")
    parser.add_argument("--write-packet", type=Path)
    args = parser.parse_args(argv)
    if not args.verify_local_freeze_and_receipt_inputs_only and args.write_packet is None:
        parser.error("CPU-only verification flag or --write-packet is required")
    # Import here so importing this CPU-only packet module never loads runtime glue.
    from phase6.sr5_final_reward_v3_k8_runtime import load_freeze_contract

    load_freeze_contract()
    packet = build_blocked_owner_packet()
    if args.write_packet is not None:
        args.write_packet.parent.mkdir(parents=True, exist_ok=True)
        args.write_packet.write_bytes(_canonical(packet))
    print(json.dumps(packet, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI wrapper
    raise SystemExit(main())
