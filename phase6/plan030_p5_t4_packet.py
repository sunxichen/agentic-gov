"""P5-T4 GPU-E packet freeze (CPU-only): contract + schedule + authorization shell.

Does **not** authorize CUDA/training. Emits a request packet that later owner
receipts must bind field-by-field before any GPU wave.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p5_t4_contract import (
    ADJUDICATOR_MODEL,
    ADJUDICATOR_ON,
    AGENT_IDENTITY,
    AGENT_PATH,
    BASE_ROLLOUTS,
    BASE_STEPS,
    CONTRACT_ID,
    DEFAULT_EVIDENCE_DIR,
    GROUPS_PER_STEP,
    KL_PENALTY_COEF,
    LR_END,
    LR_SCHEDULE,
    LR_START,
    MEMBERSHIP_MANIFEST_SELF_SHA256,
    MEMBERSHIP_TASKS_SHA256,
    REPLACEMENT_RESERVE_ROLLOUTS,
    REPO_ROOT,
    REWARD_BINDING_ID,
    REWARD_CONFIG_SHA256,
    RUN_ROOT_PREFIX,
    SEED_ROOT,
    TASK_ID,
    K,
    freeze_contract,
    verify_contract,
)
from phase6.plan030_p5_t4_contract import DEFAULT_DATA_DIR as CONTRACT_DATA_DIR
from phase6.plan030_p5_t4_schedule import DEFAULT_OUT_DIR as SCHEDULE_OUT_DIR
from phase6.plan030_p5_t4_schedule import (
    SCHEDULE_ID,
    build_schedule,
    verify_schedule,
    write_schedule,
)

SCHEMA_VERSION = 1
PACKET_ID = "plan030_p5_t4_gpu_e_request_packet_v1"

DEFAULT_PACKET_DIR = REPO_ROOT / "phase6/data/plan030_p5_t4_packet_v1"


class P5T4PacketError(RuntimeError):
    """Fail-closed packet error."""


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_request_packet(
    *,
    contract_self_sha256: str,
    schedule_sha256: str,
    groups_jsonl_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "packet_id": PACKET_ID,
        "task_id": TASK_ID,
        "contract_id": CONTRACT_ID,
        "contract_self_sha256": contract_self_sha256,
        "schedule_id": SCHEDULE_ID,
        "schedule_sha256": schedule_sha256,
        "groups_jsonl_sha256": groups_jsonl_sha256,
        "membership_tasks_sha256": MEMBERSHIP_TASKS_SHA256,
        "membership_manifest_self_sha256": MEMBERSHIP_MANIFEST_SELF_SHA256,
        "train_shape": {
            "k": K,
            "groups_per_step": GROUPS_PER_STEP,
            "base_steps": BASE_STEPS,
            "base_rollouts": BASE_ROLLOUTS,
            "replacement_reserve_rollouts": REPLACEMENT_RESERVE_ROLLOUTS,
            "seed_root": SEED_ROOT,
            "lr_schedule": LR_SCHEDULE,
            "lr_start": LR_START,
            "lr_end": LR_END,
            "kl_penalty_coef": KL_PENALTY_COEF,
        },
        "identities": {
            "agent_identity": AGENT_IDENTITY,
            "agent_path": AGENT_PATH,
            "reward_binding_id": REWARD_BINDING_ID,
            "reward_config_sha256": REWARD_CONFIG_SHA256,
            "adjudicator_on": ADJUDICATOR_ON,
            "adjudicator_model": ADJUDICATOR_MODEL,
            "run_root_prefix": RUN_ROOT_PREFIX,
        },
        "phase_ladder": [
            {"phase": "A", "name": "cpu_packet_freeze", "episodes": 0},
            {"phase": "B", "name": "env_exploration", "episodes_max": 16},
            {"phase": "C", "name": "rule15_episode_path_smoke", "episodes_max": 64},
            {"phase": "D", "name": "grpo_smoke_10_step_disposable", "episodes": 640},
            {"phase": "E1", "name": "wave_steps_1_100", "episodes": 6400},
            {"phase": "E2", "name": "wave_steps_101_200_futility", "episodes": 6400},
            {"phase": "E3", "name": "wave_steps_201_300", "episodes": 6400},
            {"phase": "E4", "name": "wave_steps_301_400", "episodes": 6400},
            {"phase": "E5", "name": "wave_steps_401_500", "episodes": 6400},
            {"phase": "F", "name": "candidate_freeze", "episodes": 0},
        ],
        "authorization_boundaries": {
            "execution_authorized": False,
            "cuda": False,
            "training": False,
            "provider": False,
            "t5_holdout_eval": False,
            "final_holdout_access": False,
            "commit": False,
            "push": False,
            "note": (
                "Owner must issue exact per-phase receipts that bind this packet "
                "self_sha256 before any GPU work."
            ),
        },
        "hard_stop_registry_ref": {
            "r2": "research-proposal/expert-consult-p5-t4-r2-scheme-20260812.md",
            "non_r2": (
                "research-proposal/expert-consult-p5-t4-nonr2-hardstops-20260812.md"
            ),
            "planning": "research-proposal/expert-consult-p5-t4-planning-20260812.md",
            "frozen_in": CONTRACT_ID,
        },
    }


def freeze_packet(
    *,
    packet_dir: Path | None = None,
    evidence_dir: Path | None = None,
    steps: int = BASE_STEPS,
    seed_root: int = SEED_ROOT,
) -> dict[str, Any]:
    packet_dir = packet_dir or DEFAULT_PACKET_DIR
    evidence_dir = evidence_dir or DEFAULT_EVIDENCE_DIR
    packet_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    contract = freeze_contract(
        data_dir=CONTRACT_DATA_DIR, evidence_dir=evidence_dir
    )
    schedule = build_schedule(steps=steps, seed_root=seed_root)
    schedule_meta = write_schedule(
        schedule, out_dir=SCHEDULE_OUT_DIR, evidence_dir=evidence_dir
    )

    req = build_request_packet(
        contract_self_sha256=contract["self_sha256"],
        schedule_sha256=schedule_meta["schedule_sha256"],
        groups_jsonl_sha256=schedule_meta["groups_jsonl_sha256"],
    )
    self_sha = _sha(_canonical(req))
    req["self_sha256"] = self_sha

    packet_path = packet_dir / "request_packet.json"
    packet_path.write_text(
        json.dumps(req, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    summary = {
        "status": "CPU_PACKET_FROZEN_NOT_AUTHORIZED",
        "packet_id": PACKET_ID,
        "self_sha256": self_sha,
        "contract_self_sha256": contract["self_sha256"],
        "schedule_sha256": schedule_meta["schedule_sha256"],
        "base_steps": steps,
        "base_rollouts": steps * GROUPS_PER_STEP * K,
        "concentration_status": schedule_meta["concentration"]["status"],
        "concentration_violation_count": len(
            schedule_meta["concentration"]["violations"]
        ),
        "execution_authorized": False,
    }
    (evidence_dir / "packet_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (evidence_dir / "packet_hashes.json").write_text(
        json.dumps(
            {
                "request_packet_self_sha256": self_sha,
                "contract_self_sha256": contract["self_sha256"],
                "schedule_sha256": schedule_meta["schedule_sha256"],
                "groups_jsonl_sha256": schedule_meta["groups_jsonl_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


def verify_packet(
    *,
    packet_dir: Path | None = None,
) -> dict[str, Any]:
    packet_dir = packet_dir or DEFAULT_PACKET_DIR
    path = packet_dir / "request_packet.json"
    if not path.is_file():
        raise P5T4PacketError(f"missing packet: {path}")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    claimed = loaded.get("self_sha256")
    body = {k: v for k, v in loaded.items() if k != "self_sha256"}
    recomputed = _sha(_canonical(body))
    if claimed != recomputed:
        raise P5T4PacketError(
            f"packet self_sha mismatch claimed={claimed} got={recomputed}"
        )
    c = verify_contract()
    s = verify_schedule()
    if loaded.get("contract_self_sha256") != c["self_sha256"]:
        raise P5T4PacketError("packet contract pin mismatch vs verify_contract")
    if loaded.get("schedule_sha256") != s["schedule_sha256"]:
        raise P5T4PacketError("packet schedule pin mismatch vs verify_schedule")
    if loaded.get("authorization_boundaries", {}).get("execution_authorized") is not False:
        raise P5T4PacketError("request packet must keep execution_authorized=false")
    return {
        "status": "PASS_VERIFY",
        "self_sha256": recomputed,
        "contract_self_sha256": c["self_sha256"],
        "schedule_sha256": s["schedule_sha256"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P5-T4 packet freeze/verify")
    parser.add_argument("command", choices=["freeze", "verify"])
    parser.add_argument("--steps", type=int, default=BASE_STEPS)
    parser.add_argument("--seed-root", type=int, default=SEED_ROOT)
    parser.add_argument("--packet-dir", type=Path, default=None)
    parser.add_argument("--evidence-dir", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "freeze":
        summary = freeze_packet(
            packet_dir=args.packet_dir,
            evidence_dir=args.evidence_dir,
            steps=args.steps,
            seed_root=args.seed_root,
        )
        print(json.dumps(summary, sort_keys=True))
        return 0
    print(json.dumps(verify_packet(packet_dir=args.packet_dir), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
