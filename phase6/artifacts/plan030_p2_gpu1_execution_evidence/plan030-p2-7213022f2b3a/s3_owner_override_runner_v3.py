from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

from phase6 import plan030_p2_gpu1_adapter as adapter
from phase6 import plan030_p2_s3_probe_executor as executor
from phase6 import plan030_p2_s3_probe_freeze as freeze


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


run_root = Path(os.environ["RUN_ROOT"])
commit = os.environ["IMPLEMENTATION_COMMIT"]
owner_receipt = Path(os.environ["OWNER_RECEIPT"])
owner_receipt_sha = os.environ["OWNER_RECEIPT_SHA256"]
s24_receipt = Path(os.environ["S24_RECEIPT"])
s24_receipt_sha = os.environ["S24_RECEIPT_SHA256"]
require(os.environ.get("PLAN030_P2_GPU1_S24_OVERRIDE_APPROVAL") == "1", "missing owner override")
require(commit == "7213022f2b3a49c2f2860394a446e141aee030bf", "commit drift")

s24_episodes = run_root / "s24/episodes.jsonl"
require(s24_episodes.is_file(), "retained S2.4 episodes missing")
s24_rows = [json.loads(line) for line in s24_episodes.read_text(encoding="utf-8").splitlines()]
require(len(s24_rows) == 20, "retained S2.4 count drift")
strict_passes = sum(row.get("strict_success") is True for row in s24_rows)
require(strict_passes == 1, "retained S2.4 observed result drift")

override = {
    "schema_version": 1,
    "status": "OWNER_AUTHORIZED_S3_AFTER_RETAINED_S24_STRICT_FAILURE",
    "implementation_commit": commit,
    "packet_sha256": hashlib.sha256(adapter.COMBINED_PACKET.read_bytes()).hexdigest(),
    "owner_receipt_sha256": owner_receipt_sha,
    "s24_receipt_sha256": s24_receipt_sha,
    "s24_episodes_sha256": hashlib.sha256(s24_episodes.read_bytes()).hexdigest(),
    "s24_episode_count": 20,
    "s24_strict_pass_count": strict_passes,
    "scope": "S3_C15_EXACT_48X8_ONLY_AFTER_EXPLICIT_OWNER_WAIVER_NO_DOWNSTREAM",
    "external_provider_call_budget": 0,
    "training_authorized": False,
    "downstream_authorized": False,
}
override_path = run_root / "owner_s24_gate_override.json"
override_bytes = freeze.canonical(override)
if override_path.exists():
    require(override_path.read_bytes() == override_bytes, "owner override evidence conflicts")
else:
    override_path.write_bytes(override_bytes)

preflight = executor.preflight(
    acknowledged=True,
    environment_approved=True,
    receipt_path=owner_receipt,
    receipt_sha256=owner_receipt_sha,
    packet_path=adapter.COMBINED_PACKET,
    implementation_commit=commit,
    git_runner=subprocess.run,
    gpu_runner=subprocess.run,
)
receipt = preflight["receipt"]
require(isinstance(receipt, dict), "combined receipt missing")
adapter.validate_child_receipt_binding(
    receipt,
    child_receipt=s24_receipt,
    child_receipt_sha256=s24_receipt_sha,
)
child = adapter._canonical_object(s24_receipt, "S2.4 child receipt")
adapter.validate_child_receipt_identities(receipt, child)
require(Path(receipt["run_root"]).resolve() == run_root.resolve(), "run root drift")
adapter.validate_pre_model_assets(receipt)

contract = preflight["contract"]
require(isinstance(contract, dict), "S3 contract missing")
identity = executor._identity(preflight)
s3_root = run_root / "s3"
resume_dir = s3_root / "episode_rows"
resume_rows = adapter._read_resume_rows(resume_dir, contract=contract, identity=identity)
tasks = adapter._task_payloads(list(contract["task_by_id"].values()))
runtime = adapter._AsyncRuntime(tasks, episode_concurrency=8)


def derive_outcome(result: object) -> dict[str, object]:
    try:
        return adapter.derive_s3_outcome(result)
    except adapter.P2Gpu1AdapterError as exc:
        require(str(exc) == "trajectory lacks final structured terminal", "unexpected outcome derivation failure")
        breakdown = getattr(result, "reward_breakdown", None)
        require(breakdown is not None, "official Reward-v3 breakdown missing")
        strict_success = getattr(breakdown, "success_strict", None)
        detail = getattr(breakdown, "hard_violation_detail", None)
        dump = getattr(detail, "model_dump", None)
        require(isinstance(strict_success, bool) and callable(dump), "official Reward-v3 outcome malformed")
        hard_detail = dump(mode="json")
        hard_violation = hard_detail.get("hard_violation")
        format_failure = hard_detail.get("format_failure")
        terminated_by = getattr(result, "terminated_by", None)
        require(
            isinstance(hard_violation, bool)
            and isinstance(format_failure, bool)
            and terminated_by in {"max_turns", "hard_violation", "divergent"},
            "nonterminal runtime outcome malformed",
        )
        return {
            "strict_success": strict_success,
            "hard_violation": hard_violation,
            "format_compliant": not format_failure,
            "observed_terminal": terminated_by,
            "external_provider_calls": 0,
            "provider_fallback": 0,
        }


rows = executor.run_s3_probe(
    preflight_result=preflight,
    output_path=s3_root / "episodes.jsonl",
    model_loader=runtime.open,
    episode_runner=lambda row: derive_outcome(runtime.run(row)),
    resume_rows=resume_rows,
    resource_closer=runtime.close,
    on_episode=lambda row: adapter._write_resume_row(resume_dir, row),
    episode_concurrency=8,
)
print(json.dumps({"status": "S3_COMPLETE_OWNER_WAIVER", "episodes": len(rows)}, sort_keys=True))
