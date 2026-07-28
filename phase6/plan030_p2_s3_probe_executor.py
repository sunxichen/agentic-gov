"""Owner-gated, backend-free S3 C15 K8 probe execution contract.

All gates use the standard library.  A deployment adapter can be injected only
by ``run_s3_probe`` after receipt, checkout, input identities, GPU-idleness,
and resume identities pass.  This module contains no training or fallback path.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from phase6.plan030_p2_s3_probe_freeze import (
    C15_FORMAL_ADAPTER_RECEIPT_SHA256,
    C15_MERGED_TREE_SHA256,
    C15_SERVED_TREE_SHA256,
    DEFAULT_ADMISSION_DIR,
    DEFAULT_DATA_DIR,
    EPISODE_COUNT,
    FORBIDDEN_FAMILIES,
    FREEZE_ID,
    SOURCE_FREEZE_SHA256,
    SOURCE_TASK_TREE_SHA256,
    STATUS,
    TASK_COUNT,
    K,
    canonical,
    file_sha,
    sha,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKET = REPO_ROOT / "phase6/cuda-packets/PLAN030-P2-GPU1-S24-S3/task_packet.md"
OWNER_ENV = "PLAN030_P2_GPU1_OWNER_APPROVAL"
OWNER_STATUS = "OWNER_APPROVED_PLAN030_P2_GPU1_S24_S3"
OWNER_SCOPE = "S24_EXACT_20_THEN_S3_C15_EXACT_48X8_NO_TRAINING_NO_ADMISSION"
SIMULATOR_IDENTITY = {
    "base_tree_sha256": "d44bf03bf44b63381878d6cb20655acab57325d90ab6f311a3226073da086f8a",
    "lora_tree_sha256": "cc12e71ea834f907070457bbbe6533c74998c2be033cb9b5e3a856a83ca6a95e",
}
FIXED_INTERPRETER_PATH = "/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python"
FIXED_INTERPRETER_RESOLVED_PATH = "/root/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12"
FIXED_INTERPRETER_SHA256 = "9544d2a29138833e6177d45dbc57468d37710b5080c901fbb579d53f251cdd6f"


class S3ProbeExecutorError(RuntimeError):
    """A receipt, frozen identity, host, or resume gate failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise S3ProbeExecutorError(message)


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _read_canonical_json(path: Path, label: str) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise S3ProbeExecutorError(f"invalid {label}: {path}") from exc
    _require(isinstance(value, dict) and raw == canonical(value), f"{label} must be canonical JSON")
    return dict(value)


def _read_canonical_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise S3ProbeExecutorError(f"missing {label}: {path}") from exc
    _require(bool(raw) and raw.endswith(b"\n"), f"{label} is empty or unterminated")
    result: list[dict[str, Any]] = []
    for number, line in enumerate(raw.splitlines(keepends=True), 1):
        try:
            value = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise S3ProbeExecutorError(f"invalid {label} line {number}") from exc
        _require(
            isinstance(value, dict) and canonical(value) == line,
            f"noncanonical {label} line {number}",
        )
        result.append(dict(value))
    return result


def _current_commit(
    *, runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run
) -> str:
    completed = runner(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, capture_output=True, check=False
    )
    if completed.returncode != 0:
        raise S3ProbeExecutorError("cannot read current implementation commit")
    return completed.stdout.strip()


def verify_clean_commit(
    expected: str, *, runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run
) -> None:
    _require(
        isinstance(expected, str) and bool(re.fullmatch(r"[0-9a-f]{40}", expected)),
        "implementation commit must be full lowercase SHA-1",
    )
    if _current_commit(runner=runner) != expected:
        raise S3ProbeExecutorError("wrong implementation commit")
    dirty = runner(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if dirty.returncode != 0 or dirty.stdout.strip():
        raise S3ProbeExecutorError("dirty checkout")


def _gpu_inventory(
    *, runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run
) -> dict[str, Any]:
    listing = runner(["nvidia-smi", "-L"], text=True, capture_output=True, check=False)
    if listing.returncode != 0:
        raise S3ProbeExecutorError("nvidia-smi -L failed")
    names = [line.strip() for line in listing.stdout.splitlines() if line.strip()]
    _require(len(names) == 2, "GPU inventory is not exactly two devices")
    query = runner(
        ["nvidia-smi", "--query-gpu=index,name,uuid", "--format=csv,noheader"],
        text=True,
        capture_output=True,
        check=False,
    )
    if query.returncode != 0:
        raise S3ProbeExecutorError("nvidia-smi inventory query failed")
    devices = []
    for line in query.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        _require(len(parts) == 3, "malformed GPU inventory row")
        devices.append({"index": parts[0], "name": parts[1], "uuid": parts[2]})
    _require(
        len(devices) == 2 and {item["index"] for item in devices} == {"0", "1"}, "GPU indices drift"
    )
    active = runner(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"],
        text=True,
        capture_output=True,
        check=False,
    )
    if active.returncode != 0:
        raise S3ProbeExecutorError("nvidia-smi compute-app query failed")
    return {
        "host": socket.gethostname(),
        "devices": devices,
        "active_compute_applications": [
            line.strip() for line in active.stdout.splitlines() if line.strip()
        ],
    }


def require_idle_receipt_gpu(
    receipt: Mapping[str, Any],
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Check idle devices before any model-loader seam, bound to receipt GPU spec."""

    inventory = _gpu_inventory(runner=runner)
    _require(not inventory["active_compute_applications"], "GPU busy")
    requirement = receipt.get("gpu_requirement")
    if not isinstance(requirement, Mapping):
        raise S3ProbeExecutorError("owner receipt lacks GPU requirement")
    expected = requirement.get("class")
    equivalent = requirement.get("approved_equivalent")
    if expected == "two_rtx_4090_class":
        _require(
            all("RTX 4090" in str(item["name"]) for item in inventory["devices"]),
            "GPU spec is not two RTX-4090 class",
        )
    else:
        approved_names = requirement.get("approved_device_names")
        _require(
            isinstance(equivalent, str) and bool(equivalent) and expected == equivalent,
            "GPU spec is neither RTX-4090 class nor receipt-approved equivalent",
        )
        _require(
            isinstance(approved_names, list)
            and len(approved_names) == 2
            and all(isinstance(name, str) and name for name in approved_names)
            and approved_names == [str(device["name"]) for device in inventory["devices"]],
            "receipt-approved equivalent GPU device names do not match nvidia-smi inventory",
        )
    return {"status": "IDLE", **inventory}


def load_contract(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Independently prove the exact 48×8 schedule without backend imports."""

    data_dir = Path(data_dir)
    freeze_path = data_dir / "s3_probe_freeze.json"
    schedule_path = data_dir / "s3_probe_schedule.jsonl"
    freeze = _read_canonical_json(freeze_path, "S3 freeze")
    schedule = _read_canonical_jsonl(schedule_path, "S3 schedule")
    unsigned = dict(freeze)
    declared_contract = unsigned.pop("freeze_sha256", None)
    _require(
        _is_sha(declared_contract) and declared_contract == sha(canonical(unsigned)),
        "S3 freeze contract hash drift",
    )
    schedule_identity = freeze.get("schedule")
    _require(
        isinstance(schedule_identity, Mapping)
        and schedule_identity.get("sha256") == file_sha(schedule_path),
        "S3 schedule hash drift",
    )
    _require(
        freeze.get("freeze_id") == FREEZE_ID and freeze.get("status") == STATUS,
        "S3 freeze identity/status drift",
    )
    _require(
        freeze.get("task_count") == TASK_COUNT
        and freeze.get("episode_count") == EPISODE_COUNT
        and freeze.get("k") == K,
        "S3 frozen cardinality drift",
    )
    source_identity = freeze.get("source")
    _require(
        isinstance(source_identity, Mapping)
        and source_identity.get("freeze_sha256") == SOURCE_FREEZE_SHA256
        and source_identity.get("tasks_dir_tree_sha256") == SOURCE_TASK_TREE_SHA256,
        "S3 source identity drift",
    )
    _require(
        freeze.get("c15_identity")
        == {
            "formal_adapter_receipt_sha256": C15_FORMAL_ADAPTER_RECEIPT_SHA256,
            "merged_tree_sha256": C15_MERGED_TREE_SHA256,
            "served_tree_sha256": C15_SERVED_TREE_SHA256,
        },
        "S3 C15 identity drift",
    )
    _require(len(schedule) == EPISODE_COUNT, "S3 schedule is not 384 episodes")
    task_rows = freeze.get("tasks")
    if not isinstance(task_rows, list) or len(task_rows) != TASK_COUNT:
        raise S3ProbeExecutorError("S3 task freeze is not 48 rows")
    task_by_id = {str(row.get("task_id")): row for row in task_rows if isinstance(row, Mapping)}
    _require(
        len(task_by_id) == TASK_COUNT and "None" not in task_by_id, "S3 task IDs are not unique"
    )
    families: dict[str, int] = {}
    episode_ids: set[str] = set()
    keys: set[tuple[str, int]] = set()
    for row in schedule:
        unsigned_row = dict(row)
        declared = unsigned_row.pop("episode_row_sha256", None)
        _require(
            _is_sha(declared) and declared == sha(canonical(unsigned_row)),
            "S3 episode row hash drift",
        )
        task_id, index = row.get("task_id"), row.get("sample_index")
        if (
            not isinstance(task_id, str)
            or task_id not in task_by_id
            or type(index) is not int
            or not 0 <= index < K
        ):
            raise S3ProbeExecutorError("S3 episode task/sample drift")
        _require(
            row.get("episode_id")
            == f"PLAN030-P2-S3:{int(row['task_index']):02d}:{index}:{task_id}",
            "S3 episode ID drift",
        )
        _require(
            row.get("status") == STATUS and row.get("trigger_family") not in FORBIDDEN_FAMILIES,
            "S3 status/family drift",
        )
        _require(row.get("c15_identity") == freeze["c15_identity"], "S3 row C15 identity drift")
        binding = task_by_id[task_id]
        for field in (
            "task_index",
            "trigger_family",
            "expected_terminal",
            "source_path",
            "source_file_sha256",
            "canonical_task_sha256",
            "admission_row_sha256",
            "task_binding_sha256",
        ):
            _require(row.get(field) == binding.get(field), f"S3 task binding drift: {field}")
        eid = str(row["episode_id"])
        key = (task_id, index)
        _require(eid not in episode_ids and key not in keys, "duplicate S3 episode")
        episode_ids.add(eid)
        keys.add(key)
        family = str(row["trigger_family"])
        families[family] = families.get(family, 0) + (1 if index == 0 else 0)
    _require(
        len(episode_ids) == EPISODE_COUNT
        and keys == {(task_id, index) for task_id in task_by_id for index in range(K)},
        "S3 schedule is not task×K exact",
    )
    _require(
        families == freeze.get("admission", {}).get("admitted_family_counts"),
        "S3 task family counts drift",
    )
    return {
        "freeze": freeze,
        "freeze_file_sha256": file_sha(freeze_path),
        "schedule_file_sha256": file_sha(schedule_path),
        "schedule": schedule,
        "task_by_id": task_by_id,
    }


def _receipt_expected(
    contract: Mapping[str, Any], *, commit: str, packet_sha256: str
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "status": OWNER_STATUS,
        "scope": OWNER_SCOPE,
        "implementation_commit": commit,
        "packet_sha256": packet_sha256,
        "s24": {
            "freeze_file_sha256": "fe78e06a30bdb73c505fbcd8723d73280b3c38f41c06c70b1b63e642d3b9953c",
            "schedule_sha256": "4b86372bf672b61b80ca3e99ebec6d94e0d5230c14dcd4eb676cff26f52f8a79",
            "episode_count": 20,
        },
        "s3": {
            "admission_sha256": contract["freeze"]["admission"]["admitted_48_sha256"],
            "admission_freeze_file_sha256": contract["freeze"]["admission"][
                "admission_freeze_file_sha256"
            ],
            "freeze_file_sha256": contract["freeze_file_sha256"],
            "freeze_contract_sha256": contract["freeze"]["freeze_sha256"],
            "schedule_sha256": contract["schedule_file_sha256"],
            "task_count": TASK_COUNT,
            "episode_count": EPISODE_COUNT,
            "k": K,
        },
        "c15_identity": contract["freeze"]["c15_identity"],
        "simulator_identity": SIMULATOR_IDENTITY,
        "fixed_interpreter_path": FIXED_INTERPRETER_PATH,
        "fixed_interpreter_resolved_path": FIXED_INTERPRETER_RESOLVED_PATH,
        "fixed_interpreter_sha256": FIXED_INTERPRETER_SHA256,
        "sequence": [
            "s24_smoke",
            "release_and_strict_report",
            "s3_c15_k8",
            "release_and_cpu_report",
            "stop",
        ],
        "external_provider_call_budget": 0,
        "provider_fallback": 0,
        "training_authorized": False,
        "admission_authorized": False,
    }


def validate_owner_receipt(
    path: Path, *, receipt_sha256: str, contract: Mapping[str, Any], commit: str, packet_path: Path
) -> dict[str, Any]:
    _require(
        _is_sha(receipt_sha256) and path.is_file() and file_sha(path) == receipt_sha256,
        "owner receipt missing or SHA drift",
    )
    receipt = _read_canonical_json(path, "owner receipt")
    packet_sha = file_sha(packet_path)
    for field, expected in _receipt_expected(
        contract, commit=commit, packet_sha256=packet_sha
    ).items():
        _require(receipt.get(field) == expected, f"owner receipt {field} drift")
    child_receipt = receipt.get("s24_approval_receipt_sha256")
    _require(_is_sha(child_receipt), "owner receipt S2.4 child receipt SHA missing")
    run_root = receipt.get("run_root")
    if not isinstance(run_root, str) or not run_root:
        raise S3ProbeExecutorError("owner receipt run root missing")
    resume_rule = receipt.get("resume_rule")
    if not isinstance(resume_rule, str) or "exact" not in resume_rule.lower():
        raise S3ProbeExecutorError("owner receipt resume rule missing")
    _require(
        isinstance(receipt.get("stop_conditions"), list) and receipt["stop_conditions"],
        "owner receipt stop conditions missing",
    )
    return receipt


def preflight(
    *,
    acknowledged: bool,
    environment_approved: bool,
    data_dir: Path = DEFAULT_DATA_DIR,
    admission_dir: Path = DEFAULT_ADMISSION_DIR,
    receipt_path: Path,
    receipt_sha256: str,
    packet_path: Path = DEFAULT_PACKET,
    implementation_commit: str,
    git_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    gpu_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """All CPU gates. Call before importing any model/simulator backend."""

    _require(acknowledged, "missing explicit owner acknowledgement")
    _require(environment_approved, f"missing {OWNER_ENV}=1 environment gate")
    verify_clean_commit(implementation_commit, runner=git_runner)
    contract = load_contract(data_dir)
    admitted = Path(admission_dir) / "admitted_48.jsonl"
    admission_freeze = Path(admission_dir) / "freeze.json"
    _require(
        admitted.is_file()
        and file_sha(admitted) == contract["freeze"]["admission"]["admitted_48_sha256"],
        "admission input SHA drift",
    )
    _require(
        admission_freeze.is_file()
        and file_sha(admission_freeze)
        == contract["freeze"]["admission"]["admission_freeze_file_sha256"],
        "admission freeze SHA drift",
    )
    _require(packet_path.is_file(), "combined packet missing")
    receipt = validate_owner_receipt(
        receipt_path,
        receipt_sha256=receipt_sha256,
        contract=contract,
        commit=implementation_commit,
        packet_path=packet_path,
    )
    gpu = require_idle_receipt_gpu(receipt, runner=gpu_runner)
    return {
        "status": "PASS_CPU_PREFLIGHT_OWNER_GATED_NOT_EXECUTED",
        "contract": contract,
        "receipt": receipt,
        "receipt_sha256": receipt_sha256,
        "packet_sha256": file_sha(packet_path),
        "gpu": gpu,
        "external_provider_calls": 0,
        "provider_fallback": 0,
    }


def _identity(preflight_result: Mapping[str, Any]) -> dict[str, Any]:
    contract = preflight_result["contract"]
    receipt = preflight_result["receipt"]
    return {
        "implementation_commit": receipt["implementation_commit"],
        "packet_sha256": preflight_result["packet_sha256"],
        "receipt_sha256": preflight_result["receipt_sha256"],
        "freeze_file_sha256": contract["freeze_file_sha256"],
        "freeze_contract_sha256": contract["freeze"]["freeze_sha256"],
        "schedule_sha256": contract["schedule_file_sha256"],
        "admission_sha256": contract["freeze"]["admission"]["admitted_48_sha256"],
        "c15_identity": contract["freeze"]["c15_identity"],
        "simulator_identity": SIMULATOR_IDENTITY,
        "episode_count": EPISODE_COUNT,
    }


def validate_resume_rows(
    rows: Sequence[Mapping[str, Any]], *, contract: Mapping[str, Any], identity: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Accept only exact one-row-per-episode outputs from this immutable run."""

    expected = {str(row["episode_id"]): row for row in contract["schedule"]}
    loaded: dict[str, dict[str, Any]] = {}
    for raw in rows:
        row = dict(raw)
        episode_id = row.get("episode_id")
        if not isinstance(episode_id, str) or episode_id not in expected or episode_id in loaded:
            raise S3ProbeExecutorError("duplicate, extra, or unknown resume episode")
        frozen = expected[episode_id]
        for field in (
            "task_id",
            "sample_index",
            "trigger_family",
            "expected_terminal",
            "source_file_sha256",
            "canonical_task_sha256",
            "admission_row_sha256",
        ):
            _require(row.get(field) == frozen.get(field), f"resume episode binding drift: {field}")
        _require(row.get("identity") == identity, "mixed resume identity")
        _require(
            row.get("external_provider_calls") == 0 and row.get("provider_fallback") == 0,
            "external provider call or fallback",
        )
        _require(
            isinstance(row.get("strict_success"), bool)
            and isinstance(row.get("hard_violation"), bool),
            "resume outcome types drift",
        )
        _require(isinstance(row.get("format_compliant"), bool), "format compliance is required")
        _require(isinstance(row.get("observed_terminal"), str), "observed terminal is required")
        loaded[episode_id] = row
    return loaded


def run_s3_probe(
    *,
    preflight_result: Mapping[str, Any],
    output_path: Path,
    model_loader: Callable[[], Any],
    episode_runner: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    resume_rows: Sequence[Mapping[str, Any]] = (),
    resource_closer: Callable[[], Any] | None = None,
    on_episode: Callable[[Mapping[str, Any]], Any] | None = None,
    episode_concurrency: int = 1,
) -> list[dict[str, Any]]:
    """Run only missing exact episodes and atomically materialize one final ledger.

    ``resume_rows`` may contain only already-derived rows with this exact identity.
    Per-episode callers can persist those rows through ``on_episode``; the final
    JSONL is deliberately created once and is never overwritten.
    """

    _require(
        preflight_result.get("status") == "PASS_CPU_PREFLIGHT_OWNER_GATED_NOT_EXECUTED",
        "preflight is not valid",
    )
    contract = preflight_result["contract"]
    _require(isinstance(contract, Mapping), "preflight contract missing")
    identity = _identity(preflight_result)
    loaded = validate_resume_rows(resume_rows, contract=contract, identity=identity)
    _require(type(episode_concurrency) is int and episode_concurrency >= 1, "episode concurrency must be >= 1")
    try:
        model_loader()
        pending = [row for row in contract["schedule"] if str(row["episode_id"]) not in loaded]
        with ThreadPoolExecutor(max_workers=episode_concurrency) as pool:
            futures = {pool.submit(episode_runner, row): row for row in pending}
            completed = ((futures[future], future.result()) for future in as_completed(futures))
            for scheduled, runtime_raw in completed:
                episode_id = str(scheduled["episode_id"])
                runtime = dict(runtime_raw)
                result = {
                    **runtime,
                    **{
                        field: scheduled[field]
                        for field in (
                            "episode_id",
                            "task_id",
                            "sample_index",
                            "trigger_family",
                            "expected_terminal",
                            "source_file_sha256",
                            "canonical_task_sha256",
                            "admission_row_sha256",
                        )
                    },
                    "identity": identity,
                }
                validated = validate_resume_rows([result], contract=contract, identity=identity)
                loaded[episode_id] = validated[episode_id]
                if on_episode is not None:
                    on_episode(loaded[episode_id])
    finally:
        if resource_closer is not None:
            resource_closer()
    _require(len(loaded) == EPISODE_COUNT, "runtime did not produce exact 384 episodes")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise S3ProbeExecutorError("refusing to overwrite existing S3 output")
    output_path.write_bytes(
        b"".join(canonical(loaded[str(row["episode_id"])]) for row in contract["schedule"])
    )
    return [loaded[str(row["episode_id"])] for row in contract["schedule"]]


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-dry-run", action="store_true")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--packet", type=Path, default=DEFAULT_PACKET)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--admission-dir", type=Path, default=DEFAULT_ADMISSION_DIR)
    parser.add_argument("--implementation-commit", required=True)
    parser.add_argument("--i-have-owner-approval", action="store_true")
    args = parser.parse_args(argv)
    if not args.cpu_dry_run:
        raise SystemExit("no deployment adapter is bundled; only --cpu-dry-run is available")
    result = preflight(
        acknowledged=args.i_have_owner_approval,
        environment_approved=os.getenv(OWNER_ENV) == "1",
        data_dir=args.data_dir,
        admission_dir=args.admission_dir,
        receipt_path=args.receipt,
        receipt_sha256=args.receipt_sha256,
        packet_path=args.packet,
        implementation_commit=args.implementation_commit,
    )
    print(
        json.dumps(
            {"status": result["status"], "s3_episodes": EPISODE_COUNT, "s24_episodes": 20},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
