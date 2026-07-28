"""Canonical owner-receipt and host gates for the corrected P2 packet.

The semantic membership decision is deliberately distinct from a compute
approval.  A compute approval exists only as a canonical receipt file plus an
out-of-band SHA-256 supplied to these gates.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from phase6.plan030_p2_corrected_identity import collect_policy_identity
from phase6.plan030_p2_corrected_membership import (
    DEFAULT_DATA_DIR,
    EPISODE_COUNT,
    OWNER_DECISIONS_SHA256,
    canonical,
    file_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKET_PATH = REPO_ROOT / "phase6/cuda-packets/PLAN030-P2-CORRECTED-PROBE/task_packet.md"
C15_PATH = "/root/autodl-tmp/checkpoints/agent_c15_merged/c0c15_0724_084538_ckpt0015_merged_bf16"
SIMULATOR_BASE = "/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B"
SIMULATOR_LORA = "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070"
FIXED_INTERPRETER = "/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python"
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_COMMIT = re.compile(r"[0-9a-f]{40}\Z")


class CorrectedReceiptError(RuntimeError):
    """A receipt, asset identity, or host gate failed closed."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise CorrectedReceiptError(message)


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA.fullmatch(value))


def packet_sha256() -> str:
    """Hash every executable packet file under the corrected packet directory."""
    root = PACKET_PATH.parent
    files = sorted(path for path in root.iterdir() if path.is_file() and not path.is_symlink())
    _require(
        {path.name for path in files}
        == {"task_packet.md", "launch_corrected_probe.sh", "sync_and_preflight.sh"},
        "packet inventory drift",
    )
    return _sha(canonical({path.name: file_sha256(path) for path in files}))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_bytes().splitlines(keepends=True):
        value = json.loads(line)
        _require(isinstance(value, dict) and canonical(value) == line, "schedule is noncanonical")
        rows.append(value)
    return rows


def build_execution_membership(*, data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Transform frozen schedule into semantic-membership-only generic schema."""
    rows = _jsonl(Path(data_dir) / "corrected_k8_schedule.jsonl")
    _require(len(rows) == EPISODE_COUNT, "schedule is not exactly 256 episodes")
    episodes: list[dict[str, Any]] = []
    for row in rows:
        _require(isinstance(row.get("episode_id"), str), "schedule episode ID drift")
        episodes.append(
            {
                "episode_id": row["episode_id"],
                "task_id": row["task_id"],
                "sample_index": row["sample_index"],
                "task_sha256": row["task_binding_sha256"],
                "source_sha256": row["source_file_sha256"],
            }
        )
    _require(
        len({item["episode_id"] for item in episodes}) == EPISODE_COUNT,
        "duplicate schedule episode",
    )
    unsigned = {
        "schema_version": 1,
        "owner_approved": True,
        "owner_approval_sha256": OWNER_DECISIONS_SHA256,
        "episode_count": EPISODE_COUNT,
        "episodes": episodes,
    }
    return {**unsigned, "membership_sha256": _sha(canonical(unsigned))}


def build_execution_freeze(*, data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Build a non-authorizing execution freeze; it has no compute approval field."""
    policy = collect_policy_identity(data_dir=data_dir)
    membership = build_execution_membership(data_dir=data_dir)
    schedule = Path(data_dir) / "corrected_k8_schedule.jsonl"
    source_freeze = Path(data_dir) / "corrected_k8_freeze.json"
    core = {
        "schema_version": 2,
        "freeze_id": "PLAN030-P2-CORRECTED-PROBE-EXECUTION-FREEZE-V2",
        "status": "CPU_READY_EXECUTION_RECEIPT_REQUIRED",
        "compute_execution_authorized": False,
        "episode_count": EPISODE_COUNT,
        "episode_ceiling": EPISODE_COUNT,
        "schedule_sha256": file_sha256(schedule),
        "source_freeze_sha256": file_sha256(source_freeze),
        "membership_sha256": membership["membership_sha256"],
        "policy_identity_hash": policy["policy_identity_hash"],
        "semantic_membership_approval_sha256": OWNER_DECISIONS_SHA256,
        "s24_r2_audit_report_sha256": policy["s24_r2_quarantine_proof"]["audit_report_sha256"],
        "selected_leak_intersection_count": 0,
        "external_provider_call_budget": 0,
        "provider_fallback": 0,
        "runtime": {
            "agent": "corrected_policy_bound_C15",
            "simulator": "P1_frozen_simulator",
            "c15_path": C15_PATH,
            "simulator_base": SIMULATOR_BASE,
            "simulator_lora": SIMULATOR_LORA,
            "fixed_interpreter": FIXED_INTERPRETER,
        },
        "resume_rule": "canonical atomic records only; receipt SHA, run root, and all identities must exactly match; no overwrite or mixed resume",
    }
    return {**core, "freeze_sha256": _sha(canonical(core))}


def build_owner_receipt_template(
    *,
    implementation_commit: str = "TODO_OWNER_FULL_CLEAN_COMMIT",
    run_root: str = "TODO_OWNER_RUN_ROOT",
) -> dict[str, Any]:
    """Build a canonical non-authorizing template; placeholders are never repaired."""
    freeze = build_execution_freeze()
    core = {
        "schema_version": 2,
        "receipt_id": "PLAN030-P2-CORRECTED-PROBE-OWNER-RECEIPT-V2",
        "status": "TEMPLATE_NOT_OWNER_APPROVED",
        "owner_compute_approved": False,
        "implementation_commit": implementation_commit,
        "run_root": run_root,
        "packet_sha256": packet_sha256(),
        "freeze_sha256": freeze["freeze_sha256"],
        "schedule_sha256": freeze["schedule_sha256"],
        "membership_sha256": freeze["membership_sha256"],
        "policy_identity_hash": freeze["policy_identity_hash"],
        "semantic_membership_approval_sha256": OWNER_DECISIONS_SHA256,
        "s24_r2_audit_report_sha256": freeze["s24_r2_audit_report_sha256"],
        "selected_leak_intersection_count": 0,
        "episode_ceiling": EPISODE_COUNT,
        "external_provider_call_budget": 0,
        "provider_fallback": 0,
        "c15_identity": {
            "path": C15_PATH,
            "tree_sha256": "TODO_OWNER_MEASURED_C15_TREE_SHA256",
            "tokenizer_identity_sha256": "TODO_OWNER_MEASURED_C15_TOKENIZER_IDENTITY_SHA256",
            "tokenizer_chat_template_sha256": "TODO_OWNER_MEASURED_C15_TOKENIZER_TEMPLATE_SHA256",
        },
        "simulator_identity": {
            "base_path": SIMULATOR_BASE,
            "base_tree_sha256": "TODO_OWNER_MEASURED_SIMULATOR_BASE_TREE_SHA256",
            "lora_path": SIMULATOR_LORA,
            "lora_tree_sha256": "TODO_OWNER_MEASURED_SIMULATOR_LORA_TREE_SHA256",
        },
        "interpreter_identity": {
            "path": FIXED_INTERPRETER,
            "resolved_path": "TODO_OWNER_RESOLVED_FIXED_INTERPRETER",
            "sha256": "TODO_OWNER_MEASURED_INTERPRETER_SHA256",
        },
        "gpu_requirement": {
            "mode": "exact",
            "count": 2,
            "names": ["NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 4090"],
            "owner_approved_equivalent": False,
            "must_be_idle": True,
        },
        "residual_process_check": {"before_load": True, "after_release": True},
    }
    return {**core, "receipt_template_sha256": _sha(canonical(core))}


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, text=True, capture_output=True, check=False)


def _canonical_receipt(path: Path, receipt_sha256: str) -> dict[str, Any]:
    _require(_is_sha(receipt_sha256), "receipt SHA must be a lowercase SHA-256")
    _require(
        path.is_file() and not path.is_symlink() and file_sha256(path) == receipt_sha256,
        "actual receipt file SHA drift",
    )
    raw = path.read_bytes()
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorrectedReceiptError("receipt is not canonical JSON") from exc
    _require(isinstance(value, dict) and canonical(value) == raw, "receipt is not canonical JSON")
    assert isinstance(value, dict)
    return value


def validate_owner_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Validate all immutable/nested declarations; file SHA is validated separately."""
    expected = build_owner_receipt_template()
    raw = dict(receipt)
    _require(set(raw) == set(expected), "receipt has unknown or missing fields")
    _require(
        raw["schema_version"] == expected["schema_version"]
        and raw["receipt_id"] == expected["receipt_id"]
        and raw["receipt_template_sha256"] == expected["receipt_template_sha256"],
        "receipt schema, identity, or template binding drift",
    )
    _require(
        raw["status"] == "OWNER_APPROVED" and raw["owner_compute_approved"] is True,
        "owner compute approval absent",
    )
    for field in (
        "packet_sha256",
        "freeze_sha256",
        "schedule_sha256",
        "membership_sha256",
        "policy_identity_hash",
        "semantic_membership_approval_sha256",
        "s24_r2_audit_report_sha256",
    ):
        _require(raw[field] == expected[field], f"receipt {field} drift")
    _require(
        _COMMIT.fullmatch(str(raw["implementation_commit"])) is not None, "receipt commit malformed"
    )
    run_root = raw["run_root"]
    _require(
        isinstance(run_root, str)
        and run_root.startswith("/")
        and run_root != "TODO_OWNER_RUN_ROOT"
        and "//" not in run_root
        and all(part not in {"", ".", ".."} for part in run_root.split("/")[1:]),
        "receipt run root malformed",
    )
    _require(
        raw["episode_ceiling"] == EPISODE_COUNT
        and raw["external_provider_call_budget"] == 0
        and raw["provider_fallback"] == 0
        and raw["selected_leak_intersection_count"] == 0,
        "receipt compute scope drift",
    )
    _require(
        raw["residual_process_check"] == {"before_load": True, "after_release": True},
        "receipt residual process declaration drift",
    )
    c15 = raw["c15_identity"]
    sim = raw["simulator_identity"]
    interpreter = raw["interpreter_identity"]
    _require(
        isinstance(c15, Mapping)
        and set(c15)
        == {"path", "tree_sha256", "tokenizer_identity_sha256", "tokenizer_chat_template_sha256"}
        and c15.get("path") == C15_PATH,
        "receipt C15 identity drift",
    )
    _require(
        isinstance(sim, Mapping)
        and set(sim) == {"base_path", "base_tree_sha256", "lora_path", "lora_tree_sha256"}
        and sim.get("base_path") == SIMULATOR_BASE
        and sim.get("lora_path") == SIMULATOR_LORA,
        "receipt simulator identity drift",
    )
    _require(
        isinstance(interpreter, Mapping)
        and set(interpreter) == {"path", "resolved_path", "sha256"}
        and interpreter.get("path") == FIXED_INTERPRETER
        and isinstance(interpreter.get("resolved_path"), str)
        and str(interpreter["resolved_path"]).startswith("/"),
        "receipt interpreter identity drift",
    )
    for item, fields in (
        (c15, ("tree_sha256", "tokenizer_identity_sha256", "tokenizer_chat_template_sha256")),
        (sim, ("base_tree_sha256", "lora_tree_sha256")),
        (interpreter, ("sha256",)),
    ):
        _require(all(_is_sha(item.get(field)) for field in fields), "receipt nested SHA malformed")
    gpu = raw["gpu_requirement"]
    _require(
        isinstance(gpu, Mapping)
        and set(gpu) == {"mode", "count", "names", "owner_approved_equivalent", "must_be_idle"}
        and gpu.get("count") == 2
        and gpu.get("must_be_idle") is True
        and isinstance(gpu.get("names"), list)
        and len(gpu["names"]) == 2
        and all(isinstance(name, str) and name for name in gpu["names"]),
        "receipt GPU declaration malformed",
    )
    _require(
        (
            gpu.get("mode") == "exact"
            and gpu.get("names") == ["NVIDIA GeForce RTX 4090"] * 2
            and gpu.get("owner_approved_equivalent") is False
        )
        or (gpu.get("mode") == "equivalent" and gpu.get("owner_approved_equivalent") is True),
        "receipt GPU equivalent declaration is not exact owner approval",
    )
    return raw


def load_owner_receipt(path: Path, receipt_sha256: str) -> dict[str, Any]:
    return validate_owner_receipt(_canonical_receipt(path, receipt_sha256))


def verify_clean_commit(commit: str, *, runner: Callable[[list[str]], Any] = _run) -> None:
    _require(_COMMIT.fullmatch(commit) is not None, "commit must be exact full lowercase SHA-1")
    head = runner(["git", "rev-parse", "HEAD"])
    _require(
        getattr(head, "returncode", 1) == 0 and getattr(head, "stdout", "").strip() == commit,
        "checkout HEAD drift",
    )
    dirty = runner(["git", "status", "--porcelain", "--untracked-files=all"])
    _require(
        getattr(dirty, "returncode", 1) == 0 and not getattr(dirty, "stdout", "").strip(),
        "checkout is dirty",
    )


def _assets() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    from phase6.plan030_s1_hardval_eval_executor import (
        checkpoint_tree_identity,
        validate_tokenizer_identity,
    )

    c15 = checkpoint_tree_identity(Path(C15_PATH))
    tokenizer = validate_tokenizer_identity(Path(C15_PATH))
    base = checkpoint_tree_identity(Path(SIMULATOR_BASE))
    lora = checkpoint_tree_identity(Path(SIMULATOR_LORA))
    template = next(
        (
            entry["sha256"]
            for entry in tokenizer["file_ledger"]
            if entry["path"] == "chat_template.jinja"
        ),
        None,
    )
    _require(isinstance(template, str), "C15 tokenizer chat_template.jinja is not retained")
    c15_aggregate = _sha(
        canonical(
            {
                "tree_sha256": c15["tree_sha256"],
                "tokenizer_digest_sha256": tokenizer["digest_sha256"],
                "chat_template_sha256": template,
            }
        )
    )
    return (
        {
            "tree_sha256": c15["tree_sha256"],
            "tokenizer_identity_sha256": c15_aggregate,
            "tokenizer_chat_template_sha256": template,
        },
        {"base_tree_sha256": base["tree_sha256"], "lora_tree_sha256": lora["tree_sha256"]},
        {
            "resolved_path": str(Path(FIXED_INTERPRETER).resolve(strict=True)),
            "sha256": file_sha256(Path(FIXED_INTERPRETER).resolve(strict=True)),
        },
    )


def gpu_inventory(*, runner: Callable[[list[str]], Any] = _run) -> list[str]:
    listing = runner(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    names = [line.strip() for line in getattr(listing, "stdout", "").splitlines() if line.strip()]
    _require(getattr(listing, "returncode", 1) == 0, "nvidia-smi inventory failed")
    processes = runner(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"])
    _require(
        getattr(processes, "returncode", 1) == 0 and not getattr(processes, "stdout", "").strip(),
        "residual GPU process exists",
    )
    return names


def validate_gpu_declaration(receipt: Mapping[str, Any], observed_names: list[str]) -> None:
    gpu = receipt["gpu_requirement"]
    _require(isinstance(gpu, Mapping), "receipt GPU declaration malformed")
    _require(
        len(observed_names) == gpu["count"] == 2 and observed_names == gpu["names"],
        "observed GPUs do not equal owner declaration",
    )


def require_no_gpu_compute_processes(*, runner: Callable[[list[str]], Any] = _run) -> None:
    result = runner(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"])
    _require(
        getattr(result, "returncode", 1) == 0 and not getattr(result, "stdout", "").strip(),
        "residual GPU process exists",
    )


def cpu_preflight(
    *,
    receipt_path: Path,
    receipt_sha256: str,
    expected_run_root: Path,
    git_runner: Callable[[list[str]], Any] = _run,
    gpu_runner: Callable[[list[str]], Any] = _run,
    asset_measure: Callable[[], tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = _assets,
) -> dict[str, Any]:
    """Independently bind file, checkout, assets, run root and exact GPUs before load."""
    receipt = load_owner_receipt(receipt_path, receipt_sha256)
    _require(packet_sha256() == receipt["packet_sha256"], "packet SHA drift")
    _require(receipt["run_root"] == str(expected_run_root), "receipt run root lexical drift")
    root = Path(expected_run_root)
    for ancestor in (root, *root.parents):
        _require(not ancestor.is_symlink(), "run root has a symlinked ancestor")
    _require(not root.exists(), "run root exists and could overwrite prior run")
    verify_clean_commit(receipt["implementation_commit"], runner=git_runner)
    import sys

    executing = Path(sys.executable).resolve(strict=True)
    _require(
        str(executing) == receipt["interpreter_identity"]["resolved_path"],
        "currently executing interpreter differs from receipt target",
    )
    c15, simulator, interpreter = asset_measure()
    _require(
        c15 == {key: receipt["c15_identity"][key] for key in c15}, "C15 or tokenizer identity drift"
    )
    _require(
        simulator == {key: receipt["simulator_identity"][key] for key in simulator},
        "simulator identity drift",
    )
    _require(
        interpreter == {key: receipt["interpreter_identity"][key] for key in interpreter},
        "interpreter identity drift",
    )
    observed = gpu_inventory(runner=gpu_runner)
    validate_gpu_declaration(receipt, observed)
    return {
        "status": "PASS_CPU_PREFLIGHT_OWNER_GATED",
        "receipt": receipt,
        "receipt_sha256": receipt_sha256,
        "gpus": observed,
        "execution_authorized": True,
    }
