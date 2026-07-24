"""CPU/disk-only SR5 combined K=8 Stage0 producer and read-only replay validator.

This module deliberately uses only the standard library plus the ``nvidia-smi`` and
``ps`` CLIs. It never imports or initializes torch, CUDA, vLLM, ART, providers,
or rollout code, and never acquires a lease.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pwd
import re
import shlex
import shutil
import socket
import stat
import subprocess
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

PROBE_ID = "sr5-combined-five-cell-k8-probe-20260723-r1"
FREEZE_FILE = "freeze.json"
LEDGER_FILE = "hashes.json"
STAGE0 = "STAGE_0_CPU_DISK_IDENTITY_ONLY_NO_LEASE_NO_CUDA_NO_VLLM"
AUTH_STAGE0 = "STAGE_0_CPU_DISK_REMOTE_IDENTITY_PREFLIGHT"
EXPECTED_HOST = "autodl-container-1sjfww9jxt-da9d609e"
EXPECTED_ACCOUNT = "root"
EXPECTED_SSH_ALIAS = "autodl_digitalcnzz"
AUTHORIZATION_FILE = "owner_stage0_authorization.json"
SYNC_FILE = "sync_manifest.json"
PORTABLE_FILES = {
    "remote_identity_manifest.json",
    "stage0_status.json",
    "progress.json",
    "preflight/authoritative_preflight_replay.json",
    "preflight/frozen_input_hashes.json",
    "preflight/gpu_inventory_before.json",
    "preflight/processes_before.json",
    "preflight/host_processes_before.json",
    "preflight/secret_scan.json",
    f"inputs/{AUTHORIZATION_FILE}",
    f"inputs/{SYNC_FILE}",
    LEDGER_FILE,
}
EXPECTED_DENIALS = [
    "P0_P1_P2_packet_formation",
    "K32",
    "SR6_SR7",
    "admission",
    "commit",
    "final_holdout_task_content",
    "provider_or_adjudicator",
    "push",
    "training",
]
SECRET_PATTERNS = (
    re.compile(r"(?i)(api[_-]?key|secret|token)\s*[:=]\s*['\"]?[A-Za-z0-9_-]{16,}"),
    re.compile(r"(?i)\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+"),
    re.compile(r"BEGIN (RSA |OPENSSH |EC )?PRIVATE KEY"),
)
FORBIDDEN_PROCESS_TOKENS = {
    "vllm",
    "ray",
    "torchrun",
    "accelerate",
    "free_rollout_eval.py",
    "rollout.py",
    "train_grpo.py",
    "minloop_launcher.py",
}


class Stage0ProducerError(RuntimeError):
    """A Stage0 publication or replay-integrity violation."""


def canonical(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def sha256_file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise Stage0ProducerError(f"regular file required: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_canonical_json(path: Path) -> dict[str, Any]:
    if path.is_symlink():
        raise Stage0ProducerError(f"symlinked JSON is forbidden: {path}")
    try:
        payload = path.read_bytes()
        value = json.loads(payload)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise Stage0ProducerError(f"invalid JSON: {path}") from exc
    if not isinstance(value, dict) or canonical(value) != payload:
        raise Stage0ProducerError(f"non-canonical JSON: {path}")
    return value


def atomic_canonical_write(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical(value)
    temporary = path.with_name(f".{path.name}.tmp")
    if temporary.exists() or temporary.is_symlink():
        raise Stage0ProducerError(f"stale publication temporary: {temporary}")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha256(payload)


def atomic_copy(path: Path, payload: bytes) -> str:
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise Stage0ProducerError("portable input is not JSON") from exc
    if not isinstance(value, dict) or canonical(value) != payload:
        raise Stage0ProducerError("portable input is not canonical JSON")
    return atomic_canonical_write(path, value)


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_tree_v1(root: Path) -> dict[str, Any]:
    if root.is_symlink() or not root.exists():
        raise Stage0ProducerError(f"identity root missing or symlinked: {root}")
    records: list[tuple[str, str]] = []
    if root.is_file():
        records.append((root.name, sha256_file(root)))
    elif root.is_dir():
        for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
            if path.is_symlink():
                raise Stage0ProducerError(f"identity descendant is symlinked: {path}")
            if path.is_file():
                records.append((path.relative_to(root).as_posix(), sha256_file(path)))
    else:
        raise Stage0ProducerError(f"unsupported identity root: {root}")
    if not records:
        raise Stage0ProducerError(f"identity root has no regular files: {root}")
    stream = b"".join(f"{relative}\0{digest}\n".encode() for relative, digest in records)
    return {"path": str(root), "tree_sha256": sha256(stream), "file_count": len(records)}


def _walk_regular_files(root: Path) -> list[Path]:
    paths: list[Path] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        if path.is_symlink():
            raise Stage0ProducerError(f"artifact symlink is forbidden: {path}")
        if path.is_file():
            paths.append(path)
    return paths


def _recursive_ledger(run_dir: Path) -> dict[str, str]:
    return {
        path.relative_to(run_dir).as_posix(): sha256_file(path)
        for path in _walk_regular_files(run_dir)
        if path != run_dir / LEDGER_FILE
    }


def finalize_root_ledger(run_dir: Path) -> str:
    ledger = run_dir / LEDGER_FILE
    if ledger.exists() or ledger.is_symlink():
        raise Stage0ProducerError("root ledger already exists; publication is immutable")
    return atomic_canonical_write(ledger, _recursive_ledger(run_dir))


def _command(
    argv: list[str], *, cwd: Path, env: Mapping[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, cwd=cwd, env=dict(env), capture_output=True, text=True, check=False)


def _safe_environment(repo_root: Path) -> dict[str, str]:
    return {"LC_ALL": "C", "PATH": os.defpath, "PYTHONPATH": f"{repo_root / 'src'}:{repo_root}"}


def _expected_preflight(freeze: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "status": "VALID_FROZEN_COMBINED_K8_PREFLIGHT_CUDA_NOT_AUTHORIZED_PREP_ONLY",
        "task_count": 120,
        "shard_task_counts": {"0": 60, "1": 60},
        "rollout_count": 960,
        "panel_sha256": freeze.get("panel_sha256"),
    }


def authoritative_preflight_replay(
    *,
    repo_root: Path,
    freeze: Mapping[str, Any],
    runner: Callable[..., subprocess.CompletedProcess[str]],
) -> dict[str, Any]:
    argv = [sys.executable, "-m", "phase6.s4r2_sr5_combined_k8_probe", "--validate-preflight"]
    environment = _safe_environment(repo_root)
    result = runner(argv, cwd=repo_root, env=environment)
    evidence = {
        "argv": argv,
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": sys.version,
        "cwd": str(repo_root),
        "environment": environment,
        "exit_code": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "stdout_sha256": sha256(result.stdout.encode()),
        "stderr_sha256": sha256(result.stderr.encode()),
    }
    try:
        parsed = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise Stage0ProducerError("authoritative preflight stdout is not JSON") from exc
    if result.returncode != 0 or parsed != _expected_preflight(freeze):
        raise Stage0ProducerError("authoritative frozen preflight replay failed")
    evidence["result"] = parsed
    return evidence


def _require_exact_keys(value: Mapping[str, Any], keys: set[str], label: str) -> None:
    if set(value) != keys:
        raise Stage0ProducerError(f"{label} has missing or unexpected fields")


def validate_authorization(value: Mapping[str, Any]) -> None:
    _require_exact_keys(
        value,
        {
            "schema_version",
            "authorization_id",
            "probe_id",
            "authorized_now",
            "explicitly_not_authorized",
            "remote",
            "stage1_conditional_authorization",
            "owner_decision",
        },
        "owner Stage0 authorization",
    )
    remote = value.get("remote")
    stage1 = value.get("stage1_conditional_authorization")
    if (
        value.get("schema_version") != 2
        or not isinstance(value.get("authorization_id"), str)
        or value.get("probe_id") != PROBE_ID
        or value.get("authorized_now") != [AUTH_STAGE0]
        or value.get("explicitly_not_authorized") != EXPECTED_DENIALS
        or not isinstance(remote, Mapping)
        or dict(remote)
        != {"host": EXPECTED_HOST, "account": EXPECTED_ACCOUNT, "ssh_alias": EXPECTED_SSH_ALIAS}
        or not isinstance(stage1, Mapping)
        or set(stage1) != {"scope", "condition", "fail_closed"}
        or stage1.get("scope") != "STAGE_1_K8_ROLLOUT_ONLY"
        or not all(
            isinstance(stage1.get(key), str) and stage1[key] for key in ("condition", "fail_closed")
        )
        or not isinstance(value.get("owner_decision"), str)
    ):
        raise Stage0ProducerError("owner Stage0 authorization differs from exact schema")


def _safe_relative_path(value: Any) -> str:
    if not isinstance(value, str) or not value or value.startswith("/"):
        raise Stage0ProducerError("sync path is unsafe")
    path = PurePosixPath(value)
    if any(part in {"", ".", ".."} for part in path.parts):
        raise Stage0ProducerError("sync path is unsafe")
    return path.as_posix()


def validate_sync_manifest(value: Mapping[str, Any], repo_root: Path) -> None:
    _require_exact_keys(
        value, {"schema_version", "git_head", "dirty_sync", "file_count", "files"}, "sync manifest"
    )
    files = value.get("files")
    if (
        value.get("schema_version") != 1
        or not isinstance(value.get("git_head"), str)
        or len(value["git_head"]) != 40
        or any(char not in "0123456789abcdef" for char in value["git_head"])
        or type(value.get("dirty_sync")) is not bool
        or type(value.get("file_count")) is not int
        or not isinstance(files, list)
        or value["file_count"] != len(files)
    ):
        raise Stage0ProducerError("sync manifest differs from exact schema")
    paths: list[str] = []
    for entry in files:
        if not isinstance(entry, Mapping):
            raise Stage0ProducerError("sync manifest file is malformed")
        _require_exact_keys(entry, {"path", "sha256", "size"}, "sync manifest file")
        relative = _safe_relative_path(entry.get("path"))
        if (
            not _is_sha256(entry.get("sha256"))
            or type(entry.get("size")) is not int
            or entry["size"] < 0
        ):
            raise Stage0ProducerError("sync manifest file identity is malformed")
        target = repo_root / relative
        if (
            target.is_symlink()
            or not target.is_file()
            or target.stat().st_size != entry["size"]
            or sha256_file(target) != entry["sha256"]
        ):
            raise Stage0ProducerError(f"sync manifest file drift: {relative}")
        paths.append(relative)
    if paths != sorted(paths) or len(paths) != len(set(paths)):
        raise Stage0ProducerError("sync manifest paths must be unique and sorted")


def _frozen_input_hashes(
    repo_root: Path, data_dir: Path, freeze: Mapping[str, Any]
) -> dict[str, str]:
    values = {
        "freeze.json": sha256_file(data_dir / FREEZE_FILE),
        "panel_manifest.jsonl": sha256_file(data_dir / "panel_manifest.jsonl"),
        "combined_supplemental_tasks.jsonl": sha256_file(
            data_dir / "combined_supplemental_tasks.jsonl"
        ),
        "shards/shard0_manifest.jsonl": sha256_file(data_dir / "shards/shard0_manifest.jsonl"),
        "shards/shard1_manifest.jsonl": sha256_file(data_dir / "shards/shard1_manifest.jsonl"),
    }
    for field in ("input_hashes", "code_hashes"):
        entries = freeze.get(field)
        if not isinstance(entries, list):
            raise Stage0ProducerError(f"freeze lacks {field}")
        for entry in entries:
            if (
                not isinstance(entry, Mapping)
                or not isinstance(entry.get("path"), str)
                or not _is_sha256(entry.get("sha256"))
            ):
                raise Stage0ProducerError(f"freeze {field} identity is malformed")
            if sha256_file(repo_root / entry["path"]) != entry["sha256"]:
                raise Stage0ProducerError(f"frozen source drift: {entry['path']}")
            values[entry["path"]] = entry["sha256"]
    return dict(sorted(values.items()))


def _bind_portable_input(
    source: Path, destination: Path, validator: Callable[[Mapping[str, Any]], None]
) -> dict[str, str]:
    payload = source.read_bytes()
    value = read_canonical_json(source)
    validator(value)
    digest = atomic_copy(destination, payload)
    return {"path": f"{destination.parent.name}/{destination.name}", "sha256": digest}


def _inventory_and_process_safety(
    *,
    repo_root: Path,
    runner: Callable[..., subprocess.CompletedProcess[str]],
    resolve: Callable[[str], str | None],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    executable = resolve("nvidia-smi")
    if not executable:
        raise Stage0ProducerError("nvidia-smi is unavailable")
    env = _safe_environment(repo_root)
    inventory = runner([executable, "-L"], cwd=repo_root, env=env)
    if inventory.returncode != 0:
        raise Stage0ProducerError("nvidia-smi inventory failed")
    lines = [line.strip() for line in inventory.stdout.splitlines() if line.strip()]
    if len(lines) != 2 or any(not re.fullmatch(r"GPU [01]: .*RTX 4090.*", line) for line in lines):
        raise Stage0ProducerError("GPU inventory is not exactly two RTX 4090 devices")
    processes = runner(
        [executable, "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        cwd=repo_root,
        env=env,
    )
    if processes.returncode != 0:
        raise Stage0ProducerError("nvidia-smi compute-process query failed")
    active = [line.strip() for line in processes.stdout.splitlines() if line.strip()]
    if active:
        raise Stage0ProducerError("active GPU compute application detected")
    host = runner(["ps", "-eo", "pid=,ppid=,comm=,args="], cwd=repo_root, env=env)
    if host.returncode != 0:
        raise Stage0ProducerError("ps process scan failed")
    rows: list[tuple[int, int, str, str]] = []
    parents: dict[int, int] = {}
    for line in host.stdout.splitlines():
        fields = line.split(None, 3)
        if len(fields) != 4 or not fields[0].isdigit() or not fields[1].isdigit():
            raise Stage0ProducerError("ps process scan is malformed")
        pid, ppid = int(fields[0]), int(fields[1])
        rows.append((pid, ppid, fields[2], fields[3]))
        parents[pid] = ppid
    excluded = {os.getpid(), os.getppid()}
    cursor = os.getpid()
    while cursor in parents and cursor not in excluded - {os.getpid()}:
        cursor = parents[cursor]
        excluded.add(cursor)
    forbidden: list[dict[str, Any]] = []
    for pid, _ppid, comm, args in rows:
        if pid in excluded:
            continue
        try:
            tokens = [Path(token).name for token in shlex.split(args)]
        except ValueError as exc:
            raise Stage0ProducerError("ps process arguments are malformed") from exc
        if Path(comm).name in FORBIDDEN_PROCESS_TOKENS or any(
            token in FORBIDDEN_PROCESS_TOKENS for token in tokens
        ):
            forbidden.append({"pid": pid, "comm": comm})
    if forbidden:
        raise Stage0ProducerError("forbidden execution process detected")
    return (
        {"status": "IDLE", "argv": [executable, "-L"], "devices": lines, "exit_code": 0},
        {
            "status": "IDLE",
            "argv": [executable, "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            "active_compute_applications": [],
            "exit_code": 0,
        },
        {
            "status": "IDLE",
            "argv": ["ps", "-eo", "pid=,ppid=,comm=,args="],
            "forbidden_processes": [],
            "scanned_process_count": len(rows),
            "exit_code": 0,
        },
    )


def _secret_scan(root: Path) -> dict[str, Any]:
    findings = 0
    scanned: list[str] = []
    for path in _walk_regular_files(root):
        if path.name in {LEDGER_FILE, "secret_scan.json"}:
            continue
        scanned.append(path.relative_to(root).as_posix())
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        findings += sum(bool(pattern.search(text)) for pattern in SECRET_PATTERNS)
    return {
        "status": "CLEAN" if findings == 0 else "FINDINGS",
        "findings": findings,
        "scanned_paths": scanned,
    }


def _readonly_tree(run_dir: Path) -> None:
    paths = [run_dir, *[path for path in run_dir.rglob("*") if not path.is_symlink()]]
    for path in sorted(paths, key=lambda item: len(item.parts), reverse=True):
        try:
            os.chmod(path, 0o555 if path.is_dir() else 0o444)
        except OSError as exc:
            raise Stage0ProducerError("failed to make Stage0 bundle read-only") from exc


def _write_failure(run_dir: Path, exc: Exception) -> None:
    if (run_dir / LEDGER_FILE).exists():
        return
    atomic_canonical_write(
        run_dir / "failure.json",
        {"exception_class": type(exc).__name__, "message": "Stage0 pre-ledger validation failed"},
    )
    atomic_canonical_write(
        run_dir / "progress.json",
        {"status": "FAILED", "phase": "terminal", "updated_at_utc": utc_now()},
    )


def publish_stage0(
    *,
    run_dir: Path,
    repo_root: Path,
    data_dir: Path,
    sync_manifest: Path,
    authorization: Path,
    runner: Callable[..., subprocess.CompletedProcess[str]] = _command,
    resolve_executable: Callable[[str], str | None] = shutil.which,
) -> dict[str, Any]:
    """Publish a fresh portable Stage0 bundle; no GPU runtime is initialized."""
    if run_dir.exists() or run_dir.is_symlink():
        raise Stage0ProducerError("Stage0 run directory must be fresh")
    run_dir.mkdir(parents=True)
    ledger_published = False
    try:
        atomic_canonical_write(
            run_dir / "progress.json",
            {"status": "STARTED", "phase": "boot", "updated_at_utc": utc_now()},
        )
        freeze = read_canonical_json(data_dir / FREEZE_FILE)
        contract = freeze.get("remote_identity_contract")
        if (
            not isinstance(contract, Mapping)
            or contract.get("stage") != STAGE0
            or freeze.get("probe_id") != PROBE_ID
        ):
            raise Stage0ProducerError("freeze lacks exact Stage0 contract")
        paths, stream_hashes = contract.get("remote_paths"), contract.get("stream1_file_sha256")
        if not isinstance(paths, Mapping) or not isinstance(stream_hashes, Mapping):
            raise Stage0ProducerError("remote identity contract is malformed")
        auth_binding = _bind_portable_input(
            authorization, run_dir / "inputs" / AUTHORIZATION_FILE, validate_authorization
        )
        sync_binding = _bind_portable_input(
            sync_manifest,
            run_dir / "inputs" / SYNC_FILE,
            lambda value: validate_sync_manifest(value, repo_root),
        )
        host, account = socket.gethostname(), pwd.getpwuid(os.geteuid()).pw_name
        if host != EXPECTED_HOST or account != EXPECTED_ACCOUNT:
            raise Stage0ProducerError("observed host/account differs from authorization")
        atomic_canonical_write(
            run_dir / "progress.json",
            {"status": "RUNNING", "phase": "authoritative_preflight", "updated_at_utc": utc_now()},
        )
        atomic_canonical_write(
            run_dir / "preflight" / "authoritative_preflight_replay.json",
            authoritative_preflight_replay(repo_root=repo_root, freeze=freeze, runner=runner),
        )
        inventory, gpu_processes, host_processes = _inventory_and_process_safety(
            repo_root=repo_root, runner=runner, resolve=resolve_executable
        )
        atomic_canonical_write(run_dir / "preflight" / "gpu_inventory_before.json", inventory)
        atomic_canonical_write(run_dir / "preflight" / "processes_before.json", gpu_processes)
        atomic_canonical_write(run_dir / "preflight" / "host_processes_before.json", host_processes)
        frozen_inputs = _frozen_input_hashes(repo_root, data_dir, freeze)
        stream_root = paths.get("stream1_dir")
        if not isinstance(stream_root, str):
            raise Stage0ProducerError("remote contract lacks Stream1 path")
        actual_stream = {
            str(name): sha256_file(Path(stream_root) / str(name)) for name in stream_hashes
        }
        if actual_stream != stream_hashes:
            raise Stage0ProducerError("Stream1 digest drift")
        atomic_canonical_write(
            run_dir / "preflight" / "frozen_input_hashes.json",
            {"frozen_input_hashes": frozen_inputs, "stream1_file_sha256": actual_stream},
        )
        identities = {
            str(name): sha256_tree_v1(Path(str(remote_path)))
            for name, remote_path in sorted(paths.items())
        }
        atomic_canonical_write(
            run_dir / "remote_identity_manifest.json",
            {
                "schema_version": 1,
                "probe_id": PROBE_ID,
                "stage": STAGE0,
                "algorithm": contract.get("algorithm"),
                "remote_host": host,
                "remote_account": account,
                "sync_lineage": f"portable-sync:{sync_binding['sha256']}",
                "sync_tree_sha256": sync_binding["sha256"],
                "frozen_input_hashes": frozen_inputs,
                "identities": identities,
                "stream1_file_sha256": actual_stream,
                "authorization_binding": {
                    "authorization_path": auth_binding["path"],
                    "authorization_sha256": auth_binding["sha256"],
                    "sync_path": sync_binding["path"],
                    "sync_sha256": sync_binding["sha256"],
                },
                "authorization_boundary": {
                    "cuda_initialized": False,
                    "gpu_lease": False,
                    "torch_cuda_imported": False,
                    "vllm_imported": False,
                    "art_imported": False,
                    "provider_or_adjudicator": False,
                    "rollout": False,
                    "training": False,
                    "commit_or_push": False,
                },
            },
        )
        atomic_canonical_write(
            run_dir / "stage0_status.json",
            {
                "status": "STAGE0_COMPLETE_AWAITING_REVIEW",
                "stage1_entered": False,
                "cuda_initialized": False,
                "gpu_lease": False,
                "finalization_order": [
                    "write_status_and_progress",
                    "scan_portable_artifacts",
                    "write_root_hashes_json_last",
                ],
            },
        )
        atomic_canonical_write(
            run_dir / "progress.json",
            {
                "status": "FINALIZING",
                "phase": "secret_scan_then_root_ledger",
                "updated_at_utc": utc_now(),
            },
        )
        secret_scan = _secret_scan(run_dir)
        atomic_canonical_write(run_dir / "preflight" / "secret_scan.json", secret_scan)
        if secret_scan["status"] != "CLEAN" or secret_scan["findings"] != 0:
            raise Stage0ProducerError("secret scan found portable artifact findings")
        ledger_sha256 = finalize_root_ledger(run_dir)
        ledger_published = True
        _readonly_tree(run_dir)
        validate_stage0_bundle(run_dir)
        return {"status": "STAGE0_COMPLETE_AWAITING_REVIEW", "root_ledger_sha256": ledger_sha256}
    except Exception as exc:
        if not ledger_published:
            _write_failure(run_dir, exc)
        raise


def validate_stage0_bundle(run_dir: Path) -> dict[str, Any]:
    """Read-only replay of a finalized Stage0 bundle; no artifacts are written."""
    if run_dir.is_symlink() or not run_dir.is_dir():
        raise Stage0ProducerError("Stage0 bundle root is invalid")
    files = {path.relative_to(run_dir).as_posix(): path for path in _walk_regular_files(run_dir)}
    if set(files) != PORTABLE_FILES:
        raise Stage0ProducerError("Stage0 bundle has missing or unexpected files")
    for path in [run_dir, *files.values(), *[item for item in run_dir.rglob("*") if item.is_dir()]]:
        if stat.S_IMODE(path.stat().st_mode) & 0o222:
            raise Stage0ProducerError("final Stage0 bundle is not read-only")
    ledger = read_canonical_json(files[LEDGER_FILE])
    if ledger != _recursive_ledger(run_dir):
        raise Stage0ProducerError("Stage0 recursive root ledger is incomplete or stale")
    values = {relative: read_canonical_json(path) for relative, path in files.items()}
    if (
        values["progress.json"].get("status") != "FINALIZING"
        or values["stage0_status.json"].get("status") != "STAGE0_COMPLETE_AWAITING_REVIEW"
    ):
        raise Stage0ProducerError("Stage0 terminal status is malformed")
    scan = values["preflight/secret_scan.json"]
    if scan.get("status") != "CLEAN" or scan.get("findings") != 0:
        raise Stage0ProducerError("Stage0 secret scan is not clean")
    replay = values["preflight/authoritative_preflight_replay.json"]
    if (
        replay.get("exit_code") != 0
        or replay.get("result", {}).get("status")
        != "VALID_FROZEN_COMBINED_K8_PREFLIGHT_CUDA_NOT_AUTHORIZED_PREP_ONLY"
    ):
        raise Stage0ProducerError("Stage0 authoritative preflight evidence is malformed")
    manifest = values["remote_identity_manifest.json"]
    binding = manifest.get("authorization_binding")
    if not isinstance(binding, Mapping):
        raise Stage0ProducerError("Stage0 portable bindings are malformed")
    for relative, path_key, hash_key in (
        (f"inputs/{AUTHORIZATION_FILE}", "authorization_path", "authorization_sha256"),
        (f"inputs/{SYNC_FILE}", "sync_path", "sync_sha256"),
    ):
        if binding.get(path_key) != relative or binding.get(hash_key) != sha256_file(
            files[relative]
        ):
            raise Stage0ProducerError("Stage0 portable binding drifted")
    validate_authorization(values[f"inputs/{AUTHORIZATION_FILE}"])
    return {
        "status": "VALID_FINALIZED_STAGE0_CPU_DISK_BUNDLE",
        "root_ledger_sha256": sha256_file(files[LEDGER_FILE]),
    }


def _cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--publish", action="store_true")
    group.add_argument("--validate", action="store_true")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--sync-manifest", type=Path)
    parser.add_argument("--authorization", type=Path)
    args = parser.parse_args()
    if args.validate:
        result = validate_stage0_bundle(args.run_dir)
    else:
        if not args.sync_manifest or not args.authorization:
            parser.error("--publish requires --sync-manifest and --authorization")
        repo_root = args.repo_root.resolve()
        result = publish_stage0(
            run_dir=args.run_dir,
            repo_root=repo_root,
            data_dir=args.data_dir or repo_root / "phase6/data/sr5_combined_five_cell_k8_probe",
            sync_manifest=args.sync_manifest,
            authorization=args.authorization,
        )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
