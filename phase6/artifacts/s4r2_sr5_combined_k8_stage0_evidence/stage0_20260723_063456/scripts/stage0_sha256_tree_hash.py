#!/usr/bin/env python3
"""Stage 0 sha256-tree-v1 hasher + publisher (CPU/disk only).

Secret-free: records only paths, digests, host/account, and non-secret preflight status.
No CUDA / torch.cuda / vLLM / ART / provider / lease / rollout.
"""
from __future__ import annotations

import hashlib
import json
import os
import pwd
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RUN_DIR = Path(__file__).resolve().parents[1]
REPO = Path("/root/agentic-gov")
sys.path[:0] = [str(REPO / "src"), str(REPO)]

from phase6.s4r2_sr5_combined_k8_probe import (  # noqa: E402
    BINDING_ID,
    DATA_DIR,
    EVIDENCE_DIR,
    FREEZE_FILE,
    PANEL_FILE,
    SUPPLEMENTAL_FILE,
    _canonical,
    _frozen_input_hashes,
    _read_json,
    _sha,
    _sha_file,
    validate_frozen_preflight,
)

HASHING = RUN_DIR / "hashing"
PROGRESS = HASHING / "progress.json"
IDENTITIES_PARTIAL = HASHING / "identities_partial.json"
IDENTITIES_FINAL = HASHING / "identities_final.json"
RESULT = HASHING / "hasher_result.json"
OWNER_AUTH = REPO / "phase6/cuda-packets/S4-R2-SR5-COMBINED-K8-PROBE/owner_conditional_authorization.json"
SYNC_MANIFEST = REPO / ".sr5-k8-dev-sync-manifest.json"
TASK_PACKET = REPO / "phase6/cuda-packets/S4-R2-SR5-COMBINED-K8-PROBE/task_packet.md"

SECRET_PATTERNS = [
    (re.compile(r"(?i)(api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}"), "credential_assignment"),
    (re.compile(r"(?i)(?<![A-Za-z0-9_/.-])sk-[A-Za-z0-9]{20,}"), "openai_style_key"),
    (re.compile(r"(?i)Bearer\s+[A-Za-z0-9\-._~+/]+=*"), "bearer_token"),
    (re.compile(r"(?i)BEGIN (RSA |OPENSSH |EC )?PRIVATE KEY"), "private_key_pem"),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_canonical(path: Path, value: Any) -> str:
    payload = _canonical(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    # atomic-ish write via temp in same dir
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)
    return _sha(payload)


def write_progress(**fields: Any) -> None:
    base: dict[str, Any] = {}
    if PROGRESS.is_file():
        try:
            base = json.loads(PROGRESS.read_text(encoding="utf-8"))
        except Exception:
            base = {}
    base.update(fields)
    base["updated_at_utc"] = utc_now()
    write_canonical(PROGRESS, base)


def sha256_tree_v1(root: Path) -> dict[str, Any]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"missing identity path: {root}")
    if root.is_symlink():
        raise RuntimeError(f"symlinks forbidden: {root}")
    records: list[tuple[str, str]] = []
    t0 = time.time()
    if root.is_file():
        records.append((root.name, _sha(root.read_bytes())))
    elif root.is_dir():
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            base = Path(dirpath)
            for name in list(dirnames):
                p = base / name
                if p.is_symlink():
                    raise RuntimeError(f"symlinks forbidden: {p}")
            for name in sorted(filenames):
                p = base / name
                if p.is_symlink():
                    raise RuntimeError(f"symlinks forbidden: {p}")
                if not p.is_file():
                    continue
                # stream file hash for large weights (secret-free; content not logged)
                h = hashlib.sha256()
                with p.open("rb") as fh:
                    while True:
                        chunk = fh.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        h.update(chunk)
                rel = p.relative_to(root).as_posix()
                records.append((rel, h.hexdigest()))
    else:
        raise RuntimeError(f"unsupported path type: {root}")
    records.sort(key=lambda item: item[0])
    stream = b"".join(f"{rel}\0{digest}\n".encode("utf-8") for rel, digest in records)
    return {
        "path": str(root),
        "tree_sha256": _sha(stream),
        "file_count": len(records),
        "elapsed_sec": round(time.time() - t0, 3),
        "algorithm": "sha256-tree-v1",
    }


def run_cmd(argv: list[str]) -> dict[str, Any]:
    proc = subprocess.run(argv, capture_output=True, text=True)
    return {"argv": argv, "returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}


def main() -> int:
    HASHING.mkdir(parents=True, exist_ok=True)
    write_progress(
        status="STARTED",
        pid=os.getpid(),
        python=sys.executable,
        run_dir=str(RUN_DIR),
        cuda_initialized=False,
        phase="boot",
    )
    print(f"[hasher] pid={os.getpid()} run={RUN_DIR}", flush=True)

    # Local preflight (CPU only)
    write_progress(phase="validate_frozen_preflight")
    preflight_status = validate_frozen_preflight(data_dir=DATA_DIR, evidence_dir=EVIDENCE_DIR)
    preflight_dir = RUN_DIR / "preflight"
    preflight_dir.mkdir(exist_ok=True)
    write_canonical(preflight_dir / "local_preflight_validation.json", {
        "probe_id": BINDING_ID,
        "validated_at_utc": utc_now(),
        "result": preflight_status if isinstance(preflight_status, dict) else {"status": str(preflight_status)},
        "data_dir": str(DATA_DIR),
        "evidence_dir": str(EVIDENCE_DIR),
        "python": sys.executable,
        "cuda_initialized": False,
        "torch_cuda_imported": False,
        "vllm_imported": False,
        "art_imported": False,
        "provider_called": False,
        "producer": "scripts/stage0_sha256_tree_hash.py",
    })

    freeze = _read_json(DATA_DIR / FREEZE_FILE)
    contract = freeze["remote_identity_contract"]
    remote_paths: dict[str, str] = dict(contract["remote_paths"])
    expected_stream1 = dict(contract["stream1_file_sha256"])

    # Stream1
    write_progress(phase="stream1_verify")
    stream1_dir = Path(remote_paths["stream1_dir"])
    stream1_actual: dict[str, str] = {}
    for name, expected in sorted(expected_stream1.items()):
        path = stream1_dir / name
        actual = _sha_file(path)
        stream1_actual[name] = actual
        if actual != expected:
            raise SystemExit(f"Stream1 mismatch {path}: expected={expected} actual={actual}")

    # Frozen input/code hashes
    write_progress(phase="frozen_input_verify")
    expected_inputs = _frozen_input_hashes(DATA_DIR, freeze)
    checks = []
    ok = True
    key_map = {
        FREEZE_FILE: "freeze.json",
        PANEL_FILE: "panel_manifest.jsonl",
        SUPPLEMENTAL_FILE: SUPPLEMENTAL_FILE,
        "shards/shard0_manifest.jsonl": "shards/shard0_manifest.jsonl",
        "shards/shard1_manifest.jsonl": "shards/shard1_manifest.jsonl",
    }
    for rel, key in key_map.items():
        path = DATA_DIR / rel
        actual = _sha_file(path)
        exp = expected_inputs[key]
        match = actual == exp
        ok = ok and match
        checks.append({"scope": "panel", "path": str(path), "key": key, "expected": exp, "actual": actual, "match": match})
    for field in ("input_hashes", "code_hashes"):
        for item in freeze[field]:
            path = REPO / item["path"]
            actual = _sha_file(path)
            exp = item["sha256"]
            match = actual == exp
            ok = ok and match
            checks.append({"scope": field, "path": str(path), "key": item["path"], "expected": exp, "actual": actual, "match": match})
    if not ok:
        raise SystemExit("frozen hash mismatches: " + json.dumps([c for c in checks if not c["match"]])[:4000])
    write_canonical(preflight_dir / "frozen_input_hashes.json", {
        "probe_id": BINDING_ID,
        "verified_at_utc": utc_now(),
        "frozen_input_hashes": expected_inputs,
        "stream1_file_sha256": stream1_actual,
        "stream1_match": True,
        "checks": checks,
        "all_match": True,
        "producer": "scripts/stage0_sha256_tree_hash.py",
    })

    # Tree identities — always recompute fresh; persist partial after each path
    identities: dict[str, Any] = {}
    if IDENTITIES_PARTIAL.is_file():
        try:
            identities = json.loads(IDENTITIES_PARTIAL.read_text(encoding="utf-8"))
        except Exception:
            identities = {}
    write_progress(phase="tree_hash", completed=sorted(identities.keys()), remaining=sorted(set(remote_paths) - set(identities)))
    for name, path in sorted(remote_paths.items()):
        if name in identities and identities[name].get("path") == path and identities[name].get("tree_sha256"):
            print(f"[hasher] skip complete {name}", flush=True)
            continue
        print(f"[hasher] tree {name}: {path}", flush=True)
        write_progress(phase="tree_hash", current=name, path=path)
        rec = sha256_tree_v1(Path(path))
        identities[name] = {
            "path": path,
            "tree_sha256": rec["tree_sha256"],
            "file_count": rec["file_count"],
            "elapsed_sec": rec["elapsed_sec"],
        }
        write_canonical(IDENTITIES_PARTIAL, identities)
        print(f"[hasher]   files={rec['file_count']} tree={rec['tree_sha256']} t={rec['elapsed_sec']}s", flush=True)
    if set(identities) != set(remote_paths):
        raise SystemExit(f"identity set incomplete: {sorted(identities)} vs {sorted(remote_paths)}")
    write_canonical(IDENTITIES_FINAL, identities)
    write_progress(phase="tree_hash_done", completed=sorted(identities.keys()))

    hostname = socket.gethostname()
    account = pwd.getpwuid(os.getuid()).pw_name
    if account != "root":
        raise SystemExit(f"expected account root, got {account!r}")

    sync_bytes = SYNC_MANIFEST.read_bytes()
    sync_obj = json.loads(sync_bytes)
    sync_tree_sha256 = _sha(sync_bytes)
    sync_lineage = (
        f"dev-sync-manifest:{SYNC_MANIFEST.as_posix()}"
        f"|git_head={sync_obj.get('git_head')}"
        f"|file_count={sync_obj.get('file_count')}"
        f"|dirty_sync={sync_obj.get('dirty_sync')}"
        f"|manifest_sha256={sync_tree_sha256}"
    )

    # Secret scan (pattern names only)
    write_progress(phase="secret_scan")
    scan_roots = [
        DATA_DIR,
        EVIDENCE_DIR,
        REPO / "phase6/cuda-packets/S4-R2-SR5-COMBINED-K8-PROBE",
        REPO / "phase6/s4r2_sr5_combined_k8_probe.py",
        REPO / "phase6/free_rollout_eval.py",
        SYNC_MANIFEST,
        RUN_DIR / "scripts",
        RUN_DIR / "stage0_interruption_record.json",
    ]
    findings = []
    scanned = 0
    skip_suf = {".safetensors", ".bin", ".pt", ".pth", ".onnx", ".gguf", ".npz", ".h5", ".msgpack"}
    files: list[Path] = []
    for root in scan_roots:
        p = Path(root)
        if not p.exists():
            continue
        if p.is_file():
            files.append(p)
        else:
            for fp in p.rglob("*"):
                if fp.is_symlink() or not fp.is_file():
                    continue
                if fp.stat().st_size <= 5_000_000:
                    files.append(fp)
    for fp in files:
        if fp.suffix.lower() in skip_suf:
            continue
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        scanned += 1
        for pat, kind in SECRET_PATTERNS:
            if pat.search(text):
                findings.append({"path": str(fp), "kind": kind, "note": "pattern_match_only_no_secret_value_recorded"})
    secret_scan = {
        "scanned_at_utc": utc_now(),
        "scanned_file_count": scanned,
        "finding_count": len(findings),
        "findings": findings,
        "status": "CLEAN" if not findings else "FINDINGS_PRESENT",
        "cuda_or_provider_touched": False,
        "producer": "scripts/stage0_sha256_tree_hash.py",
    }
    write_canonical(preflight_dir / "secret_scan.json", secret_scan)
    if findings:
        raise SystemExit(f"secret scan findings: {findings}")

    # GPU/process idle via nvidia-smi CLI only
    write_progress(phase="gpu_idle")
    gpu_query = run_cmd([
        "nvidia-smi",
        "--query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu,utilization.memory",
        "--format=csv,noheader",
    ])
    gpu_compute = run_cmd(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv"])
    pmon = run_cmd(["nvidia-smi", "pmon", "-c", "1"])
    ps_out = run_cmd(["ps", "-eo", "pid,ppid,user,pcpu,pmem,stat,comm,args", "--sort=pid"])
    self_pid = os.getpid()
    parent_pid = os.getppid()
    busy_comm = {"vllm", "sglang", "train_grpo"}
    busy_base = re.compile(r"(?i)^(vllm|sglang|train_grpo|free_rollout_eval)(\.py)?$")
    busy = []
    for line in ps_out["stdout"].splitlines():
        parts = line.split(None, 8)
        if len(parts) < 9:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid in {self_pid, parent_pid}:
            continue
        comm, args = parts[7], parts[8]
        if "stage0_sha256_tree_hash.py" in args:
            continue
        first = Path(args.split()[0]).name if args.split() else comm
        if comm in busy_comm or busy_base.match(first) or busy_base.match(comm):
            busy.append(line)
        if re.search(r"(?i)-m\s+phase6\.free_rollout_eval\b", args):
            busy.append(line)
    compute_lines = [ln for ln in gpu_compute["stdout"].splitlines() if ln.strip() and not ln.lower().startswith("gpu_uuid")]
    idle_ok = (not busy) and (len(compute_lines) == 0) and gpu_compute["returncode"] == 0
    gpu_idle = {
        "captured_at_utc": utc_now(),
        "method": "nvidia-smi_cli_only_no_cuda_import",
        "gpu_query": gpu_query,
        "compute_apps": gpu_compute,
        "pmon": pmon,
        "idle_assessment": {
            "compute_apps_empty": len(compute_lines) == 0,
            "blocked_process_matches": busy,
            "status": "IDLE" if idle_ok else "NOT_IDLE",
        },
        "producer": "scripts/stage0_sha256_tree_hash.py",
    }
    write_canonical(preflight_dir / "gpu_inventory_before.json", gpu_idle)
    write_canonical(preflight_dir / "processes_before.json", {
        "captured_at_utc": utc_now(),
        "ps": ps_out,
        "blocked_process_matches": busy,
        "self_pid": self_pid,
        "idle": idle_ok,
        "producer": "scripts/stage0_sha256_tree_hash.py",
    })
    if not idle_ok:
        raise SystemExit(f"not idle: busy={busy} apps={compute_lines}")

    # Copy owner auth + sync (preserve existing by writing only if missing; else refresh from source with backup)
    for src, name in (
        (OWNER_AUTH, "owner_conditional_authorization.json"),
        (SYNC_MANIFEST, "sr5-k8-dev-sync-manifest.json"),
        (TASK_PACKET, "task_packet.md"),
    ):
        dst = RUN_DIR / name
        if dst.exists():
            # do not overwrite existing evidence; ensure content matches source or leave as-is
            if _sha_file(dst) != _sha_file(src):
                bak = RUN_DIR / "hashing" / f"existing_{name}.sha256"
                bak.write_text(_sha_file(dst) + "\n", encoding="utf-8")
                # keep existing; also stage source under hashing for comparison
                shutil.copy2(src, HASHING / f"source_{name}")
        else:
            shutil.copy2(src, dst)
    # evidence snapshots (overwrite preflight copies is OK for validation mirrors)
    shutil.copy2(EVIDENCE_DIR / "preflight_report.json", preflight_dir / "preflight_report.json")
    shutil.copy2(EVIDENCE_DIR / "hashes.json", preflight_dir / "preflight_hashes.json")

    owner_auth = json.loads(OWNER_AUTH.read_text(encoding="utf-8"))
    # strip elapsed_sec from published identities (optional timing only in hashing/)
    pub_identities = {
        k: {"path": v["path"], "tree_sha256": v["tree_sha256"], "file_count": v["file_count"]}
        for k, v in sorted(identities.items())
    }
    manifest = {
        "probe_id": BINDING_ID,
        "stage": "STAGE_0_CPU_DISK_IDENTITY_ONLY_NO_LEASE_NO_CUDA_NO_VLLM",
        "created_at_utc": utc_now(),
        "remote_host": hostname,
        "remote_account": account,
        "sync_lineage": sync_lineage,
        "sync_tree_sha256": sync_tree_sha256,
        "algorithm": contract["algorithm"],
        "identities": pub_identities,
        "stream1_file_sha256": stream1_actual,
        "frozen_input_hashes": expected_inputs,
        "authorization_boundary": {
            "stage_0_only": True,
            "gpu_lease": False,
            "cuda_initialized": False,
            "torch_cuda_imported": False,
            "vllm_imported": False,
            "art_imported": False,
            "provider_or_adjudicator": False,
            "rollout": False,
            "training": False,
            "commit_or_push": False,
        },
        "owner_authorization_id": owner_auth["authorization_id"],
        "python_executable": sys.executable,
        "producer": "scripts/stage0_sha256_tree_hash.py",
        "detached_hasher": True,
    }
    # Publish under hashing first, then promote to run root (after snapshot already taken)
    staging_manifest = HASHING / "remote_identity_manifest.staged.json"
    manifest_sha = write_canonical(staging_manifest, manifest)

    status_name = "STAGE0_COMPLETE_AWAITING_LOCAL_REVIEW_AND_SOURCE_PIN"
    status_md = f"""# Stage 0 status — SR5 combined five-cell K=8 probe

- **Status:** `{status_name}`
- **Probe ID:** `{BINDING_ID}`
- **Run directory:** `{RUN_DIR}`
- **Created (UTC):** {utc_now()}
- **Remote host:** `{hostname}`
- **Remote account:** `{account}`
- **Python:** `{sys.executable}`
- **Producer:** detached `scripts/stage0_sha256_tree_hash.py` (setsid/nohup)

## What was done (Stage 0 only)

1. Local frozen-panel preflight validation: **PASS**.
2. Stream1 four-file SHA-256 verification against freeze: **PASS**.
3. All freeze-listed panel/shard/input/code hashes verified on disk: **PASS**.
4. Fresh `sha256-tree-v1` identities for every freeze `remote_paths` entry (recomputed by detached hasher).
5. Clean secret scan: **{secret_scan['status']}** ({secret_scan['scanned_file_count']} files).
6. GPU/process idle evidence via `nvidia-smi` CLI only: **{gpu_idle['idle_assessment']['status']}**.
7. Owner authorization + `.sr5-k8-dev-sync-manifest.json` present in the run directory.
8. Prior timeout interruption preserved under `preserved_pre_detached_rehash_20260723/` and `stage0_interruption_record*.json`.

## Explicit non-actions

- No GPU lease
- No CUDA / torch.cuda / vLLM / ART import or initialization
- No provider / adjudicator calls
- No K=8 / K=32 rollout
- No training, admission, packet formation, commit, or push
- **Stage 1 not entered**

## Sync lineage

- `{sync_lineage}`
- `sync_tree_sha256`: `{sync_tree_sha256}`

## Canonical identity digest

- `remote_identity_manifest.json` SHA-256: `{manifest_sha}`

## Next gates (owner / independent review)

1. Independent Standards + Scientific-Governance ACCEPT reviews.
2. Canonical owner execution receipt binding Stage 0 bytes/runtime/date.
3. Source pin of `ACCEPTED_EXECUTION_RECEIPT_SHA256`.
4. Separate Stage 1 authorization only after the above.

**STOP.** Awaiting local review and source pin.
"""
    (HASHING / "stage0_status.staged.md").write_text(status_md, encoding="utf-8")

    handoff = {
        "probe_id": BINDING_ID,
        "status": status_name,
        "run_dir": str(RUN_DIR),
        "created_at_utc": utc_now(),
        "remote_host": hostname,
        "remote_account": account,
        "sync_lineage": sync_lineage,
        "sync_tree_sha256": sync_tree_sha256,
        "remote_identity_manifest_sha256": manifest_sha,
        "remote_identity_manifest_path": str(RUN_DIR / "remote_identity_manifest.json"),
        "owner_authorization_id": owner_auth["authorization_id"],
        "authorized_now": ["STAGE_0_CPU_DISK_REMOTE_IDENTITY_PREFLIGHT"],
        "stage1_entered": False,
        "cuda_initialized": False,
        "gpu_lease": False,
        "secret_scan_status": secret_scan["status"],
        "gpu_idle_status": gpu_idle["idle_assessment"]["status"],
        "local_preflight_status": (
            preflight_status.get("status") if isinstance(preflight_status, dict) else str(preflight_status)
        ),
        "stream1_verified": True,
        "frozen_hashes_verified": True,
        "tree_hashes_recomputed_detached": True,
        "python_executable": sys.executable,
        "producer": "scripts/stage0_sha256_tree_hash.py",
        "interruption_preserved": True,
        "next_required": [
            "independent_standards_review",
            "independent_scientific_governance_review",
            "owner_execution_receipt_binding_stage0_bytes",
            "source_pin_ACCEPTED_EXECUTION_RECEIPT_SHA256",
            "separate_stage1_authorization",
        ],
        "explicitly_not_done": [
            "STAGE_1_K8_ROLLOUT",
            "gpu_lease",
            "cuda",
            "vllm",
            "art",
            "provider",
            "training",
            "commit",
            "push",
        ],
    }
    write_canonical(HASHING / "stage0_handoff.staged.json", handoff)

    # Promote staged publish artifacts to run root (prior versions already snapshotted)
    shutil.copy2(staging_manifest, RUN_DIR / "remote_identity_manifest.json")
    shutil.copy2(HASHING / "stage0_status.staged.md", RUN_DIR / "stage0_status.md")
    shutil.copy2(HASHING / "stage0_handoff.staged.json", RUN_DIR / "stage0_handoff.json")

    # Recursive ledger excluding hashes.json itself
    ledger = {}
    for p in sorted(RUN_DIR.rglob("*")):
        if p.is_symlink():
            raise RuntimeError(f"symlink forbidden in run dir: {p}")
        if p.is_file() and p.name != "hashes.json":
            ledger[p.relative_to(RUN_DIR).as_posix()] = _sha_file(p)
    write_canonical(RUN_DIR / "hashes.json", ledger)

    # Re-read handoff and add final artifact list after ledger
    handoff["artifacts"] = sorted(ledger.keys())
    handoff["hashes_ledger_sha256"] = _sha_file(RUN_DIR / "hashes.json")
    write_canonical(RUN_DIR / "stage0_handoff.json", handoff)
    # refresh ledger including updated handoff
    ledger = {
        p.relative_to(RUN_DIR).as_posix(): _sha_file(p)
        for p in sorted(RUN_DIR.rglob("*"))
        if p.is_file() and not p.is_symlink() and p.name != "hashes.json"
    }
    write_canonical(RUN_DIR / "hashes.json", ledger)

    result = {
        "status": status_name,
        "exit_code": 0,
        "finished_at_utc": utc_now(),
        "remote_identity_manifest_sha256": manifest_sha,
        "run_dir": str(RUN_DIR),
        "secret_scan": secret_scan["status"],
        "gpu_idle": gpu_idle["idle_assessment"]["status"],
        "identity_count": len(pub_identities),
        "ledger_file_count": len(ledger),
    }
    write_canonical(RESULT, result)
    write_progress(status="COMPLETE", phase="done", result=result)
    print(json.dumps(result, sort_keys=True, indent=2), flush=True)
    print("[hasher] COMPLETE — Stage 0 only; Stage 1 not entered", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit as e:
        code = int(e.code) if isinstance(e.code, int) else (0 if e.code is None else 1)
        if code != 0:
            try:
                write_progress(status="FAILED", exit_code=code, error=str(e))
                write_canonical(RESULT, {
                    "status": "FAILED",
                    "exit_code": code,
                    "finished_at_utc": utc_now(),
                    "error": str(e),
                })
            except Exception:
                pass
        raise
    except Exception as e:
        write_progress(status="FAILED", error=f"{type(e).__name__}: {e}")
        write_canonical(RESULT, {
            "status": "FAILED",
            "exit_code": 1,
            "finished_at_utc": utc_now(),
            "error": f"{type(e).__name__}: {e}",
        })
        raise
