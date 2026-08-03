"""Receipt content binding and constraint pinning (Rules 2 & 3).

Rule 2: bind executed module content digests, not only a git commit pointer.
Rule 3: pin run-root constraints (prefix) rather than only a full absolute leaf.

CPU-only. No CUDA, model load, remote execution, or provider calls.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from phase6.plan030_p3_t6_common import (
    REPO_ROOT,
    P3T6Error,
    canonical,
    file_sha256,
    is_commit,
    is_sha256,
    require,
    sha256_bytes,
)

# ---------------------------------------------------------------------------
# Code-identity status labels (reported by preflight / driver reports)
# ---------------------------------------------------------------------------

CODE_IDENTITY_BY_MANIFEST = "CODE_IDENTITY_BY_MANIFEST"
CODE_IDENTITY_BY_CLEAN_GIT = "CODE_IDENTITY_BY_CLEAN_GIT"
CODE_IDENTITY_UNVERIFIED = "CODE_IDENTITY_UNVERIFIED"

# ---------------------------------------------------------------------------
# Rule 2 — explicit executed module set for PLAN030 P3 GPU-A
# ---------------------------------------------------------------------------
# Committed explicit list only. No globs. Fail closed if a listed path is missing.
# Covers phase6 T6/T8 driver stack + live-eval runtime/reward/sandbox modules.

GPUA_EXECUTED_MODULE_RELS: tuple[str, ...] = (
    # Phase6 packet / driver / identity / executor stack
    "phase6/plan030_p3_t6_common.py",
    "phase6/plan030_p3_t6_executor.py",
    "phase6/plan030_p3_t6_freeze.py",
    "phase6/plan030_p3_t6_report.py",
    "phase6/plan030_receipt_binding.py",
    "phase6/plan030_p3_t8_art_adapter.py",
    "phase6/plan030_p3_t8_common.py",
    "phase6/plan030_p3_t8_eval_driver.py",
    "phase6/plan030_p3_t8_live_eval_factory.py",
    "phase6/plan030_p3_t8_pipeline.py",
    "phase6/plan030_p3_t8_runtime_identity.py",
    "phase6/plan030_p3_t8_train_driver.py",
    # Phase6 modules imported by the T8 stack
    "phase6/plan030_p2_corrected_identity.py",
    "phase6/plan030_p2_corrected_membership.py",
    "phase6/plan030_p2_corrected_receipt.py",
    "phase6/plan030_p2_corrected_runtime.py",
    "phase6/plan030_s1_hardval_eval_executor.py",
    # Runtime package (eval backends / episode runner)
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
    # Other src modules the live eval factory imports at runtime
    "src/agentic_gov/reward/config.py",
    "src/agentic_gov/reward/schemas.py",
    "src/agentic_gov/reward/v3_config_binding.py",
    "src/agentic_gov/sandbox/__init__.py",
    "src/agentic_gov/schemas/task.py",
    "src/agentic_gov/task_types/registry.py",
    "src/agentic_gov/verifier/nli.py",
)

_AUTODL_TMP_PREFIX = "/root/autodl-tmp"
_UTC_COMPACT_RE = re.compile(r"\d{8}T\d{6}Z\Z")
_LEAF_RE = re.compile(r"([0-9a-f]{12})-(\d{8}T\d{6}Z)\Z")


def _module_rels(module_rels: Sequence[str] | None) -> tuple[str, ...]:
    if module_rels is None:
        return GPUA_EXECUTED_MODULE_RELS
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


def compute_module_manifest(
    repo_root: Path | None = None,
    *,
    module_rels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return ordered digests + aggregate manifest_sha256 for the executed set.

    Aggregate uses the project canonical convention:
    ``sha256_bytes(canonical(digests_map))`` (JSON sort_keys + trailing newline).
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    rels = _module_rels(module_rels)
    digests: dict[str, str] = {}
    for rel in rels:
        path = root / rel
        require(
            path.is_file() and not path.is_symlink(),
            f"executed module missing or not a regular file: {rel}",
        )
        digests[rel] = file_sha256(path)
    # Ordered mapping: insertion follows declared set order; aggregate is sort_keys.
    manifest_sha256 = sha256_bytes(canonical(digests))
    return {
        "module_count": len(digests),
        "executed_module_digests": digests,
        "manifest_sha256": manifest_sha256,
        "code_identity_source": CODE_IDENTITY_BY_MANIFEST,
    }


def receipt_has_module_manifest(receipt: Mapping[str, Any]) -> bool:
    has_sha = "executed_module_manifest_sha256" in receipt
    has_map = "executed_module_digests" in receipt
    if has_sha or has_map:
        require(has_sha and has_map, "executed_module_manifest_sha256 and digests must both be set")
        return True
    return False


def validate_receipt_module_manifest_fields(
    receipt: Mapping[str, Any],
    *,
    module_rels: Sequence[str] | None = None,
) -> None:
    """When present, manifest fields must be well-formed and self-consistent."""
    if not receipt_has_module_manifest(receipt):
        return
    aggregate = receipt.get("executed_module_manifest_sha256")
    digests_raw = receipt.get("executed_module_digests")
    require(is_sha256(aggregate), "executed_module_manifest_sha256 must be 64-hex")
    require(isinstance(digests_raw, Mapping), "executed_module_digests must be an object")
    assert isinstance(digests_raw, Mapping)
    declared = set(_module_rels(module_rels))
    digests: dict[str, str] = {}
    for key, value in digests_raw.items():
        require(isinstance(key, str), "executed_module_digests keys must be strings")
        require(is_sha256(value), f"executed_module_digests[{key}] must be 64-hex")
        digests[key] = str(value)
    receipt_keys = set(digests)
    missing = sorted(declared - receipt_keys)
    extra = sorted(receipt_keys - declared)
    require(not missing, f"executed_module_digests missing declared modules: {missing}")
    require(not extra, f"executed_module_digests has unlisted modules: {extra}")
    recomputed = sha256_bytes(canonical(digests))
    require(
        recomputed == aggregate,
        (
            "executed_module_manifest_sha256 inconsistent with digests map: "
            f"expected {recomputed}, got {aggregate}"
        ),
    )


def verify_module_manifest(
    receipt: Mapping[str, Any],
    repo_root: Path | None = None,
    *,
    module_rels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fail closed on digest mismatch, missing file, or map/declared-set drift."""
    validate_receipt_module_manifest_fields(receipt, module_rels=module_rels)
    require(receipt_has_module_manifest(receipt), "receipt has no executed module manifest")
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    live = compute_module_manifest(root, module_rels=module_rels)
    expected_map = dict(receipt["executed_module_digests"])
    live_map = live["executed_module_digests"]
    for rel, expected in expected_map.items():
        actual = live_map.get(rel)
        require(actual == expected, f"executed module digest mismatch for {rel}")
    require(
        live["manifest_sha256"] == receipt["executed_module_manifest_sha256"],
        "executed_module_manifest_sha256 mismatch vs working tree",
    )
    return {
        "status": "MODULE_MANIFEST_MATCH",
        "code_identity_source": CODE_IDENTITY_BY_MANIFEST,
        "module_count": live["module_count"],
        "manifest_sha256": live["manifest_sha256"],
    }


def git_clean_commit(repo_root: Path | None = None) -> str:
    """Return HEAD only when the working tree is fully clean (including untracked)."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    head = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    require(is_commit(head), "HEAD is not a full commit")
    status = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
        text=True,
    )
    require(status.strip() == "", "working tree is not clean")
    return head


def resolve_code_identity(
    receipt: Mapping[str, Any],
    *,
    repo_root: Path | None = None,
    require_clean_git: bool = True,
    module_rels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Choose code-identity authority: manifest > clean git > unverified.

    When the receipt carries a module manifest, working-tree digests are the
    authority (dirty tree / HEAD ≠ implementation_commit is acceptable).
    Without a manifest, clean-git behaviour is unchanged. ``--skip-git`` without
    a manifest yields CODE_IDENTITY_UNVERIFIED for CPU dry runs.
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    commit = receipt.get("implementation_commit")
    require(is_commit(commit), "implementation_commit must be 40-hex")
    assert isinstance(commit, str)

    if receipt_has_module_manifest(receipt):
        verified = verify_module_manifest(receipt, root, module_rels=module_rels)
        head: str | None = None
        try:
            head = subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            head = None
        return {
            "code_identity_source": CODE_IDENTITY_BY_MANIFEST,
            "implementation_commit": commit,
            "git_head": head,
            "git_head_matches_implementation_commit": head == commit if head else None,
            "module_manifest": verified,
        }

    if require_clean_git:
        head = git_clean_commit(root)
        require(head == commit, "implementation_commit does not match HEAD")
        return {
            "code_identity_source": CODE_IDENTITY_BY_CLEAN_GIT,
            "implementation_commit": commit,
            "git_head": head,
            "git_head_matches_implementation_commit": True,
            "module_manifest": None,
        }

    # skip-git path: pointer accepted without content or clean-tree proof
    return {
        "code_identity_source": CODE_IDENTITY_UNVERIFIED,
        "implementation_commit": commit,
        "git_head": None,
        "git_head_matches_implementation_commit": None,
        "module_manifest": None,
    }


# ---------------------------------------------------------------------------
# Rule 3 — pin run-root constraints, not only a full absolute leaf
# ---------------------------------------------------------------------------


def _has_nonempty_run_root(receipt: Mapping[str, Any]) -> bool:
    value = receipt.get("run_root")
    return isinstance(value, str) and bool(value.strip())


def _has_nonempty_run_root_prefix(receipt: Mapping[str, Any]) -> bool:
    value = receipt.get("run_root_prefix")
    return isinstance(value, str) and bool(value.strip())


def validate_run_root_fields(receipt: Mapping[str, Any]) -> None:
    """Require exactly one of run_root / run_root_prefix; validate shapes."""
    has_root = _has_nonempty_run_root(receipt)
    has_prefix = _has_nonempty_run_root_prefix(receipt)
    require(has_root ^ has_prefix, "exactly one of run_root / run_root_prefix is required")
    if has_root:
        root = receipt["run_root"]
        require(isinstance(root, str) and root.startswith("/"), "run_root must be absolute")
        require(".." not in Path(root).parts, "run_root must not contain ..")
        return
    prefix = receipt["run_root_prefix"]
    require(isinstance(prefix, str) and prefix.startswith("/"), "run_root_prefix must be absolute")
    assert isinstance(prefix, str)
    require(".." not in Path(prefix).parts, "run_root_prefix must not contain ..")
    require(
        prefix == _AUTODL_TMP_PREFIX or prefix.startswith(_AUTODL_TMP_PREFIX + "/"),
        f"run_root_prefix must sit under {_AUTODL_TMP_PREFIX}",
    )
    # No symlink component on an existing prefix path (fail closed when present).
    path = Path(prefix)
    # Walk from root downward; skip missing parents (remote-only paths on laptop).
    cumulative = Path("/")
    for part in path.parts[1:]:
        cumulative = cumulative / part
        if cumulative.exists():
            require(
                not cumulative.is_symlink(),
                f"run_root_prefix must not contain symlink component: {cumulative}",
            )


def _normalize_now_utc(now_utc: datetime | str) -> str:
    if isinstance(now_utc, datetime):
        dt = now_utc
        dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        return dt.strftime("%Y%m%dT%H%M%SZ")
    require(isinstance(now_utc, str), "now_utc must be datetime or string")
    text = now_utc.strip()
    # Accept ISO with separators by stripping to compact form when needed.
    if _UTC_COMPACT_RE.fullmatch(text):
        return text
    # Try parse common ISO forms
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise P3T6Error(f"now_utc not compact UTC or ISO: {now_utc!r}") from exc
    return _normalize_now_utc(parsed)


def _path_absent_or_empty(path: Path) -> None:
    if not path.exists():
        return
    require(path.is_dir() and not path.is_symlink(), f"resolved run_root exists but is not a dir: {path}")
    remaining = list(path.iterdir())
    require(not remaining, f"resolved run_root is non-empty: {path}")


def resolve_run_root(
    receipt: Mapping[str, Any],
    *,
    receipt_sha256: str,
    now_utc: datetime | str | None = None,
) -> Path:
    """Resolve the absolute run root from receipt constraints.

    * ``run_root`` → return unchanged (today's behaviour).
    * ``run_root_prefix`` → ``<prefix>/<receipt_sha[:12]>-<UTC compact>``.
      Deterministic given (receipt SHA, timestamp). Directory must be absent or empty.
    """
    require(is_sha256(receipt_sha256), "receipt_sha256 must be 64-hex")
    validate_run_root_fields(receipt)
    if _has_nonempty_run_root(receipt):
        return Path(str(receipt["run_root"]))
    require(now_utc is not None, "now_utc required when receipt uses run_root_prefix")
    assert now_utc is not None
    compact = _normalize_now_utc(now_utc)
    prefix = Path(str(receipt["run_root_prefix"]))
    leaf = f"{receipt_sha256[:12]}-{compact}"
    resolved = prefix / leaf
    require(str(resolved).startswith(str(prefix)), "resolved run_root escaped prefix")
    _path_absent_or_empty(resolved)
    return resolved


def validate_resolved_run_root(
    receipt: Mapping[str, Any],
    *,
    receipt_sha256: str,
    run_root: Path | str,
) -> Path:
    """Validate a concrete shared run root without reapplying launch freshness.

    ``resolve_run_root`` owns the absent-or-empty gate at launch. Later split
    processes must validate the same root after train/merge artifacts exist.
    """
    require(is_sha256(receipt_sha256), "receipt_sha256 must be 64-hex")
    validate_run_root_fields(receipt)
    path = Path(run_root)
    require(str(path).startswith("/"), "run_root must be absolute")
    require(".." not in path.parts, "run_root must not contain ..")
    if path.exists():
        require(
            path.is_dir() and not path.is_symlink(),
            f"resolved run_root exists but is not a regular directory: {path}",
        )
    if _has_nonempty_run_root(receipt):
        require(str(path) == str(receipt["run_root"]), "run_root mismatch vs receipt")
        return path
    prefix = Path(str(receipt["run_root_prefix"]))
    require(path.parent == prefix, f"run_root must be a direct child of prefix {prefix}")
    match = _LEAF_RE.fullmatch(path.name)
    require(match is not None, f"run_root leaf must be <sha12>-<UTC compact>: {path.name}")
    assert match is not None
    require(
        match.group(1) == receipt_sha256[:12],
        "run_root leaf receipt-sha prefix mismatch",
    )
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PLAN030 receipt binding helpers")
    sub = parser.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("compute-module-manifest")
    m.add_argument("--repo-root", type=Path, default=REPO_ROOT)

    r = sub.add_parser("resolve-run-root")
    r.add_argument("--owner-receipt", type=Path, required=True)
    r.add_argument("--owner-receipt-sha256", required=True)
    r.add_argument("--now-utc", default=None, help="UTC compact or ISO; required for prefix mode")

    v = sub.add_parser("validate-run-root")
    v.add_argument("--owner-receipt", type=Path, required=True)
    v.add_argument("--owner-receipt-sha256", required=True)
    v.add_argument("--run-root", type=Path, required=True)

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.cmd == "compute-module-manifest":
        result = compute_module_manifest(args.repo_root)
        print(canonical(result).decode(), end="")
        return 0
    if args.cmd == "resolve-run-root":
        import json

        receipt_path = Path(args.owner_receipt)
        require(
            receipt_path.is_file() and not receipt_path.is_symlink(),
            "receipt must be regular file",
        )
        actual = file_sha256(receipt_path)
        require(actual == args.owner_receipt_sha256, "receipt SHA mismatch")
        receipt = json.loads(receipt_path.read_bytes())
        require(isinstance(receipt, dict), "receipt must be object")
        resolved = resolve_run_root(
            receipt,
            receipt_sha256=args.owner_receipt_sha256,
            now_utc=args.now_utc,
        )
        print(resolved)
        return 0
    if args.cmd == "validate-run-root":
        import json

        receipt_path = Path(args.owner_receipt)
        require(
            receipt_path.is_file() and not receipt_path.is_symlink(),
            "receipt must be regular file",
        )
        actual = file_sha256(receipt_path)
        require(actual == args.owner_receipt_sha256, "receipt SHA mismatch")
        receipt = json.loads(receipt_path.read_bytes())
        require(isinstance(receipt, dict), "receipt must be object")
        validated = validate_resolved_run_root(
            receipt,
            receipt_sha256=args.owner_receipt_sha256,
            run_root=args.run_root,
        )
        print(validated)
        return 0
    raise P3T6Error(f"unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
