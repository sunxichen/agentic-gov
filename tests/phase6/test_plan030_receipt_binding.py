"""CPU-only tests for receipt content binding (Rule 2) and run-root pins (Rule 3)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from phase6.plan030_p3_t6_common import (
    CODE_IDENTITY_BY_CLEAN_GIT,
    CODE_IDENTITY_BY_MANIFEST,
    CODE_IDENTITY_UNVERIFIED,
    P3T6Error,
    canonical,
    file_sha256,
    sha256_bytes,
)
from phase6.plan030_receipt_binding import (
    compute_module_manifest,
    resolve_code_identity,
    resolve_run_root,
    validate_receipt_module_manifest_fields,
    validate_resolved_run_root,
    validate_run_root_fields,
    verify_module_manifest,
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def module_tree(tmp_path: Path) -> tuple[Path, tuple[str, ...]]:
    rels = (
        "phase6/mod_a.py",
        "phase6/mod_b.py",
        "src/agentic_gov/runtime/core.py",
    )
    root = tmp_path / "repo"
    for rel in rels:
        _write(root / rel, f"# {rel}\nprint({rel!r})\n")
    return root, rels


def test_compute_module_manifest_happy_path(module_tree: tuple[Path, tuple[str, ...]]) -> None:
    root, rels = module_tree
    result = compute_module_manifest(root, module_rels=rels)
    assert result["module_count"] == 3
    digests = result["executed_module_digests"]
    assert list(digests) == list(rels)
    for rel in rels:
        assert digests[rel] == file_sha256(root / rel)
    # Project canonical aggregate: sha256_bytes(canonical(map)) with trailing newline.
    assert result["manifest_sha256"] == sha256_bytes(canonical(digests))
    assert result["manifest_sha256"] == sha256_bytes(
        (
            json.dumps(digests, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        ).encode("utf-8")
    )


def test_canonical_newline_aggregate_matches_project_convention(
    module_tree: tuple[Path, tuple[str, ...]],
) -> None:
    root, rels = module_tree
    digests = compute_module_manifest(root, module_rels=rels)["executed_module_digests"]
    with_nl = sha256_bytes(canonical(digests))
    without_nl = sha256_bytes(
        json.dumps(digests, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    )
    assert with_nl != without_nl
    assert compute_module_manifest(root, module_rels=rels)["manifest_sha256"] == with_nl


def test_single_byte_tamper_fails(module_tree: tuple[Path, tuple[str, ...]]) -> None:
    root, rels = module_tree
    live = compute_module_manifest(root, module_rels=rels)
    receipt = {
        "executed_module_digests": live["executed_module_digests"],
        "executed_module_manifest_sha256": live["manifest_sha256"],
    }
    (root / rels[0]).write_bytes((root / rels[0]).read_bytes() + b"x")
    with pytest.raises(P3T6Error, match="digest mismatch"):
        verify_module_manifest(receipt, root, module_rels=rels)


def test_missing_listed_module_fails(module_tree: tuple[Path, tuple[str, ...]]) -> None:
    root, rels = module_tree
    (root / rels[1]).unlink()
    with pytest.raises(P3T6Error, match="missing or not a regular file"):
        compute_module_manifest(root, module_rels=rels)


def test_extra_unlisted_module_in_declared_set_fails(
    module_tree: tuple[Path, tuple[str, ...]],
) -> None:
    root, rels = module_tree
    live = compute_module_manifest(root, module_rels=rels)
    digests = dict(live["executed_module_digests"])
    digests["phase6/extra_unlisted.py"] = "a" * 64
    receipt = {
        "executed_module_digests": digests,
        "executed_module_manifest_sha256": sha256_bytes(canonical(digests)),
    }
    with pytest.raises(P3T6Error, match="unlisted modules"):
        validate_receipt_module_manifest_fields(receipt, module_rels=rels)


def test_aggregate_digest_map_inconsistency_fails(
    module_tree: tuple[Path, tuple[str, ...]],
) -> None:
    root, rels = module_tree
    live = compute_module_manifest(root, module_rels=rels)
    receipt = {
        "executed_module_digests": live["executed_module_digests"],
        "executed_module_manifest_sha256": "0" * 64,
    }
    with pytest.raises(P3T6Error, match="inconsistent with digests map"):
        validate_receipt_module_manifest_fields(receipt, module_rels=rels)


def test_verify_module_manifest_happy_path(module_tree: tuple[Path, tuple[str, ...]]) -> None:
    root, rels = module_tree
    live = compute_module_manifest(root, module_rels=rels)
    receipt = {
        "executed_module_digests": live["executed_module_digests"],
        "executed_module_manifest_sha256": live["manifest_sha256"],
    }
    out = verify_module_manifest(receipt, root, module_rels=rels)
    assert out["status"] == "MODULE_MANIFEST_MATCH"
    assert out["code_identity_source"] == CODE_IDENTITY_BY_MANIFEST


def test_run_root_prefix_resolves_stable_for_fixed_sha_and_timestamp() -> None:
    receipt = {"run_root_prefix": "/root/autodl-tmp/agentic-gov-runs"}
    sha = "897f1085f93d8fb415871d99462c0ed93cb52300a639ef04e01d625da47a7bc4"
    now = "20260731T081806Z"
    a = resolve_run_root(receipt, receipt_sha256=sha, now_utc=now)
    b = resolve_run_root(receipt, receipt_sha256=sha, now_utc=now)
    assert a == b
    assert str(a) == f"/root/autodl-tmp/agentic-gov-runs/{sha[:12]}-{now}"


def test_run_root_exact_unchanged() -> None:
    receipt = {"run_root": "/root/autodl-tmp/agentic-gov-runs/fixed-leaf"}
    sha = "a" * 64
    assert resolve_run_root(receipt, receipt_sha256=sha) == Path(
        "/root/autodl-tmp/agentic-gov-runs/fixed-leaf"
    )


def test_run_root_both_fields_fail() -> None:
    receipt = {
        "run_root": "/root/autodl-tmp/agentic-gov-runs/x",
        "run_root_prefix": "/root/autodl-tmp/agentic-gov-runs",
    }
    with pytest.raises(P3T6Error, match="exactly one"):
        validate_run_root_fields(receipt)


def test_run_root_neither_field_fail() -> None:
    with pytest.raises(P3T6Error, match="exactly one"):
        validate_run_root_fields({})


def test_run_root_prefix_rejects_relative_traversal_and_non_autodl() -> None:
    with pytest.raises(P3T6Error, match="absolute"):
        validate_run_root_fields({"run_root_prefix": "relative/path"})
    with pytest.raises(P3T6Error, match=r"\.\."):
        validate_run_root_fields({"run_root_prefix": "/root/autodl-tmp/../etc"})
    with pytest.raises(P3T6Error, match="autodl-tmp"):
        validate_run_root_fields({"run_root_prefix": "/tmp/not-allowed"})


def test_run_root_prefix_existing_nonempty_resolved_dir_fails(tmp_path: Path) -> None:
    # Use a local absolute path under a fake autodl-tmp tree for emptiness check only.
    # validate_run_root_fields requires prefix under /root/autodl-tmp; emptiness is
    # checked on the resolved path. Create a non-empty dir and point resolve at it
    # by monkeypatching is impractical for /root; instead test _path via resolve
    # when the resolved leaf already exists under a temporary tree by constructing
    # receipt that uses run_root (exact) is wrong. For prefix mode on CI laptop,
    # /root/autodl-tmp usually does not exist — skip emptiness if parent missing.
    # Direct unit: validate_resolved_run_root against a non-empty temp leaf by
    # temporarily placing files under a path that matches the leaf naming rules
    # only works if prefix exists. So exercise via a local prefix under /root
    # is not possible; use exact-mode non-empty check via validate_resolved with
    # a temp absolute path when using prefix that we can't create under /root.
    #
    # Instead: create non-empty dir and call validate_resolved_run_root after
    # patching by using run_root exact match — not the nonempty case.
    # Non-empty gate is inside resolve_run_root / validate for prefix children.
    # We simulate by calling resolve after creating the resolved path if /root is writable.
    prefix = Path("/root/autodl-tmp/agentic-gov-runs")
    if not prefix.parent.exists():
        pytest.skip("/root/autodl-tmp not present; nonempty leaf gate covered by resolve unit below")
    sha = "b" * 64
    now = "20260731T000000Z"
    leaf = prefix / f"{sha[:12]}-{now}"
    leaf.mkdir(parents=True, exist_ok=True)
    (leaf / "stale.txt").write_text("x", encoding="utf-8")
    receipt = {"run_root_prefix": str(prefix)}
    try:
        with pytest.raises(P3T6Error, match="non-empty"):
            resolve_run_root(receipt, receipt_sha256=sha, now_utc=now)
    finally:
        (leaf / "stale.txt").unlink(missing_ok=True)
        leaf.rmdir()


def test_run_root_nonempty_check_via_temp_leaf(tmp_path: Path) -> None:
    """Direct exercise of absent-or-empty gate without requiring /root/autodl-tmp."""
    from phase6 import plan030_receipt_binding as binding

    target = tmp_path / "leaf"
    target.mkdir()
    (target / "x").write_text("1", encoding="utf-8")
    with pytest.raises(P3T6Error, match="non-empty"):
        binding._path_absent_or_empty(target)
    empty = tmp_path / "empty"
    empty.mkdir()
    binding._path_absent_or_empty(empty)
    binding._path_absent_or_empty(tmp_path / "missing")


def test_code_identity_by_manifest(
    module_tree: tuple[Path, tuple[str, ...]],
) -> None:
    root, rels = module_tree
    live = compute_module_manifest(root, module_rels=rels)
    receipt = {
        "implementation_commit": "a" * 40,
        "executed_module_digests": live["executed_module_digests"],
        "executed_module_manifest_sha256": live["manifest_sha256"],
    }
    # Dirty unrelated file must not block when content is pinned.
    (root / "dirt.txt").write_text("dirty", encoding="utf-8")
    out = resolve_code_identity(
        receipt, repo_root=root, require_clean_git=True, module_rels=rels
    )
    assert out["code_identity_source"] == CODE_IDENTITY_BY_MANIFEST


def test_code_identity_by_clean_git(tmp_path: Path) -> None:
    repo = tmp_path / "gitrepo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "f.txt").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "add", "f.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    out = resolve_code_identity(
        {"implementation_commit": head},
        repo_root=repo,
        require_clean_git=True,
    )
    assert out["code_identity_source"] == CODE_IDENTITY_BY_CLEAN_GIT
    assert out["git_head"] == head


def test_code_identity_unverified_skip_git() -> None:
    out = resolve_code_identity(
        {"implementation_commit": "c" * 40},
        require_clean_git=False,
    )
    assert out["code_identity_source"] == CODE_IDENTITY_UNVERIFIED


def test_validate_resolved_run_root_allows_nonempty_shared_phase_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from phase6 import plan030_receipt_binding as binding

    monkeypatch.setattr(binding, "_AUTODL_TMP_PREFIX", str(tmp_path))
    sha = "2bdfb5c17994a620f3c27f4dceef5327ff9f49ea957fecf263f8028827484b99"
    now = "20260803T133152Z"
    prefix = tmp_path / "runs"
    leaf = prefix / f"{sha[:12]}-{now}"
    leaf.mkdir(parents=True)
    (leaf / "train").mkdir()
    (leaf / "train" / "train_driver_report.json").write_text("{}", encoding="utf-8")
    receipt = {"run_root_prefix": str(prefix)}

    # Fresh resolution must still reject a stale/non-empty leaf.
    with pytest.raises(P3T6Error, match="non-empty"):
        binding.resolve_run_root(receipt, receipt_sha256=sha, now_utc=now)

    # Later split phases must be able to validate the same now-populated root.
    assert binding.validate_resolved_run_root(receipt, receipt_sha256=sha, run_root=leaf) == leaf


def test_validate_resolved_run_root_prefix_leaf() -> None:
    sha = "897f1085f93d8fb415871d99462c0ed93cb52300a639ef04e01d625da47a7bc4"
    now = "20260731T081806Z"
    receipt = {"run_root_prefix": "/root/autodl-tmp/agentic-gov-runs"}
    path = Path(f"/root/autodl-tmp/agentic-gov-runs/{sha[:12]}-{now}")
    assert validate_resolved_run_root(receipt, receipt_sha256=sha, run_root=path) == path
    with pytest.raises(P3T6Error, match="leaf receipt-sha prefix mismatch"):
        validate_resolved_run_root(
            receipt,
            receipt_sha256=sha,
            run_root=Path(f"/root/autodl-tmp/agentic-gov-runs/deadbeefdead-{now}"),
        )


def test_default_gpua_module_set_exists_in_repo() -> None:
    """Declared GPU-A module set must resolve against the real repo (no silent drift)."""
    live = compute_module_manifest()
    assert live["module_count"] == len(live["executed_module_digests"])
    assert live["manifest_sha256"] == sha256_bytes(canonical(live["executed_module_digests"]))
    assert len(live["manifest_sha256"]) == 64
