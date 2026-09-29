from __future__ import annotations

import ast
from pathlib import Path

import pytest

from phase6 import s4r2_sr5_combined_k8_stage0 as stage0


def test_sha256_tree_v1_uses_exact_file_root_record(tmp_path: Path) -> None:
    path = tmp_path / "probe.py"
    path.write_bytes(b"pre-pin bytes\n")
    identity = stage0.sha256_tree_v1(path)
    digest = stage0.sha256(b"pre-pin bytes\n")
    assert identity == {
        "path": str(path),
        "tree_sha256": stage0.sha256(f"probe.py\0{digest}\n".encode()),
        "file_count": 1,
    }


def test_sha256_tree_v1_rejects_symlinks(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.write_text("bytes")
    link = tmp_path / "link"
    try:
        link.symlink_to(target)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"platform does not permit symlink fixture: {exc}")
    with pytest.raises(stage0.Stage0ProducerError, match="symlinked"):
        stage0.sha256_tree_v1(link)


def test_root_ledger_is_final_and_covers_every_prior_regular_file(tmp_path: Path) -> None:
    stage0.atomic_canonical_write(tmp_path / "manifest.json", {"identity": "abc"})
    stage0.atomic_canonical_write(tmp_path / "preflight" / "progress.json", {"phase": "done"})
    ledger_sha256 = stage0.finalize_root_ledger(tmp_path)
    ledger = stage0.read_canonical_json(tmp_path / "hashes.json")
    assert ledger == stage0._recursive_ledger(tmp_path)
    assert ledger_sha256 == stage0.sha256((tmp_path / "hashes.json").read_bytes())
    with pytest.raises(stage0.Stage0ProducerError, match="immutable"):
        stage0.finalize_root_ledger(tmp_path)


def test_producer_imports_only_standard_library_modules() -> None:
    source = Path(stage0.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    modules = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert modules <= {
        "__future__",
        "argparse",
        "collections",
        "datetime",
        "hashlib",
        "json",
        "os",
        "pathlib",
        "pwd",
        "re",
        "shlex",
        "shutil",
        "socket",
        "stat",
        "subprocess",
        "sys",
        "typing",
    }
