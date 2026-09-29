#!/usr/bin/env python3
"""Generate a content-hash manifest for offline machine sync.

The manifest format is JSON Lines.  Each line is one regular file:
{"path": "relative/path", "size": 123, "mtime_ns": ..., "sha256": "..."}

Ignore files intentionally implement a small, predictable subset of .gitignore:
- blank lines and comments are ignored
- trailing slash means directory pattern
- patterns containing slash match repository-relative paths
- patterns without slash match any path segment / basename
- no negation (`!`) support
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

DEFAULT_IGNORES = [
    ".git/",
    ".sync/",
    ".sync-diff/",
    ".sync-inbox/",
    ".sync-packages/",
    ".sync-state/",
    "__pycache__/",
    ".DS_Store",
    "*.pyc",
]


@dataclass(frozen=True)
class ManifestRow:
    path: str
    size: int
    mtime_ns: int
    sha256: str


def load_patterns(paths: Iterable[str], root: Path) -> list[str]:
    patterns = list(DEFAULT_IGNORES)

    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_absolute():
            path = root / path
        if not path.exists():
            continue

        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("!"):
                    raise SystemExit(f"{path}: negation patterns are not supported: {line!r}")
                patterns.append(line)

    return patterns


def _norm(path: str) -> str:
    return path.replace(os.sep, "/").strip("/")


def is_ignored(rel: str, patterns: list[str]) -> bool:
    rel = _norm(rel)
    if not rel:
        return False

    parts = rel.split("/")
    name = parts[-1]

    for pattern in patterns:
        pat = pattern.replace("\\", "/").strip()
        if not pat:
            continue

        if pat.endswith("/"):
            q = pat.rstrip("/")
            if not q:
                continue
            if "/" in q:
                if (
                    rel == q
                    or rel.startswith(q + "/")
                    or fnmatch.fnmatch(rel, q)
                    or fnmatch.fnmatch(rel, q + "/*")
                ):
                    return True
            elif q in parts or any(fnmatch.fnmatch(part, q) for part in parts):
                return True
            continue

        if "/" in pat:
            if fnmatch.fnmatch(rel, pat):
                return True
        else:
            if fnmatch.fnmatch(name, pat) or any(fnmatch.fnmatch(part, pat) for part in parts):
                return True

    return False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_row(root: Path, full: Path) -> ManifestRow | None:
    if not full.is_file() or full.is_symlink():
        return None
    st = full.stat()
    return ManifestRow(
        path=full.relative_to(root).as_posix(),
        size=st.st_size,
        mtime_ns=st.st_mtime_ns,
        sha256=sha256_file(full),
    )


def iter_rows(root: Path, patterns: list[str], include_paths: list[str]) -> list[ManifestRow]:
    rows_by_path: dict[str, ManifestRow] = {}

    scan_roots = [root]
    if include_paths:
        scan_roots = []
        for raw in include_paths:
            path = Path(raw)
            if not path.is_absolute():
                path = root / path
            path = path.resolve()
            if not path.exists():
                raise SystemExit(f"include path does not exist: {raw}")
            if root not in [path, *path.parents]:
                raise SystemExit(f"include path is outside root: {raw}")
            scan_roots.append(path)

    for scan_root in scan_roots:
        if scan_root.is_file():
            rel = scan_root.relative_to(root).as_posix()
            if not is_ignored(rel, patterns):
                row = make_row(root, scan_root)
                if row is not None:
                    rows_by_path[row.path] = row
            continue

        for current, dirs, files in os.walk(scan_root):
            current_path = Path(current)
            rel_dir = current_path.relative_to(root).as_posix()
            rel_dir = "" if rel_dir == "." else rel_dir

            kept_dirs: list[str] = []
            for dirname in dirs:
                rel = f"{rel_dir}/{dirname}" if rel_dir else dirname
                if not is_ignored(rel, patterns):
                    kept_dirs.append(dirname)
            dirs[:] = kept_dirs

            for filename in files:
                full = current_path / filename
                rel = full.relative_to(root).as_posix()

                if is_ignored(rel, patterns):
                    continue

                row = make_row(root, full)
                if row is not None:
                    rows_by_path[row.path] = row

    return sorted(rows_by_path.values(), key=lambda row: row.path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="repository root; default: current dir")
    parser.add_argument(
        "--ignore",
        action="append",
        default=[],
        help="ignore file; may be passed multiple times",
    )
    parser.add_argument(
        "--include-path",
        action="append",
        default=[],
        help="only scan this repository-relative file/dir; may be passed multiple times",
    )
    parser.add_argument("-o", "--output", default="-", help="output manifest path")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    patterns = load_patterns(args.ignore, root)
    rows = iter_rows(root, patterns, args.include_path)

    def write_rows(out: TextIO) -> None:
        for row in rows:
            out.write(json.dumps(row.__dict__, ensure_ascii=False, sort_keys=True) + "\n")

    if args.output == "-":
        write_rows(sys.stdout)
    else:
        with open(args.output, "w", encoding="utf-8") as out:
            write_rows(out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
