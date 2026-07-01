#!/usr/bin/env python3
"""Compare two machine manifests against a last-synced base manifest.

This is an offline, explicit alternative to rsync/unison when machines cannot
connect to each other directly.  It emits text file lists under --out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ABSENT = (False, "")
State = tuple[bool, str]


def safe_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)


def load_manifest(path: str | None) -> dict[str, dict[str, Any]]:
    if not path:
        return {}

    data: dict[str, dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "path" not in row or "sha256" not in row:
                raise SystemExit(f"{path}:{lineno}: expected JSON object with path/sha256")
            data[row["path"]] = row
    return data


def state(manifest: dict[str, dict[str, Any]], path: str) -> State:
    if path not in manifest:
        return ABSENT
    return (True, manifest[path]["sha256"])


def write_list(out_dir: Path, name: str, items: list[str]) -> None:
    with (out_dir / name).open("w", encoding="utf-8") as f:
        for item in sorted(items):
            f.write(item + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", required=True, help="left/local manifest")
    parser.add_argument("--right", required=True, help="right/other manifest")
    parser.add_argument("--base", help="last-sync base manifest")
    parser.add_argument("--left-name", default="left")
    parser.add_argument("--right-name", default="right")
    parser.add_argument("--out", default=".sync-diff/current")
    args = parser.parse_args()

    left_name = safe_name(args.left_name)
    right_name = safe_name(args.right_name)

    left = load_manifest(args.left)
    right = load_manifest(args.right)
    base = load_manifest(args.base) if args.base else None

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, list[str]] = {
        f"copy_{left_name}_to_{right_name}.txt": [],
        f"copy_{right_name}_to_{left_name}.txt": [],
        f"delete_on_{right_name}.txt": [],
        f"delete_on_{left_name}.txt": [],
        "conflicts.txt": [],
        f"only_{left_name}.txt": [],
        f"only_{right_name}.txt": [],
        "modified_without_base.txt": [],
        "same.txt": [],
    }

    paths = set(left) | set(right)
    if base is not None:
        paths |= set(base)

    for path in sorted(paths):
        l_state = state(left, path)
        r_state = state(right, path)

        if l_state == r_state:
            outputs["same.txt"].append(path)
            continue

        if base is None:
            if l_state[0] and not r_state[0]:
                outputs[f"only_{left_name}.txt"].append(path)
            elif r_state[0] and not l_state[0]:
                outputs[f"only_{right_name}.txt"].append(path)
            else:
                outputs["modified_without_base.txt"].append(path)
            continue

        b_state = state(base, path)

        # Left unchanged, right changed/deleted => apply right to left.
        if l_state == b_state:
            if r_state[0]:
                outputs[f"copy_{right_name}_to_{left_name}.txt"].append(path)
            else:
                outputs[f"delete_on_{left_name}.txt"].append(path)
            continue

        # Right unchanged, left changed/deleted => apply left to right.
        if r_state == b_state:
            if l_state[0]:
                outputs[f"copy_{left_name}_to_{right_name}.txt"].append(path)
            else:
                outputs[f"delete_on_{right_name}.txt"].append(path)
            continue

        # New file on one side since base had nothing.
        if b_state == ABSENT:
            if l_state[0] and not r_state[0]:
                outputs[f"copy_{left_name}_to_{right_name}.txt"].append(path)
            elif r_state[0] and not l_state[0]:
                outputs[f"copy_{right_name}_to_{left_name}.txt"].append(path)
            else:
                outputs["conflicts.txt"].append(path)
            continue

        # Both changed differently, or one side deleted while the other changed.
        outputs["conflicts.txt"].append(path)

    for name, items in outputs.items():
        write_list(out_dir, name, items)

    print(f"wrote diff lists to: {out_dir}")
    for name in sorted(outputs):
        count = len(outputs[name])
        if count:
            print(f"{name}: {count}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
