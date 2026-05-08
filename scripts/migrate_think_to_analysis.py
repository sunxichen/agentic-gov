#!/usr/bin/env python3
"""Migrate old <arg_key>...halle envelope to <analysis>...</analysis> (PR-6.2.4).

Scans JSON trajectory files and raw text reports for the old ``halle`` /
``halle`` envelope used by DeepSeek-style internal reasoning and
replaces them with the new ``<analysis>`` / ``</analysis>`` XML-style
envelope.

JSON trajectory migration:
  - Renames ``"think"`` field to ``"analysis"`` in assistant turns.
  - Updates ``raw_output`` / ``content`` strings from halle...halle
    to <analysis>...</analysis>.

Raw text migration:
  - Replaces halle...halle envelope tokens in markdown/jsonl reports.

Usage:
    python scripts/migrate_think_to_analysis.py --dry-run
    python scripts/migrate_think_to_analysis.py          # writes in-place

Scan targets (paths are relative to repo root):
    - tests/fixtures/
    - docs/thoughts/phase2-step6-synthesis-dry-run/run_02/tasks/
    - docs/thoughts/.../rebuild_adv_tasks/tasks/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# Directories to scan
_SCAN_DIRS = [
    REPO_ROOT / "tests" / "fixtures",
    REPO_ROOT / "docs" / "thoughts"
    / "phase2-step6-synthesis-dry-run" / "run_02" / "tasks",
    REPO_ROOT / "docs" / "thoughts"
    / "phase2-step6-synthesis-dry-run" / "run_02"
    / "followup" / "rebuild_adv_tasks" / "tasks",
]

_FILE_EXTENSIONS = {".json", ".jsonl", ".md"}


def _migrate_raw_text(text: str) -> str:
    r"""Replace <arg_key>/halle tags in raw text with <analysis>/<\/analysis>."""
    text = text.replace("halle", "<analysis>")
    text = text.replace("halle", "</analysis>")
    return text


def _migrate_json_object(obj: Any) -> Any:
    """Recursively migrate a JSON-like object."""
    if isinstance(obj, dict):
        new: dict[str, Any] = {}
        for key, value in obj.items():
            # Rename "think" field to "analysis" in assistant turns
            if key == "think":
                new["analysis"] = _migrate_json_object(value)
            elif key in ("raw_output", "content") and isinstance(value, str):
                new[key] = _migrate_raw_text(value)
            else:
                new[key] = _migrate_json_object(value)
        return new
    if isinstance(obj, list):
        return [_migrate_json_object(item) for item in obj]
    if isinstance(obj, str):
        return _migrate_raw_text(obj)
    return obj


def _scan_files() -> list[Path]:
    """Collect all scannable files."""
    files: list[Path] = []
    for scan_dir in _SCAN_DIRS:
        if not scan_dir.exists():
            continue
        for path in scan_dir.rglob("*"):
            if path.suffix in _FILE_EXTENSIONS:
                files.append(path)
    return sorted(files)


def _process_file(path: Path, *, dry_run: bool) -> bool:
    """Process one file. Returns True if changes were made."""
    original = path.read_text(encoding="utf-8")

    if path.suffix == ".json":
        try:
            data = json.loads(original)
            migrated = _migrate_json_object(data)
            new_text = json.dumps(
                migrated, ensure_ascii=False, indent=2,
            ) + "\n"
        except json.JSONDecodeError:
            # Not valid JSON; treat as raw text
            new_text = _migrate_raw_text(original)
    else:
        new_text = _migrate_raw_text(original)

    if new_text == original:
        return False

    if dry_run:
        print(f"  [DRY-RUN] would migrate: {path}")
        old_lines = original.splitlines()
        new_lines = new_text.splitlines()
        changed = sum(
            1 for o, n in zip(old_lines, new_lines, strict=False) if o != n
        )
        delta = len(new_lines) - len(old_lines)
        print(f"             {changed} line(s) changed, {delta} line(s) delta")
    else:
        path.write_text(new_text, encoding="utf-8")
        print(f"  migrated: {path}")

    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Migrate halle to <analysis> (PR-6.2.4)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be changed without writing",
    )
    args = parser.parse_args()

    files = _scan_files()
    print(f"scanning {len(files)} file(s)...")

    changed = 0
    for path in files:
        if _process_file(path, dry_run=args.dry_run):
            changed += 1

    if args.dry_run:
        print(f"\n[DRY-RUN] {changed} file(s) would be migrated")
    else:
        print(f"\n{changed} file(s) migrated")

    return 0


if __name__ == "__main__":
    sys.exit(main())
