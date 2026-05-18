#!/usr/bin/env python3
"""Migrate old ID_######## format to 18-digit Chinese IDs (GB 11643).

PR-6.2.2: Scans JSON fixtures and task files for the old ``ID_########``
pattern and replaces each unique instance with a deterministic, checksum-valid
18-digit Chinese ID number.

Usage:
    python scripts/migrate_id_numbers_to_18.py --dry-run
    python scripts/migrate_id_numbers_to_18.py          # writes in-place

Scan targets (paths are relative to repo root):
    - tests/fixtures/
    - docs/thoughts/phase2-step6-synthesis-dry-run/run_02/tasks/
    - docs/thoughts/phase2-step6-synthesis-dry-run/run_02/followup/rebuild_adv_tasks/tasks/

Only files ending in ``.json`` are scanned.  Each unique ``ID_########``
value is mapped to a single 18-digit replacement so that cross-reference
consistency (e.g. fund_account.id == user_profile.id_number) is preserved.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

# Ensure we can import from the project
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from agentic_gov.task_factory.id_card import generate_chinese_id_card_18  # noqa: E402

_ID_PATTERN = re.compile(r"\bID_(\d{8})\b")

_SCAN_DIRS: list[str] = [
    "tests/fixtures",
    "docs/thoughts/phase2-step6-synthesis-dry-run/run_02/tasks",
    "docs/thoughts/phase2-step6-synthesis-dry-run/run_02/followup/rebuild_adv_tasks/tasks",
]


def _collect_json_files(root: Path) -> list[Path]:
    """Collect all .json files under the scan directories."""
    files: list[Path] = []
    for scan_dir in _SCAN_DIRS:
        target = root / scan_dir
        if not target.is_dir():
            continue
        for p in target.rglob("*.json"):
            files.append(p)
    return sorted(files)


def _find_old_ids(obj: Any, path: str = "") -> set[str]:
    """Recursively find all unique ID_######## values in a JSON-like object."""
    found: set[str] = set()
    if isinstance(obj, str):
        for m in _ID_PATTERN.finditer(obj):
            found.add(m.group(0))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            found |= _find_old_ids(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found |= _find_old_ids(v, f"{path}[{i}]")
    return found


def _replace_old_ids(obj: Any, mapping: dict[str, str]) -> Any:
    """Recursively replace ID_######## strings using the mapping."""
    if isinstance(obj, str):
        return _ID_PATTERN.sub(lambda m: mapping.get(m.group(0), m.group(0)), obj)
    if isinstance(obj, dict):
        return {k: _replace_old_ids(v, mapping) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_replace_old_ids(v, mapping) for v in obj]
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate ID_######## to 18-digit IDs")
    parser.add_argument("--dry-run", action="store_true", help="Show changes without writing")
    args = parser.parse_args()

    root = _REPO_ROOT
    json_files = _collect_json_files(root)

    if not json_files:
        print("No JSON files found in scan directories.")
        return

    # Phase 1: collect all unique old IDs across all files
    all_old_ids: set[str] = set()
    file_contents: dict[Path, Any] = {}
    for fpath in json_files:
        try:
            data = json.loads(fpath.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            print(f"  SKIP (invalid JSON): {fpath}")
            continue
        file_contents[fpath] = data
        all_old_ids |= _find_old_ids(data)

    if not all_old_ids:
        print("No ID_######## patterns found. Nothing to migrate.")
        return

    # Phase 2: generate deterministic 18-digit replacements
    rng = random.Random(0)  # Fixed seed for reproducibility
    id_mapping: dict[str, str] = {}
    for old_id in sorted(all_old_ids):
        new_id = generate_chinese_id_card_18(rng)
        id_mapping[old_id] = new_id

    print(f"Found {len(all_old_ids)} unique old ID(s):")
    for old_id, new_id in sorted(id_mapping.items()):
        print(f"  {old_id} → {new_id}")

    # Phase 3: apply replacements
    changed_files = 0
    for fpath, data in file_contents.items():
        old_ids_in_file = _find_old_ids(data)
        if not old_ids_in_file:
            continue
        new_data = _replace_old_ids(data, id_mapping)
        rel = fpath.relative_to(root)
        if args.dry_run:
            print(f"  [dry-run] Would update: {rel} ({len(old_ids_in_file)} ID(s))")
        else:
            fpath.write_text(
                json.dumps(new_data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"  Updated: {rel} ({len(old_ids_in_file)} ID(s))")
        changed_files += 1

    action = "Would update" if args.dry_run else "Updated"
    print(f"\n{action} {changed_files} file(s) with {len(id_mapping)} ID mapping(s).")


if __name__ == "__main__":
    main()
