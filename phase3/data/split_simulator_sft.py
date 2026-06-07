"""Create a deterministic train/val split for Simulator SFT LlamaFactory data.

The Stream② converter writes the release-shaped bucket files verbatim.  For
training-time monitoring we additionally materialize:

  * ``simulator_sft_main_train.jsonl``
  * ``simulator_sft_val.jsonl``

The split is family-level, using the manifest rows emitted by
``convert_stream2_to_llamafactory`` so multiple turn-level examples from the
same source family do not cross train/val.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

TRAIN_KEY = "simulator_sft_main_train"
VAL_KEY = "simulator_sft_val"
MAIN_KEY = "simulator_sft_main"
TRAIN_FILE = "simulator_sft_main_train.jsonl"
VAL_FILE = "simulator_sft_val.jsonl"
MAIN_FILE = "simulator_sft_main.jsonl"
MAIN_MANIFEST_FILE = "simulator_sft_main.manifest.jsonl"
TRAIN_MANIFEST_FILE = "simulator_sft_main_train.manifest.jsonl"
VAL_MANIFEST_FILE = "simulator_sft_val.manifest.jsonl"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False))
            fh.write("\n")


def _hash_unit(value: str, seed: str) -> float:
    digest = hashlib.sha1(f"{seed}|{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def split_main_train_val(
    *,
    dataset_root: Path | str,
    val_ratio: float = 0.05,
    seed: str = "phase3-simulator-v1",
) -> dict[str, Any]:
    """Materialize family-level train/val files under ``dataset_root``.

    ``dataset_root`` is the parent that contains ``llamafactory/`` and
    ``manifest/``; e.g. ``phase3/datasets/stream2_v1.0``.
    """

    if not 0 < val_ratio < 1:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    root = Path(dataset_root)
    lf_root = root / "llamafactory"
    manifest_root = root / "manifest"
    main_rows = _read_jsonl(lf_root / MAIN_FILE)
    manifest_rows = _read_jsonl(manifest_root / MAIN_MANIFEST_FILE)
    if len(main_rows) != len(manifest_rows):
        raise RuntimeError(
            f"main row count ({len(main_rows)}) != manifest row count ({len(manifest_rows)})"
        )
    if not main_rows:
        raise RuntimeError(f"no rows found in {lf_root / MAIN_FILE}")

    sample_to_family: dict[str, str] = {}
    for idx, row in enumerate(manifest_rows):
        sample_id = str(row.get("sample_id") or "")
        family_id = str(row.get("family_id") or sample_id or f"idx:{idx}")
        if not sample_id:
            raise RuntimeError(f"manifest row {idx} missing sample_id")
        sample_to_family[sample_id] = family_id

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    train_manifest: list[dict[str, Any]] = []
    val_manifest: list[dict[str, Any]] = []

    for lf_row, manifest_row in zip(main_rows, manifest_rows, strict=True):
        sample_id = str(lf_row.get("sample_id") or manifest_row.get("sample_id") or "")
        family_id = sample_to_family.get(sample_id, sample_id)
        split = "val" if _hash_unit(family_id, seed) < val_ratio else "train"
        manifest_copy = dict(manifest_row)
        manifest_copy["split"] = split
        if split == "val":
            val_rows.append(lf_row)
            val_manifest.append(manifest_copy)
        else:
            train_rows.append(lf_row)
            train_manifest.append(manifest_copy)

    # Avoid pathological empty val on tiny dev slices.
    if not val_rows and len(main_rows) > 1:
        val_rows.append(train_rows.pop())
        moved = train_manifest.pop()
        moved["split"] = "val"
        val_manifest.append(moved)

    _write_jsonl(lf_root / TRAIN_FILE, train_rows)
    _write_jsonl(lf_root / VAL_FILE, val_rows)
    _write_jsonl(manifest_root / TRAIN_MANIFEST_FILE, train_manifest)
    _write_jsonl(manifest_root / VAL_MANIFEST_FILE, val_manifest)

    info_path = lf_root / "dataset_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    base = dict(info.get(MAIN_KEY) or {})
    if not base:
        raise RuntimeError(f"{info_path} missing {MAIN_KEY!r}")
    info[TRAIN_KEY] = {**base, "file_name": TRAIN_FILE}
    info[VAL_KEY] = {**base, "file_name": VAL_FILE}
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = {
        "splitter_version": "v1.0",
        "dataset_root": str(root),
        "source_file": MAIN_FILE,
        "train_file": TRAIN_FILE,
        "val_file": VAL_FILE,
        "val_ratio": val_ratio,
        "seed": seed,
        "rows": {"train": len(train_rows), "val": len(val_rows), "total": len(main_rows)},
    }
    meta_root = root / "_meta"
    meta_root.mkdir(parents=True, exist_ok=True)
    (meta_root / "simulator_split_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Split Simulator SFT main data into train/val.")
    parser.add_argument(
        "--dataset-root", required=True, help="Directory containing llamafactory/ and manifest/"
    )
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", default="phase3-simulator-v1")
    args = parser.parse_args()
    report = split_main_train_val(
        dataset_root=Path(args.dataset_root),
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
