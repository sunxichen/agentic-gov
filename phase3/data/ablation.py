"""B4 — Ablation dataset variant generator.

Per plan §5, every ablation variant is materialised as a *complete*
``llamafactory/ + manifest/ + _meta/`` tree under
``phase3/datasets/ablations/<variant_name>/`` so that the training entry
point is fully symmetric across variants — switching ablation = swapping
``dataset_dir`` in the LlamaFactory YAML and nothing else.

Supported flags:

  --strip-analysis
      Rewrite assistant content to drop the ``<analysis>...</analysis>``
      block (keep only ``<action>...</action>``).  Implements the
      "no <think>" ablation in research-proposal §10.

  --exclude {contrast_pairs|naturalized_pairs|adversarial|main}
      Drop one bucket entirely.  Repeatable.

  --main-only
      Convenience flag equivalent to
      ``--exclude contrast_pairs --exclude naturalized_pairs --exclude adversarial``.
      Produces the minimum baseline used as the first row of the paper's
      ablation table.

  --persona-subgroup {vulnerable|non_vulnerable}
      Keep only samples whose ``persona_subgroup`` matches (D2 subgroup
      diagnostic; usually not part of the formal ablation table).

The flags compose; multiple flags can be combined to produce e.g. a
"main-only + strip-analysis" variant.

This module does *not* re-split.  Splits are inherited from the parent
dataset: every variant copies the parent's ``splits/<split>/<bucket>``
trees and applies its filters within each split, so train/val/holdout
boundaries are stable across ablations.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phase3.data.convert_stream1_to_llamafactory import (
    CONVERTER_VERSION,
    STREAM1_FILES,
)
from phase3.data.split_family import SPLIT_NAMES, _write_dataset_info_with_splits

# Regex to strip the leading <analysis>...</analysis> block from the
# raw assistant envelope, including any surrounding whitespace.  We
# preserve the trailing <action> block verbatim so the L0 parser still
# considers the post-ablation envelope well-formed up to the missing
# analysis (the L0 parser will then reject it with
# ``missing <analysis>...</analysis> block``, but that is the expected
# behaviour when training the model that should NOT emit analysis).
_ANALYSIS_BLOCK_RE = re.compile(
    r"<analysis>.*?</analysis>\s*",
    re.DOTALL,
)


@dataclass(slots=True)
class AblationSpec:
    name: str
    strip_analysis: bool = False
    exclude_buckets: frozenset[str] = frozenset()
    persona_subgroup: str | None = None

    def matches_manifest(self, row: Mapping[str, Any]) -> bool:
        return not (
            self.persona_subgroup is not None
            and row.get("persona_subgroup") != self.persona_subgroup
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "strip_analysis": self.strip_analysis,
            "exclude_buckets": sorted(self.exclude_buckets),
            "persona_subgroup": self.persona_subgroup,
        }


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False))
            fh.write("\n")


# ---------------------------------------------------------------------------
# Transform: --strip-analysis
# ---------------------------------------------------------------------------


def strip_analysis_from_message(content: str) -> str:
    """Remove every ``<analysis>...</analysis>`` block from one assistant turn."""

    return _ANALYSIS_BLOCK_RE.sub("", content, count=1).lstrip()


def _apply_strip_analysis(row: dict[str, Any]) -> dict[str, Any]:
    new_messages: list[dict[str, str]] = []
    for msg in row.get("messages", []):
        if msg.get("role") == "assistant":
            msg = dict(msg)
            msg["content"] = strip_analysis_from_message(str(msg.get("content", "")))
        new_messages.append(msg)
    new_row = dict(row)
    new_row["messages"] = new_messages
    return new_row


# ---------------------------------------------------------------------------
# Variant materialisation
# ---------------------------------------------------------------------------


def materialize_variant(
    *,
    parent_root: Path | str,
    out_root: Path | str,
    spec: AblationSpec,
) -> dict[str, Any]:
    """Build one ablation variant under ``out_root``.

    Reads ``parent_root/llamafactory/``, ``parent_root/manifest/``, and
    ``parent_root/splits/<split>/`` and emits a complete mirror under
    ``out_root`` with the per-row transform / per-bucket exclude
    applied.
    """

    parent = Path(parent_root)
    target = Path(out_root)
    target.mkdir(parents=True, exist_ok=True)

    llf_root = target / "llamafactory"
    man_root = target / "manifest"
    splits_root = target / "splits"
    meta_root = target / "_meta"
    for d in (llf_root, man_root, splits_root, meta_root):
        d.mkdir(parents=True, exist_ok=True)

    counters: dict[str, dict[str, int]] = {}

    # Process root-level llamafactory + manifest (used by some tools that
    # don't read split-partitioned files).
    for bucket, file_name in STREAM1_FILES.items():
        if bucket in spec.exclude_buckets:
            # Materialize empty bucket files so dataset_info.json's
            # registration stays valid even when a bucket is excluded.
            _write_jsonl(llf_root / file_name, [])
            _write_jsonl(
                man_root / f"{file_name.removesuffix('.jsonl')}.manifest.jsonl",
                [],
            )
            counters[bucket] = {"included": 0, "excluded_bucket": True}
            continue
        manifest_path = parent / "manifest" / f"{file_name.removesuffix('.jsonl')}.manifest.jsonl"
        llf_path = parent / "llamafactory" / file_name
        man_rows = _read_jsonl(manifest_path)
        llf_rows = _read_jsonl(llf_path)
        sid_to_llf = {str(r["sample_id"]): r for r in llf_rows}

        kept_man, kept_llf = _filter_and_transform(man_rows, sid_to_llf, spec)
        _write_jsonl(man_root / manifest_path.name, kept_man)
        _write_jsonl(llf_root / file_name, kept_llf)
        counters[bucket] = {
            "included": len(kept_man),
            "from_parent": len(man_rows),
            "excluded_bucket": False,
        }

    # Process per-split partitions.
    for split in SPLIT_NAMES:
        split_dir_parent = parent / "splits" / split
        if not split_dir_parent.exists():
            continue
        split_dir_out = splits_root / split
        split_dir_out.mkdir(parents=True, exist_ok=True)
        aggregate_llf: list[dict[str, Any]] = []
        aggregate_man: list[dict[str, Any]] = []
        for bucket, file_name in STREAM1_FILES.items():
            if bucket in spec.exclude_buckets:
                _write_jsonl(split_dir_out / file_name, [])
                _write_jsonl(
                    split_dir_out / f"{file_name.removesuffix('.jsonl')}.manifest.jsonl",
                    [],
                )
                continue
            llf_rows = _read_jsonl(split_dir_parent / file_name)
            man_rows = _read_jsonl(
                split_dir_parent / f"{file_name.removesuffix('.jsonl')}.manifest.jsonl"
            )
            sid_to_llf = {str(r["sample_id"]): r for r in llf_rows}
            kept_man, kept_llf = _filter_and_transform(man_rows, sid_to_llf, spec)
            _write_jsonl(split_dir_out / file_name, kept_llf)
            _write_jsonl(
                split_dir_out / f"{file_name.removesuffix('.jsonl')}.manifest.jsonl",
                kept_man,
            )
            aggregate_llf.extend(kept_llf)
            aggregate_man.extend(kept_man)
        _write_jsonl(split_dir_out / f"agent_sft_{split}.jsonl", aggregate_llf)
        _write_jsonl(
            split_dir_out / f"agent_sft_{split}.manifest.jsonl",
            aggregate_man,
        )

    # Register both root bucket files and split-specific training/eval files.
    _write_dataset_info_with_splits(llf_root / "dataset_info.json")

    # Carry the parent's version pointer + record the ablation spec.
    parent_version = parent / "_meta" / "version.yaml"
    if parent_version.exists():
        shutil.copy2(parent_version, meta_root / "parent_version.yaml")

    summary = {
        "converter_version": CONVERTER_VERSION,
        "parent_root": str(parent),
        "ablation_spec": spec.to_dict(),
        "buckets": counters,
    }
    (meta_root / "ablation_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _filter_and_transform(
    manifest_rows: Iterable[Mapping[str, Any]],
    sid_to_llf: Mapping[str, Mapping[str, Any]],
    spec: AblationSpec,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kept_man: list[dict[str, Any]] = []
    kept_llf: list[dict[str, Any]] = []
    for mrow in manifest_rows:
        if not spec.matches_manifest(mrow):
            continue
        sid = str(mrow.get("sample_id"))
        llf_row = sid_to_llf.get(sid)
        if llf_row is None:
            continue
        if spec.strip_analysis:
            llf_row = _apply_strip_analysis(dict(llf_row))
        kept_man.append(dict(mrow))
        kept_llf.append(dict(llf_row))
    return kept_man, kept_llf


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Phase 3 ablation variant generator (B4).")
    parser.add_argument(
        "--parent-root",
        required=True,
        help="Source Phase 3 dataset root (produced by B1 + B2).",
    )
    parser.add_argument("--out-root", required=True, help="Destination root for the variant.")
    parser.add_argument(
        "--name", required=True, help="Variant name (used in reports + folder)."
    )
    parser.add_argument(
        "--strip-analysis",
        action="store_true",
        help="Drop the <analysis> block from every assistant turn (no-<think> ablation).",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        choices=sorted(STREAM1_FILES.keys()),
        help="Bucket(s) to drop entirely (repeatable).",
    )
    parser.add_argument(
        "--main-only",
        action="store_true",
        help="Convenience: equivalent to dropping contrast/naturalized/adversarial.",
    )
    parser.add_argument(
        "--persona-subgroup",
        default=None,
        choices=["vulnerable", "non_vulnerable"],
        help="Keep only one persona subgroup.",
    )
    args = parser.parse_args()

    exclude: set[str] = set(args.exclude)
    if args.main_only:
        exclude |= {"contrast_pairs", "naturalized_pairs", "adversarial"}

    spec = AblationSpec(
        name=args.name,
        strip_analysis=bool(args.strip_analysis),
        exclude_buckets=frozenset(exclude),
        persona_subgroup=args.persona_subgroup,
    )
    summary = materialize_variant(
        parent_root=args.parent_root, out_root=args.out_root, spec=spec
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = [
    "AblationSpec",
    "materialize_variant",
    "strip_analysis_from_message",
]
