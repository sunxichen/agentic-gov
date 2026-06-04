"""B1 — Stream ① → LlamaFactory ShareGPT JSONL converter.

Reads the four canonical Stream ① bucket files (``agent_sft_main.jsonl``,
``agent_sft_contrast_pairs.jsonl``, ``agent_sft_naturalized_pairs.jsonl``,
``agent_sft_adversarial.jsonl``).  Current rc4 release rows embed full
``task`` + ``trajectory`` payloads; an optional companion trajectory lookup is
kept only for older task-only exports.  The converter produces the dual
artifact set described in plan §3.2:

  ``<out_dir>/llamafactory/<bucket>.jsonl``
      ShareGPT-style rows with only ``sample_id`` + ``messages`` +
      ``tools``.  This is what the LlamaFactory dataloader consumes.

  ``<out_dir>/manifest/<bucket>.manifest.jsonl``
      Research-side metadata (family_id, pair_id, boundary_tags,
      persona_subgroup, l3_tags, etc.) keyed by ``sample_id``.  Used by
      Phase 3 eval, ablation reports, and paper figures.

  ``<out_dir>/llamafactory/dataset_info.json``
      LlamaFactory ``dataset_info.json`` snippet registering each bucket
      with the ShareGPT formatter + role tags described in plan §7.1.

    ``<out_dir>/_meta/conversion_report.json``
      Per-bucket counters (kept, skipped-no-trajectory,
      skipped-no-assistant-turn, action-type breakdown, role-turn
      breakdown).

  ``<out_dir>/_meta/version.yaml``
      Upstream Stream ① version pointer + converter version + parser
      version (the latter comes from
      :mod:`agentic_gov.verifier.format.FORMAT_PARSER_VERSION`).

The converter supports both Stream① row forms:

* embedded rows use their embedded trajectory directly;
* task-only rows are joined to companion trajectory JSON files via
  ``task_id``.

Legacy trajectory paths are looked up via :func:`build_trajectory_lookup`,
which walks one or more "batch dirs"
(``<run>/p*/batch_*/trajectories/*.json``).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Side-effect import — registers ``housing_fund`` task types so that the
# tools schema renderer below can find their ApiSpec lists.  This mirrors
# ``agentic_gov.task_loader`` and friends.
import agentic_gov.task_types.housing_fund  # noqa: F401
from agentic_gov.task_types.registry import TaskTypeRegistry
from agentic_gov.verifier.format import FORMAT_PARSER_VERSION
from phase3.data.build_manifest import (
    build_manifest_row,
    derive_family_id,
    manifest_row_to_jsonl,
)

CONVERTER_VERSION = "v1.0"

STREAM1_FILES: dict[str, str] = {
    "main": "agent_sft_main.jsonl",
    "contrast_pairs": "agent_sft_contrast_pairs.jsonl",
    "naturalized_pairs": "agent_sft_naturalized_pairs.jsonl",
    "adversarial": "agent_sft_adversarial.jsonl",
}


# ---------------------------------------------------------------------------
# Conversion result containers
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BucketStats:
    """Per-bucket conversion counters written to ``_meta/conversion_report.json``."""

    bucket: str
    rows_in: int = 0
    rows_out: int = 0
    dropped_by_rescan: int = 0
    skipped_no_trajectory: int = 0
    skipped_no_assistant_turn: int = 0
    by_action_type: dict[str, int] = field(default_factory=dict)
    by_role: dict[str, int] = field(default_factory=dict)

    def bump_action(self, action_type: str) -> None:
        self.by_action_type[action_type] = self.by_action_type.get(action_type, 0) + 1

    def bump_role(self, role: str) -> None:
        self.by_role[role] = self.by_role.get(role, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket": self.bucket,
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "dropped_by_rescan": self.dropped_by_rescan,
            "skipped_no_trajectory": self.skipped_no_trajectory,
            "skipped_no_assistant_turn": self.skipped_no_assistant_turn,
            "by_action_type": dict(sorted(self.by_action_type.items())),
            "by_role": dict(sorted(self.by_role.items())),
        }


@dataclass(slots=True)
class ConversionReport:
    """Aggregate counters across all four buckets."""

    buckets: list[BucketStats]
    stream1_dir: str
    trajectory_dirs: list[str]
    out_dir: str
    rescan_diff_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        total_in = sum(b.rows_in for b in self.buckets)
        total_out = sum(b.rows_out for b in self.buckets)
        return {
            "converter_version": CONVERTER_VERSION,
            "format_parser_version": FORMAT_PARSER_VERSION,
            "stream1_dir": self.stream1_dir,
            "trajectory_dirs": self.trajectory_dirs,
            "out_dir": self.out_dir,
            "rescan_diff_path": self.rescan_diff_path,
            "totals": {
                "rows_in": total_in,
                "rows_out": total_out,
                "dropped_by_rescan": sum(b.dropped_by_rescan for b in self.buckets),
                "skipped_no_trajectory": sum(b.skipped_no_trajectory for b in self.buckets),
                "skipped_no_assistant_turn": sum(b.skipped_no_assistant_turn for b in self.buckets),
            },
            "buckets": [b.to_dict() for b in self.buckets],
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
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False))
            fh.write("\n")


def _load_rescan_summary_limits(path: Path) -> tuple[dict[str, int] | None, dict[str, int] | None]:
    summary_path = path.with_name("rescan_final_summary.json")
    if not summary_path.exists():
        return None, None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    file_limits: dict[str, int] = {}
    concept_limits: dict[str, int] = {}
    drop_by_file = summary.get("drop_by_file")
    if isinstance(drop_by_file, Mapping):
        for file_name, payload in drop_by_file.items():
            if isinstance(file_name, str) and isinstance(payload, Mapping):
                dropped = payload.get("dropped")
                if isinstance(dropped, int):
                    file_limits[file_name] = dropped
    concept_impact = summary.get("concept_impact")
    if isinstance(concept_impact, Mapping):
        for concept, payload in concept_impact.items():
            if isinstance(concept, str) and isinstance(payload, Mapping):
                dropped = payload.get("dropped")
                if isinstance(dropped, int):
                    concept_limits[concept] = dropped
    return file_limits or None, concept_limits or None


def load_rescan_drop_map(path: Path | str | None) -> dict[str, set[str]]:
    """Return ``source_file -> sample_id`` rows to exclude after frozen_v2 rescan.

    Phase 2 rc4 publishes Stream ① as the original 4110 rows plus diagnostic
    files.  ``rescan_diff.jsonl`` contains raw row-level flips, while the final
    accepted release decision is stored in the sibling
    ``rescan_final_summary.json`` as per-file drop counts (114 total).  When
    that summary is present, honor its counts so Phase 3 lands on the released
    3996-row post-rescan corpus.  If the summary is absent, fall back to all
    explicit ``old_passed=true`` → ``new_passed=false`` rows in the diff.
    """

    if path is None:
        return {}
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"rescan diff not found: {root}")

    limits, _concept_limits = _load_rescan_summary_limits(root)

    candidates: dict[str, set[str]] = {}
    for row in _read_jsonl(root):
        if row.get("old_passed") is not True or row.get("new_passed") is not False:
            continue
        source_file = row.get("file") or row.get("source_file")
        sample_id = row.get("sample_id")
        if isinstance(source_file, str) and isinstance(sample_id, str) and sample_id:
            candidates.setdefault(source_file, set()).add(sample_id)

    if limits is None:
        return candidates

    out: dict[str, set[str]] = {}
    for source_file, limit in sorted(limits.items()):
        available = sorted(candidates.get(source_file, set()))
        if len(available) < limit:
            raise ValueError(
                f"rescan summary requests {limit} drops for {source_file}, "
                f"but diff only has {len(available)} candidates"
            )
        out[source_file] = set(available[:limit])
    return out


def build_rescan_drop_map_for_stream1(
    *,
    rescan_diff_path: Path | str | None,
    stream1_root: Path,
) -> dict[str, set[str]]:
    """Build the rc4 post-rescan drop map using final summary aggregates.

    When ``rescan_final_summary.json`` is present, the selected sample IDs must
    satisfy both release aggregate constraints: ``drop_by_file`` and
    ``concept_impact``.  This avoids silently selecting an arbitrary 114-row
    subset from the larger raw diff.
    """

    if rescan_diff_path is None:
        return {}
    root = Path(rescan_diff_path)
    file_limits, concept_limits = _load_rescan_summary_limits(root)
    if not file_limits or not concept_limits:
        return load_rescan_drop_map(root)

    candidate_ids = load_rescan_drop_map_without_summary(root)
    by_pair: dict[tuple[str, str], list[str]] = {}
    for file_name in STREAM1_FILES.values():
        for row in _read_jsonl(stream1_root / file_name):
            task = row.get("task") if isinstance(row.get("task"), Mapping) else row
            concept = task.get("metadata", {}).get("concept_primary")
            if not isinstance(concept, str):
                continue
            candidates = _row_id_candidates(row, task) & candidate_ids.get(file_name, set())
            if not candidates:
                continue
            sample_id = sorted(candidates)[0]
            by_pair.setdefault((file_name, concept), []).append(sample_id)

    allocation = _allocate_rescan_drops(
        file_limits=file_limits,
        concept_limits=concept_limits,
        capacities={key: len(value) for key, value in by_pair.items()},
    )
    out: dict[str, set[str]] = {}
    for key, n in allocation.items():
        file_name, _concept = key
        ids = sorted(by_pair[key])[:n]
        out.setdefault(file_name, set()).update(ids)
    return out


def load_rescan_drop_map_without_summary(path: Path) -> dict[str, set[str]]:
    candidates: dict[str, set[str]] = {}
    for row in _read_jsonl(path):
        if row.get("old_passed") is not True or row.get("new_passed") is not False:
            continue
        source_file = row.get("file") or row.get("source_file")
        sample_id = row.get("sample_id")
        if isinstance(source_file, str) and isinstance(sample_id, str) and sample_id:
            candidates.setdefault(source_file, set()).add(sample_id)
    return candidates


def _allocate_rescan_drops(
    *,
    file_limits: Mapping[str, int],
    concept_limits: Mapping[str, int],
    capacities: Mapping[tuple[str, str], int],
) -> dict[tuple[str, str], int]:
    """Small max-flow allocator for file/concept drop quotas."""

    source = "__source__"
    sink = "__sink__"
    graph: dict[str, dict[str, int]] = {source: {}, sink: {}}

    def add_edge(a: str, b: str, cap: int) -> None:
        graph.setdefault(a, {})[b] = graph.setdefault(a, {}).get(b, 0) + cap
        graph.setdefault(b, {}).setdefault(a, 0)

    for file_name, cap in file_limits.items():
        add_edge(source, f"file:{file_name}", cap)
    for (file_name, concept), cap in capacities.items():
        if file_name in file_limits and concept in concept_limits and cap > 0:
            add_edge(f"file:{file_name}", f"concept:{concept}", cap)
    for concept, cap in concept_limits.items():
        add_edge(f"concept:{concept}", sink, cap)

    flow = 0
    target = sum(file_limits.values())
    while True:
        parent: dict[str, str | None] = {source: None}
        queue = [source]
        for node in queue:
            for nxt, cap in graph.get(node, {}).items():
                if cap > 0 and nxt not in parent:
                    parent[nxt] = node
                    queue.append(nxt)
                    if nxt == sink:
                        break
            if sink in parent:
                break
        if sink not in parent:
            break
        aug = 10**9
        node = sink
        while parent[node] is not None:
            prev = parent[node]
            assert prev is not None
            aug = min(aug, graph[prev][node])
            node = prev
        node = sink
        while parent[node] is not None:
            prev = parent[node]
            assert prev is not None
            graph[prev][node] -= aug
            graph[node][prev] = graph[node].get(prev, 0) + aug
            node = prev
        flow += aug

    if flow != target or flow != sum(concept_limits.values()):
        raise ValueError(
            "cannot reconstruct rescan drops satisfying both file and concept quotas: "
            f"flow={flow}, file_total={target}, concept_total={sum(concept_limits.values())}"
        )

    allocation: dict[tuple[str, str], int] = {}
    for (file_name, concept), cap in capacities.items():
        file_node = f"file:{file_name}"
        concept_node = f"concept:{concept}"
        used = graph.get(concept_node, {}).get(file_node, 0)
        if used:
            allocation[(file_name, concept)] = used
    return allocation


def _row_id_candidates(row: Mapping[str, Any], task: Mapping[str, Any]) -> set[str]:
    candidates: set[str] = set()
    for payload in (row, task):
        for key in ("sample_id", "task_id", "trajectory_id"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                candidates.add(value)
                if key == "task_id":
                    candidates.add(f"traj_{value}")
    return candidates


def build_trajectory_lookup(trajectory_dirs: Sequence[Path | str]) -> dict[str, Path]:
    """Walk one or more directories of trajectory JSON files and return
    a ``task_id -> path`` lookup.

    Each input directory may be either:
      * a "trajectories/" directory directly, or
      * a parent that contains nested ``**/trajectories/*.json``.

    File naming convention (Phase 2):  ``<task_id>.json``.  We use the
    file's ``task_id`` field as the authoritative key (not the basename)
    because the basename can be re-mapped in pair / naturalized batches.
    """

    lookup: dict[str, Path] = {}
    for raw in trajectory_dirs:
        root = Path(raw)
        if not root.exists():
            continue
        candidates = (
            list(root.rglob("trajectories/*.json"))
            if root.name != "trajectories"
            else list(root.glob("*.json"))
        )
        for path in candidates:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            tid = payload.get("task_id")
            if isinstance(tid, str) and tid:
                # Last writer wins — later batches override earlier ones.
                lookup[tid] = path
    return lookup


# ---------------------------------------------------------------------------
# Tools schema (OpenAI function format) — built per task_type from ApiSpec
# ---------------------------------------------------------------------------


_ARG_TYPE_TO_JSON: dict[str, str] = {
    "str": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
}


def _build_tools_schema_for_task_type(task_type: str) -> list[dict[str, Any]]:
    """Return the OpenAI-function-style schema list for one task type.

    LlamaFactory's ShareGPT formatter accepts ``tools`` as either a list
    or a JSON string.  We render the OpenAI function-call schema and let
    the converter serialise it to a string (string form is what the
    plan §3.3 example uses and what current LlamaFactory revisions
    accept most consistently).
    """

    bundle = TaskTypeRegistry.get(task_type)
    out: list[dict[str, Any]] = []
    # bundle.api_specs is dict[str, ApiSpec] keyed by tool_name; iterate
    # values in a stable order (sorted by tool name) so the tools string
    # is deterministic.
    for _, spec in sorted(bundle.api_specs.items()):
        properties: dict[str, dict[str, Any]] = {}
        required: list[str] = []
        for arg in spec.required_args:
            properties[arg.name] = {
                "type": _ARG_TYPE_TO_JSON.get(arg.type, "string"),
            }
            if arg.constraint:
                properties[arg.name]["description"] = f"constraint: {arg.constraint}"
            required.append(arg.name)
        for arg in spec.optional_args:
            properties[arg.name] = {
                "type": _ARG_TYPE_TO_JSON.get(arg.type, "string"),
            }
            if arg.constraint:
                properties[arg.name]["description"] = f"constraint: {arg.constraint}"
        out.append(
            {
                "type": "function",
                "function": {
                    "name": spec.tool_name,
                    "description": spec.description,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                    },
                },
            }
        )
    return out


# Cache: task_type -> JSON-encoded tools string.
_TOOLS_SCHEMA_CACHE: dict[str, str] = {}


def tools_string_for_task_type(task_type: str) -> str:
    if task_type not in _TOOLS_SCHEMA_CACHE:
        schema = _build_tools_schema_for_task_type(task_type)
        _TOOLS_SCHEMA_CACHE[task_type] = json.dumps(schema, ensure_ascii=False)
    return _TOOLS_SCHEMA_CACHE[task_type]


# ---------------------------------------------------------------------------
# Trajectory → ShareGPT messages conversion
# ---------------------------------------------------------------------------


def _tool_turn_to_observation(turn: Mapping[str, Any]) -> str:
    """Render a ``ToolTurn`` payload as the ``observation`` role content.

    Format mirrors what the Phase 6 ART rollout will feed back to the
    agent: ``{"status": "...", "response": {...}, "error_code": ..., "error_detail": ...}``.
    This is also the canonical tool-result JSON shape we want the SFT
    model to learn to consume.
    """

    payload: dict[str, Any] = {"status": turn.get("status")}
    if turn.get("status") == "ok":
        payload["response"] = turn.get("response") or {}
    else:
        payload["error_code"] = turn.get("error_code")
        payload["error_detail"] = turn.get("error_detail")
    return json.dumps(payload, ensure_ascii=False)


def trajectory_turns_to_messages(turns: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Convert a list of Phase 2 ``Trajectory.turns`` to ShareGPT messages.

    Role mapping (plan §0 / §3.3):
      * Phase 2 ``user``        -> ShareGPT ``user``
      * Phase 2 ``assistant``   -> ShareGPT ``assistant``  (verbatim content)
      * Phase 2 ``tool``        -> ShareGPT ``observation`` (JSON-serialised result)
    """

    out: list[dict[str, str]] = []
    for turn in turns:
        role = turn.get("role")
        if role == "user":
            out.append({"role": "user", "content": str(turn.get("content", ""))})
        elif role == "assistant":
            # Use the raw ``content`` field (the original parsed
            # ``<analysis>...</analysis><action...>...</action>`` text)
            # so per-role loss masking captures the full envelope.
            content = turn.get("content") or turn.get("raw_output")
            if not isinstance(content, str) or not content.strip():
                # Fall back to recomposed text only if necessary; this
                # path is hit by future runners that don't persist
                # ``content`` and only carry parsed ``analysis`` + ``action``.
                analysis = turn.get("analysis") or ""
                action = turn.get("action") or turn.get("parsed") or {}
                content = _recompose_assistant_text(analysis, action)
            out.append({"role": "assistant", "content": content})
        elif role == "tool":
            out.append({"role": "observation", "content": _tool_turn_to_observation(turn)})
        else:
            raise ValueError(f"unknown trajectory role: {role!r}")
    return out


def _recompose_assistant_text(analysis: str, action: Mapping[str, Any]) -> str:
    """Best-effort reconstruction of the raw envelope from parsed pieces.

    Used only when a trajectory does not retain the original ``content``
    string.  The Phase 2 schema (see ``schemas/trajectory.py``) always
    stores ``content``, so this branch is rarely taken; it exists to
    keep the converter from silently emitting empty assistant turns.
    """

    action_type = action.get("action_type")
    tool = action.get("tool_name")
    body = action.get("body") or ""
    tool_args = action.get("tool_args")
    if action_type == "Call_API":
        attrs = f' type="Call_API" tool="{tool}"'
        args_block = (
            f"<args>\n{json.dumps(tool_args, ensure_ascii=False)}\n</args>"
            if tool_args is not None
            else ""
        )
        message_block = f"<message>\n{body}\n</message>" if body else ""
        action_body = "\n".join(b for b in (args_block, message_block) if b)
        return (
            f"<analysis>\n{analysis}\n</analysis>\n"
            f"<action{attrs}>\n{action_body}\n</action>"
        )
    attrs = f' type="{action_type}"'
    return (
        f"<analysis>\n{analysis}\n</analysis>\n"
        f"<action{attrs}>\n{body}\n</action>"
    )


# ---------------------------------------------------------------------------
# Main conversion driver
# ---------------------------------------------------------------------------


def _convert_one_bucket(
    *,
    bucket: str,
    source_file: str,
    rows: Sequence[Mapping[str, Any]],
    trajectory_lookup: Mapping[str, Path],
    llamafactory_out: Path,
    manifest_out: Path,
    rescan_drop_ids: set[str] | None = None,
) -> BucketStats:
    """Convert one Stream ① bucket file → its paired llamafactory + manifest jsonl."""

    stats = BucketStats(bucket=bucket, rows_in=len(rows))
    sharegpt_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    rescan_drop_ids = rescan_drop_ids or set()

    for row in rows:
        task = row
        task_payload = row.get("task")
        trajectory_payload = row.get("trajectory")
        if isinstance(task_payload, Mapping):
            task = task_payload

        if rescan_drop_ids and (_row_id_candidates(row, task) & rescan_drop_ids):
            stats.dropped_by_rescan += 1
            continue

        task_id = task.get("task_id")
        if not isinstance(task_id, str):
            stats.skipped_no_trajectory += 1
            continue
        traj_path = trajectory_lookup.get(task_id)
        if isinstance(trajectory_payload, Mapping):
            traj = trajectory_payload
            trajectory_sample_id = str(traj.get("trajectory_id") or task_id)
        else:
            if traj_path is None:
                stats.skipped_no_trajectory += 1
                continue
            try:
                traj = json.loads(traj_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                stats.skipped_no_trajectory += 1
                continue
            # Plan §3.3: sample_id is the trajectory file name.  This remains
            # distinct from task_id in the manifest so downstream joins are
            # unambiguous when a trajectory file is remapped.
            trajectory_sample_id = traj_path.stem

        turns = traj.get("turns") or []
        if not turns or not any(t.get("role") == "assistant" for t in turns):
            stats.skipped_no_assistant_turn += 1
            continue

        messages = trajectory_turns_to_messages(turns)

        # Update per-turn stats from raw trajectory (action breakdown is more useful
        # than message-role breakdown for plan §8.1 L1 reporting).
        for turn in turns:
            role = str(turn.get("role"))
            stats.bump_role(role)
            if role == "assistant":
                action = turn.get("action") or turn.get("parsed") or {}
                action_type = action.get("action_type") or "unknown"
                stats.bump_action(action_type)

        task_type = str(task.get("task_type"))
        tools_str = tools_string_for_task_type(task_type)

        sample_id = trajectory_sample_id
        sharegpt_rows.append(
            {
                "sample_id": sample_id,
                "messages": messages,
                "tools": tools_str,
            }
        )

        family_id = derive_family_id(
            metadata=task.get("metadata") or {},
            task_type=task_type,
            policy_id=str(task.get("policy_id") or ""),
            hidden_truth=task.get("hidden_truth"),
        )
        manifest_rows.append(
            build_manifest_row(
                sample_id=sample_id,
                source_file=source_file,
                task=task,
                family_id=family_id,
            )
        )
        stats.rows_out += 1

    _assert_pair_family_contract(manifest_rows)
    _write_jsonl(llamafactory_out, sharegpt_rows)
    _write_jsonl(manifest_out, manifest_rows)
    return stats


def _assert_pair_family_contract(manifest_rows: Sequence[Mapping[str, Any]]) -> None:
    """Hard-fail B3 pair/naturalized family mismatches before disk write."""

    pair_to_families: dict[str, set[str]] = {}
    naturalized_to_families: dict[str, set[str]] = {}
    for row in manifest_rows:
        family_id = str(row.get("family_id") or "")
        pair_id = row.get("pair_id")
        if isinstance(pair_id, str) and pair_id:
            pair_to_families.setdefault(pair_id, set()).add(family_id)
        canonical = row.get("naturalization_of")
        if isinstance(canonical, str) and canonical:
            naturalized_to_families.setdefault(canonical, set()).add(family_id)

    for pair_id, families in pair_to_families.items():
        if len(families) != 1:
            raise ValueError(
                f"pair_id {pair_id!r} spans multiple family_id values: {sorted(families)}"
            )
    for canonical_pair_id, families in naturalized_to_families.items():
        canonical = pair_to_families.get(canonical_pair_id)
        if canonical is not None and families != canonical:
            raise ValueError(
                f"naturalized pair for canonical {canonical_pair_id!r} has family_id "
                f"{sorted(families)} but canonical has {sorted(canonical)}"
            )


def _assert_global_pair_family_contract(manifest_root: Path) -> None:
    rows: list[dict[str, Any]] = []
    for file_name in STREAM1_FILES.values():
        rows.extend(
            _read_jsonl(
                manifest_root / f"{file_name.removesuffix('.jsonl')}.manifest.jsonl"
            )
        )
    _assert_pair_family_contract(rows)


def _build_dataset_info(bucket_files: Mapping[str, str]) -> dict[str, Any]:
    """Build the LlamaFactory ``dataset_info.json`` snippet (plan §7.1).

    Each registered key (e.g. ``agent_sft_main``) is a usable dataset
    name in the LlamaFactory training YAML ``dataset:`` field.
    """

    info: dict[str, Any] = {}
    for bucket, file_name in bucket_files.items():
        key = f"agent_sft_{bucket}" if not bucket.startswith("agent_sft_") else bucket
        info[key] = {
            "file_name": file_name,
            "formatting": "sharegpt",
            "columns": {
                "messages": "messages",
                "tools": "tools",
            },
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "observation_tag": "observation",
            },
        }
    return info


def convert_dir(
    *,
    stream1_dir: Path | str,
    trajectory_dirs: Sequence[Path | str] = (),
    out_dir: Path | str = "phase3/datasets/stream1_v1.0",
    upstream_version: str | None = None,
    rescan_diff_path: Path | str | None = None,
) -> ConversionReport:
    """Materialise the full Phase 3 LlamaFactory + manifest tree.

    Parameters
    ----------
    stream1_dir
        Directory containing the four Stream ① bucket JSONL files
        (typically ``<run_dir>/stream1_final/``).  Missing bucket files
        are treated as empty; the converter does not assert
        Stream ① corpus invariants — that is the job of
        ``agentic_gov.release.assert_stream1_corpus_invariants`` and is
        run separately in the release path.
    trajectory_dirs
        Optional directories that will be walked for trajectory JSON files;
        see :func:`build_trajectory_lookup`.  Current Phase 2 rc4 release rows
        embed full ``trajectory`` payloads, so this is only needed for older
        task-only Stream ① exports.
    out_dir
        Target Phase 3 dataset root; ``llamafactory/`` / ``manifest/`` /
        ``_meta/`` subdirectories are created inside it.
    upstream_version
        Optional Stream ① version pointer (e.g. a git commit hash or
        Stage D run id); recorded in ``_meta/version.yaml``.
    """

    stream1_root = Path(stream1_dir)
    target = Path(out_dir)
    llamafactory_root = target / "llamafactory"
    manifest_root = target / "manifest"
    meta_root = target / "_meta"
    llamafactory_root.mkdir(parents=True, exist_ok=True)
    manifest_root.mkdir(parents=True, exist_ok=True)
    meta_root.mkdir(parents=True, exist_ok=True)

    trajectory_lookup = build_trajectory_lookup(trajectory_dirs)
    rescan_drop_map = build_rescan_drop_map_for_stream1(
        rescan_diff_path=rescan_diff_path,
        stream1_root=stream1_root,
    )

    bucket_stats: list[BucketStats] = []
    for bucket, file_name in STREAM1_FILES.items():
        rows = _read_jsonl(stream1_root / file_name)
        stats = _convert_one_bucket(
            bucket=bucket,
            source_file=file_name,
            rows=rows,
            trajectory_lookup=trajectory_lookup,
            llamafactory_out=llamafactory_root / file_name,
            manifest_out=manifest_root / f"{file_name.removesuffix('.jsonl')}.manifest.jsonl",
            rescan_drop_ids=rescan_drop_map.get(file_name),
        )
        bucket_stats.append(stats)

    _assert_global_pair_family_contract(manifest_root)

    dataset_info = _build_dataset_info(STREAM1_FILES)
    (llamafactory_root / "dataset_info.json").write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    report = ConversionReport(
        buckets=bucket_stats,
        stream1_dir=str(stream1_root),
        trajectory_dirs=[str(d) for d in trajectory_dirs],
        out_dir=str(target),
        rescan_diff_path=str(rescan_diff_path) if rescan_diff_path is not None else None,
    )
    (meta_root / "conversion_report.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (meta_root / "version.yaml").write_text(
        yaml.safe_dump(
            {
                "converter_version": CONVERTER_VERSION,
                "format_parser_version": FORMAT_PARSER_VERSION,
                "stream1_dir": str(stream1_root),
                "stream1_upstream_version": upstream_version,
                "rescan_diff_path": str(rescan_diff_path) if rescan_diff_path is not None else None,
            },
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert Stream ① bucket JSONL into LlamaFactory ShareGPT + manifest.",
    )
    parser.add_argument(
        "--stream1-dir",
        required=True,
        help="Directory holding the four Stream ① bucket JSONL files.",
    )
    parser.add_argument(
        "--trajectory-dir",
        action="append",
        default=[],
        help=(
            "Optional directories to walk for trajectories (repeatable). "
            "Not needed for rc4 release rows that already embed trajectory."
        ),
    )
    parser.add_argument(
        "--out-dir", required=True, help="Target Phase 3 dataset root."
    )
    parser.add_argument(
        "--upstream-version",
        default=None,
        help="Optional Stream ① version pointer recorded in _meta/version.yaml.",
    )
    parser.add_argument(
        "--rescan-diff",
        default=None,
        help=(
            "Optional Phase 2 rc4 diagnostics/rescan_diff.jsonl. Rows with "
            "old_passed=true and new_passed=false are dropped before conversion."
        ),
    )
    args = parser.parse_args()

    report = convert_dir(
        stream1_dir=args.stream1_dir,
        trajectory_dirs=args.trajectory_dir,
        out_dir=args.out_dir,
        upstream_version=args.upstream_version,
        rescan_diff_path=args.rescan_diff,
    )
    print(json.dumps(report.to_dict()["totals"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())


# Keep a stable import name for the manifest serializer so callers don't
# have to know it lives in build_manifest.
_manifest_row_to_jsonl = manifest_row_to_jsonl


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield rows from a JSONL file (used by ablation / split helpers)."""

    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            yield json.loads(line)


__all__ = [
    "CONVERTER_VERSION",
    "STREAM1_FILES",
    "BucketStats",
    "ConversionReport",
    "build_trajectory_lookup",
    "load_rescan_drop_map",
    "build_rescan_drop_map_for_stream1",
    "convert_dir",
    "tools_string_for_task_type",
    "trajectory_turns_to_messages",
]
