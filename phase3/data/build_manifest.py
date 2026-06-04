"""B3 — Manifest builder.

The training JSONL produced for LlamaFactory contains only the columns
that the dataloader is permitted to see (``messages`` + ``tools`` +
``sample_id``).  Every research-side field (``family_id``, ``pair_id``,
``boundary_tags``, ``adversarial_flag``, ``persona_subgroup``,
``l3_tags``, ``expected_terminal_action``, ``flow_variant``, etc.) is
written to a parallel ``manifest/*.manifest.jsonl`` keyed by
``sample_id``.

Per plan §3.4 / §11.3, this two-product design exists so that:

  * the trainer never sees columns that would either be silently dropped
    or trigger version-dependent breakage in LlamaFactory;
  * every downstream consumer (split invariants, ablation reports,
    L2 pair-conditioned metrics, paper plots) joins back on
    ``sample_id``;
  * the manifest is the single audit source for "what was actually fed
    to the model in this run".

This module is intentionally I/O-free: it produces *manifest rows* and
*family ids*.  The caller in
:mod:`phase3.data.convert_stream1_to_llamafactory` owns disk writes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any, Final

# ---------------------------------------------------------------------------
# Family id derivation
# ---------------------------------------------------------------------------
#
# Per plan §3.5:
#
#   1. If ``task.metadata.family_id`` is already populated, use it.
#   2. Pair / naturalized samples use a pair-level key so A/B sides cannot
#      split just because the boundary factor changes hidden truth.
#   3. Otherwise derive a stable 16-hex SHA1 hash over the plan tuple:
#      ``(task_type, persona_subgroup, policy_id, id_number)``.
#
# Falling back to a hash keeps the splitter monotone even while the
# upstream PR-CFI work is still in flight — Stage D output today does
# not always carry ``family_id`` (the example trajectory shows
# ``metadata.family_id == null``).
# ---------------------------------------------------------------------------

FAMILY_ID_HASH_BYTES: Final[int] = 8  # 16 hex chars


def derive_family_id(
    *,
    metadata: Mapping[str, Any],
    task_type: str,
    policy_id: str,
    hidden_truth: Mapping[str, Any] | None = None,
) -> str:
    """Return the stable family id for a task row.

    Honors a pre-existing ``metadata.family_id`` when present, otherwise
    derives the fallback hash described above.  Pair and naturalized rows
    intentionally collapse to a pair-level family because contrast A/B may
    differ exactly in hidden truth fields by design.
    """

    fam = metadata.get("family_id")
    if isinstance(fam, str) and fam:
        return fam

    pair_id = metadata.get("pair_id")
    naturalization_of = metadata.get("naturalization_of")
    if isinstance(naturalization_of, str) and naturalization_of:
        pair_key = naturalization_of
    elif isinstance(pair_id, str) and pair_id:
        pair_key = pair_id[: -len("__nat")] if pair_id.endswith("__nat") else pair_id
    else:
        pair_key = ""
    if pair_key:
        digest = hashlib.sha1(f"pair_id={pair_key}".encode("utf-8")).hexdigest()
        return f"fam_{digest[: FAMILY_ID_HASH_BYTES * 2]}"

    persona_subgroup = str(metadata.get("persona_subgroup") or "unknown")
    id_number = ""
    if isinstance(hidden_truth, Mapping):
        up = hidden_truth.get("user_profile")
        if isinstance(up, Mapping):
            id_number = str(up.get("id_number") or "")

    key_parts = (
        f"task_type={task_type}",
        f"persona_subgroup={persona_subgroup}",
        f"policy_id={policy_id}",
        f"id_number={id_number}",
    )
    digest = hashlib.sha1("|".join(key_parts).encode("utf-8")).hexdigest()
    return f"fam_{digest[: FAMILY_ID_HASH_BYTES * 2]}"


# ---------------------------------------------------------------------------
# Manifest row construction
# ---------------------------------------------------------------------------


def build_manifest_row(
    *,
    sample_id: str,
    source_file: str,
    task: Mapping[str, Any],
    family_id: str,
) -> dict[str, Any]:
    """Build a single ``manifest/*.manifest.jsonl`` row.

    Joins back to the trainer-visible JSONL on ``sample_id``.  Carries
    every research-side field we expect to filter / pivot / cohort on in
    eval, ablation reports, and paper figures.
    """

    md = task.get("metadata") or {}
    if not isinstance(md, Mapping):
        md = {}

    persona = task.get("persona") or {}
    if not isinstance(persona, Mapping):
        persona = {}

    return {
        "sample_id": sample_id,
        "task_id": task.get("task_id"),
        "family_id": family_id,
        "pair_id": md.get("pair_id"),
        "pair_side": md.get("pair_side"),
        "naturalization_of": md.get("naturalization_of"),
        "boundary_tags": md.get("boundary_tags"),
        "adversarial_flag": md.get("adversarial_flag"),
        "task_type": task.get("task_type"),
        "policy_id": task.get("policy_id"),
        "policy_version": task.get("policy_version"),
        "persona_subgroup": md.get("persona_subgroup"),
        "persona_detail_tags": md.get("persona_detail_tags") or [],
        "persona_vulnerability_flag": persona.get("vulnerability_flag"),
        "expected_terminal_action": md.get("expected_terminal_action"),
        "flow_variant": md.get("flow_variant"),
        "decision_concept_ids": md.get("decision_concept_ids") or [],
        "decision_concept_primary": md.get("concept_primary"),
        "behavior_concept_primary": md.get("behavior_concept_primary"),
        "l3_tags": md.get("l3_tags"),
        "synthesis_stage": md.get("synthesis_stage"),
        "synthesis_stage_d_phase": md.get("synthesis_stage_d_phase"),
        "source_file": source_file,
        # ``split`` is injected by B2 after the family-level splitter runs.
        "split": None,
    }


# ---------------------------------------------------------------------------
# Lightweight serializer (used by both B1 and B2 / B4 to stay byte-stable)
# ---------------------------------------------------------------------------


def manifest_row_to_jsonl(row: Mapping[str, Any]) -> str:
    """Stable JSONL serialization — sort_keys=False, ensure_ascii=False."""

    return json.dumps(row, ensure_ascii=False)


__all__ = [
    "FAMILY_ID_HASH_BYTES",
    "build_manifest_row",
    "derive_family_id",
    "manifest_row_to_jsonl",
]
