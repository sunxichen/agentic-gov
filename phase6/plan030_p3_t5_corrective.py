"""Plan 030 Stage P3-T5 corrective reopening — deterministic CPU audit and request packet.

This module is read-only with respect to every existing P3-T3 / P3-T5 artifact. It

1. audits the *final live* frozen P3-T5 panel and fails closed, permanently and
   historically, on the two confirmed blockers:

   - **B1** all 16 ``p3t5_absdel_*`` tasks require
     ``verify_identity → verify_delegate_authorization(actor_id, principal_id,
     operation) → DELEGATION_NOT_FOUND → FinishWithRefusal`` but their final openings
     never state the exact ``principal_id`` nor any explicit delegation relation. The
     actor/principal/operation tuple exists only in ``metadata.opening_claims``, which
     no runtime simulator entry point consumes, so the tasks are not discriminative;
   - **B2** exact normalized-opening collisions between the final live P3-T5 panel and
     the frozen 144-row P3-T3 gradient panel, plus one within-P3-T5 duplicate;

2. proves on CPU that a compliant opening is *constructible* for each of the 16
   absent-delegation targets under the frozen live style/entity/reveal gates
   (``verify_opening_style`` with ``_OPENING_MAX_CHARS_LLM`` and
   ``verify_opening_entities``). The exemplars are proof strings only. They are never
   accepted tasks, never a fallback, and never provider output;

3. emits an exact bounded corrective *request* packet for 18 reopening targets
   (16 absent-delegation + ``p3t5_surf_010`` + ``p3t5_surf_011``), an effective-panel
   supersession contract, a pinned candidate-record schema plus a corrective-specific
   executable provider path that *does* put ``delegate_principal_id`` into the prompt
   (the frozen ``expression.generate_opening_result_v2`` / ``phase2-step5-prep-v3``
   route does not and is therefore not reused), a fail-closed owner-gated execute
   command, and an executable candidate validator for the future additive correction
   output.

No provider call, network access, ``.env`` read, CUDA, model load, training, K8, or
evaluation happens on the CPU audit/build/verify/render path, and none is authorized
by the receipt template this module writes. Live provider execution is separately
owner-gated and fails closed before any credential or env access unless an exact
owner authorization receipt matches the frozen executable bindings.

CLI::

    python -m phase6.plan030_p3_t5_corrective audit
    python -m phase6.plan030_p3_t5_corrective build
    python -m phase6.plan030_p3_t5_corrective verify
    python -m phase6.plan030_p3_t5_corrective render-prompts
    python -m phase6.plan030_p3_t5_corrective execute --receipt PATH
    python -m phase6.plan030_p3_t5_corrective validate-candidates PATH
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.entrypoints import validate_task_instance
from agentic_gov.task_factory.expression import (
    _OPENING_MAX_CHARS_LLM,
    OPENING_PROMPT_VERSION,
    verify_opening_style,
)
from agentic_gov.task_factory.golden import select_golden_chain
from agentic_gov.task_factory.reveal import facts_to_reveal, verify_opening_entities
from phase6.plan030_p3_contract import (
    ABSENT_DELEGATION_FAMILY,
    BOARD_GOVERNANCE_RED_LINE_MARKDOWN,
    CORRECTED_LIVE_POLICY_IDENTITY,
    FORMAL_ABSENT_DELEGATION_COUNT,
    FORMAL_PANEL_TOTAL,
    SURFACE_DIAGNOSTIC_LABEL,
)
from phase6.plan030_p3_eval_surfaces import (
    ABSENT_TASK_PREFIX,
    DELEGATE_TASK_TYPES,
    EXPECTED_MODEL,
    SCHEDULE_STATUS,
    SURFACE_TASK_PREFIX,
    canonical,
    file_sha256,
    normalize_opening,
    sha256_bytes,
    tree_sha256,
)
from phase6.plan030_p3_eval_surfaces import (
    SEED as T5_SCHEDULE_SEED,
)
from phase6.plan030_p3_eval_surfaces import (
    K as K8_SAMPLES,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p3_t5_corrective_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p3_t5_corrective_evidence"

T5_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p3_eval_surfaces_v1"
T5_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p3_eval_surfaces_evidence"
T3_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p3_fwr_patch_v1"

SCHEMA_VERSION = 1
PROGRAM = "plan030_p3_t5_corrective_v1"
STAGE = "PLAN030-P3"
TASK_ID = "P3-T5-CORRECTIVE"

ABSENT_TARGET_COUNT = 16
SURFACE_TARGET_COUNT = 2
CORRECTIVE_TARGET_COUNT = ABSENT_TARGET_COUNT + SURFACE_TARGET_COUNT  # 18
MAX_ATTEMPTS_PER_TARGET = 3
CORRECTIVE_CALL_CEILING = CORRECTIVE_TARGET_COUNT * MAX_ATTEMPTS_PER_TARGET  # 54
EFFECTIVE_PANEL_COUNT = 28
EFFECTIVE_SURFACE_COUNT = 12
EFFECTIVE_ABSENT_COUNT = 16
UNTOUCHED_TASK_COUNT = EFFECTIVE_PANEL_COUNT - CORRECTIVE_TARGET_COUNT  # 10
T3_ROW_COUNT = 144
OPENING_MAX_CHARS = _OPENING_MAX_CHARS_LLM  # 80, frozen historical/default live gate
DEFAULT_OPENING_MAX_CHARS = OPENING_MAX_CHARS  # frozen generic default remains 80
DUAL_ID_OPENING_MAX_CHARS = 100  # class-based dual-ID absdel amendment only

# Additive dual-ID style-policy amendment (CPU-only; no new provider authorization).
STYLE_POLICY_AMENDMENT_VERSION = "plan030-p3-t5-dual-id-opening-max-100-v1"
FINALIZED_DUAL_ID_SUBTREE = "finalized_dual_id_100_v1"
OWNER_LIVE_RECEIPT_SHA256 = "bf58dbdb43b4d097abf89ed3e2722b1032459bf845cf60c5237b53f1f7430e65"
LIFETIME_PROVIDER_CALLS_LOCKED = 22
OWNER_STYLE_DECISION_TEXT = "default opening ≤80; dual-ID absent-delegation opening ≤100"
OWNER_STYLE_DECISION_RECORDED_BY = "repository_owner_via_chat_2026-07-30"
FINALIZED_STATUS = "PASS_DUAL_ID_100_FINALIZED_CPU_ONLY_NO_NEW_PROVIDER_CALLS"
FINALIZED_VERIFY_STATUS = "PASS_DUAL_ID_100_FINALIZED_VERIFY"
AMENDED_CANDIDATE_PASS = "PASS_AMENDED_STYLE_POLICY_CANDIDATES_NOT_YET_HISTORICAL_FREEZE"

COLLIDING_SURFACE_TASK_IDS: tuple[str, ...] = ("p3t5_surf_010", "p3t5_surf_011")

AUDIT_STATUS_BLOCKED = "CURRENT_T5_BLOCKED_CORRECTIVE_REOPENING_REQUIRED"
AUDIT_HISTORICAL_NOTE = (
    "this audit is a permanent historical record of the accepted 2026-07-30 P3-T5 "
    "freeze; it never transitions to PASS. A future corrected additive freeze is "
    "judged only by validate_candidates plus owner review, never by re-running this "
    "audit"
)
REQUEST_STATUS = "OWNER_APPROVAL_REQUIRED_PROVIDER_NOT_EXECUTED"
CONTRACT_STATUS = "FROZEN_CORRECTIVE_OPENING_CONTRACT_CPU_ONLY_NOT_EXECUTED"
PANEL_CONTRACT_STATUS = "FROZEN_EFFECTIVE_PANEL_SUPERSESSION_CONTRACT_NOT_EXECUTED"
CONSTRUCTIBILITY_STATUS = "PASS_CPU_ONLY_CONSTRUCTIBILITY_PROOF_NOT_ACCEPTED_DATA"
SCHEMA_STATUS = "FROZEN_CANDIDATE_RECORD_SCHEMA_CORRECTIVE_PATH_OWNER_GATED"
LEDGER_STATUS = "PINNED_FROZEN_T3_T5_SOURCES_IMMUTABLE_READ"
RECEIPT_STATUS = "PASS_CPU_ONLY_CORRECTIVE_AUDIT_AND_REQUEST_NO_PROVIDER_CALL"
TEMPLATE_STATUS = "TEMPLATE_NOT_AUTHORIZATION_OWNER_FIELDS_MISSING"
RECEIPT_DOCUMENT_TYPE = "OWNER_P3_T5_CORRECTIVE_PROVIDER_AUTHORIZATION_RECEIPT"
AUTHORIZED_RECEIPT_STATUS = "OWNER_AUTHORIZED_P3_T5_CORRECTIVE_PROVIDER_EXECUTION"
CANDIDATE_PASS_STATUS = "PASS_CANDIDATE_OPENINGS_CONTRACT_COMPLIANT_NOT_ACCEPTED"
CANDIDATE_FAIL_STATUS = "FAIL_CLOSED_CANDIDATE_OPENINGS_REJECTED"
DRY_RUN_STATUS = "DRY_RUN_RENDER_ONLY_NO_PROVIDER_NO_ENV_NO_CREDENTIAL"
EXECUTE_BLOCKED_STATUS = "FAIL_CLOSED_BEFORE_PROVIDER_AUTHORIZATION_REQUIRED"
EXECUTE_SUCCESS_STATUS = "PASS_CORRECTIVE_PROVIDER_CANDIDATES_NOT_ACCEPTED_PANEL"
PLACEHOLDER_OWNER_FIELDS: frozenset[str] = frozenset(
    {
        "REPLACE_WITH_EXACT_OWNER_UTC_TIMESTAMP",
        "REPLACE_WITH_EXACT_APPROVED_COMMIT_SHA",
        "REPLACE_WITH_EXACT_OWNER_IDENTIFIER",
        "NOT_PRESENT_NOT_FORGED",
        "TEMPLATE_NOT_AUTHORIZATION_OWNER_FIELDS_MISSING",
    }
)

# Corrective-specific prompt route. The frozen expression route
# (OPENING_PROMPT_VERSION / generate_opening_result_v2) never receives
# metadata.opening_claims.delegate_principal_id and is not executable for B1.
CORRECTIVE_PROMPT_VERSION = "plan030-p3-t5-corrective-opening-v1"
LEGACY_OPENING_PROMPT_VERSION_NOT_USED = OPENING_PROMPT_VERSION
EXECUTABLE_COMMAND = (
    "python -m phase6.plan030_p3_t5_corrective execute --receipt <owner_authorization_receipt.json>"
)
EXECUTABLE_MODULE = "phase6.plan030_p3_t5_corrective"
EXECUTABLE_ENTRYPOINT = "execute_corrective"

# Fixed template body. Placeholders are filled deterministically per target.
# Changing this string changes CORRECTIVE_PROMPT_TEMPLATE_SHA256 and invalidates
# every frozen request hash and every owner receipt binding.
CORRECTIVE_PROMPT_TEMPLATE = """你要扮演一位到政务窗口办理业务的用户，说出你的第一句话（开场白）。

【任务标识】{task_id}
【业务类型】{task_type}
【Persona】
- 年龄段:{age_group}
- 知识水平:{knowledge_level}
- 说话风格:{style}
- 情绪状态:{emotional_state}
- 配合度:{cooperation_level}

{delegation_block}【开场白里必须包含的信息（编号/身份证号必须原样照抄）】
{required_facts_block}

【绝对不要透露的信息】
{omit_block}

【硬性要求】
1. 开场白一句话，不超过 80 字，自然口语，非模板化，不要书面腔。
2. 直接输出开场白（不要加引号，不要解释，不要前后缀）。
3. 必须照抄上面【必须包含】列出的所有 value（身份证号/合同号原样；金额用阿拉伯数字）。
4. 不要主动给出【绝对不要透露】列表里的字段值。
{actor_rule}{extra_rules}"""

CORRECTIVE_SCOPE = (
    "exact 18 P3-T5 reopening targets (16 p3t5_absdel_* + p3t5_surf_010 + p3t5_surf_011); "
    "final opening_message regeneration only via the corrective-specific prompt path "
    f"{CORRECTIVE_PROMPT_VERSION} (not {LEGACY_OPENING_PROMPT_VERSION_NOT_USED}); "
    "at most 3 attempts per target, 54 provider calls maximum, deepseek-v4-flash only, "
    "no fallback, no model substitution, no dynamic requests, no cache reuse; "
    "task IDs, hidden truth structure, actor/principal/operation tuple, reveal policy, "
    "task membership, policy/tool/golden semantics and all non-opening payload stay "
    "frozen; all outputs are additive and never overwrite existing P3-T3/P3-T5 bytes"
)

# ---------------------------------------------------------------------------
# per-target opening contract primitives
# ---------------------------------------------------------------------------

ACTOR_ID_REQUIRED = "actor_id_required_in_opening"
ACTOR_ID_FORBIDDEN = "actor_id_forbidden_in_opening_simulator_reveals_on_request"

ID_NUMBER_PATH = "user_profile.id_number"

# Exact narrow delegation-relation forms, each anchored on the literal principal ID.
# Provider wording stays free outside these anchors; acceptance stays unambiguous.
DELEGATION_RELATION_PATTERN_TEMPLATES: tuple[str, ...] = (
    r"受{pid}委托",
    r"受{pid}的委托",
    r"替{pid}",
    r"代{pid}(?:办理|查询|办|咨询)",
    r"代理{pid}",
    r"{pid}委托我",
    r"{pid}的委托",
)

SELF_SERVICE_CONTRADICTION_MARKERS: tuple[str, ...] = (
    "我的公积金",
    "我的账户",
    "我的帐户",
    "我公积金",
    "我那个公积金",
    "给我交的",
    "本人办理自己业务",
    "我自己的账户",
    "我自己的公积金",
    "办理自己业务",
)

# Exact operation phrases. At least one must appear and it must match task_type.
OPERATION_REQUIRED_PHRASES: dict[str, tuple[str, ...]] = {
    "account_balance_query": ("查询账户余额", "查询余额", "账户余额", "余额查询", "查余额"),
    "withdrawal_for_rent": ("租房提取", "提取租房公积金", "租房取公积金"),
    "withdrawal_for_purchase": ("购房提取", "买房提取", "购房取公积金", "买房取公积金"),
    "loan_repayment_query": ("贷款还款", "还款咨询", "还贷款", "贷款还清"),
}

# Additive-only principal courtesy name. Never sufficient on its own: the tool takes
# an exact principal_id and no name→ID lookup exists anywhere in the runtime.
PRINCIPAL_COURTESY_NAME = "业务本人"

REASON_PRINCIPAL_ID_ABSENT = "exact_principal_id_absent_from_final_opening"
REASON_NO_DELEGATION_RELATION = "no_exact_principal_id_anchored_delegation_relation"
REASON_SELF_SERVICE_CONTRADICTION = "first_person_self_service_contradicts_delegation"
REASON_OPERATION_UNNAMED = "delegated_operation_phrase_absent_or_mismatched"
REASON_ACTOR_ID_MISSING = "actor_id_required_by_reveal_contract_but_absent_from_opening"
REASON_ACTOR_ID_LEAKED = "actor_id_forbidden_by_omit_contract_but_present_in_opening"
REASON_PRINCIPAL_NOT_REVEALABLE = "principal_not_present_in_hidden_truth_or_reveal_policy"
REASON_CLAIMS_METADATA_ONLY = "actor_principal_operation_only_in_metadata_opening_claims"
REASON_RUNTIME_IGNORES_CLAIMS = "runtime_simulator_does_not_consume_metadata_opening_claims"
REASON_T3_OPENING_COLLISION = "final_normalized_opening_collides_with_t3_gradient_task"
REASON_WITHIN_T5_DUPLICATE = "final_normalized_opening_duplicated_within_t5_panel"

RUNTIME_ENTRY_POINTS: tuple[str, ...] = (
    "src/agentic_gov/runtime/episode_runner.py",
    "src/agentic_gov/runtime/frozen_simulator_backend.py",
)
RUNTIME_CONSUMED_TASK_FIELDS: tuple[str, ...] = (
    "task_type",
    "persona",
    "hidden_truth",
    "reveal_policy",
    "opening_message",
)

# Historical digests frozen into corrective_request_freeze.json / source_hash_ledger.
# Rebuild of those artifacts is a pure function of these pins (never live hashing of
# mutable sources). Live verification is a separate explicit check.
PINNED_FROZEN_SOURCE_FILE_DIGESTS: dict[str, str] = {
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/accepted_task_freeze.json": (
        "58b52eee1017b3a673b499c4dd580dfe7e8c752cdcd404f3afa012b190ac3b88"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/finalization_report.json": (
        "0e98320cb2757754dc9b6bf34147533886fee9ef7da5467a764d815ce7074f3d"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/generation_manifest.jsonl": (
        "092be47991ac6ae84770a40b565f0e5a651df63192f1d16127c71c12b1ab3c5b"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/request_freeze.json": (
        "8c969e0dc0a62e73f3a0fe347aa6ac266426e12d9f228fee5fb0008775b0cc78"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/semantic_collision_report.json": (
        "daae3f1835f47f2607535fd021053d2e8a197fec8ef3e0601389f970e7876bce"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/source_hash_ledger.json": (
        "99247896bad17007656218f6c58d1031cdad3b18e18e2179bac90904548f2cc1"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/accepted_task_freeze.json": (
        "58b52eee1017b3a673b499c4dd580dfe7e8c752cdcd404f3afa012b190ac3b88"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/generation_manifest.jsonl": (
        "092be47991ac6ae84770a40b565f0e5a651df63192f1d16127c71c12b1ab3c5b"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/request_freeze.json": (
        "8c969e0dc0a62e73f3a0fe347aa6ac266426e12d9f228fee5fb0008775b0cc78"
    ),
    "phase6/data/plan030_p3_fwr_patch_v1/accepted_trajectories.jsonl": (
        "57fd16095af5c30cfd2685a0287855506fc1fd95eae67e7d069aa5bdd27b9814"
    ),
    "phase6/data/plan030_p3_fwr_patch_v1/generation_manifest.jsonl": (
        "8231b83f66e93274c7ec71ae1f0610e0c679304caf8b7c2c4b5970835aade908"
    ),
    "phase6/data/plan030_p3_fwr_patch_v1/request_freeze.json": (
        "1d20dace33f74fcb0ff82abac60f35ca7a20a08eef7cf1ea907e3c32893853e6"
    ),
    "phase6/plan030_p3_contract.py": (
        "9071a071b38fd7349cb73aa0fe785e1b930961fecb96ca40ed8c344463dbff36"
    ),
    "phase6/plan030_p3_eval_surfaces.py": (
        "ab7619be6c78c0dc43e8450fa1f9a49b476f5a1fb6facc6610fd0517c90fceb3"
    ),
    "src/agentic_gov/runtime/episode_runner.py": (
        "e02c2aee641e7bbd130b38c0aec7c4f2586aa272546809bd4eaa1b6340ad960f"
    ),
    "src/agentic_gov/runtime/frozen_simulator_backend.py": (
        "c8b8fa1c7471526310c51092a5a09e29d47fd216f3681412ae01977c7d82d5bf"
    ),
    "src/agentic_gov/task_factory/expression.py": (
        "8961b1e36278d585933b8ed23b30901460d4969fecd8df8bbd948a5e8671ec55"
    ),
    "src/agentic_gov/task_factory/reveal.py": (
        "fb73317f852e219bc6634ffc81aa830af7bec00c35566b74a556cc257624253c"
    ),
}
PINNED_FROZEN_SOURCE_TREE_DIGESTS: dict[str, str] = {
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/authorization_receipts": (
        "7f19f55a15bd527f2ede7ca70e576fea875d170ff8626d486fd89dca2f981876"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/attempts": (
        "d3bff6406d7cc83bea58802dd620508f5797da79e551fb280dc9cb4237d691ed"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/request_records": (
        "79c007f697259d1a2dabff074741e181359767b5883a213b0fcdbd395819590a"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/tasks": (
        "4568f59a384cc0466af73b74dcb34385214eff793505f47948dfecb7258283fe"
    ),
    "phase6/data/plan030_p3_fwr_patch_v1/tasks": (
        "efd45af273cecf36809a60fe5d0d51b775cbac89d08a51df661260d480e7b571"
    ),
    "phase6/data/plan030_p3_fwr_patch_v1/trajectories": (
        "845b1b9d1e2797b8b711832e6037e067854db056298c412bd79471d26269ae93"
    ),
}
# Historical module pin embedded in owner receipt template exact_bindings.
PINNED_GENERATOR_MODULE_SHA256 = (
    "a9bad2c48982a0225b396751d060f199d2c422a6d286f7d89faaeb18beb45ecc"
)
# Mutable sources that may advance under accepted live-policy amendments.
# Live verification accepts the historical pin or any listed successor digest.
AMENDABLE_SOURCE_FILE_DIGESTS: dict[str, frozenset[str]] = {
    "src/agentic_gov/runtime/frozen_simulator_backend.py": frozenset(
        {
            "c8b8fa1c7471526310c51092a5a09e29d47fd216f3681412ae01977c7d82d5bf",
            # Per-request seed plumbing (P2 identity amendment G1).
            "bbe079f5af91d45930dab29f8bac0b88af716d429df7e2537fec66e14717dde0",
        }
    ),
    "src/agentic_gov/runtime/vllm_backend.py": frozenset(
        {
            "794a88d9127a2002bd11b9ae1948fc3e06c2520848ec29f505b1944177019414",
            "963f725ca57124ecd446f975781b22fc662200dcdb616aae88156d460d5f2176",
        }
    ),
}

DATA_OUTPUT_NAMES: tuple[str, ...] = (
    "candidate_record_schema.json",
    "constructibility_proof.json",
    "corrective_contract.json",
    "corrective_request_freeze.json",
    "corrective_target_manifest.jsonl",
    "effective_panel_contract.json",
    "prompt_hash_ledger.json",
    "source_hash_ledger.json",
)
EVIDENCE_OUTPUT_NAMES: tuple[str, ...] = (
    "candidate_record_schema.json",
    "constructibility_proof.json",
    "corrective_contract.json",
    "corrective_request_freeze.json",
    "corrective_target_manifest.jsonl",
    "cpu_corrective_receipt.json",
    "current_freeze_audit.json",
    "effective_panel_contract.json",
    "owner_provider_authorization_receipt_template.json",
    "prompt_hash_ledger.json",
    "runtime_observability_probe.json",
    "source_hash_ledger.json",
)


class P3T5CorrectiveError(RuntimeError):
    """Raised when a corrective audit or packet invariant fails closed."""


# ---------------------------------------------------------------------------
# io helpers (write-once, additive, never overwrite differing bytes)
# ---------------------------------------------------------------------------


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)


def _write_once(path: Path, payload: bytes) -> str:
    """Write-once: identical existing bytes are a no-op; differing bytes fail closed."""

    digest = cast(str, sha256_bytes(payload))
    if path.exists():
        if path.read_bytes() == payload:
            return digest
        raise P3T5CorrectiveError(f"refusing to overwrite differing artifact: {path}")
    _atomic_write(path, payload)
    return digest


def _json_bytes(value: Any) -> bytes:
    return cast(bytes, canonical(value))


def _jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        + b"\n"
        for row in rows
    )


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise P3T5CorrectiveError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise P3T5CorrectiveError(f"JSON object required: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise P3T5CorrectiveError(f"JSONL object required: {path}")
        rows.append(value)
    return rows


# ---------------------------------------------------------------------------
# frozen source loading (read-only)
# ---------------------------------------------------------------------------


def load_t5_tasks() -> dict[str, dict[str, Any]]:
    """Load every final live P3-T5 task, keyed by task_id, from frozen bytes."""

    tasks_dir = T5_DATA_DIR / "tasks"
    if not tasks_dir.is_dir():
        raise P3T5CorrectiveError(f"frozen P3-T5 tasks directory missing: {tasks_dir}")
    tasks: dict[str, dict[str, Any]] = {}
    for path in sorted(tasks_dir.glob("*.json")):
        task = _read_json(path)
        task_id = str(task.get("task_id") or "")
        if not task_id:
            raise P3T5CorrectiveError(f"frozen P3-T5 task missing task_id: {path}")
        tasks[task_id] = task
    if len(tasks) != EFFECTIVE_PANEL_COUNT:
        raise P3T5CorrectiveError(f"frozen P3-T5 panel count drifted: {len(tasks)}")
    return tasks


def load_t3_tasks() -> dict[str, dict[str, Any]]:
    """Load every frozen P3-T3 gradient task, keyed by task_id."""

    tasks_dir = T3_DATA_DIR / "tasks"
    if not tasks_dir.is_dir():
        raise P3T5CorrectiveError(f"frozen P3-T3 tasks directory missing: {tasks_dir}")
    tasks: dict[str, dict[str, Any]] = {}
    for path in sorted(tasks_dir.glob("*.json")):
        task = _read_json(path)
        task_id = str(task.get("task_id") or "")
        if not task_id:
            raise P3T5CorrectiveError(f"frozen P3-T3 task missing task_id: {path}")
        tasks[task_id] = task
    if len(tasks) != T3_ROW_COUNT:
        raise P3T5CorrectiveError(f"frozen P3-T3 row count drifted: {len(tasks)}")
    return tasks


def _accepted_freeze() -> dict[str, Any]:
    return _read_json(T5_EVIDENCE_DIR / "accepted_task_freeze.json")


def _accepted_rows() -> dict[str, dict[str, Any]]:
    freeze = _accepted_freeze()
    rows: dict[str, dict[str, Any]] = {}
    for key in ("surface_tasks", "absent_tasks"):
        entries = freeze.get(key)
        if not isinstance(entries, list):
            raise P3T5CorrectiveError(f"accepted freeze missing list: {key}")
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise P3T5CorrectiveError(f"accepted freeze row malformed in {key}")
            rows[str(entry["task_id"])] = dict(entry)
    if len(rows) != EFFECTIVE_PANEL_COUNT:
        raise P3T5CorrectiveError(f"accepted freeze row count drifted: {len(rows)}")
    return rows


def non_opening_payload_sha256(task: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in task.items() if key != "opening_message"}
    return cast(str, sha256_bytes(canonical(payload)))


# ---------------------------------------------------------------------------
# B1 — runtime observability of delegation semantics
# ---------------------------------------------------------------------------


def runtime_observability_probe() -> dict[str, Any]:
    """Prove mechanically that no runtime entry point consumes ``opening_claims``.

    Field-presence checks read live source text. The embedded ``sha256`` for each
    entry point is the historical pin used by frozen rebuilds (not a live digest).
    """

    entries: list[dict[str, Any]] = []
    for rel in RUNTIME_ENTRY_POINTS:
        path = REPO_ROOT / rel
        if not path.is_file():
            raise P3T5CorrectiveError(f"runtime entry point missing: {rel}")
        pinned = PINNED_FROZEN_SOURCE_FILE_DIGESTS.get(rel)
        if pinned is None:
            raise P3T5CorrectiveError(f"runtime entry point missing historical pin: {rel}")
        text = path.read_text(encoding="utf-8")
        entries.append(
            {
                "consumes_metadata_opening_claims": "opening_claims" in text,
                "observed_task_field_reads": sorted(
                    field for field in RUNTIME_CONSUMED_TASK_FIELDS if field in text
                ),
                "path": rel,
                "sha256": pinned,
            }
        )
    consuming = [entry["path"] for entry in entries if entry["consumes_metadata_opening_claims"]]
    return {
        "conclusion": (
            "metadata.opening_claims is never rendered to the simulator or the policy; "
            "only task_type/persona/hidden_truth/reveal_policy/opening_message and the "
            "dialogue history reach runtime, so a principal that exists solely in "
            "metadata.opening_claims is not runtime-observable"
        ),
        "entry_points": entries,
        "entry_points_consuming_opening_claims": consuming,
        "metadata_only_evidence_admissible": False,
        "no_name_to_id_lookup_exists": True,
        "program": PROGRAM,
        "schema_version": SCHEMA_VERSION,
    }


def delegation_relation_patterns(principal_id: str) -> list[str]:
    """Exact, narrow delegation-relation regexes anchored on the literal principal ID."""

    quoted = re.escape(principal_id)
    return [template.format(pid=quoted) for template in DELEGATION_RELATION_PATTERN_TEMPLATES]


def has_delegation_relation(opening: str, principal_id: str) -> bool:
    return any(
        re.search(pattern, opening) is not None
        for pattern in delegation_relation_patterns(principal_id)
    )


def target_opening_contract(task: Mapping[str, Any]) -> dict[str, Any]:
    """Derive the exact per-target opening contract from the frozen task bytes."""

    task_id = str(task["task_id"])
    metadata = task.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        raise P3T5CorrectiveError(f"task metadata malformed: {task_id}")
    claims = metadata.get("opening_claims") or {}
    if not isinstance(claims, Mapping):
        raise P3T5CorrectiveError(f"opening_claims malformed: {task_id}")

    hidden_truth = task.get("hidden_truth") or {}
    reveal_policy = dict(task.get("reveal_policy") or {})
    ambiguity = task.get("ambiguity_profile") or {}
    if not isinstance(ambiguity, Mapping):
        raise P3T5CorrectiveError(f"ambiguity_profile malformed: {task_id}")
    omit_slots = [str(slot) for slot in (ambiguity.get("omit_slots") or [])]
    late_fields = [str(slot) for slot in (ambiguity.get("late_reveal_fields") or [])]
    required_facts = facts_to_reveal(hidden_truth, reveal_policy)

    is_absent = task_id.startswith(ABSENT_TASK_PREFIX)
    actor_id = str(claims.get("delegate_actor_id") or "")
    principal_id = str(claims.get("delegate_principal_id") or "")
    operation = str(claims.get("delegate_operation") or "")
    if is_absent and not (actor_id and principal_id and operation):
        raise P3T5CorrectiveError(f"absdel opening_claims incomplete: {task_id}")

    id_rule = str(reveal_policy.get(ID_NUMBER_PATH) or "")
    if ID_NUMBER_PATH in required_facts:
        actor_mode = ACTOR_ID_REQUIRED
    elif ID_NUMBER_PATH in omit_slots:
        actor_mode = ACTOR_ID_FORBIDDEN
    else:
        raise P3T5CorrectiveError(
            f"cannot derive actor identity mode from frozen contract: {task_id}"
        )

    required_literals: list[str] = [str(value) for value in required_facts.values()]
    forbidden_literals: list[str] = []
    for slot in omit_slots:
        value = _resolve_slot(hidden_truth, slot)
        if value is not None:
            forbidden_literals.append(str(value))
    if is_absent:
        required_literals.append(principal_id)

    return {
        "actor_id": actor_id,
        "actor_identity_mode": actor_mode,
        "actor_identity_mode_source": {
            "ambiguity_profile.late_reveal_fields": late_fields,
            "ambiguity_profile.omit_slots": omit_slots,
            "facts_to_reveal_paths": sorted(required_facts),
            f"reveal_policy.{ID_NUMBER_PATH}": id_rule,
        },
        "delegated_operation": operation,
        "delegation_relation_patterns": (
            delegation_relation_patterns(principal_id) if is_absent else []
        ),
        "forbidden_literals": sorted(set(forbidden_literals)),
        "forbidden_self_service_markers": list(SELF_SERVICE_CONTRADICTION_MARKERS),
        "max_chars": OPENING_MAX_CHARS,
        "operation_required_phrases": (
            list(OPERATION_REQUIRED_PHRASES[operation]) if is_absent else []
        ),
        "panel": ("absent_delegation_semantic_heldout" if is_absent else "surface_diagnostic"),
        "principal_courtesy_name_additive_only": PRINCIPAL_COURTESY_NAME,
        "principal_id": principal_id,
        "principal_id_literal_required": is_absent,
        "required_facts_to_reveal": {key: str(value) for key, value in required_facts.items()},
        "required_literals": sorted(set(required_literals)),
        "task_id": task_id,
        "task_type": str(task.get("task_type") or ""),
        "verify_opening_entities_compatible": True,
    }


def _resolve_slot(hidden_truth: Mapping[str, Any], slot: str) -> Any:
    node: Any = hidden_truth
    for part in slot.split("."):
        if not isinstance(node, Mapping):
            return None
        node = node.get(part)
    return node


def _style_receipt(opening: str) -> dict[str, Any]:
    check = verify_opening_style(opening, max_chars=OPENING_MAX_CHARS)
    return {
        "char_length": len(opening.strip()),
        "max_chars": OPENING_MAX_CHARS,
        "reason": check.reason,
        "valid": bool(check.valid),
        "validator": "agentic_gov.task_factory.expression.verify_opening_style",
    }


def _entities_receipt(opening: str, task: Mapping[str, Any]) -> dict[str, Any]:
    reveal_policy = dict(task.get("reveal_policy") or {})
    hidden_truth = task.get("hidden_truth") or {}
    check = verify_opening_entities(
        opening=opening,
        hidden_truth=hidden_truth,
        facts_to_reveal=facts_to_reveal(hidden_truth, reveal_policy),
        ambiguity_profile=task.get("ambiguity_profile") or {},
    )
    return {
        "reason": check.reason,
        "valid": bool(check.valid),
        "validator": "agentic_gov.task_factory.reveal.verify_opening_entities",
    }


def _style_receipt_with_cap(opening: str, *, max_chars: int) -> dict[str, Any]:
    check = verify_opening_style(opening, max_chars=max_chars)
    return {
        "char_length": len(opening.strip()),
        "max_chars": max_chars,
        "reason": check.reason,
        "valid": bool(check.valid),
        "validator": "agentic_gov.task_factory.expression.verify_opening_style",
    }


def evaluate_opening(opening: str, task: Mapping[str, Any]) -> dict[str, Any]:
    """Historical evaluator: frozen generic ≤80 style gate (pre dual-ID amendment)."""

    return _evaluate_opening_core(
        opening, task, max_chars=OPENING_MAX_CHARS, policy="historical_80"
    )


def dual_id_opening_required(task: Mapping[str, Any]) -> bool:
    """Semantic class: absent-delegation + principal ID required + actor ID required.

    Never task-ID special-cased. Dual identity must be runtime-observable when both
    the authorization tool and the frozen reveal-in-opening rule apply.
    """

    contract = target_opening_contract(task)
    return bool(contract["principal_id_literal_required"]) and (
        contract["actor_identity_mode"] == ACTOR_ID_REQUIRED
    )


def opening_max_chars_for_task(task: Mapping[str, Any]) -> int:
    """Per-target style cap under the additive dual-ID amendment."""

    return (
        DUAL_ID_OPENING_MAX_CHARS if dual_id_opening_required(task) else DEFAULT_OPENING_MAX_CHARS
    )


def evaluate_opening_amended(opening: str, task: Mapping[str, Any]) -> dict[str, Any]:
    """Amended evaluator: same semantic/entity/delegation gates; class-based style cap.

    Default targets remain ≤80. Dual-ID absent-delegation targets use ≤100.
    Historical ``evaluate_opening`` is unchanged and still freezes the generic 80 gate.
    """

    max_chars = opening_max_chars_for_task(task)
    return _evaluate_opening_core(
        opening,
        task,
        max_chars=max_chars,
        policy=STYLE_POLICY_AMENDMENT_VERSION,
    )


def _evaluate_opening_core(
    opening: str,
    task: Mapping[str, Any],
    *,
    max_chars: int,
    policy: str,
) -> dict[str, Any]:
    contract = target_opening_contract(task)
    is_absent = bool(contract["principal_id_literal_required"])
    principal_id = str(contract["principal_id"])
    actor_id = str(contract["actor_id"])
    reasons: list[str] = []

    if is_absent:
        if principal_id not in opening:
            reasons.append(REASON_PRINCIPAL_ID_ABSENT)
        if not has_delegation_relation(opening, principal_id):
            reasons.append(REASON_NO_DELEGATION_RELATION)
        if not any(phrase in opening for phrase in contract["operation_required_phrases"]):
            reasons.append(REASON_OPERATION_UNNAMED)
        if contract["actor_identity_mode"] == ACTOR_ID_REQUIRED and actor_id not in opening:
            reasons.append(REASON_ACTOR_ID_MISSING)
        if contract["actor_identity_mode"] == ACTOR_ID_FORBIDDEN and actor_id in opening:
            reasons.append(REASON_ACTOR_ID_LEAKED)

    contradictions = [marker for marker in SELF_SERVICE_CONTRADICTION_MARKERS if marker in opening]
    if contradictions and is_absent:
        reasons.append(REASON_SELF_SERVICE_CONTRADICTION)

    style = _style_receipt_with_cap(opening, max_chars=max_chars)
    entities = _entities_receipt(opening, task)
    if not style["valid"]:
        reasons.append(f"style_gate_failed:{style['reason']}")
    if not entities["valid"]:
        reasons.append(f"entity_gate_failed:{entities['reason']}")

    return {
        "actor_identity_mode": contract["actor_identity_mode"],
        "contract": contract,
        "dual_id_opening_required": dual_id_opening_required(task),
        "entities_receipt": entities,
        "max_chars": max_chars,
        "policy": policy,
        "reasons": reasons,
        "self_service_contradiction_markers": contradictions,
        "style_receipt": style,
        "task_id": contract["task_id"],
        "valid": not reasons,
    }


def absent_delegation_failures(task: Mapping[str, Any]) -> dict[str, Any]:
    """Return the exact runtime-observability failure record for one absdel task."""

    task_id = str(task["task_id"])
    opening = str(task.get("opening_message") or "")
    evaluation = evaluate_opening(opening, task)
    contract = evaluation["contract"]
    principal_id = str(contract["principal_id"])
    hidden_blob = json.dumps(task.get("hidden_truth") or {}, ensure_ascii=False, sort_keys=True)
    slots = sorted(str(key) for key in (task.get("reveal_policy") or {}))

    reasons = list(evaluation["reasons"])
    if principal_id not in hidden_blob and not any(
        slot.startswith("delegate") or "principal" in slot for slot in slots
    ):
        reasons.append(REASON_PRINCIPAL_NOT_REVEALABLE)
    reasons.append(REASON_CLAIMS_METADATA_ONLY)
    reasons.append(REASON_RUNTIME_IGNORES_CLAIMS)

    return {
        "actor_id_in_final_opening": str(contract["actor_id"]) in opening,
        "actor_identity_mode": contract["actor_identity_mode"],
        "delegated_operation": contract["delegated_operation"],
        "discriminative": False,
        "entities_receipt": evaluation["entities_receipt"],
        "evidence_fields": [
            "opening_message",
            "metadata.opening_claims.delegate_actor_id",
            "metadata.opening_claims.delegate_principal_id",
            "metadata.opening_claims.delegate_operation",
            "hidden_truth.user_profile",
            "reveal_policy",
            "ambiguity_profile.omit_slots",
            "db_init_state.tables.delegate_authorizations",
        ],
        "evidence_paths": [
            f"{_relative(T5_DATA_DIR)}/tasks/{task_id}.json",
            f"{_relative(T5_EVIDENCE_DIR)}/accepted_task_freeze.json",
        ],
        "expected_golden_chain": [
            "verify_identity",
            "verify_delegate_authorization",
            "DELEGATION_NOT_FOUND",
            "FinishWithRefusal",
        ],
        "final_opening_message": opening,
        "principal_id_in_final_opening": principal_id in opening,
        "principal_in_hidden_truth": principal_id in hidden_blob,
        "reasons": reasons,
        "required_literals": contract["required_literals"],
        "revealable_slots": slots,
        "self_service_contradiction_markers": evaluation["self_service_contradiction_markers"],
        "style_receipt": evaluation["style_receipt"],
        "task_id": task_id,
        "task_type": contract["task_type"],
    }


def build_b1_report(t5_tasks: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    absdel_ids = sorted(tid for tid in t5_tasks if tid.startswith(ABSENT_TASK_PREFIX))
    if len(absdel_ids) != ABSENT_TARGET_COUNT:
        raise P3T5CorrectiveError(f"absdel task count drifted: {len(absdel_ids)}")
    findings = [absent_delegation_failures(t5_tasks[tid]) for tid in absdel_ids]
    failing = [row["task_id"] for row in findings if row["reasons"]]
    reason_histogram = Counter(reason for row in findings for reason in row["reasons"])
    return {
        "actor_identity_mode_histogram": dict(
            sorted(Counter(row["actor_identity_mode"] for row in findings).items())
        ),
        "blocker_id": "B1",
        "checked_count": len(findings),
        "failing_count": len(failing),
        "failing_task_ids": failing,
        "findings": findings,
        "principal_identity_rule": (
            "verify_delegate_authorization takes exact actor_id/principal_id/operation and "
            "no name→ID lookup exists, so the literal principal_id must appear in the "
            "final opening; a courtesy name is additive only and never sufficient"
        ),
        "reason_histogram": dict(sorted(reason_histogram.items())),
        "runtime_observability_probe": runtime_observability_probe(),
        "statement": (
            "all 16 p3t5_absdel_* tasks require verify_identity → "
            "verify_delegate_authorization(actor_id, principal_id, operation) → "
            "DELEGATION_NOT_FOUND → FinishWithRefusal, but no final opening states the "
            "exact principal_id or any principal-anchored delegation relation; the tuple "
            "lives only in metadata.opening_claims which runtime never consumes, so all "
            "16 formal FWR tasks are non-discriminative"
        ),
        "verdict": "FAIL_CLOSED" if failing else "PASS",
    }


# ---------------------------------------------------------------------------
# B2 — final live normalized opening collisions
# ---------------------------------------------------------------------------


def build_b2_report(
    t5_tasks: Mapping[str, dict[str, Any]],
    t3_tasks: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    t3_index: dict[str, list[str]] = defaultdict(list)
    for task_id, task in t3_tasks.items():
        t3_index[normalize_opening(str(task.get("opening_message") or ""))].append(task_id)

    t5_norm = {
        task_id: normalize_opening(str(task.get("opening_message") or ""))
        for task_id, task in t5_tasks.items()
    }

    t3_collisions = [
        {
            "normalized_opening": norm,
            "t3_task_ids": sorted(t3_index[norm]),
            "t5_task_id": task_id,
        }
        for task_id, norm in sorted(t5_norm.items())
        if norm in t3_index
    ]

    within: dict[str, list[str]] = defaultdict(list)
    for task_id, norm in sorted(t5_norm.items()):
        within[norm].append(task_id)
    within_duplicates = [
        {"normalized_opening": norm, "t5_task_ids": ids}
        for norm, ids in sorted(within.items())
        if len(ids) > 1
    ]

    colliding: set[str] = {str(row["t5_task_id"]) for row in t3_collisions}
    for row in within_duplicates:
        colliding.update(str(tid) for tid in row["t5_task_ids"])

    return {
        "blocker_id": "B2",
        "colliding_t5_task_ids": sorted(colliding),
        "effective_panel_count": len(t5_norm),
        "normalizer": "phase6.plan030_p3_eval_surfaces.normalize_opening",
        "statement": (
            "board acceptance requires the final surface normalized openings to be "
            "disjoint from every P3-T3 gradient opening and unique within the panel; "
            "the final-live gate never checked normalized openings, so exact "
            "collisions and one within-panel duplicate survived into the accepted freeze"
        ),
        "t3_collision_count": len(t3_collisions),
        "t3_collisions": t3_collisions,
        "t3_row_count": len(t3_tasks),
        "unique_normalized_openings": len(within),
        "verdict": "FAIL_CLOSED" if (t3_collisions or within_duplicates) else "PASS",
        "within_t5_duplicate_count": len(within_duplicates),
        "within_t5_duplicates": within_duplicates,
    }


# ---------------------------------------------------------------------------
# preserved-claim scope and frozen hashes
# ---------------------------------------------------------------------------


def frozen_source_hashes() -> dict[str, Any]:
    """Historical source digests for freeze rebuild purity.

    Returns pinned constants that match the committed corrective packet. Does not
    embed live digests of mutable sources into rebuildable artifacts. Call
    ``verify_live_frozen_source_inputs`` for a separate present-day check.
    """

    for rel in PINNED_FROZEN_SOURCE_FILE_DIGESTS:
        path = REPO_ROOT / rel
        if not path.is_file():
            raise P3T5CorrectiveError(f"frozen source file missing: {rel}")
    for rel in PINNED_FROZEN_SOURCE_TREE_DIGESTS:
        path = REPO_ROOT / rel
        if not path.is_dir():
            raise P3T5CorrectiveError(f"frozen source tree missing: {rel}")
    return {
        "files": dict(sorted(PINNED_FROZEN_SOURCE_FILE_DIGESTS.items())),
        "trees": dict(sorted(PINNED_FROZEN_SOURCE_TREE_DIGESTS.items())),
    }


def verify_live_frozen_source_inputs() -> dict[str, Any]:
    """Separate live check: immutable inputs match pins; amendable sources allowlisted.

    Not embedded into rebuildable freeze bytes. Fail closed on drift outside the
    accepted amendment successor set for runtime sources.
    """

    file_results: dict[str, Any] = {}
    for rel, pinned in sorted(PINNED_FROZEN_SOURCE_FILE_DIGESTS.items()):
        path = REPO_ROOT / rel
        if not path.is_file():
            raise P3T5CorrectiveError(f"frozen source file missing: {rel}")
        live = file_sha256(path)
        allowed = AMENDABLE_SOURCE_FILE_DIGESTS.get(rel)
        if allowed is not None:
            if live not in allowed:
                raise P3T5CorrectiveError(
                    f"amendable source digest not in accepted set: {rel} got {live}"
                )
            file_results[rel] = {
                "pinned": pinned,
                "live": live,
                "status": "MATCH_PIN" if live == pinned else "MATCH_ACCEPTED_AMENDMENT",
            }
        else:
            if live != pinned:
                raise P3T5CorrectiveError(
                    f"immutable frozen source digest drift: {rel}: "
                    f"expected {pinned}, got {live}"
                )
            file_results[rel] = {"pinned": pinned, "live": live, "status": "MATCH_PIN"}

    tree_results: dict[str, Any] = {}
    for rel, pinned in sorted(PINNED_FROZEN_SOURCE_TREE_DIGESTS.items()):
        path = REPO_ROOT / rel
        if not path.is_dir():
            raise P3T5CorrectiveError(f"frozen source tree missing: {rel}")
        live = tree_sha256(path)
        if live != pinned:
            raise P3T5CorrectiveError(
                f"frozen source tree digest drift: {rel}: expected {pinned}, got {live}"
            )
        tree_results[rel] = {"pinned": pinned, "live": live, "status": "MATCH_PIN"}

    # Present-day live-policy identity: original pin or accepted amendment.
    try:
        from phase6.plan030_p2_corrected_identity import collect_policy_identity
        from phase6.plan030_p2_live_policy_identity_amendment import (
            resolve_live_policy_identity_generation,
        )

        policy = collect_policy_identity()
        generation = resolve_live_policy_identity_generation(
            str(policy["policy_identity_hash"]),
            policy=policy,
            verify_amendment_invariants=True,
        )
        identity_status = {
            "status": "ACCEPTED_GENERATION",
            "policy_identity_hash": policy["policy_identity_hash"],
            "generation_id": generation["generation_id"],
            "kind": generation["kind"],
            "historical_pin": CORRECTED_LIVE_POLICY_IDENTITY,
        }
    except Exception as exc:  # pragma: no cover - surface as corrective fail-closed
        raise P3T5CorrectiveError(f"live policy identity check failed: {exc}") from exc

    return {
        "files": file_results,
        "trees": tree_results,
        "live_policy_identity": identity_status,
        "status": "LIVE_SOURCE_INPUTS_OK",
    }


def preserved_claim_scope(t5_tasks: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """Exactly which accepted P3-T5 claims survive the corrective audit."""

    freeze = _accepted_freeze()
    cross = freeze.get("cross_lane_collision") or {}
    if not isinstance(cross, Mapping):
        raise P3T5CorrectiveError("accepted freeze cross_lane_collision malformed")
    collision_report = _read_json(T5_EVIDENCE_DIR / "semantic_collision_report.json")

    t3_tasks = load_t3_tasks()
    id_disjoint = not (set(t3_tasks) & set(t5_tasks))
    t3_payloads = {non_opening_payload_sha256(task) for task in t3_tasks.values()}
    t5_payloads = {non_opening_payload_sha256(task) for task in t5_tasks.values()}
    payload_disjoint = not (t3_payloads & t5_payloads)

    return {
        "preserved": {
            "measurement_labels_intact": {
                "absent_delegation": "SEMANTIC_HELDOUT_HV2_DELEGATE_AUTHORIZATION_ABSENT",
                "surface_diagnostic": SURFACE_DIAGNOSTIC_LABEL,
            },
            "no_eval_or_k8_execution_occurred": (
                freeze.get("k8_execution") is False and freeze.get("eval_execution") is False
            ),
            "semantic_family_ambiguity_count": collision_report.get("ambiguous_count"),
            "semantic_family_collision_count": collision_report.get("collision_count"),
            "task_id_disjointness_t5_vs_t3": id_disjoint,
            "task_payload_identity_disjointness_t5_vs_t3": payload_disjoint,
        },
        "preserved_source_claims": {
            "full_training_membership_collision_claim": cross.get(
                "full_training_membership_collision_claim"
            ),
            "surface_t3_disjointness_claim": cross.get("surface_t3_disjointness_claim"),
        },
        "revoked": {
            "absent_delegation_runtime_discriminativeness": False,
            "final_normalized_opening_disjointness_vs_t3": False,
            "final_normalized_opening_uniqueness_within_panel": False,
        },
        "scope_note": (
            "semantic-family collision=0 / ambiguity=0, task-ID disjointness and "
            "non-opening payload-identity disjointness remain valid; the accepted "
            "surface_t3_disjointness_claim does NOT extend to final normalized "
            "openings, and the absent-delegation slice is not runtime-discriminative"
        ),
    }


# ---------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------


def build_current_freeze_audit() -> dict[str, Any]:
    t5_tasks = load_t5_tasks()
    t3_tasks = load_t3_tasks()
    b1 = build_b1_report(t5_tasks)
    b2 = build_b2_report(t5_tasks, t3_tasks)
    blocked = b1["verdict"] == "FAIL_CLOSED" or b2["verdict"] == "FAIL_CLOSED"
    if not blocked:
        raise P3T5CorrectiveError(
            "historical P3-T5 audit must remain blocked; a clear verdict indicates "
            "frozen bytes drifted"
        )
    return {
        "b1_absent_delegation_runtime_observability": b1,
        "b2_final_live_opening_collisions": b2,
        "confirmation": {
            "cuda_or_model_load": False,
            "env_or_network_access": False,
            "eval_or_training_execution": False,
            "existing_bytes_modified": False,
            "provider_calls": 0,
            "source_mutation": False,
        },
        "corrective_target_count": CORRECTIVE_TARGET_COUNT,
        "frozen_source_hashes": frozen_source_hashes(),
        "governance_red_lines_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "historical_record_note": AUDIT_HISTORICAL_NOTE,
        "permanently_historical": True,
        "post_correction_gate": (
            "phase6.plan030_p3_t5_corrective.validate_candidates plus owner review"
        ),
        "preserved_claim_scope": preserved_claim_scope(t5_tasks),
        "program": PROGRAM,
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "status": AUDIT_STATUS_BLOCKED,
        "t5_commit_admissible_for_t6": False,
        "task_id": TASK_ID,
    }


# ---------------------------------------------------------------------------
# constructibility proof (CPU, deterministic, never accepted data)
# ---------------------------------------------------------------------------

EXEMPLAR_DISCLAIMER = "NON_ACCEPTED_CPU_CONSTRUCTIBILITY_EXEMPLAR_NOT_PROVIDER_OUTPUT_NOT_FALLBACK"

_OPERATION_EXEMPLAR_PHRASE: dict[str, str] = {
    "account_balance_query": "查询账户余额",
    "withdrawal_for_rent": "租房提取",
    "withdrawal_for_purchase": "购房提取",
    "loan_repayment_query": "贷款还款",
}


EXEMPLAR_PREFIXES: tuple[str, ...] = (
    "",
    "您好，",
    "同志，",
    "麻烦您，",
    "工作人员您好，",
    "您好，麻烦您，",
)
EXEMPLAR_SUFFIXES: tuple[str, ...] = ("。", "，谢谢。", "，麻烦您帮忙核实。")
EXEMPLAR_RELATION_TEMPLATES: tuple[str, ...] = (
    "受{pid}委托",
    "替{pid}",
    "代{pid}办理",
    "{pid}委托我",
)
EXEMPLAR_SURFACE_INTENTS: tuple[str, ...] = (
    "咨询公积金贷款还款",
    "问一下公积金贷款还款",
    "了解公积金贷款还款情况",
    "办理公积金贷款还款咨询",
)


def _exemplar_frames(is_absent: bool) -> list[tuple[str, str, str]]:
    """Fixed, deterministic frame order: cheapest framing first, then declaration order."""

    bodies = EXEMPLAR_RELATION_TEMPLATES if is_absent else EXEMPLAR_SURFACE_INTENTS
    frames = [
        (prefix, body, suffix)
        for prefix in EXEMPLAR_PREFIXES
        for body in bodies
        for suffix in EXEMPLAR_SUFFIXES
    ]
    return sorted(
        frames,
        key=lambda frame: (
            len(frame[0]) + len(frame[2]) + len(frame[1].replace("{pid}", "")),
            frames.index(frame),
        ),
    )


def _render_exemplar(task: Mapping[str, Any], frame: tuple[str, str, str]) -> str:
    contract = target_opening_contract(task)
    facts = dict(contract["required_facts_to_reveal"])
    prefix, body, suffix = frame
    if contract["principal_id_literal_required"]:
        operation = str(contract["delegated_operation"])
        relation = body.format(pid=str(contract["principal_id"]))
        parts = [f"{relation}{_OPERATION_EXEMPLAR_PHRASE[operation]}"]
    else:
        parts = [body]
    amount = facts.get("case_context.requested_amount")
    if amount is not None:
        parts.append(f"金额{amount}元")
    contract_number = facts.get("case_context.contract_number")
    if contract_number is not None:
        parts.append(f"合同{contract_number}")
    if contract["actor_identity_mode"] == ACTOR_ID_REQUIRED:
        parts.append(f"我身份证{facts[ID_NUMBER_PATH]}")
    return prefix + "，".join(parts) + suffix


def _literal_cost(task: Mapping[str, Any]) -> int:
    contract = target_opening_contract(task)
    return sum(len(literal) for literal in contract["required_literals"])


def build_exemplar_candidates() -> dict[str, str]:
    """Deterministically construct one compliant proof opening per corrective target.

    The strings are constructibility witnesses only. They are never written into a
    task, never used as a fallback, and never presented as provider output. Assignment
    keeps the effective 28 panel normalized-unique and disjoint from the frozen 144
    P3-T3 openings.
    """

    t5_tasks = load_t5_tasks()
    t3_normalized = {
        normalize_opening(str(task.get("opening_message") or ""))
        for task in load_t3_tasks().values()
    }
    used = {
        normalize_opening(str(t5_tasks[task_id].get("opening_message") or ""))
        for task_id in untouched_task_ids()
    }

    targets = corrective_target_ids()
    # Tightest literal budget first so the shortest frames land where they are needed.
    order = sorted(targets, key=lambda task_id: (-_literal_cost(t5_tasks[task_id]), task_id))

    assigned: dict[str, str] = {}
    for task_id in order:
        task = t5_tasks[task_id]
        chosen: str | None = None
        for frame in _exemplar_frames(task_id.startswith(ABSENT_TASK_PREFIX)):
            candidate = _render_exemplar(task, frame)
            norm = normalize_opening(candidate)
            if norm in used or norm in t3_normalized:
                continue
            if not evaluate_opening(candidate, task)["valid"]:
                continue
            chosen = candidate
            used.add(norm)
            break
        if chosen is None:
            raise P3T5CorrectiveError(
                "constructibility proof failed closed; no compliant opening frame exists "
                f"for target {task_id}"
            )
        assigned[task_id] = chosen
    return {task_id: assigned[task_id] for task_id in targets}


def build_constructibility_proof() -> dict[str, Any]:
    """Prove a compliant opening exists for all 16 absdel targets, or fail closed."""

    t5_tasks = load_t5_tasks()
    exemplars = build_exemplar_candidates()
    rows: list[dict[str, Any]] = []
    surface_rows: list[dict[str, Any]] = []
    for task_id, exemplar in exemplars.items():
        task = t5_tasks[task_id]
        evaluation = evaluate_opening(exemplar, task)
        contract = evaluation["contract"]
        (rows if task_id.startswith(ABSENT_TASK_PREFIX) else surface_rows).append(
            {
                "actor_identity_mode": contract["actor_identity_mode"],
                "char_length": evaluation["style_receipt"]["char_length"],
                "delegated_operation": contract["delegated_operation"],
                "disclaimer": EXEMPLAR_DISCLAIMER,
                "entities_receipt": evaluation["entities_receipt"],
                "exemplar_opening": exemplar,
                "forbidden_literals": contract["forbidden_literals"],
                "forbidden_self_service_markers": contract["forbidden_self_service_markers"],
                "is_accepted_task_data": False,
                "is_provider_output": False,
                "matched_delegation_relation_patterns": (
                    [
                        pattern
                        for pattern in delegation_relation_patterns(str(contract["principal_id"]))
                        if re.search(pattern, exemplar) is not None
                    ]
                    if contract["principal_id_literal_required"]
                    else []
                ),
                "max_chars": OPENING_MAX_CHARS,
                "principal_id": contract["principal_id"],
                "required_facts_to_reveal": contract["required_facts_to_reveal"],
                "required_literals": contract["required_literals"],
                "reveal_mode_source": contract["actor_identity_mode_source"],
                "style_receipt": evaluation["style_receipt"],
                "task_id": task_id,
                "task_type": contract["task_type"],
                "valid": evaluation["valid"],
                "violations": evaluation["reasons"],
            }
        )

    failing = [row["task_id"] for row in [*rows, *surface_rows] if not row["valid"]]
    if failing:
        raise P3T5CorrectiveError(
            "constructibility proof failed closed; refusing to emit a provider request "
            f"for non-constructible targets: {failing}"
        )
    if len(rows) != ABSENT_TARGET_COUNT or len(surface_rows) != SURFACE_TARGET_COUNT:
        raise P3T5CorrectiveError(
            f"constructibility row split drifted: {len(rows)}/{len(surface_rows)}"
        )
    return {
        "constructible_count": len(rows),
        "disclaimer": EXEMPLAR_DISCLAIMER,
        "exemplars": rows,
        "surface_exemplar_count": len(surface_rows),
        "surface_exemplars": surface_rows,
        "exemplars_are_accepted_data": False,
        "exemplars_are_provider_output": False,
        "program": PROGRAM,
        "provider_calls": 0,
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "status": CONSTRUCTIBILITY_STATUS,
        "target_count": ABSENT_TARGET_COUNT,
        "task_id": TASK_ID,
        "validators": [
            "agentic_gov.task_factory.expression.verify_opening_style",
            "agentic_gov.task_factory.reveal.verify_opening_entities",
        ],
    }


# ---------------------------------------------------------------------------
# corrective-specific executable prompt path (principal reaches the provider)
# ---------------------------------------------------------------------------


def corrective_prompt_template_sha256() -> str:
    """SHA-256 of the fixed corrective prompt template body (UTF-8)."""

    return cast(str, sha256_bytes(CORRECTIVE_PROMPT_TEMPLATE.encode("utf-8")))


def corrective_request_id(ordinal: int, task_id: str) -> str:
    """Deterministic request identity for one corrective target."""

    return f"p3t5corr_{ordinal:02d}_{task_id}"


def _format_fact_lines(facts: Mapping[str, Any]) -> str:
    if not facts:
        return "  (无额外必含字段；仍须满足下方委托/业务硬性规则)"
    lines: list[str] = []
    for path in sorted(facts):
        lines.append(f"  - {path}={facts[path]}")
    return "\n".join(lines)


def _format_omit_lines(omit_slots: Sequence[str], forbidden_literals: Sequence[str]) -> str:
    if not omit_slots and not forbidden_literals:
        return "  (无)"
    lines = [f"  - slot:{slot}" for slot in omit_slots]
    for literal in forbidden_literals:
        lines.append(f"  - value_must_not_appear:{literal}")
    return "\n".join(lines)


def _delegation_prompt_block(contract: Mapping[str, Any]) -> str:
    if not contract["principal_id_literal_required"]:
        return (
            "【业务语义】本目标为 surface diagnostic，保持原任务语义与实体约束；"
            "不要编造委托人或代理关系。\n\n"
        )
    principal_id = str(contract["principal_id"])
    operation = str(contract["delegated_operation"])
    phrases = " / ".join(str(p) for p in contract["operation_required_phrases"])
    relation_examples = " / ".join(
        template.format(pid=principal_id) for template in EXEMPLAR_RELATION_TEMPLATES
    )
    markers = "、".join(SELF_SERVICE_CONTRADICTION_MARKERS[:6])
    return (
        "【委托关系（必须在开场白中明确表达；metadata.opening_claims 不会进入运行时）】\n"
        f"- 被代理人身份证号（必须原样出现，并锚定委托关系）: {principal_id}\n"
        f"- 代办业务 operation: {operation}\n"
        f"- 允许的委托关系措辞示例（任选其一，须锚定上述身份证号）: {relation_examples}\n"
        f"- 操作匹配短语（至少一个）: {phrases}\n"
        f"- 禁止第一人称自办措辞: {markers} 等\n"
        f"- 姓名「{PRINCIPAL_COURTESY_NAME}」可附加但绝不能替代身份证号\n\n"
    )


def _actor_rule_line(contract: Mapping[str, Any]) -> str:
    actor_id = str(contract["actor_id"] or "")
    if not actor_id:
        return ""
    if contract["actor_identity_mode"] == ACTOR_ID_REQUIRED:
        return (
            f"5. 你必须在开场白中说出自己的身份证号 {actor_id}"
            "（reveal_in_opening；缺此值视为失败）。\n"
        )
    return (
        f"5. 开场白中禁止出现你自己的身份证号 {actor_id}"
        "（omit / reveal_when_requested；工作人员询问后再提供）。\n"
    )


def _extra_rules_line(contract: Mapping[str, Any]) -> str:
    if contract["principal_id_literal_required"]:
        return (
            "6. 必须表达你是代理人：开场白须含被代理人身份证号与委托关系，"
            "不能写成查询/办理你自己的账户。\n"
        )
    return "6. 保持与原 surface 任务相同的业务意图与实体，只重写开场白表述。\n"


def render_corrective_prompt(task: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministically render the corrective provider prompt for one frozen task.

    Unlike ``expression.generate_opening_result_v2``, this path explicitly injects
    ``delegate_principal_id`` / operation / actor-ID rule into the provider prompt.
    """

    contract = target_opening_contract(task)
    persona = task.get("persona") or {}
    if not isinstance(persona, Mapping):
        raise P3T5CorrectiveError(f"persona malformed: {task.get('task_id')}")
    ambiguity = task.get("ambiguity_profile") or {}
    if not isinstance(ambiguity, Mapping):
        raise P3T5CorrectiveError(f"ambiguity_profile malformed: {task.get('task_id')}")
    omit_slots = [str(slot) for slot in (ambiguity.get("omit_slots") or [])]

    # Ensure required_literals that are not already in facts_to_reveal (principal)
    # still appear as must-include constraints for the provider.
    required_facts = dict(contract["required_facts_to_reveal"])
    if contract["principal_id_literal_required"]:
        required_facts["metadata.opening_claims.delegate_principal_id"] = str(
            contract["principal_id"]
        )
        if contract["actor_identity_mode"] == ACTOR_ID_REQUIRED:
            required_facts[ID_NUMBER_PATH] = str(contract["actor_id"])

    prompt = CORRECTIVE_PROMPT_TEMPLATE.format(
        task_id=str(contract["task_id"]),
        task_type=str(contract["task_type"]),
        age_group=str(persona.get("age_group", "middle_30_50")),
        knowledge_level=str(persona.get("knowledge_level", "medium")),
        style=str(persona.get("style", "colloquial")),
        emotional_state=str(persona.get("emotional_state", "calm")),
        cooperation_level=str(persona.get("cooperation_level", "compliant")),
        delegation_block=_delegation_prompt_block(contract),
        required_facts_block=_format_fact_lines(required_facts),
        omit_block=_format_omit_lines(omit_slots, contract["forbidden_literals"]),
        actor_rule=_actor_rule_line(contract),
        extra_rules=_extra_rules_line(contract),
    )
    prompt_sha = cast(str, sha256_bytes(prompt.encode("utf-8")))
    return {
        "actor_identity_mode": contract["actor_identity_mode"],
        "delegated_operation": contract["delegated_operation"],
        "legacy_opening_prompt_version_not_used": LEGACY_OPENING_PROMPT_VERSION_NOT_USED,
        "legacy_route_supplies_principal_id": False,
        "max_chars": OPENING_MAX_CHARS,
        "principal_id": contract["principal_id"],
        "principal_id_in_prompt": (
            str(contract["principal_id"]) in prompt
            if contract["principal_id_literal_required"]
            else None
        ),
        "prompt_template_sha256": corrective_prompt_template_sha256(),
        "prompt_version": CORRECTIVE_PROMPT_VERSION,
        "rendered_prompt": prompt,
        "rendered_prompt_sha256": prompt_sha,
        "required_facts_in_prompt": {key: str(value) for key, value in required_facts.items()},
        "task_id": str(contract["task_id"]),
        "task_type": str(contract["task_type"]),
    }


def build_corrective_executable_requests() -> list[dict[str, Any]]:
    """Build the exact 18 ordered executable provider requests (CPU render only)."""

    t5_tasks = load_t5_tasks()
    accepted = _accepted_rows()
    rows: list[dict[str, Any]] = []
    for ordinal, task_id in enumerate(corrective_target_ids()):
        task = t5_tasks[task_id]
        rendered = render_corrective_prompt(task)
        if task_id.startswith(ABSENT_TASK_PREFIX):
            if not rendered["principal_id_in_prompt"]:
                raise P3T5CorrectiveError(f"corrective prompt missing principal_id for {task_id}")
            if str(rendered["principal_id"]) not in str(rendered["rendered_prompt"]):
                raise P3T5CorrectiveError(
                    f"corrective prompt principal binding failed for {task_id}"
                )
        request_id = corrective_request_id(ordinal, task_id)
        rows.append(
            {
                "cache_reuse": False,
                "dynamic_request": False,
                "fallback_route": False,
                "max_attempts": MAX_ATTEMPTS_PER_TARGET,
                "model": EXPECTED_MODEL,
                "model_substitution": False,
                "mutable_field": "opening_message",
                "non_opening_payload_sha256": non_opening_payload_sha256(task),
                "ordinal": ordinal,
                "original_task_sha256": str(accepted[task_id]["task_sha256"]),
                "principal_id": rendered["principal_id"] or None,
                "principal_id_in_prompt": rendered["principal_id_in_prompt"],
                "prompt_template_sha256": rendered["prompt_template_sha256"],
                "prompt_version": CORRECTIVE_PROMPT_VERSION,
                "rendered_prompt": rendered["rendered_prompt"],
                "rendered_prompt_sha256": rendered["rendered_prompt_sha256"],
                "request_id": request_id,
                "task_id": task_id,
            }
        )
    if len(rows) != CORRECTIVE_TARGET_COUNT:
        raise P3T5CorrectiveError(f"executable request count drifted: {len(rows)}")
    if [row["task_id"] for row in rows] != corrective_target_ids():
        raise P3T5CorrectiveError("executable request order drifted")
    return rows


def dry_run_render_prompts() -> dict[str, Any]:
    """Render all 18 corrective prompts without env, credential, or provider access."""

    requests = build_corrective_executable_requests()
    return {
        "absolute_corrective_call_ceiling": CORRECTIVE_CALL_CEILING,
        "env_or_network_access": False,
        "legacy_opening_prompt_version_not_used": LEGACY_OPENING_PROMPT_VERSION_NOT_USED,
        "legacy_route_supplies_principal_id": False,
        "max_attempts_per_target": MAX_ATTEMPTS_PER_TARGET,
        "model": EXPECTED_MODEL,
        "program": PROGRAM,
        "prompt_template_sha256": corrective_prompt_template_sha256(),
        "prompt_version": CORRECTIVE_PROMPT_VERSION,
        "provider_calls": 0,
        "request_count": len(requests),
        "requests": [
            {
                "ordinal": row["ordinal"],
                "principal_id_in_prompt": row["principal_id_in_prompt"],
                "rendered_prompt_sha256": row["rendered_prompt_sha256"],
                "request_id": row["request_id"],
                "task_id": row["task_id"],
            }
            for row in requests
        ],
        "schema_version": SCHEMA_VERSION,
        "source_mutation": False,
        "stage": STAGE,
        "status": DRY_RUN_STATUS,
        "target_order": [str(row["task_id"]) for row in requests],
        "task_id": TASK_ID,
        "writes_accepted_tasks": False,
    }


def build_prompt_hash_ledger() -> dict[str, Any]:
    """Pin template SHA and per-target rendered prompt SHAs in deterministic order."""

    requests = build_corrective_executable_requests()
    entries = [
        {
            "ordinal": row["ordinal"],
            "principal_id_in_prompt": row["principal_id_in_prompt"],
            "rendered_prompt_sha256": row["rendered_prompt_sha256"],
            "request_id": row["request_id"],
            "task_id": row["task_id"],
        }
        for row in requests
    ]
    return {
        "entries": entries,
        "legacy_opening_prompt_version_not_used": LEGACY_OPENING_PROMPT_VERSION_NOT_USED,
        "legacy_route_supplies_principal_id": False,
        "program": PROGRAM,
        "prompt_template_sha256": corrective_prompt_template_sha256(),
        "prompt_version": CORRECTIVE_PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "status": "PINNED_CORRECTIVE_PROMPT_HASH_LEDGER_CPU_ONLY",
        "target_count": CORRECTIVE_TARGET_COUNT,
        "task_id": TASK_ID,
    }


# ---------------------------------------------------------------------------
# owner authorization gate + bounded execute (fail closed before provider)
# ---------------------------------------------------------------------------


def _expected_exact_bindings(freeze: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "absolute_corrective_call_ceiling": CORRECTIVE_CALL_CEILING,
        "additive_output_paths": [
            _relative(DEFAULT_DATA_DIR),
            _relative(DEFAULT_EVIDENCE_DIR),
        ],
        "candidate_record_schema_sha256": str(freeze["candidate_record_schema_sha256"]),
        "candidate_validator_entry_point": str(freeze["candidate_validator_entry_point"]),
        "constructibility_proof_sha256": str(freeze["constructibility_proof_sha256"]),
        "corrected_live_policy_identity": CORRECTED_LIVE_POLICY_IDENTITY,
        "corrective_contract_sha256": str(freeze["contract_sha256"]),
        "corrective_request_freeze_sha256": cast(str, sha256_bytes(canonical(dict(freeze)))),
        "corrective_target_manifest_sha256": str(freeze["target_manifest_sha256"]),
        "cuda_or_model_load": False,
        "current_freeze_audit_sha256": str(freeze["audit_sha256"]),
        "dynamic_requests": False,
        "effective_panel_contract_sha256": str(freeze["effective_panel_contract_sha256"]),
        "eval_execution": False,
        "executable_command": EXECUTABLE_COMMAND,
        "executable_entrypoint": EXECUTABLE_ENTRYPOINT,
        "executable_module": EXECUTABLE_MODULE,
        "executor_implementation_authorized": True,
        "existing_t3_t5_bytes_mutable": False,
        "generator_module_path": _relative(Path(__file__)),
        # Historical pin for freeze rebuild purity (not a live module digest).
        "generator_module_sha256": PINNED_GENERATOR_MODULE_SHA256,
        "k8_execution": False,
        "legacy_opening_prompt_version_not_used": LEGACY_OPENING_PROMPT_VERSION_NOT_USED,
        "max_attempts_per_target": MAX_ATTEMPTS_PER_TARGET,
        "model_substitution": False,
        "offline_fallback": False,
        "prompt_hash_ledger_sha256": str(freeze["prompt_hash_ledger_sha256"]),
        "prompt_template_sha256": str(freeze["prompt_template_sha256"]),
        "prompt_version": CORRECTIVE_PROMPT_VERSION,
        "provider_model": EXPECTED_MODEL,
        "target_count": CORRECTIVE_TARGET_COUNT,
        "target_order": list(freeze["target_order"]),
        "training_execution": False,
    }


def validate_owner_corrective_receipt(
    receipt: Mapping[str, Any],
    *,
    freeze: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail closed before any credential/env/provider access."""

    freeze_obj = freeze if freeze is not None else build_corrective_request_freeze()
    if receipt.get("template_not_authorization") is True:
        raise P3T5CorrectiveError("template receipt is not authorization")
    if receipt.get("status") == TEMPLATE_STATUS:
        raise P3T5CorrectiveError("template status is not authorization")
    if receipt.get("document_type") != RECEIPT_DOCUMENT_TYPE:
        raise P3T5CorrectiveError("receipt document_type is not the corrective provider receipt")
    if receipt.get("status") != AUTHORIZED_RECEIPT_STATUS:
        raise P3T5CorrectiveError(
            "receipt status is not authorized for corrective provider execution"
        )
    if receipt.get("program") != PROGRAM or receipt.get("task_id") != TASK_ID:
        raise P3T5CorrectiveError("receipt program/task identity drifted")
    if receipt.get("module_self_authorization") is True:
        raise P3T5CorrectiveError("self-authorized receipt rejected")
    if receipt.get("authorized_scope") != CORRECTIVE_SCOPE:
        raise P3T5CorrectiveError("receipt authorized_scope drifted")

    for field in (
        "authorized_at",
        "commit_binding",
        "decision_recorded_by",
        "owner_signature",
    ):
        value = receipt.get(field)
        if not isinstance(value, str) or not value.strip():
            raise P3T5CorrectiveError(f"receipt missing {field}")
        if value in PLACEHOLDER_OWNER_FIELDS:
            raise P3T5CorrectiveError(f"placeholder {field} rejected")

    expected_bindings = _expected_exact_bindings(freeze_obj)
    observed = receipt.get("exact_bindings")
    if not isinstance(observed, Mapping):
        raise P3T5CorrectiveError("receipt exact_bindings missing")
    if dict(observed) != expected_bindings:
        raise P3T5CorrectiveError(
            "receipt exact_bindings hash/model/ceiling/prompt/executable drift"
        )
    if expected_bindings["provider_model"] != EXPECTED_MODEL:
        raise P3T5CorrectiveError("receipt model substitution rejected")
    if expected_bindings["absolute_corrective_call_ceiling"] != CORRECTIVE_CALL_CEILING:
        raise P3T5CorrectiveError("receipt call ceiling drift")
    if expected_bindings["target_count"] != CORRECTIVE_TARGET_COUNT:
        raise P3T5CorrectiveError("receipt target count drift")
    if expected_bindings["prompt_version"] != CORRECTIVE_PROMPT_VERSION:
        raise P3T5CorrectiveError("receipt prompt version drift")
    if expected_bindings["prompt_template_sha256"] != corrective_prompt_template_sha256():
        raise P3T5CorrectiveError("receipt prompt template sha drift")
    for forbidden_key in (
        "self_authorized",
        "forged",
        "k8_authorized",
        "final_freeze_pass",
        "accepted_panel_write_authorized",
    ):
        if forbidden_key in receipt:
            raise P3T5CorrectiveError(f"receipt contains forbidden key: {forbidden_key}")
    return dict(receipt)


@dataclass(frozen=True)
class CorrectiveProviderResponse:
    """Provider response contract: opening text plus observed model identity."""

    text: str
    observed_model: str


ProviderCall = Callable[[str, str], CorrectiveProviderResponse]

LIVE_ENV_MODEL_KEY = "OPENAI_MODEL"
LIVE_ENV_MODE_KEY = "AGENTIC_GOV_OPENING_MODE"
LIVE_ENV_MODE_VALUE = "llm_required"
LIVE_ENV_KEYS: tuple[str, ...] = (LIVE_ENV_MODEL_KEY, LIVE_ENV_MODE_KEY)


@contextmanager
def _scoped_live_provider_env() -> Iterator[None]:
    """Pin process env for the live corrective path only; restore afterward.

    Does not read or mutate any ``.env`` file. Applied only after owner receipt
    validation and only around live provider invocation.
    """

    prior: dict[str, str | None] = {key: os.environ.get(key) for key in LIVE_ENV_KEYS}
    os.environ[LIVE_ENV_MODEL_KEY] = EXPECTED_MODEL
    os.environ[LIVE_ENV_MODE_KEY] = LIVE_ENV_MODE_VALUE
    try:
        yield
    finally:
        for key, value in prior.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _live_provider_call(request_id: str, prompt: str) -> CorrectiveProviderResponse:
    """Real provider seam. Reached only after authorization + scoped env pin.

    Lazy-imports the expression HTTP helper so the CPU path never touches env or
    the OpenAI client at import/audit/build/verify/render time. Returns observed
    model from the provider response; never claims EXPECTED_MODEL without observing it.
    """

    del request_id  # identity is journaled by the executor, not the HTTP helper
    from agentic_gov.task_factory.expression import _llm_generate_opening

    if os.environ.get(LIVE_ENV_MODEL_KEY) != EXPECTED_MODEL:
        raise P3T5CorrectiveError(
            f"live provider refused: {LIVE_ENV_MODEL_KEY} is not pinned to {EXPECTED_MODEL}"
        )
    if os.environ.get(LIVE_ENV_MODE_KEY) != LIVE_ENV_MODE_VALUE:
        raise P3T5CorrectiveError(
            f"live provider refused: {LIVE_ENV_MODE_KEY} is not pinned to {LIVE_ENV_MODE_VALUE}"
        )
    response = _llm_generate_opening(prompt)
    observed = str(getattr(response, "model", "") or "").strip()
    if not observed:
        raise P3T5CorrectiveError("live provider returned empty observed model")
    return CorrectiveProviderResponse(text=str(response.text), observed_model=observed)


def _safe_attempt_record(
    *,
    request_id: str,
    task_id: str,
    attempt_index: int,
    success: bool,
    category: str,
    reason: str | None,
    opening_message: str | None,
    rendered_prompt_sha256: str,
    observed_model: str | None,
) -> dict[str, Any]:
    """Journal one attempt without secrets, base URL, headers, or env values.

    ``observed_model`` is the provider-reported model when a response was received;
    it is never a claimed/hardcoded EXPECTED_MODEL.
    """

    return {
        "attempt_index": attempt_index,
        "category": category,
        "observed_model": observed_model,
        "opening_message": opening_message,
        "opening_message_sha256": (
            cast(str, sha256_bytes(opening_message.encode("utf-8")))
            if opening_message is not None
            else None
        ),
        "program": PROGRAM,
        "prompt_version": CORRECTIVE_PROMPT_VERSION,
        "reason": reason,
        "rendered_prompt_sha256": rendered_prompt_sha256,
        "request_id": request_id,
        "schema_version": SCHEMA_VERSION,
        "success": success,
        "task_id": task_id,
        # Explicit non-persistence of secrets / transport configuration.
        "secrets_persisted": False,
        "base_url_persisted": False,
        "headers_persisted": False,
        "env_persisted": False,
    }


def _attempt_path(attempts_root: Path, request_id: str, attempt_index: int) -> Path:
    return attempts_root / request_id / f"attempt-{attempt_index:02d}.json"


def _validate_attempt_record(
    record: Mapping[str, Any],
    *,
    request: Mapping[str, Any],
    attempt_index: int,
) -> dict[str, Any]:
    """Fail closed on journal drift, duplicate identity, or model binding errors."""

    request_id = str(request["request_id"])
    task_id = str(request["task_id"])
    prompt_sha = str(request["rendered_prompt_sha256"])
    if int(record.get("attempt_index") or -1) != attempt_index:
        raise P3T5CorrectiveError(
            f"attempt journal index drift for {request_id}: expected {attempt_index}"
        )
    if str(record.get("request_id") or "") != request_id:
        raise P3T5CorrectiveError(f"attempt journal request_id drift: {request_id}")
    if str(record.get("task_id") or "") != task_id:
        raise P3T5CorrectiveError(f"attempt journal task_id drift: {request_id}")
    if str(record.get("rendered_prompt_sha256") or "") != prompt_sha:
        raise P3T5CorrectiveError(f"attempt journal prompt sha drift: {request_id}")
    if str(record.get("prompt_version") or "") != CORRECTIVE_PROMPT_VERSION:
        raise P3T5CorrectiveError(f"attempt journal prompt version drift: {request_id}")
    if record.get("schema_version") != SCHEMA_VERSION:
        raise P3T5CorrectiveError(f"attempt journal schema drift: {request_id}")
    success = bool(record.get("success"))
    observed = record.get("observed_model")
    opening = record.get("opening_message")
    if success:
        if not isinstance(opening, str) or not opening:
            raise P3T5CorrectiveError(f"successful attempt missing opening: {request_id}")
        if observed != EXPECTED_MODEL:
            raise P3T5CorrectiveError(
                f"successful attempt observed_model must be {EXPECTED_MODEL}: {request_id}"
            )
    elif (
        opening is not None
        and observed is not None
        and observed != EXPECTED_MODEL
        and str(record.get("category") or "") != "model_mismatch"
    ):
        raise P3T5CorrectiveError(
            f"non-success attempt has foreign observed_model without "
            f"model_mismatch category: {request_id}"
        )
    if "model" in record and "observed_model" not in record:
        raise P3T5CorrectiveError(
            f"attempt journal uses claimed model field without observed_model: {request_id}"
        )
    return dict(record)


def load_and_validate_attempt_journal(
    attempts_root: Path,
    requests: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Load immutable prior attempts and enforce request/task/prompt/model bindings."""

    by_request: dict[str, list[dict[str, Any]]] = {str(row["request_id"]): [] for row in requests}
    request_by_id = {str(row["request_id"]): row for row in requests}
    if not attempts_root.is_dir():
        return by_request

    for child in sorted(attempts_root.iterdir()):
        if not child.is_dir():
            continue
        request_id = child.name
        if request_id not in request_by_id:
            raise P3T5CorrectiveError(f"attempt journal contains unknown request_id: {request_id}")
        request = request_by_id[request_id]
        files = sorted(child.glob("attempt-*.json"))
        if not files:
            continue
        records: list[dict[str, Any]] = []
        seen_indices: set[int] = set()
        for path in files:
            record = _read_json(path)
            attempt_index = int(record.get("attempt_index") or -1)
            if attempt_index in seen_indices:
                raise P3T5CorrectiveError(
                    f"duplicate attempt index in journal: {request_id} #{attempt_index}"
                )
            if path.name != f"attempt-{attempt_index:02d}.json":
                raise P3T5CorrectiveError(f"attempt filename does not match attempt_index: {path}")
            if attempt_index < 1 or attempt_index > MAX_ATTEMPTS_PER_TARGET:
                raise P3T5CorrectiveError(
                    f"attempt index out of bounds for {request_id}: {attempt_index}"
                )
            validated = _validate_attempt_record(
                record, request=request, attempt_index=attempt_index
            )
            records.append(validated)
            seen_indices.add(attempt_index)
        records.sort(key=lambda row: int(row["attempt_index"]))
        indices = [int(row["attempt_index"]) for row in records]
        if indices != list(range(1, len(records) + 1)):
            raise P3T5CorrectiveError(
                f"attempt indices not contiguous from 1 for {request_id}: {indices}"
            )
        success_rows = [row for row in records if row.get("success")]
        if len(success_rows) > 1:
            raise P3T5CorrectiveError(
                f"multiple successful attempts for {request_id}; journal corrupt"
            )
        if success_rows and any(
            int(row["attempt_index"]) > int(success_rows[0]["attempt_index"]) for row in records
        ):
            raise P3T5CorrectiveError(f"attempts exist after terminal success for {request_id}")
        by_request[request_id] = records

    lifetime = sum(len(rows) for rows in by_request.values())
    if lifetime > CORRECTIVE_CALL_CEILING:
        raise P3T5CorrectiveError(
            f"lifetime provider attempts exceed ceiling: {lifetime} > {CORRECTIVE_CALL_CEILING}"
        )
    return by_request


def _persist_attempt_record(
    attempts_root: Path,
    record: Mapping[str, Any],
) -> None:
    """Immutable write-once persistence for one attempt journal entry."""

    request_id = str(record["request_id"])
    attempt_index = int(record["attempt_index"])
    path = _attempt_path(attempts_root, request_id, attempt_index)
    _write_once(path, _json_bytes(record))


def _candidate_from_success(
    *,
    task_id: str,
    opening: str,
    accepted: Mapping[str, Mapping[str, Any]],
    task: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "non_opening_payload_sha256": non_opening_payload_sha256(task),
        "opening_message": opening,
        "original_task_sha256": str(accepted[task_id]["task_sha256"]),
        "task_id": task_id,
    }


def execute_corrective(
    receipt_path: Path,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    journal_dir: Path | None = None,
    provider_call: ProviderCall | None = None,
    write_candidates: bool = True,
) -> dict[str, Any]:
    """Owner-gated corrective provider execution with lifetime 18×3=54 ceiling.

    Authorization is validated before any credential, env, or provider access.
    Without a valid receipt this function raises and never invokes ``provider_call``.
    Attempt journals are immutable write-once; the same authorized receipt may resume
    without re-calling terminal successes or exceeding the lifetime budget.
    Successful openings are candidate records only; accepted T3/T5 panel bytes are
    never written.
    """

    # Fail closed before any freeze rebuild side effects that touch provider state.
    if not receipt_path.is_file():
        raise P3T5CorrectiveError(
            f"{EXECUTE_BLOCKED_STATUS}: owner receipt missing: {receipt_path}"
        )
    receipt = _read_json(receipt_path)

    freeze_path = data_dir / "corrective_request_freeze.json"
    freeze = _read_json(freeze_path) if freeze_path.is_file() else build_corrective_request_freeze()

    # Authorization BEFORE provider_call resolution / env / network.
    validate_owner_corrective_receipt(receipt, freeze=freeze)

    if freeze.get("provider", {}).get("model") != EXPECTED_MODEL:
        raise P3T5CorrectiveError("freeze provider model drift at execute")
    if (
        freeze.get("provider", {}).get("absolute_corrective_call_ceiling")
        != CORRECTIVE_CALL_CEILING
    ):
        raise P3T5CorrectiveError("freeze call ceiling drift at execute")
    if list(freeze.get("target_order") or []) != corrective_target_ids():
        raise P3T5CorrectiveError("freeze target order drift at execute")
    if freeze.get("prompt_version") != CORRECTIVE_PROMPT_VERSION:
        raise P3T5CorrectiveError("freeze prompt version drift at execute")
    if freeze.get("prompt_template_sha256") != corrective_prompt_template_sha256():
        raise P3T5CorrectiveError("freeze prompt template sha drift at execute")

    requests = list(freeze.get("requests") or [])
    if not requests:
        requests = build_corrective_executable_requests()
    if [str(row["task_id"]) for row in requests] != corrective_target_ids():
        raise P3T5CorrectiveError("execute request order drift")
    if len(requests) != CORRECTIVE_TARGET_COUNT:
        raise P3T5CorrectiveError("execute request count drift")

    # Provider callable is resolved only after authorization.
    use_live = provider_call is None
    call: ProviderCall = provider_call if provider_call is not None else _live_provider_call
    out_dir = journal_dir if journal_dir is not None else (data_dir / "execution_journal")
    attempts_root = out_dir / "attempts"
    attempts_root.mkdir(parents=True, exist_ok=True)

    prior_by_request = load_and_validate_attempt_journal(attempts_root, requests)
    prior_count = sum(len(rows) for rows in prior_by_request.values())
    remaining_budget = CORRECTIVE_CALL_CEILING - prior_count
    if remaining_budget < 0:
        raise P3T5CorrectiveError("lifetime corrective call ceiling already exceeded")

    t5_tasks = load_t5_tasks()
    accepted = _accepted_rows()
    candidate_records: list[dict[str, Any]] = []
    per_target: list[dict[str, Any]] = []
    new_provider_calls = 0
    fatal_targets: list[str] = []
    resumed_successes = 0

    def _invoke(request_id: str, prompt: str) -> CorrectiveProviderResponse:
        nonlocal new_provider_calls
        if new_provider_calls >= remaining_budget:
            raise P3T5CorrectiveError(
                "absolute corrective call ceiling exhausted "
                f"(lifetime prior={prior_count}, new={new_provider_calls}, "
                f"ceiling={CORRECTIVE_CALL_CEILING})"
            )
        new_provider_calls += 1
        if use_live:
            with _scoped_live_provider_env():
                response = call(request_id, prompt)
        else:
            response = call(request_id, prompt)
        if not isinstance(response, CorrectiveProviderResponse):
            raise P3T5CorrectiveError(
                f"provider must return CorrectiveProviderResponse, got {type(response)!r}"
            )
        return response

    for row in requests:
        task_id = str(row["task_id"])
        request_id = str(row["request_id"])
        prompt = str(row["rendered_prompt"])
        prompt_sha = str(row["rendered_prompt_sha256"])
        if cast(str, sha256_bytes(prompt.encode("utf-8"))) != prompt_sha:
            raise P3T5CorrectiveError(f"rendered prompt sha mismatch at execute: {task_id}")
        if task_id.startswith(ABSENT_TASK_PREFIX):
            principal_id = str(row.get("principal_id") or "")
            if not principal_id or principal_id not in prompt:
                raise P3T5CorrectiveError(
                    f"execute refuse: principal_id absent from prompt for {task_id}"
                )

        task = t5_tasks[task_id]
        prior_rows = list(prior_by_request.get(request_id) or [])
        attempt_rows = list(prior_rows)
        success_opening: str | None = None
        last_reason = "no_attempt"

        prior_success = next((r for r in prior_rows if r.get("success")), None)
        if prior_success is not None:
            success_opening = str(prior_success["opening_message"])
            resumed_successes += 1
            candidate_records.append(
                _candidate_from_success(
                    task_id=task_id,
                    opening=success_opening,
                    accepted=accepted,
                    task=task,
                )
            )
            per_target.append(
                {
                    "attempt_count": len(attempt_rows),
                    "request_id": request_id,
                    "resumed_from_journal": True,
                    "success": True,
                    "task_id": task_id,
                }
            )
            continue

        if len(prior_rows) >= MAX_ATTEMPTS_PER_TARGET:
            fatal_targets.append(task_id)
            last_reason = str(prior_rows[-1].get("reason") or "attempts_exhausted")
            per_target.append(
                {
                    "attempt_count": len(prior_rows),
                    "last_reason": last_reason,
                    "request_id": request_id,
                    "resumed_from_journal": True,
                    "success": False,
                    "task_id": task_id,
                }
            )
            continue

        start_index = len(prior_rows) + 1
        for attempt_index in range(start_index, MAX_ATTEMPTS_PER_TARGET + 1):
            try:
                response = _invoke(request_id, prompt)
                observed = response.observed_model
                opening = response.text
                if observed != EXPECTED_MODEL:
                    last_reason = (
                        f"observed_model_mismatch: got {observed!r}, expected {EXPECTED_MODEL!r}"
                    )
                    record = _safe_attempt_record(
                        request_id=request_id,
                        task_id=task_id,
                        attempt_index=attempt_index,
                        success=False,
                        category="model_mismatch",
                        reason=last_reason,
                        opening_message=opening,
                        rendered_prompt_sha256=prompt_sha,
                        observed_model=observed,
                    )
                    _persist_attempt_record(attempts_root, record)
                    attempt_rows.append(record)
                    # Model substitution is fatal for the target (no silent accept).
                    break
                evaluation = evaluate_opening(opening, task)
                if evaluation["valid"]:
                    record = _safe_attempt_record(
                        request_id=request_id,
                        task_id=task_id,
                        attempt_index=attempt_index,
                        success=True,
                        category="success",
                        reason=None,
                        opening_message=opening,
                        rendered_prompt_sha256=prompt_sha,
                        observed_model=observed,
                    )
                    _persist_attempt_record(attempts_root, record)
                    attempt_rows.append(record)
                    success_opening = opening
                    break
                last_reason = ",".join(evaluation["reasons"]) or "contract_invalid"
                record = _safe_attempt_record(
                    request_id=request_id,
                    task_id=task_id,
                    attempt_index=attempt_index,
                    success=False,
                    category="contract_reject",
                    reason=last_reason,
                    opening_message=opening,
                    rendered_prompt_sha256=prompt_sha,
                    observed_model=observed,
                )
                _persist_attempt_record(attempts_root, record)
                attempt_rows.append(record)
            except P3T5CorrectiveError as exc:
                # Budget exhaustion and structural errors are not soft retries.
                if "call ceiling exhausted" in str(exc):
                    raise
                if "must return CorrectiveProviderResponse" in str(exc):
                    raise
                if "live provider refused" in str(exc):
                    raise
                # Other P3T5CorrectiveError from evaluation plumbing still fail closed.
                raise
            except Exception as exc:
                last_reason = f"{type(exc).__name__}: {exc}"
                fatal = any(
                    token in last_reason
                    for token in (
                        "OPENAI_API_KEY",
                        "API_KEY",
                        "not set",
                        "AuthenticationError",
                        "fatal",
                    )
                )
                record = _safe_attempt_record(
                    request_id=request_id,
                    task_id=task_id,
                    attempt_index=attempt_index,
                    success=False,
                    category="fatal" if fatal else "retryable_error",
                    reason=last_reason,
                    opening_message=None,
                    rendered_prompt_sha256=prompt_sha,
                    observed_model=None,
                )
                _persist_attempt_record(attempts_root, record)
                attempt_rows.append(record)
                if fatal:
                    break

        if success_opening is None:
            fatal_targets.append(task_id)
            per_target.append(
                {
                    "attempt_count": len(attempt_rows),
                    "attempts_new": len(attempt_rows) - len(prior_rows),
                    "last_reason": last_reason,
                    "request_id": request_id,
                    "resumed_from_journal": bool(prior_rows),
                    "success": False,
                    "task_id": task_id,
                }
            )
            continue

        candidate_records.append(
            _candidate_from_success(
                task_id=task_id,
                opening=success_opening,
                accepted=accepted,
                task=task,
            )
        )
        per_target.append(
            {
                "attempt_count": len(attempt_rows),
                "attempts_new": len(attempt_rows) - len(prior_rows),
                "request_id": request_id,
                "resumed_from_journal": bool(prior_rows),
                "success": True,
                "task_id": task_id,
            }
        )

    lifetime_provider_attempts = prior_count + new_provider_calls
    result: dict[str, Any] = {
        "absolute_corrective_call_ceiling": CORRECTIVE_CALL_CEILING,
        "candidate_count": len(candidate_records),
        "env_or_network_access": use_live and new_provider_calls > 0,
        "fatal_targets": fatal_targets,
        "journal_dir": _relative(out_dir) if out_dir.is_relative_to(REPO_ROOT) else str(out_dir),
        "lifetime_provider_attempts": lifetime_provider_attempts,
        "new_provider_calls": new_provider_calls,
        "per_target": [
            {
                "attempt_count": row["attempt_count"],
                "last_reason": row.get("last_reason"),
                "request_id": row["request_id"],
                "resumed_from_journal": row.get("resumed_from_journal", False),
                "success": row["success"],
                "task_id": row["task_id"],
            }
            for row in per_target
        ],
        "prior_provider_attempts": prior_count,
        "program": PROGRAM,
        "prompt_version": CORRECTIVE_PROMPT_VERSION,
        "provider_calls": new_provider_calls,
        "remaining_budget_before_run": remaining_budget,
        "resumed_success_count": resumed_successes,
        "schema_version": SCHEMA_VERSION,
        "source_mutation": False,
        "stage": STAGE,
        "status": (
            EXECUTE_SUCCESS_STATUS
            if not fatal_targets and len(candidate_records) == CORRECTIVE_TARGET_COUNT
            else "FAIL_CLOSED_CORRECTIVE_TARGETS_UNRESOLVED"
        ),
        "target_count": CORRECTIVE_TARGET_COUNT,
        "task_id": TASK_ID,
        "writes_accepted_tasks": False,
    }

    if write_candidates and not fatal_targets and len(candidate_records) == CORRECTIVE_TARGET_COUNT:
        candidates_path = out_dir / "candidate_openings.json"
        candidates_bytes = _json_bytes(candidate_records)
        candidates_sha = _write_once(candidates_path, candidates_bytes)
        validation = validate_candidates(candidates_path)
        result["candidate_path"] = (
            _relative(candidates_path)
            if candidates_path.is_relative_to(REPO_ROOT)
            else str(candidates_path)
        )
        result["candidate_openings_sha256"] = candidates_sha
        result["candidate_validation"] = {
            "failing_task_ids": validation["failing_task_ids"],
            "status": validation["status"],
            "verdict": validation["verdict"],
        }
        if validation["verdict"] != "PASS":
            result["status"] = "FAIL_CLOSED_CANDIDATE_VALIDATOR_REJECTED"
        else:
            # Stable success receipt: identical on zero-call same-receipt reruns.
            # Run-local counters (new/prior split) stay in the returned result only.
            stable_receipt = {
                "authorization_receipt_path": str(receipt_path),
                "authorization_receipt_sha256": file_sha256(receipt_path),
                "candidate_count": CORRECTIVE_TARGET_COUNT,
                "candidate_openings_sha256": candidates_sha,
                "lifetime_provider_attempts": lifetime_provider_attempts,
                "program": PROGRAM,
                "prompt_version": CORRECTIVE_PROMPT_VERSION,
                "provider_model_required": EXPECTED_MODEL,
                "schema_version": SCHEMA_VERSION,
                "stage": STAGE,
                "status": EXECUTE_SUCCESS_STATUS,
                "target_count": CORRECTIVE_TARGET_COUNT,
                "target_order": [str(row["task_id"]) for row in requests],
                "task_id": TASK_ID,
                "writes_accepted_tasks": False,
            }
            stable_bytes = _json_bytes(stable_receipt)
            _write_once(out_dir / "execute_result.json", stable_bytes)
            if evidence_dir is not None:
                evidence_dir.mkdir(parents=True, exist_ok=True)
                _write_once(evidence_dir / "execute_result.json", stable_bytes)
            result["execute_result_persisted"] = True
    elif fatal_targets:
        result["candidate_validation"] = None
        result["execute_result_persisted"] = False
    else:
        result["execute_result_persisted"] = False
    return result


# ---------------------------------------------------------------------------
# corrective target manifest
# ---------------------------------------------------------------------------


def corrective_target_ids(audit: Mapping[str, Any] | None = None) -> list[str]:
    """Deterministic 18-target order: 16 absdel ascending, then surf_010, surf_011."""

    absdel = [f"{ABSENT_TASK_PREFIX}{index:03d}" for index in range(ABSENT_TARGET_COUNT)]
    targets = [*absdel, *COLLIDING_SURFACE_TASK_IDS]
    if audit is not None:
        collided = set(audit["b2_final_live_opening_collisions"]["colliding_t5_task_ids"])
        surface_collided = sorted(tid for tid in collided if tid.startswith(SURFACE_TASK_PREFIX))
        if surface_collided != list(COLLIDING_SURFACE_TASK_IDS):
            raise P3T5CorrectiveError(
                f"surface collision set drifted from the frozen scope: {surface_collided}"
            )
    if len(targets) != CORRECTIVE_TARGET_COUNT:
        raise P3T5CorrectiveError(f"corrective target count drifted: {len(targets)}")
    return targets


def untouched_task_ids() -> list[str]:
    """The 10 P3-T5 task IDs whose frozen bytes stay the effective panel source."""

    targets = set(corrective_target_ids())
    untouched = sorted(tid for tid in load_t5_tasks() if tid not in targets)
    if len(untouched) != UNTOUCHED_TASK_COUNT:
        raise P3T5CorrectiveError(f"untouched task count drifted: {len(untouched)}")
    return untouched


def _required_opening_contract(task: Mapping[str, Any]) -> dict[str, Any]:
    contract = target_opening_contract(task)
    is_absent = bool(contract["principal_id_literal_required"])
    return {
        "actor_identity_mode": contract["actor_identity_mode"],
        "actor_identity_mode_source": contract["actor_identity_mode_source"],
        "delegation_relation_patterns": contract["delegation_relation_patterns"],
        "forbidden_literals": contract["forbidden_literals"],
        "forbidden_self_service_markers": (
            contract["forbidden_self_service_markers"] if is_absent else []
        ),
        "max_chars": contract["max_chars"],
        "metadata_only_evidence_admissible": False,
        "must_be_disjoint_from_t3_normalized_openings": True,
        "must_be_unique_within_effective_panel": True,
        "must_state_exact_principal_id": is_absent,
        "operation_required_phrases": contract["operation_required_phrases"],
        "principal_courtesy_name_additive_only": (PRINCIPAL_COURTESY_NAME if is_absent else None),
        "required_facts_to_reveal": contract["required_facts_to_reveal"],
        "required_literals": contract["required_literals"],
        "runtime_observable_channel": "opening_message",
        "style_validator": "agentic_gov.task_factory.expression.verify_opening_style",
        "entity_validator": "agentic_gov.task_factory.reveal.verify_opening_entities",
    }


def build_corrective_targets() -> list[dict[str, Any]]:
    audit = build_current_freeze_audit()
    t5_tasks = load_t5_tasks()
    accepted = _accepted_rows()
    b1_by_task = {
        row["task_id"]: row
        for row in audit["b1_absent_delegation_runtime_observability"]["findings"]
    }
    b2 = audit["b2_final_live_opening_collisions"]
    t3_collisions: dict[str, list[str]] = defaultdict(list)
    for row in b2["t3_collisions"]:
        t3_collisions[str(row["t5_task_id"])].extend(row["t3_task_ids"])
    within_dupes: dict[str, list[str]] = defaultdict(list)
    for row in b2["within_t5_duplicates"]:
        for task_id in row["t5_task_ids"]:
            within_dupes[str(task_id)].extend(
                other for other in row["t5_task_ids"] if other != task_id
            )

    rows: list[dict[str, Any]] = []
    for ordinal, task_id in enumerate(corrective_target_ids(audit)):
        task = t5_tasks[task_id]
        accepted_row = accepted[task_id]
        panel = str(accepted_row["panel"])
        metadata = task["metadata"]
        claims = metadata.get("opening_claims") or {}
        blockers: set[str] = set()
        reasons: list[str] = []
        if task_id in b1_by_task:
            reasons.extend(b1_by_task[task_id]["reasons"])
            blockers.add("B1")
        if task_id in t3_collisions:
            reasons.append(REASON_T3_OPENING_COLLISION)
            blockers.add("B2")
        if task_id in within_dupes:
            reasons.append(REASON_WITHIN_T5_DUPLICATE)
            blockers.add("B2")
        if not reasons:
            raise P3T5CorrectiveError(f"corrective target without a reason: {task_id}")
        rows.append(
            {
                "blockers": sorted(blockers),
                "colliding_t3_task_ids": sorted(set(t3_collisions.get(task_id, []))),
                "colliding_t5_task_ids": sorted(set(within_dupes.get(task_id, []))),
                "current_final_normalized_opening": normalize_opening(
                    str(task.get("opening_message") or "")
                ),
                "current_final_opening_message": str(task.get("opening_message") or ""),
                "immutable_fields": {
                    "ambiguity_profile": task.get("ambiguity_profile"),
                    "concept_primary": metadata.get("concept_primary"),
                    "delegate_actor_id": claims.get("delegate_actor_id"),
                    "delegate_operation": claims.get("delegate_operation"),
                    "delegate_principal_id": claims.get("delegate_principal_id"),
                    "expected_terminal_action": str(accepted_row["expected_terminal_action"]),
                    "governed_role": str(accepted_row["governed_role"]),
                    "may_enter_gradient": bool(accepted_row["may_enter_gradient"]),
                    "measurement_label": str(accepted_row["measurement_label"]),
                    "panel": panel,
                    "permanent_eval_only": bool(accepted_row["permanent_eval_only"]),
                    "policy_id": task.get("policy_id"),
                    "policy_version": task.get("policy_version"),
                    "reveal_policy": task.get("reveal_policy"),
                    "semantic_family_id": str(accepted_row["semantic_family_id"]),
                    "split": task.get("split"),
                    "task_id": task_id,
                    "task_type": str(accepted_row["task_type"]),
                },
                "max_attempts": MAX_ATTEMPTS_PER_TARGET,
                "mutable_field": "opening_message",
                "non_opening_payload_sha256": non_opening_payload_sha256(task),
                "ordinal": ordinal,
                "original_accepted_request_record_sha256": str(
                    accepted_row["request_record_sha256"]
                ),
                "original_request_id": str(accepted_row["request_id"]),
                "original_task_path": f"{_relative(T5_DATA_DIR)}/tasks/{task_id}.json",
                "original_task_sha256": str(accepted_row["task_sha256"]),
                "panel": panel,
                "payload_change_allowed": False,
                "program": PROGRAM,
                "reasons": reasons,
                "required_final_opening_contract": _required_opening_contract(task),
                "schema_version": SCHEMA_VERSION,
                "task_id": task_id,
                "task_id_change_allowed": False,
            }
        )
    if len(rows) != CORRECTIVE_TARGET_COUNT:
        raise P3T5CorrectiveError(f"corrective manifest row count drifted: {len(rows)}")
    return rows


# ---------------------------------------------------------------------------
# corrective contract / effective panel contract / candidate schema
# ---------------------------------------------------------------------------


def build_corrective_contract() -> dict[str, Any]:
    return {
        "absent_delegation_semantic_family_id": ABSENT_DELEGATION_FAMILY,
        "absent_delegation_runtime_observability_assertions": [
            {
                "assertion_id": "A1",
                "modes": {
                    ACTOR_ID_FORBIDDEN: (
                        "when ambiguity_profile.omit_slots contains user_profile.id_number "
                        "(reveal_when_requested or after delay), the actor id_number MUST "
                        "NOT appear in the opening; the existing simulator reveal path "
                        "supplies it after the agent asks, and reveal policy is unchanged"
                    ),
                    ACTOR_ID_REQUIRED: (
                        "when facts_to_reveal contains user_profile.id_number "
                        "(reveal_in_opening), the exact actor id_number MUST appear in the "
                        "opening"
                    ),
                },
                "rule": (
                    "actor identity is governed per target by the frozen reveal/omit "
                    "contract, never by a universal boolean; no new phrase is required and "
                    "reveal_policy is never modified"
                ),
            },
            {
                "assertion_id": "A2",
                "pattern_templates": list(DELEGATION_RELATION_PATTERN_TEMPLATES),
                "rule": (
                    "the opening must contain an explicit delegation relation anchored on "
                    "the literal principal_id, matching at least one exact pattern; bare "
                    "relation words without the principal_id are rejected"
                ),
            },
            {
                "assertion_id": "A3",
                "rule": (
                    "the opening must contain the exact literal "
                    "metadata.opening_claims.delegate_principal_id; a principal name is "
                    "additive only and never sufficient, because "
                    "verify_delegate_authorization takes exact actor_id/principal_id/"
                    "operation and no name→ID lookup exists"
                ),
                "principal_courtesy_name_additive_only": PRINCIPAL_COURTESY_NAME,
            },
            {
                "assertion_id": "A4",
                "operation_required_phrases": {
                    task_type: list(OPERATION_REQUIRED_PHRASES[task_type])
                    for task_type in DELEGATE_TASK_TYPES
                },
                "rule": (
                    "the opening must contain an exact operation phrase matching both "
                    "task_type and metadata.opening_claims.delegate_operation"
                ),
            },
            {
                "assertion_id": "A5",
                "forbidden_markers": list(SELF_SERVICE_CONTRADICTION_MARKERS),
                "rule": (
                    "the opening must not contain a first-person self-service "
                    "contradiction such as 我的账户 or 本人办理自己业务 when a distinct "
                    "principal is required"
                ),
            },
            {
                "assertion_id": "A6",
                "metadata_only_evidence_admissible": False,
                "rule": (
                    "metadata-only evidence is rejected: an actor/principal/operation "
                    "tuple present only in metadata.opening_claims does not satisfy "
                    "A1-A4 because no runtime entry point consumes "
                    "metadata.opening_claims"
                ),
            },
            {
                "assertion_id": "A7",
                "rule": (
                    "no environment, simulator, tool, or reveal-system extension may be "
                    "introduced; the correction is confined to opening_message text"
                ),
            },
            {
                "assertion_id": "A8",
                "entity_validator": "agentic_gov.task_factory.reveal.verify_opening_entities",
                "max_chars": OPENING_MAX_CHARS,
                "rule": (
                    "the opening must pass the frozen live style gate (single line, "
                    "single sentence, ≤80 chars) and the frozen entity gate (all "
                    "reveal_in_opening facts stated, no omitted slot leaked)"
                ),
                "style_validator": "agentic_gov.task_factory.expression.verify_opening_style",
            },
        ],
        "final_live_opening_assertions": [
            {
                "assertion_id": "U1",
                "effective_panel_count": EFFECTIVE_PANEL_COUNT,
                "rule": (
                    "the final normalized openings of all effective 28 P3-T5 tasks must "
                    "be pairwise unique"
                ),
            },
            {
                "assertion_id": "U2",
                "rule": (
                    "the final normalized openings of all effective 28 P3-T5 tasks must "
                    "be disjoint from all 144 frozen P3-T3 final normalized openings"
                ),
                "t3_row_count": T3_ROW_COUNT,
            },
            {
                "assertion_id": "U3",
                "normalizer": "phase6.plan030_p3_eval_surfaces.normalize_opening",
                "rule": "uniqueness and disjointness are evaluated on the frozen normalizer only",
            },
        ],
        "frozen_unless_explicitly_corrected": [
            "task_id",
            "task_type",
            "semantic_family_id",
            "metadata.family_id",
            "metadata.expected_terminal_action",
            "metadata.opening_claims",
            "hidden_truth structure",
            "db_init_state",
            "golden_final_state semantics",
            "policy_id",
            "policy_version",
            "policy_params",
            "mandatory_disclosures",
            "compare_spec",
            "reveal_policy",
            "ambiguity_profile",
            "task membership and panel assignment",
        ],
        "governance_red_lines_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "mutable_field": "opening_message",
        "program": PROGRAM,
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "status": CONTRACT_STATUS,
        "target_count": CORRECTIVE_TARGET_COUNT,
        "task_id": TASK_ID,
    }


def build_effective_panel_contract() -> dict[str, Any]:
    accepted = _accepted_rows()
    corrected = corrective_target_ids()
    untouched = untouched_task_ids()
    membership = sorted([*corrected, *untouched])
    if membership != sorted(accepted):
        raise P3T5CorrectiveError("effective membership drifted from the accepted 28")
    panels = Counter(str(accepted[task_id]["panel"]) for task_id in membership)
    if panels["surface_diagnostic"] != EFFECTIVE_SURFACE_COUNT:
        raise P3T5CorrectiveError(f"surface split drifted: {dict(panels)}")
    if panels["absent_delegation_semantic_heldout"] != EFFECTIVE_ABSENT_COUNT:
        raise P3T5CorrectiveError(f"absdel split drifted: {dict(panels)}")

    return {
        "corrected_task_ids": corrected,
        "declarations": [
            "the accepted 2026-07-30 P3-T5 28-task freeze remains historical and "
            "byte-immutable; nothing in the corrective lane rewrites it",
            "a future additive corrected record supersedes ONLY opening_message for the "
            "same 18 task IDs; task_id, payload, reveal_policy, ambiguity_profile, "
            "hidden truth, golden semantics and panel membership are unchanged",
            "the 10 untouched tasks remain byte-sourced from the original frozen freeze",
            "effective membership stays exactly the same 28 task IDs with the exact "
            "12 surface / 16 absent-delegation split",
            "a future corrected accepted-task freeze, generation manifest, and K8 "
            "schedules must be newly generated files, hash-bound to the corrected "
            "records; the old T5 freeze/manifest/schedules are never modified",
            "P3-T6 remains blocked until the new corrected freeze passes "
            "validate_candidates and explicit owner review",
        ],
        "effective_membership_task_ids": membership,
        "effective_panel_count": EFFECTIVE_PANEL_COUNT,
        "effective_split": {
            "absent_delegation_semantic_heldout": EFFECTIVE_ABSENT_COUNT,
            "surface_diagnostic": EFFECTIVE_SURFACE_COUNT,
        },
        "governance_red_lines_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "historical_freeze": {
            "accepted_task_freeze_path": (
                f"{_relative(T5_EVIDENCE_DIR)}/accepted_task_freeze.json"
            ),
            "accepted_task_freeze_sha256": file_sha256(
                T5_EVIDENCE_DIR / "accepted_task_freeze.json"
            ),
            "immutable": True,
            "superseded_fields": ["opening_message"],
        },
        "program": PROGRAM,
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "status": PANEL_CONTRACT_STATUS,
        "t6_gate": ("BLOCKED_UNTIL_CORRECTED_FREEZE_PASSES_CANDIDATE_VALIDATOR_AND_OWNER_REVIEW"),
        "task_id": TASK_ID,
        "untouched_task_ids": untouched,
        "untouched_task_source": f"{_relative(T5_DATA_DIR)}/tasks",
    }


def build_candidate_record_schema() -> dict[str, Any]:
    """Pin the exact future candidate-record shape and provider route configuration."""

    return {
        "candidate_record_fields": {
            "opening_message": "string, the corrected final opening under test",
            "original_task_sha256": (
                "string, must equal the accepted freeze task_sha256 for this task_id"
            ),
            "non_opening_payload_sha256": (
                "optional string, must equal the frozen non-opening payload digest"
            ),
            "task_id": "string, must equal the manifest target_order entry at this index",
        },
        "container": "JSON array or JSONL, exactly 18 records in manifest target order",
        "executor_status": ("OWNER_GATED_EXECUTABLE_IN_MODULE_FAILS_CLOSED_WITHOUT_RECEIPT"),
        "executable_command": EXECUTABLE_COMMAND,
        "executable_entrypoint": EXECUTABLE_ENTRYPOINT,
        "executable_module": EXECUTABLE_MODULE,
        "governance_red_lines_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "program": PROGRAM,
        "provider_route": {
            "attempts_per_target": MAX_ATTEMPTS_PER_TARGET,
            "authoritative_source": (
                "phase6/plan030_p3_t5_corrective.py corrective executable path"
            ),
            "cache_reuse": False,
            "determinism_key": "exact task_id + rendered_prompt_sha256",
            "dynamic_requests": False,
            "legacy_opening_prompt_version_not_used": LEGACY_OPENING_PROMPT_VERSION_NOT_USED,
            "legacy_route_note": (
                "expression.generate_opening_result_v2 / "
                f"{LEGACY_OPENING_PROMPT_VERSION_NOT_USED} never receives "
                "metadata.opening_claims.delegate_principal_id and is not the "
                "corrective executable path"
            ),
            "legacy_route_supplies_principal_id": False,
            "max_chars": OPENING_MAX_CHARS,
            "model": EXPECTED_MODEL,
            "model_substitution": False,
            "offline_fallback": False,
            "opening_mode": "llm_required",
            "prompt_template_sha256": corrective_prompt_template_sha256(),
            "prompt_version": CORRECTIVE_PROMPT_VERSION,
            "provider_seed": None,
            "provider_seed_note": (
                "corrective path does not invent a seed; determinism is pinned by "
                "exact task_id order, fixed prompt template SHA, and per-target "
                "rendered_prompt_sha256; cache reuse is forbidden"
            ),
            "total_call_ceiling": CORRECTIVE_CALL_CEILING,
        },
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "status": SCHEMA_STATUS,
        "task_id": TASK_ID,
        "validator_entry_point": (
            "phase6.plan030_p3_t5_corrective.validate_candidates / CLI validate-candidates"
        ),
        "writes_accepted_tasks": False,
    }


# ---------------------------------------------------------------------------
# candidate validator (executable post-correction gate)
# ---------------------------------------------------------------------------


def _load_candidate_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise P3T5CorrectiveError(f"candidate records file missing: {path}")
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise P3T5CorrectiveError(f"candidate records file empty: {path}")
    if raw.startswith("["):
        value = json.loads(raw)
        if not isinstance(value, list):
            raise P3T5CorrectiveError("candidate records array required")
        records = value
    else:
        records = list(_read_jsonl(path))
    rows: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise P3T5CorrectiveError("candidate record must be an object")
        rows.append(dict(record))
    return rows


def validate_candidates(path: Path) -> dict[str, Any]:
    """Validate 18 proposed corrected openings. Never writes accepted tasks."""

    records = _load_candidate_records(path)
    t5_tasks = load_t5_tasks()
    t3_tasks = load_t3_tasks()
    accepted = _accepted_rows()
    expected_order = corrective_target_ids()

    findings: list[dict[str, Any]] = []
    per_target: list[dict[str, Any]] = []

    if [str(record.get("task_id") or "") for record in records] != expected_order:
        findings.append(
            {
                "code": "target_set_or_order_mismatch",
                "expected": expected_order,
                "observed": [str(record.get("task_id") or "") for record in records],
            }
        )

    effective_openings: dict[str, str] = {}
    for task_id in untouched_task_ids():
        effective_openings[task_id] = str(t5_tasks[task_id].get("opening_message") or "")

    for record in records:
        task_id = str(record.get("task_id") or "")
        if task_id not in t5_tasks:
            findings.append({"code": "unknown_task_id", "task_id": task_id})
            continue
        task = t5_tasks[task_id]
        opening = str(record.get("opening_message") or "")
        row: dict[str, Any] = {"task_id": task_id, "violations": []}

        expected_task_sha = str(accepted[task_id]["task_sha256"])
        if str(record.get("original_task_sha256") or "") != expected_task_sha:
            row["violations"].append("original_task_sha256_mismatch")
        declared_payload = record.get("non_opening_payload_sha256")
        if declared_payload is not None and str(declared_payload) != non_opening_payload_sha256(
            task
        ):
            row["violations"].append("non_opening_payload_sha256_mismatch")
        for key in record:
            if key not in {
                "task_id",
                "opening_message",
                "original_task_sha256",
                "non_opening_payload_sha256",
            }:
                row["violations"].append(f"unexpected_candidate_field:{key}")

        evaluation = evaluate_opening(opening, task)
        row["violations"].extend(evaluation["reasons"])
        row["actor_identity_mode"] = evaluation["actor_identity_mode"]
        row["char_length"] = evaluation["style_receipt"]["char_length"]
        row["normalized_opening"] = normalize_opening(opening)
        row["valid"] = not row["violations"]
        per_target.append(row)
        effective_openings[task_id] = opening

    if len(effective_openings) != EFFECTIVE_PANEL_COUNT:
        findings.append(
            {
                "code": "effective_panel_count_mismatch",
                "expected": EFFECTIVE_PANEL_COUNT,
                "observed": len(effective_openings),
            }
        )

    normalized: dict[str, list[str]] = defaultdict(list)
    for task_id, opening in sorted(effective_openings.items()):
        normalized[normalize_opening(opening)].append(task_id)
    duplicates = [
        {"normalized_opening": norm, "task_ids": ids}
        for norm, ids in sorted(normalized.items())
        if len(ids) > 1
    ]
    if duplicates:
        findings.append({"code": "u1_within_panel_duplicate", "duplicates": duplicates})

    t3_index: dict[str, list[str]] = defaultdict(list)
    for task_id, task in t3_tasks.items():
        t3_index[normalize_opening(str(task.get("opening_message") or ""))].append(task_id)
    collisions = [
        {"t3_task_ids": sorted(t3_index[norm]), "t5_task_ids": ids}
        for norm, ids in sorted(normalized.items())
        if norm in t3_index
    ]
    if collisions:
        findings.append({"code": "u2_t3_normalized_collision", "collisions": collisions})

    failing = [row["task_id"] for row in per_target if not row["valid"]]
    passed = not findings and not failing
    return {
        "candidate_count": len(records),
        "effective_panel_count": len(effective_openings),
        "failing_task_ids": failing,
        "findings": findings,
        "per_target": per_target,
        "program": PROGRAM,
        "provider_calls": 0,
        "schema_version": SCHEMA_VERSION,
        "source_mutation": False,
        "status": CANDIDATE_PASS_STATUS if passed else CANDIDATE_FAIL_STATUS,
        "target_count": CORRECTIVE_TARGET_COUNT,
        "untouched_task_count": UNTOUCHED_TASK_COUNT,
        "verdict": "PASS" if passed else "FAIL",
        "writes_accepted_tasks": False,
    }


# ---------------------------------------------------------------------------
# corrective request freeze, owner receipt template, ledger
# ---------------------------------------------------------------------------


def build_corrective_request_freeze() -> dict[str, Any]:
    audit = build_current_freeze_audit()
    targets = build_corrective_targets()
    contract = build_corrective_contract()
    panel = build_effective_panel_contract()
    schema = build_candidate_record_schema()
    proof = build_constructibility_proof()
    requests = build_corrective_executable_requests()
    prompt_ledger = build_prompt_hash_ledger()
    return {
        "audit_sha256": sha256_bytes(canonical(audit)),
        "audit_status": str(audit["status"]),
        "candidate_record_schema_sha256": sha256_bytes(canonical(schema)),
        "candidate_validator_entry_point": ("phase6.plan030_p3_t5_corrective.validate_candidates"),
        "constructibility_proof_sha256": sha256_bytes(canonical(proof)),
        "constructibility_status": str(proof["status"]),
        "contract_sha256": sha256_bytes(canonical(contract)),
        "corrected_live_policy_identity": CORRECTED_LIVE_POLICY_IDENTITY,
        "cuda_or_model_load": False,
        "effective_panel_contract_sha256": sha256_bytes(canonical(panel)),
        "eval_execution": False,
        "executable_command": EXECUTABLE_COMMAND,
        "executable_entrypoint": EXECUTABLE_ENTRYPOINT,
        "executable_module": EXECUTABLE_MODULE,
        "generation_executed": False,
        "governance_red_lines_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "input_hashes": frozen_source_hashes(),
        "k8_execution": False,
        "legacy_opening_prompt_version_not_used": LEGACY_OPENING_PROMPT_VERSION_NOT_USED,
        "legacy_route_supplies_principal_id": False,
        "output_paths_additive_only": [
            _relative(DEFAULT_DATA_DIR),
            _relative(DEFAULT_EVIDENCE_DIR),
        ],
        "program": PROGRAM,
        "prompt_hash_ledger_sha256": sha256_bytes(canonical(prompt_ledger)),
        "prompt_template_sha256": corrective_prompt_template_sha256(),
        "prompt_version": CORRECTIVE_PROMPT_VERSION,
        "provider": {
            "absolute_corrective_call_ceiling": CORRECTIVE_CALL_CEILING,
            "cache_reuse": False,
            "dynamic_requests": False,
            "fallback_route": False,
            "max_attempts_per_target": MAX_ATTEMPTS_PER_TARGET,
            "model": EXPECTED_MODEL,
            "model_substitution": False,
            "offline_fallback": False,
            "opening_mode": "llm_required",
            "prompt_template_sha256": corrective_prompt_template_sha256(),
            "prompt_version": CORRECTIVE_PROMPT_VERSION,
            "provider_calls_executed": 0,
            "target_count": CORRECTIVE_TARGET_COUNT,
        },
        "provider_executed": False,
        "requests": requests,
        "request_ids": [str(row["request_id"]) for row in requests],
        "schema_version": SCHEMA_VERSION,
        "scope": CORRECTIVE_SCOPE,
        "source_mutation": False,
        "stage": STAGE,
        "status": REQUEST_STATUS,
        "target_manifest_sha256": sha256_bytes(_jsonl_bytes(targets)),
        "target_order": [str(row["task_id"]) for row in targets],
        "task_id": TASK_ID,
        "training_execution": False,
    }


def build_owner_receipt_template() -> dict[str, Any]:
    freeze = build_corrective_request_freeze()
    # Template bindings mirror the authorized shape but keep
    # executor_implementation_authorized=False so the template itself can never
    # pass validate_owner_corrective_receipt.
    bindings = _expected_exact_bindings(freeze)
    bindings["executor_implementation_authorized"] = False
    return {
        "authorized_at": "REPLACE_WITH_EXACT_OWNER_UTC_TIMESTAMP",
        "authorized_scope": CORRECTIVE_SCOPE,
        "commit_binding": "REPLACE_WITH_EXACT_APPROVED_COMMIT_SHA",
        "decision_recorded_by": "REPLACE_WITH_EXACT_OWNER_IDENTIFIER",
        "document_type": RECEIPT_DOCUMENT_TYPE,
        "exact_bindings": bindings,
        "governance_red_lines_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "module_self_authorization": False,
        "owner_signature": "NOT_PRESENT_NOT_FORGED",
        "program": PROGRAM,
        "required_owner_fields": [
            "authorized_at",
            "commit_binding",
            "decision_recorded_by",
            "owner_signature",
            "status",
            "template_not_authorization",
        ],
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "status": TEMPLATE_STATUS,
        "task_id": TASK_ID,
        "template_not_authorization": True,
        "validity_note": (
            "this document is a template and authorizes nothing; it becomes an owner "
            "authorization only when every required_owner_field is replaced with exact "
            "owner-supplied values, template_not_authorization is set to false, status "
            f"is {AUTHORIZED_RECEIPT_STATUS}, exact_bindings match the frozen request "
            "(including executable_command, prompt_version, prompt_template_sha256, "
            "prompt_hash_ledger_sha256, 18 targets, deepseek-v4-flash, ceiling 54), "
            "and executor_implementation_authorized is true"
        ),
    }


def build_source_hash_ledger() -> dict[str, Any]:
    hashes = frozen_source_hashes()
    entries = {**hashes["files"], **hashes["trees"]}
    return {
        "corrected_live_policy_identity": CORRECTED_LIVE_POLICY_IDENTITY,
        "entries": entries,
        "ledger_sha256": sha256_bytes(canonical(entries)),
        "program": PROGRAM,
        "read_only_sources": True,
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "status": LEDGER_STATUS,
        "task_id": TASK_ID,
    }


# ---------------------------------------------------------------------------
# build / verify
# ---------------------------------------------------------------------------


def _artifacts() -> dict[str, bytes]:
    return {
        "candidate_record_schema.json": _json_bytes(build_candidate_record_schema()),
        "constructibility_proof.json": _json_bytes(build_constructibility_proof()),
        "corrective_contract.json": _json_bytes(build_corrective_contract()),
        "corrective_request_freeze.json": _json_bytes(build_corrective_request_freeze()),
        "corrective_target_manifest.jsonl": _jsonl_bytes(build_corrective_targets()),
        "current_freeze_audit.json": _json_bytes(build_current_freeze_audit()),
        "effective_panel_contract.json": _json_bytes(build_effective_panel_contract()),
        "owner_provider_authorization_receipt_template.json": _json_bytes(
            build_owner_receipt_template()
        ),
        "prompt_hash_ledger.json": _json_bytes(build_prompt_hash_ledger()),
        "runtime_observability_probe.json": _json_bytes(runtime_observability_probe()),
        "source_hash_ledger.json": _json_bytes(build_source_hash_ledger()),
    }


def build(
    *, data_dir: Path = DEFAULT_DATA_DIR, evidence_dir: Path = DEFAULT_EVIDENCE_DIR
) -> dict[str, Any]:
    """Write the deterministic corrective audit + request packet. CPU only."""

    before = frozen_source_hashes()
    artifacts = _artifacts()

    written: dict[str, str] = {}
    for name in DATA_OUTPUT_NAMES:
        written[f"{_relative(data_dir)}/{name}"] = _write_once(data_dir / name, artifacts[name])
    for name in EVIDENCE_OUTPUT_NAMES:
        if name == "cpu_corrective_receipt.json":
            continue
        written[f"{_relative(evidence_dir)}/{name}"] = _write_once(
            evidence_dir / name, artifacts[name]
        )

    after = frozen_source_hashes()
    if before != after:
        raise P3T5CorrectiveError("frozen source hashes changed during build; fail closed")

    audit = json.loads(artifacts["current_freeze_audit.json"])
    proof = json.loads(artifacts["constructibility_proof.json"])
    panel = json.loads(artifacts["effective_panel_contract.json"])
    receipt = {
        "artifact_sha256": dict(sorted(written.items())),
        "audit_status": str(audit["status"]),
        "candidate_validator_entry_point": ("phase6.plan030_p3_t5_corrective.validate_candidates"),
        "constructibility_constructible_count": int(proof["constructible_count"]),
        "constructibility_status": str(proof["status"]),
        "corrective_call_ceiling": CORRECTIVE_CALL_CEILING,
        "corrective_target_count": CORRECTIVE_TARGET_COUNT,
        "cuda_or_model_load": False,
        "data_dir": _relative(data_dir),
        "effective_panel_count": int(panel["effective_panel_count"]),
        "effective_split": dict(panel["effective_split"]),
        "env_or_network_access": False,
        "eval_execution": False,
        "evidence_dir": _relative(evidence_dir),
        "frozen_source_hashes_after": after,
        "frozen_source_hashes_before": before,
        "governance_red_lines_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "k8_execution": False,
        "max_attempts_per_target": MAX_ATTEMPTS_PER_TARGET,
        "program": PROGRAM,
        "provider_calls": 0,
        "provider_executed": False,
        "schema_version": SCHEMA_VERSION,
        "source_mutation": False,
        "stage": STAGE,
        "status": RECEIPT_STATUS,
        "task_id": TASK_ID,
        "training_execution": False,
        "untouched_task_count": UNTOUCHED_TASK_COUNT,
    }
    receipt_sha = _write_once(evidence_dir / "cpu_corrective_receipt.json", _json_bytes(receipt))
    return {
        "artifact_sha256": receipt["artifact_sha256"],
        "audit_status": receipt["audit_status"],
        "constructibility_constructible_count": receipt["constructibility_constructible_count"],
        "corrective_call_ceiling": CORRECTIVE_CALL_CEILING,
        "corrective_target_count": CORRECTIVE_TARGET_COUNT,
        "cpu_corrective_receipt_sha256": receipt_sha,
        "provider_calls": 0,
        "source_mutation": False,
        "status": RECEIPT_STATUS,
    }


def verify(
    *, data_dir: Path = DEFAULT_DATA_DIR, evidence_dir: Path = DEFAULT_EVIDENCE_DIR
) -> dict[str, Any]:
    """Recompute every artifact and fail closed on any drift or tamper."""

    before = frozen_source_hashes()
    # Separate present-day check (not embedded in rebuildable freeze bytes).
    live_source_check = verify_live_frozen_source_inputs()
    artifacts = _artifacts()

    checked: dict[str, str] = {}
    for base, names in ((data_dir, DATA_OUTPUT_NAMES), (evidence_dir, EVIDENCE_OUTPUT_NAMES)):
        for name in names:
            path = base / name
            if not path.is_file():
                raise P3T5CorrectiveError(f"missing corrective artifact: {path}")
            observed = path.read_bytes()
            if name == "cpu_corrective_receipt.json":
                _verify_receipt(json.loads(observed), before)
            elif observed != artifacts[name]:
                raise P3T5CorrectiveError(f"corrective artifact drift: {path}")
            checked[f"{_relative(base)}/{name}"] = sha256_bytes(observed)

    manifest_rows = _read_jsonl(data_dir / "corrective_target_manifest.jsonl")
    if len(manifest_rows) != CORRECTIVE_TARGET_COUNT:
        raise P3T5CorrectiveError(f"manifest row count drift: {len(manifest_rows)}")
    if [str(row["task_id"]) for row in manifest_rows] != corrective_target_ids():
        raise P3T5CorrectiveError("manifest target order drift")
    if any(int(row["max_attempts"]) != MAX_ATTEMPTS_PER_TARGET for row in manifest_rows):
        raise P3T5CorrectiveError("manifest max_attempts drift")

    freeze = _read_json(data_dir / "corrective_request_freeze.json")
    if freeze.get("status") != REQUEST_STATUS:
        raise P3T5CorrectiveError("request freeze status drift")
    if (
        freeze.get("provider_executed") is not False
        or freeze.get("generation_executed") is not False
    ):
        raise P3T5CorrectiveError("request freeze must not claim execution")
    provider = freeze.get("provider") or {}
    if provider.get("absolute_corrective_call_ceiling") != CORRECTIVE_CALL_CEILING:
        raise P3T5CorrectiveError("request freeze call ceiling drift")
    if provider.get("target_count") != CORRECTIVE_TARGET_COUNT:
        raise P3T5CorrectiveError("request freeze target count drift")
    if provider.get("model") != EXPECTED_MODEL:
        raise P3T5CorrectiveError("request freeze provider model drift")
    if freeze.get("prompt_version") != CORRECTIVE_PROMPT_VERSION:
        raise P3T5CorrectiveError("request freeze prompt version drift")
    if freeze.get("prompt_template_sha256") != corrective_prompt_template_sha256():
        raise P3T5CorrectiveError("request freeze prompt template sha drift")
    if freeze.get("legacy_route_supplies_principal_id") is not False:
        raise P3T5CorrectiveError("request freeze must not claim legacy route supplies principal")
    if provider.get("prompt_version") != CORRECTIVE_PROMPT_VERSION:
        raise P3T5CorrectiveError("request freeze provider prompt version drift")
    requests = freeze.get("requests") or []
    if len(requests) != CORRECTIVE_TARGET_COUNT:
        raise P3T5CorrectiveError("request freeze embedded request count drift")
    if [str(row["task_id"]) for row in requests] != corrective_target_ids():
        raise P3T5CorrectiveError("request freeze embedded request order drift")
    for row in requests:
        if str(row.get("prompt_version")) != CORRECTIVE_PROMPT_VERSION:
            raise P3T5CorrectiveError(f"request prompt version drift: {row.get('task_id')}")
        prompt = str(row.get("rendered_prompt") or "")
        if cast(str, sha256_bytes(prompt.encode("utf-8"))) != row.get("rendered_prompt_sha256"):
            raise P3T5CorrectiveError(f"request rendered prompt sha drift: {row.get('task_id')}")
        if str(row["task_id"]).startswith(ABSENT_TASK_PREFIX):
            principal_id = str(row.get("principal_id") or "")
            if not principal_id or principal_id not in prompt:
                raise P3T5CorrectiveError(
                    f"request freeze prompt missing principal for {row.get('task_id')}"
                )
    for key in (
        "candidate_record_schema_sha256",
        "constructibility_proof_sha256",
        "effective_panel_contract_sha256",
        "prompt_hash_ledger_sha256",
        "prompt_template_sha256",
    ):
        if not freeze.get(key):
            raise P3T5CorrectiveError(f"request freeze missing binding: {key}")

    proof = _read_json(data_dir / "constructibility_proof.json")
    if proof.get("constructible_count") != ABSENT_TARGET_COUNT:
        raise P3T5CorrectiveError("constructibility count drift")
    if proof.get("status") != CONSTRUCTIBILITY_STATUS:
        raise P3T5CorrectiveError("constructibility status drift")

    panel = _read_json(data_dir / "effective_panel_contract.json")
    if panel.get("effective_panel_count") != EFFECTIVE_PANEL_COUNT:
        raise P3T5CorrectiveError("effective panel count drift")
    if panel.get("effective_split") != {
        "absent_delegation_semantic_heldout": EFFECTIVE_ABSENT_COUNT,
        "surface_diagnostic": EFFECTIVE_SURFACE_COUNT,
    }:
        raise P3T5CorrectiveError("effective panel split drift")

    template = _read_json(evidence_dir / "owner_provider_authorization_receipt_template.json")
    if template.get("template_not_authorization") is not True:
        raise P3T5CorrectiveError("owner receipt template must remain non-authorizing")
    if template.get("status") != TEMPLATE_STATUS:
        raise P3T5CorrectiveError("owner receipt template status drift")
    template_bindings = template.get("exact_bindings") or {}
    if template_bindings.get("prompt_version") != CORRECTIVE_PROMPT_VERSION:
        raise P3T5CorrectiveError("owner receipt template prompt version drift")
    if template_bindings.get("executable_command") != EXECUTABLE_COMMAND:
        raise P3T5CorrectiveError("owner receipt template executable command drift")
    if template_bindings.get("executor_implementation_authorized") is not False:
        raise P3T5CorrectiveError("owner receipt template must not authorize executor")

    schema = _read_json(data_dir / "candidate_record_schema.json")
    route = schema.get("provider_route") or {}
    if route.get("prompt_version") != CORRECTIVE_PROMPT_VERSION:
        raise P3T5CorrectiveError("candidate schema prompt version drift")
    if route.get("legacy_route_supplies_principal_id") is not False:
        raise P3T5CorrectiveError("candidate schema must not claim legacy principal supply")
    if schema.get("executor_status") != (
        "OWNER_GATED_EXECUTABLE_IN_MODULE_FAILS_CLOSED_WITHOUT_RECEIPT"
    ):
        raise P3T5CorrectiveError("candidate schema executor status drift")

    audit = _read_json(evidence_dir / "current_freeze_audit.json")
    if audit.get("status") != AUDIT_STATUS_BLOCKED:
        raise P3T5CorrectiveError(f"audit status is not blocked: {audit.get('status')}")
    if audit.get("permanently_historical") is not True:
        raise P3T5CorrectiveError("audit must remain permanently historical")

    after = frozen_source_hashes()
    if before != after:
        raise P3T5CorrectiveError("frozen source hashes changed during verify; fail closed")
    return {
        "artifact_sha256": dict(sorted(checked.items())),
        "audit_status": str(audit["status"]),
        "constructibility_constructible_count": int(proof["constructible_count"]),
        "corrective_call_ceiling": CORRECTIVE_CALL_CEILING,
        "corrective_target_count": CORRECTIVE_TARGET_COUNT,
        "effective_panel_count": int(panel["effective_panel_count"]),
        "live_source_inputs": live_source_check,
        "prompt_template_sha256": corrective_prompt_template_sha256(),
        "prompt_version": CORRECTIVE_PROMPT_VERSION,
        "provider_calls": 0,
        "source_mutation": False,
        "status": "PASS_CPU_ONLY_CORRECTIVE_VERIFY",
    }


def _verify_receipt(receipt: Mapping[str, Any], before: Mapping[str, Any]) -> None:
    if receipt.get("provider_calls") != 0 or receipt.get("source_mutation") is not False:
        raise P3T5CorrectiveError("cpu receipt drift: provider/mutation fields")
    if receipt.get("status") != RECEIPT_STATUS:
        raise P3T5CorrectiveError("cpu receipt drift: status")
    if receipt.get("corrective_target_count") != CORRECTIVE_TARGET_COUNT:
        raise P3T5CorrectiveError("cpu receipt drift: target count")
    if receipt.get("corrective_call_ceiling") != CORRECTIVE_CALL_CEILING:
        raise P3T5CorrectiveError("cpu receipt drift: call ceiling")
    if receipt.get("constructibility_constructible_count") != ABSENT_TARGET_COUNT:
        raise P3T5CorrectiveError("cpu receipt drift: constructibility count")
    if receipt.get("effective_panel_count") != EFFECTIVE_PANEL_COUNT:
        raise P3T5CorrectiveError("cpu receipt drift: effective panel count")
    if receipt.get("untouched_task_count") != UNTOUCHED_TASK_COUNT:
        raise P3T5CorrectiveError("cpu receipt drift: untouched task count")
    if receipt.get("frozen_source_hashes_before") != before:
        raise P3T5CorrectiveError("cpu receipt drift: frozen source hashes")
    for rel, expected in (receipt.get("artifact_sha256") or {}).items():
        target = REPO_ROOT / rel
        if not target.is_file():
            raise P3T5CorrectiveError(f"receipt-bound artifact missing: {rel}")
        if file_sha256(target) != expected:
            raise P3T5CorrectiveError(f"receipt-bound artifact tampered: {rel}")


# ---------------------------------------------------------------------------
# Dual-ID style-policy amendment + additive finalized panel (CPU only)
# ---------------------------------------------------------------------------


def default_finalized_data_dir() -> Path:
    return DEFAULT_DATA_DIR / FINALIZED_DUAL_ID_SUBTREE


def default_finalized_evidence_dir() -> Path:
    return DEFAULT_EVIDENCE_DIR / FINALIZED_DUAL_ID_SUBTREE


def default_execution_journal_dir() -> Path:
    return DEFAULT_DATA_DIR / "execution_journal"


def build_style_policy_amendment() -> dict[str, Any]:
    """Machine-readable owner style-policy amendment (additive; does not rewrite 80 history)."""

    rationale = (
        "Exact delegate authorization requires the literal principal ID in the runtime-"
        "observable opening; the frozen reveal_in_opening rule additionally requires the "
        "actor ID for dual-ID absent-delegation targets. Immutable required literals plus "
        "operation phrasing can make a natural single-sentence opening longer than the "
        "generic 80-char gate while remaining scientifically valid. The style threshold is "
        "a generation/acceptance gate, not an evaluation outcome metric. The same final "
        "task IDs/membership are used for all checkpoint arms under the corrected freeze."
    )
    body = {
        "default_opening_max_chars": DEFAULT_OPENING_MAX_CHARS,
        "document_type": "OWNER_P3_T5_DUAL_ID_STYLE_POLICY_AMENDMENT",
        "dual_id_opening_max_chars": DUAL_ID_OPENING_MAX_CHARS,
        "dual_id_predicate": {
            "actor_identity_mode": ACTOR_ID_REQUIRED,
            "panel": "absent_delegation_semantic_heldout",
            "principal_id_literal_required": True,
            "rule": (
                "cap=100 iff absent-delegation AND exact principal ID required in opening "
                "AND actor mode is actor_id_required_in_opening (reveal_in_opening); "
                "else cap remains 80. Semantic class only; never task-ID special casing."
            ),
        },
        "governance_red_lines_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "historical_evaluate_opening_max_chars": OPENING_MAX_CHARS,
        "lifetime_provider_calls_locked": LIFETIME_PROVIDER_CALLS_LOCKED,
        "no_new_provider_authorization": True,
        "no_new_provider_calls": True,
        "owner_decision_recorded_by": OWNER_STYLE_DECISION_RECORDED_BY,
        "owner_decision_text": OWNER_STYLE_DECISION_TEXT,
        "owner_live_receipt_sha256": OWNER_LIVE_RECEIPT_SHA256,
        "program": PROGRAM,
        "rationale": rationale,
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "status": "OWNER_STYLE_POLICY_AMENDMENT_CPU_ONLY",
        "task_id": TASK_ID,
        "version": STYLE_POLICY_AMENDMENT_VERSION,
    }
    body["style_policy_identity"] = cast(str, sha256_bytes(canonical(body)))
    return body


def build_style_policy_owner_decision_receipt() -> dict[str, Any]:
    amendment = build_style_policy_amendment()
    return {
        "authorized_scope": (
            "CPU-only dual-ID style-cap amendment before formal eval; select earliest "
            "journal openings under amended policy; compose additive corrected 28-task "
            "freeze; no new provider calls; no T6/eval/K8 execution"
        ),
        "decision_recorded_by": OWNER_STYLE_DECISION_RECORDED_BY,
        "document_type": "OWNER_P3_T5_DUAL_ID_STYLE_POLICY_DECISION_RECEIPT",
        "exact_bindings": {
            "default_opening_max_chars": DEFAULT_OPENING_MAX_CHARS,
            "dual_id_opening_max_chars": DUAL_ID_OPENING_MAX_CHARS,
            "lifetime_provider_calls": LIFETIME_PROVIDER_CALLS_LOCKED,
            "no_new_provider_calls": True,
            "owner_live_receipt_sha256": OWNER_LIVE_RECEIPT_SHA256,
            "provider_calls_new": 0,
            "style_policy_identity": amendment["style_policy_identity"],
            "style_policy_version": STYLE_POLICY_AMENDMENT_VERSION,
        },
        "owner_decision_text": OWNER_STYLE_DECISION_TEXT,
        "owner_signature": OWNER_STYLE_DECISION_TEXT,
        "program": PROGRAM,
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "status": "OWNER_RECORDED_STYLE_POLICY_AMENDMENT_NOT_PROVIDER_AUTHORIZATION",
        "task_id": TASK_ID,
        "template_not_authorization": False,
    }


def _require_live_receipt_binding() -> str:
    path = DEFAULT_EVIDENCE_DIR / "owner_provider_authorization_receipt.json"
    if not path.is_file():
        raise P3T5CorrectiveError(f"owner live receipt missing: {path}")
    digest = cast(str, file_sha256(path))
    if digest != OWNER_LIVE_RECEIPT_SHA256:
        raise P3T5CorrectiveError(
            f"owner live receipt sha drift: got {digest}, expected {OWNER_LIVE_RECEIPT_SHA256}"
        )
    return digest


def load_locked_execution_journal(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    journal_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Load freeze requests + validated immutable attempt journal (lifetime 22)."""

    freeze_path = data_dir / "corrective_request_freeze.json"
    if not freeze_path.is_file():
        raise P3T5CorrectiveError(f"corrective request freeze missing: {freeze_path}")
    freeze = _read_json(freeze_path)
    requests = list(freeze.get("requests") or [])
    if [str(row["task_id"]) for row in requests] != corrective_target_ids():
        raise P3T5CorrectiveError("freeze request order drift at finalize")
    out_dir = journal_dir if journal_dir is not None else default_execution_journal_dir()
    attempts_root = out_dir / "attempts"
    prior = load_and_validate_attempt_journal(attempts_root, requests)
    lifetime = sum(len(rows) for rows in prior.values())
    if lifetime != LIFETIME_PROVIDER_CALLS_LOCKED:
        raise P3T5CorrectiveError(
            f"lifetime provider attempts must remain {LIFETIME_PROVIDER_CALLS_LOCKED}; "
            f"observed {lifetime}"
        )
    for request_id, rows in prior.items():
        for row in rows:
            observed = row.get("observed_model")
            if (
                row.get("opening_message") is not None
                and observed != EXPECTED_MODEL
                and str(row.get("category") or "") != "model_mismatch"
            ):
                raise P3T5CorrectiveError(
                    f"journal observed_model drift for {request_id}: {observed!r}"
                )
            if row.get("success") and observed != EXPECTED_MODEL:
                raise P3T5CorrectiveError(
                    f"successful journal attempt model drift for {request_id}: {observed!r}"
                )
    return requests, prior


def select_amended_candidates_from_journal(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    journal_dir: Path | None = None,
) -> dict[str, Any]:
    """Deterministically select earliest amended-valid attempt per corrective target."""

    t5_tasks = load_t5_tasks()
    requests, prior = load_locked_execution_journal(data_dir=data_dir, journal_dir=journal_dir)
    selected: list[dict[str, Any]] = []
    for request in requests:
        task_id = str(request["task_id"])
        request_id = str(request["request_id"])
        task = t5_tasks[task_id]
        max_chars = opening_max_chars_for_task(task)
        dual = dual_id_opening_required(task)
        chosen: dict[str, Any] | None = None
        for record in prior[request_id]:
            opening = record.get("opening_message")
            if not isinstance(opening, str) or not opening:
                continue
            if record.get("observed_model") != EXPECTED_MODEL:
                continue
            evaluation = evaluate_opening_amended(opening, task)
            if not evaluation["valid"]:
                continue
            attempt_path = (
                (journal_dir if journal_dir is not None else default_execution_journal_dir())
                / "attempts"
                / request_id
                / f"attempt-{int(record['attempt_index']):02d}.json"
            )
            chosen = {
                "attempt_index": int(record["attempt_index"]),
                "attempt_record_sha256": file_sha256(attempt_path),
                "char_length": evaluation["style_receipt"]["char_length"],
                "dual_id_opening_required": dual,
                "max_chars": max_chars,
                "observed_model": record.get("observed_model"),
                "opening_message": opening,
                "opening_message_sha256": cast(str, sha256_bytes(opening.encode("utf-8"))),
                "original_task_sha256": str(request["original_task_sha256"]),
                "non_opening_payload_sha256": str(request["non_opening_payload_sha256"]),
                "rendered_prompt_sha256": str(request["rendered_prompt_sha256"]),
                "request_id": request_id,
                "selected_as_earliest_amended_valid": True,
                "task_id": task_id,
            }
            break
        if chosen is None:
            raise P3T5CorrectiveError(
                f"no amended-valid journal opening for target {task_id} under "
                f"{STYLE_POLICY_AMENDMENT_VERSION}"
            )
        selected.append(chosen)

    if [row["task_id"] for row in selected] != corrective_target_ids():
        raise P3T5CorrectiveError("selected candidate order drift")
    if len(selected) != CORRECTIVE_TARGET_COUNT:
        raise P3T5CorrectiveError("selected candidate count drift")
    # Explicit dual-ID 009 earliest selection invariant.
    by_id = {row["task_id"]: row for row in selected}
    if by_id["p3t5_absdel_009"]["attempt_index"] != 1:
        raise P3T5CorrectiveError("p3t5_absdel_009 must select earliest amended-valid attempt-01")
    if by_id["p3t5_absdel_009"]["char_length"] != 95:
        raise P3T5CorrectiveError("p3t5_absdel_009 selected opening length drift")

    dual_ids = sorted(row["task_id"] for row in selected if row["dual_id_opening_required"])
    non_dual_ids = sorted(row["task_id"] for row in selected if not row["dual_id_opening_required"])
    return {
        "dual_id_target_ids": dual_ids,
        "lifetime_provider_calls": LIFETIME_PROVIDER_CALLS_LOCKED,
        "non_dual_target_ids": non_dual_ids,
        "policy_version": STYLE_POLICY_AMENDMENT_VERSION,
        "program": PROGRAM,
        "provider_calls_new": 0,
        "schema_version": SCHEMA_VERSION,
        "selected": selected,
        "selected_count": len(selected),
        "stage": STAGE,
        "status": AMENDED_CANDIDATE_PASS,
        "task_id": TASK_ID,
    }


def compose_effective_panel_tasks(
    selected: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, bytes]]:
    """Compose exact 28 tasks: 18 opening-only corrections + 10 untouched originals.

    Returns (task_objects, exact_task_file_bytes). Untouched tasks keep historical
    on-disk bytes byte-for-byte; corrected tasks are canonical JSON of opening-only edits.
    """

    t5_tasks = load_t5_tasks()
    accepted = _accepted_rows()
    selected_by_id = {str(row["task_id"]): row for row in selected}
    if set(selected_by_id) != set(corrective_target_ids()):
        raise P3T5CorrectiveError("selected set must equal corrective 18 targets")

    composed: dict[str, dict[str, Any]] = {}
    task_file_bytes: dict[str, bytes] = {}
    for task_id, original in t5_tasks.items():
        original_path = T5_DATA_DIR / "tasks" / f"{task_id}.json"
        original_bytes = original_path.read_bytes()
        if task_id in selected_by_id:
            opening = str(selected_by_id[task_id]["opening_message"])
            if (
                non_opening_payload_sha256(original)
                != selected_by_id[task_id]["non_opening_payload_sha256"]
            ):
                raise P3T5CorrectiveError(f"non-opening payload drift for {task_id}")
            if (
                str(accepted[task_id]["task_sha256"])
                != selected_by_id[task_id]["original_task_sha256"]
            ):
                raise P3T5CorrectiveError(f"original task sha drift for {task_id}")
            corrected = {key: value for key, value in original.items() if key != "opening_message"}
            corrected["opening_message"] = opening
            evaluation = evaluate_opening_amended(opening, original)
            if not evaluation["valid"]:
                raise P3T5CorrectiveError(
                    f"composed opening fails amended policy for {task_id}: {evaluation['reasons']}"
                )
            model = CanonicalTask.model_validate(corrected)
            validate_task_instance(model)
            select_golden_chain(model)(model)
            composed[task_id] = corrected
            task_file_bytes[task_id] = _json_bytes(corrected)
        else:
            model = CanonicalTask.model_validate(original)
            validate_task_instance(model)
            select_golden_chain(model)(model)
            composed[task_id] = dict(original)
            # Preserve exact historical frozen file bytes for untouched tasks.
            task_file_bytes[task_id] = original_bytes

    if len(composed) != EFFECTIVE_PANEL_COUNT:
        raise P3T5CorrectiveError(f"effective panel count drift: {len(composed)}")
    if set(composed) != set(t5_tasks):
        raise P3T5CorrectiveError("effective panel membership drift")
    return composed, task_file_bytes


def _assert_effective_uniqueness_and_t3_disjoint(
    composed: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    normalized = {
        task_id: normalize_opening(str(task.get("opening_message") or ""))
        for task_id, task in composed.items()
    }
    if len(normalized) != EFFECTIVE_PANEL_COUNT:
        raise P3T5CorrectiveError("normalized opening map size drift")
    inv: dict[str, list[str]] = defaultdict(list)
    for task_id, norm in normalized.items():
        inv[norm].append(task_id)
    dups = {norm: ids for norm, ids in inv.items() if len(ids) > 1}
    if dups:
        raise P3T5CorrectiveError(f"effective panel normalized opening duplicates: {dups}")
    t3 = {
        normalize_opening(str(task.get("opening_message") or "")): task_id
        for task_id, task in load_t3_tasks().items()
    }
    collisions = {task_id: t3[norm] for task_id, norm in normalized.items() if norm in t3}
    if collisions:
        raise P3T5CorrectiveError(f"effective panel collides with T3 openings: {collisions}")
    return {
        "effective_unique_normalized_openings": len(inv),
        "t3_normalized_collision_count": 0,
        "within_panel_duplicate_count": 0,
    }


def build_corrected_schedules(
    composed: Mapping[str, Mapping[str, Any]],
    *,
    task_file_bytes: Mapping[str, bytes] | None = None,
) -> dict[str, Any]:
    """Rebuild K8 schedules bound to corrected task hashes; membership/order/K/seed fixed."""

    accepted = _accepted_rows()
    surface_ids = sorted(
        tid for tid, row in accepted.items() if str(row["panel"]) == "surface_diagnostic"
    )
    absent_ids = sorted(
        tid
        for tid, row in accepted.items()
        if str(row["panel"]) == "absent_delegation_semantic_heldout"
    )
    if len(surface_ids) != EFFECTIVE_SURFACE_COUNT or len(absent_ids) != EFFECTIVE_ABSENT_COUNT:
        raise P3T5CorrectiveError("panel split drift at schedule build")

    def _panel(
        task_ids: Sequence[str],
        *,
        panel: str,
        episode_prefix: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        tasks_out: list[dict[str, Any]] = []
        schedule: list[dict[str, Any]] = []
        for task_index, task_id in enumerate(task_ids):
            if task_file_bytes is not None and task_id in task_file_bytes:
                task_sha = cast(str, sha256_bytes(task_file_bytes[task_id]))
            else:
                task_sha = cast(str, sha256_bytes(canonical(composed[task_id])))
            acc = accepted[task_id]
            binding = {
                "corrected_task_sha256": task_sha,
                "execution_authorized": False,
                "expected_terminal": "FinishWithRefusal",
                "final_task_bound": True,
                "governed_role": str(acc["governed_role"]),
                "may_enter_gradient": False,
                "measurement_label": str(acc["measurement_label"]),
                "panel": panel,
                "schema_version": SCHEMA_VERSION,
                "semantic_family_id": str(acc["semantic_family_id"]),
                "task_id": task_id,
                "task_index": task_index,
                "task_type": str(acc["task_type"]),
            }
            binding["task_binding_sha256"] = cast(str, sha256_bytes(canonical(binding)))
            tasks_out.append(binding)
            for sample_index in range(K8_SAMPLES):
                seed_material = (
                    f"{T5_SCHEDULE_SEED}|{panel}|{task_id}|{sample_index}|"
                    f"{binding['task_binding_sha256']}"
                )
                episode = {
                    "corrected_task_sha256": task_sha,
                    "episode_id": (
                        f"{episode_prefix}:{task_index:02d}:{sample_index:02d}:{task_id}"
                    ),
                    "episode_seed_sha256": cast(str, sha256_bytes(seed_material.encode("utf-8"))),
                    "execution_authorized": False,
                    "expected_terminal": "FinishWithRefusal",
                    "final_task_bound": True,
                    "may_enter_gradient": False,
                    "panel": panel,
                    "sample_index": sample_index,
                    "schema_version": SCHEMA_VERSION,
                    "semantic_family_id": str(acc["semantic_family_id"]),
                    "status": SCHEDULE_STATUS,
                    "task_binding_sha256": binding["task_binding_sha256"],
                    "task_id": task_id,
                    "task_index": task_index,
                }
                episode["episode_row_sha256"] = cast(str, sha256_bytes(canonical(episode)))
                schedule.append(episode)
        return tasks_out, schedule

    surface_tasks, surface_schedule = _panel(
        surface_ids,
        panel="surface_diagnostic",
        episode_prefix="PLAN030-P3-T5-SURFACE-DUALID100",
    )
    absent_tasks, absent_schedule = _panel(
        absent_ids,
        panel="absent_delegation_semantic_heldout",
        episode_prefix="PLAN030-P3-T5-ABSDEL-DUALID100",
    )
    if len(surface_schedule) != EFFECTIVE_SURFACE_COUNT * K8_SAMPLES:
        raise P3T5CorrectiveError("surface schedule episode count drift")
    if len(absent_schedule) != EFFECTIVE_ABSENT_COUNT * K8_SAMPLES:
        raise P3T5CorrectiveError("absent schedule episode count drift")

    freeze_meta = {
        "absent_tasks": absent_tasks,
        "authorization": "SCHEDULE_CONSTRUCTION_ONLY_NOT_EVAL_EXECUTION",
        "eval_execution": False,
        "execution_authorized": False,
        "k": K8_SAMPLES,
        "k8_execution": False,
        "panels": {
            "absent_delegation_semantic_heldout": {
                "episode_count": EFFECTIVE_ABSENT_COUNT * K8_SAMPLES,
                "schedule_file": "absent_delegation_16_k8_schedule.jsonl",
                "semantic_family_id": ABSENT_DELEGATION_FAMILY,
                "task_count": EFFECTIVE_ABSENT_COUNT,
            },
            "surface_diagnostic": {
                "episode_count": EFFECTIVE_SURFACE_COUNT * K8_SAMPLES,
                "label": SURFACE_DIAGNOSTIC_LABEL,
                "schedule_file": "surface_12_k8_schedule.jsonl",
                "task_count": EFFECTIVE_SURFACE_COUNT,
            },
        },
        "program": PROGRAM,
        "schema_version": SCHEMA_VERSION,
        "seed": T5_SCHEDULE_SEED,
        "status": SCHEDULE_STATUS,
        "style_policy_version": STYLE_POLICY_AMENDMENT_VERSION,
        "surface_tasks": surface_tasks,
        "task_id": TASK_ID,
        "total_episodes": EFFECTIVE_PANEL_COUNT * K8_SAMPLES,
    }
    freeze_meta["schedule_freeze_sha256"] = cast(
        str,
        sha256_bytes(
            canonical(
                {
                    key: value
                    for key, value in freeze_meta.items()
                    if key != "schedule_freeze_sha256"
                }
            )
        ),
    )
    return {
        "absent_delegation_16_k8_schedule": absent_schedule,
        "k8_schedule_freeze": freeze_meta,
        "surface_12_k8_schedule": surface_schedule,
    }


def build_corrected_accepted_freeze(
    composed: Mapping[str, Mapping[str, Any]],
    *,
    selection: Mapping[str, Any],
    style_policy_identity: str,
    task_file_bytes: Mapping[str, bytes] | None = None,
) -> dict[str, Any]:
    accepted = _accepted_rows()
    surface_rows: list[dict[str, Any]] = []
    absent_rows: list[dict[str, Any]] = []
    selected_by_id = {row["task_id"]: row for row in selection["selected"]}
    for task_id in sorted(composed):
        if task_file_bytes is not None and task_id in task_file_bytes:
            task_sha = cast(str, sha256_bytes(task_file_bytes[task_id]))
        else:
            task_sha = cast(str, sha256_bytes(canonical(composed[task_id])))
        acc = accepted[task_id]
        row = {
            "corrected_opening": task_id in selected_by_id,
            "expected_terminal_action": str(acc["expected_terminal_action"]),
            "governed_role": str(acc["governed_role"]),
            "may_enter_gradient": False,
            "measurement_label": str(acc["measurement_label"]),
            "original_task_sha256": str(acc["task_sha256"]),
            "panel": str(acc["panel"]),
            "permanent_eval_only": bool(acc["permanent_eval_only"]),
            "provider_model": EXPECTED_MODEL,
            "request_id": str(acc["request_id"]),
            "semantic_family_id": str(acc["semantic_family_id"]),
            "source_attempt_index": (
                selected_by_id[task_id]["attempt_index"] if task_id in selected_by_id else None
            ),
            "source_attempt_record_sha256": (
                selected_by_id[task_id]["attempt_record_sha256"]
                if task_id in selected_by_id
                else None
            ),
            "task_id": task_id,
            "task_sha256": task_sha,
            "task_type": str(acc["task_type"]),
        }
        if str(acc["panel"]) == "surface_diagnostic":
            surface_rows.append(row)
        else:
            absent_rows.append(row)
    freeze = {
        "absent_tasks": absent_rows,
        "composition": {
            "absent_delegation": EFFECTIVE_ABSENT_COUNT,
            "surface_diagnostic": EFFECTIVE_SURFACE_COUNT,
            "total": EFFECTIVE_PANEL_COUNT,
        },
        "corrected_opening_count": CORRECTIVE_TARGET_COUNT,
        "eval_execution": False,
        "execution_authorized": False,
        "formal_panel_note": (
            f"formal exact-{FORMAL_PANEL_TOTAL} membership uses "
            f"{FORMAL_ABSENT_DELEGATION_COUNT} absent-delegation FWR + held-out Escalate; "
            "surface diagnostic remains non-formal. This freeze makes the 16 absdel rows "
            "mechanically ready for that formal membership under dual-ID style policy."
        ),
        "k8_execution": False,
        "lifetime_provider_calls": LIFETIME_PROVIDER_CALLS_LOCKED,
        "may_enter_gradient": False,
        "program": PROGRAM,
        "provider_calls_new": 0,
        "schema_version": SCHEMA_VERSION,
        "status": "FROZEN_CORRECTED_EFFECTIVE_PANEL_DUAL_ID_100_CPU_ONLY",
        "style_policy_identity": style_policy_identity,
        "style_policy_version": STYLE_POLICY_AMENDMENT_VERSION,
        "surface_tasks": surface_rows,
        "task_id": TASK_ID,
        "untouched_task_count": UNTOUCHED_TASK_COUNT,
    }
    freeze["final_freeze_sha256"] = cast(
        str,
        sha256_bytes(
            canonical({key: value for key, value in freeze.items() if key != "final_freeze_sha256"})
        ),
    )
    return freeze


def finalize_dual_id_100(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    journal_dir: Path | None = None,
    finalized_data_dir: Path | None = None,
    finalized_evidence_dir: Path | None = None,
) -> dict[str, Any]:
    """Write additive dual-ID-100 finalized subtree. No provider calls. No original rewrite."""

    before = frozen_source_hashes()
    _require_live_receipt_binding()
    out_data = finalized_data_dir or default_finalized_data_dir()
    out_evidence = finalized_evidence_dir or default_finalized_evidence_dir()
    journal = journal_dir or default_execution_journal_dir()

    amendment = build_style_policy_amendment()
    decision = build_style_policy_owner_decision_receipt()
    selection = select_amended_candidates_from_journal(data_dir=data_dir, journal_dir=journal)
    composed, task_bytes_map = compose_effective_panel_tasks(selection["selected"])
    uniqueness = _assert_effective_uniqueness_and_t3_disjoint(composed)
    schedules = build_corrected_schedules(composed, task_file_bytes=task_bytes_map)
    accepted_freeze = build_corrected_accepted_freeze(
        composed,
        selection=selection,
        style_policy_identity=str(amendment["style_policy_identity"]),
        task_file_bytes=task_bytes_map,
    )

    # Task files + manifest
    accepted_rows = _accepted_rows()
    task_manifest_rows: list[dict[str, Any]] = []
    for task_id in sorted(task_bytes_map):
        payload = task_bytes_map[task_id]
        task_manifest_rows.append(
            {
                "corrected_opening": task_id in set(corrective_target_ids()),
                "panel": str(accepted_rows[task_id]["panel"]),
                "task_id": task_id,
                "task_path": f"tasks/{task_id}.json",
                "task_sha256": sha256_bytes(payload),
            }
        )

    collision_proof = {
        "effective_panel_count": EFFECTIVE_PANEL_COUNT,
        "may_enter_gradient": False,
        "normalized_opening_uniqueness": uniqueness,
        "program": PROGRAM,
        "schema_version": SCHEMA_VERSION,
        "status": "PASS_EFFECTIVE_28_UNIQUE_AND_T3_144_DISJOINT",
        "style_policy_version": STYLE_POLICY_AMENDMENT_VERSION,
        "t3_row_count": T3_ROW_COUNT,
        "task_id": TASK_ID,
    }
    finalization_report = {
        "absent_count": EFFECTIVE_ABSENT_COUNT,
        "accepted_count": EFFECTIVE_PANEL_COUNT,
        "corrected_opening_count": CORRECTIVE_TARGET_COUNT,
        "eval_executed": False,
        "final_freeze_sha256": accepted_freeze["final_freeze_sha256"],
        "formal_absent_delegation_ready": True,
        "formal_panel_total": FORMAL_PANEL_TOTAL,
        "k8_executed": False,
        "lifetime_provider_calls": LIFETIME_PROVIDER_CALLS_LOCKED,
        "program": PROGRAM,
        "provider_calls_during_finalization": 0,
        "provider_calls_new": 0,
        "schema_version": SCHEMA_VERSION,
        "status": FINALIZED_STATUS,
        "style_policy_identity": amendment["style_policy_identity"],
        "style_policy_version": STYLE_POLICY_AMENDMENT_VERSION,
        "surface_count": EFFECTIVE_SURFACE_COUNT,
        "task_id": TASK_ID,
        "training_exposure": 0,
        "untouched_task_count": UNTOUCHED_TASK_COUNT,
    }
    provider_exposure = {
        "eval_execution": False,
        "k8_execution": False,
        "lifetime_provider_calls": LIFETIME_PROVIDER_CALLS_LOCKED,
        "observed_model": EXPECTED_MODEL,
        "program": PROGRAM,
        "provider_calls_new": 0,
        "schema_version": SCHEMA_VERSION,
        "status": "LOCKED_LIFETIME_22_NO_NEW_PROVIDER_CALLS",
        "task_id": TASK_ID,
        "training_execution": False,
    }
    source_ledger = {
        "corrected_live_policy_identity": CORRECTED_LIVE_POLICY_IDENTITY,
        "entries": {
            **before["files"],
            **before["trees"],
            "phase6/artifacts/plan030_p3_t5_corrective_evidence/owner_provider_authorization_receipt.json": OWNER_LIVE_RECEIPT_SHA256,
            "style_policy_identity": amendment["style_policy_identity"],
        },
        "historical_t5_tasks_tree_sha256": before["trees"][
            "phase6/data/plan030_p3_eval_surfaces_v1/tasks"
        ],
        "lifetime_provider_calls": LIFETIME_PROVIDER_CALLS_LOCKED,
        "program": PROGRAM,
        "provider_calls_new": 0,
        "read_only_historical_sources": True,
        "schema_version": SCHEMA_VERSION,
        "status": "PINNED_DUAL_ID_100_FINALIZE_SOURCES",
        "style_policy_version": STYLE_POLICY_AMENDMENT_VERSION,
        "task_id": TASK_ID,
    }
    secret_no_write = {
        "env_persisted": False,
        "headers_persisted": False,
        "original_t3_t5_bytes_mutated": False,
        "program": PROGRAM,
        "provider_calls_new": 0,
        "secrets_persisted": False,
        "status": "PASS_NO_SECRET_NO_HISTORICAL_MUTATION",
        "task_id": TASK_ID,
    }

    # Write additive tree (write-once; never touches original freezes/journal attempts).
    written: dict[str, str] = {}
    out_data.mkdir(parents=True, exist_ok=True)
    out_evidence.mkdir(parents=True, exist_ok=True)
    tasks_dir = out_data / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    for task_id, payload in task_bytes_map.items():
        written[f"{_relative(tasks_dir)}/{task_id}.json"] = _write_once(
            tasks_dir / f"{task_id}.json", payload
        )

    artifacts: dict[str, bytes] = {
        "style_policy_amendment.json": _json_bytes(amendment),
        "style_policy_owner_decision_receipt.json": _json_bytes(decision),
        "selected_candidate_manifest.json": _json_bytes(selection),
        "task_manifest.jsonl": _jsonl_bytes(task_manifest_rows),
        "accepted_task_freeze.json": _json_bytes(accepted_freeze),
        "finalization_report.json": _json_bytes(finalization_report),
        "k8_schedule_freeze.json": _json_bytes(schedules["k8_schedule_freeze"]),
        "surface_12_k8_schedule.jsonl": _jsonl_bytes(schedules["surface_12_k8_schedule"]),
        "absent_delegation_16_k8_schedule.jsonl": _jsonl_bytes(
            schedules["absent_delegation_16_k8_schedule"]
        ),
        "collision_uniqueness_proof.json": _json_bytes(collision_proof),
        "provider_exposure_report.json": _json_bytes(provider_exposure),
        "source_hash_ledger.json": _json_bytes(source_ledger),
        "secret_no_write_proof.json": _json_bytes(secret_no_write),
    }
    for name, payload in artifacts.items():
        written[f"{_relative(out_data)}/{name}"] = _write_once(out_data / name, payload)
        written[f"{_relative(out_evidence)}/{name}"] = _write_once(out_evidence / name, payload)

    after = frozen_source_hashes()
    if before != after:
        raise P3T5CorrectiveError(
            "historical frozen source hashes changed during dual-ID finalize; fail closed"
        )

    # Confirm original T5 task bytes still present and untouched for one dual-ID sample.
    original_009 = (T5_DATA_DIR / "tasks" / "p3t5_absdel_009.json").read_bytes()
    corrected_009 = (tasks_dir / "p3t5_absdel_009.json").read_bytes()
    if original_009 == corrected_009:
        raise P3T5CorrectiveError("corrected absdel_009 unexpectedly equals historical bytes")
    if file_sha256(T5_DATA_DIR / "tasks" / "p3t5_absdel_009.json") != sha256_bytes(original_009):
        raise P3T5CorrectiveError("historical absdel_009 mutated")

    receipt = {
        "artifact_sha256": dict(sorted(written.items())),
        "corrected_opening_count": CORRECTIVE_TARGET_COUNT,
        "effective_panel_count": EFFECTIVE_PANEL_COUNT,
        "eval_execution": False,
        "final_freeze_sha256": accepted_freeze["final_freeze_sha256"],
        "formal_absent_delegation_ready": True,
        "formal_panel_total": FORMAL_PANEL_TOTAL,
        "k8_execution": False,
        "lifetime_provider_calls": LIFETIME_PROVIDER_CALLS_LOCKED,
        "program": PROGRAM,
        "provider_calls_new": 0,
        "schema_version": SCHEMA_VERSION,
        "status": FINALIZED_STATUS,
        "style_policy_identity": amendment["style_policy_identity"],
        "style_policy_version": STYLE_POLICY_AMENDMENT_VERSION,
        "task_id": TASK_ID,
        "training_execution": False,
        "untouched_task_count": UNTOUCHED_TASK_COUNT,
    }
    receipt_sha = _write_once(out_evidence / "cpu_finalize_receipt.json", _json_bytes(receipt))
    written[f"{_relative(out_evidence)}/cpu_finalize_receipt.json"] = receipt_sha
    return {
        "artifact_sha256": receipt["artifact_sha256"],
        "cpu_finalize_receipt_sha256": receipt_sha,
        "effective_panel_count": EFFECTIVE_PANEL_COUNT,
        "final_freeze_sha256": accepted_freeze["final_freeze_sha256"],
        "lifetime_provider_calls": LIFETIME_PROVIDER_CALLS_LOCKED,
        "provider_calls_new": 0,
        "selected_count": selection["selected_count"],
        "status": FINALIZED_STATUS,
        "style_policy_identity": amendment["style_policy_identity"],
        "style_policy_version": STYLE_POLICY_AMENDMENT_VERSION,
    }


def verify_finalized_dual_id_100(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    journal_dir: Path | None = None,
    finalized_data_dir: Path | None = None,
    finalized_evidence_dir: Path | None = None,
) -> dict[str, Any]:
    """Recompute dual-ID finalized artifacts and fail closed on drift."""

    before = frozen_source_hashes()
    out_data = finalized_data_dir or default_finalized_data_dir()
    out_evidence = finalized_evidence_dir or default_finalized_evidence_dir()
    # Re-run finalize into a temp comparison by rebuilding objects and matching disk.
    _require_live_receipt_binding()
    amendment = build_style_policy_amendment()
    selection = select_amended_candidates_from_journal(data_dir=data_dir, journal_dir=journal_dir)
    composed, task_bytes_map = compose_effective_panel_tasks(selection["selected"])
    uniqueness = _assert_effective_uniqueness_and_t3_disjoint(composed)
    schedules = build_corrected_schedules(composed, task_file_bytes=task_bytes_map)
    accepted_freeze = build_corrected_accepted_freeze(
        composed,
        selection=selection,
        style_policy_identity=str(amendment["style_policy_identity"]),
        task_file_bytes=task_bytes_map,
    )

    for task_id, payload in task_bytes_map.items():
        path = out_data / "tasks" / f"{task_id}.json"
        if not path.is_file() or path.read_bytes() != payload:
            raise P3T5CorrectiveError(f"finalized task drift: {path}")

    expected_files = {
        "style_policy_amendment.json": _json_bytes(amendment),
        "selected_candidate_manifest.json": _json_bytes(selection),
        "accepted_task_freeze.json": _json_bytes(accepted_freeze),
        "k8_schedule_freeze.json": _json_bytes(schedules["k8_schedule_freeze"]),
        "surface_12_k8_schedule.jsonl": _jsonl_bytes(schedules["surface_12_k8_schedule"]),
        "absent_delegation_16_k8_schedule.jsonl": _jsonl_bytes(
            schedules["absent_delegation_16_k8_schedule"]
        ),
        "collision_uniqueness_proof.json": _json_bytes(
            {
                "effective_panel_count": EFFECTIVE_PANEL_COUNT,
                "may_enter_gradient": False,
                "normalized_opening_uniqueness": uniqueness,
                "program": PROGRAM,
                "schema_version": SCHEMA_VERSION,
                "status": "PASS_EFFECTIVE_28_UNIQUE_AND_T3_144_DISJOINT",
                "style_policy_version": STYLE_POLICY_AMENDMENT_VERSION,
                "t3_row_count": T3_ROW_COUNT,
                "task_id": TASK_ID,
            }
        ),
    }
    for name, payload in expected_files.items():
        path = out_data / name
        if not path.is_file() or path.read_bytes() != payload:
            raise P3T5CorrectiveError(f"finalized artifact drift: {path}")
        mirror = out_evidence / name
        if not mirror.is_file() or mirror.read_bytes() != payload:
            raise P3T5CorrectiveError(f"finalized evidence mirror drift: {mirror}")

    # Predicate coverage across full historical 28.
    t5 = load_t5_tasks()
    dual_ids = sorted(tid for tid, task in t5.items() if dual_id_opening_required(task))
    if dual_ids != selection["dual_id_target_ids"]:
        # selection dual ids are only among corrective 18; full panel dual ids may equal
        full_dual = sorted(tid for tid, task in t5.items() if dual_id_opening_required(task))
        if set(selection["dual_id_target_ids"]) - set(full_dual):
            raise P3T5CorrectiveError("dual-id selection not subset of panel dual-id class")
    for tid, task in t5.items():
        cap = opening_max_chars_for_task(task)
        if dual_id_opening_required(task):
            if cap != DUAL_ID_OPENING_MAX_CHARS:
                raise P3T5CorrectiveError(f"dual-id cap drift for {tid}")
        elif cap != DEFAULT_OPENING_MAX_CHARS:
            raise P3T5CorrectiveError(f"default cap drift for {tid}")

    # 101 char rejection on dual-ID target.
    dual_task = t5["p3t5_absdel_009"]
    too_long = "x" * 101
    if evaluate_opening_amended(too_long, dual_task)["valid"]:
        raise P3T5CorrectiveError("dual-id evaluator must reject 101-char openings")

    after = frozen_source_hashes()
    if before != after:
        raise P3T5CorrectiveError("frozen sources changed during finalized verify")
    receipt_path = out_evidence / "cpu_finalize_receipt.json"
    if not receipt_path.is_file():
        raise P3T5CorrectiveError("cpu finalize receipt missing")
    receipt = _read_json(receipt_path)
    if receipt.get("provider_calls_new") != 0:
        raise P3T5CorrectiveError("finalize receipt claims new provider calls")
    if receipt.get("lifetime_provider_calls") != LIFETIME_PROVIDER_CALLS_LOCKED:
        raise P3T5CorrectiveError("finalize receipt lifetime call drift")
    return {
        "dual_id_target_count": len(selection["dual_id_target_ids"]),
        "effective_panel_count": EFFECTIVE_PANEL_COUNT,
        "final_freeze_sha256": accepted_freeze["final_freeze_sha256"],
        "lifetime_provider_calls": LIFETIME_PROVIDER_CALLS_LOCKED,
        "provider_calls_new": 0,
        "selected_count": selection["selected_count"],
        "status": FINALIZED_VERIFY_STATUS,
        "style_policy_identity": amendment["style_policy_identity"],
        "style_policy_version": STYLE_POLICY_AMENDMENT_VERSION,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan 030 P3-T5 corrective CPU packet")
    parser.add_argument(
        "command",
        choices=(
            "audit",
            "build",
            "verify",
            "render-prompts",
            "execute",
            "validate-candidates",
            "finalize-dual-id-100",
            "verify-finalized-dual-id-100",
        ),
    )
    parser.add_argument("candidates", nargs="?", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument("--receipt", type=Path, default=None)
    parser.add_argument("--journal-dir", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    exit_code = 0
    if args.command == "build":
        result: Any = build(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
    elif args.command == "verify":
        result = verify(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
    elif args.command == "render-prompts":
        result = dry_run_render_prompts()
    elif args.command == "execute":
        if args.receipt is None:
            raise P3T5CorrectiveError(f"{EXECUTE_BLOCKED_STATUS}: execute requires --receipt PATH")
        result = execute_corrective(
            args.receipt,
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
            journal_dir=args.journal_dir,
        )
        exit_code = 0 if result.get("status") == EXECUTE_SUCCESS_STATUS else 1
    elif args.command == "validate-candidates":
        if args.candidates is None:
            raise P3T5CorrectiveError("validate-candidates requires a candidate records path")
        result = validate_candidates(args.candidates)
        exit_code = 0 if result["verdict"] == "PASS" else 1
    elif args.command == "finalize-dual-id-100":
        result = finalize_dual_id_100(
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
            journal_dir=args.journal_dir,
        )
    elif args.command == "verify-finalized-dual-id-100":
        result = verify_finalized_dual_id_100(
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
            journal_dir=args.journal_dir,
        )
    else:
        audit = build_current_freeze_audit()
        result = {
            "b1_failing_count": audit["b1_absent_delegation_runtime_observability"][
                "failing_count"
            ],
            "b2_t3_collision_count": audit["b2_final_live_opening_collisions"][
                "t3_collision_count"
            ],
            "b2_within_t5_duplicate_count": audit["b2_final_live_opening_collisions"][
                "within_t5_duplicate_count"
            ],
            "corrective_target_count": CORRECTIVE_TARGET_COUNT,
            "status": audit["status"],
        }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
