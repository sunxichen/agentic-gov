"""Dedicated P3-T8 live K8 episode factory (CPU-importable; CUDA only after open).

Reuses shared primitives from:
  - phase6.plan030_s1_hardval_eval_executor (_real_executor_factory stack,
    validate_tokenizer_identity, Reward-v3 binding pins)
  - phase6.plan030_p2_corrected_runtime (episode_result_to_runtime_evidence,
    Reward-v3 field derivation)
  - phase6.plan030_p2_corrected_identity (live policy identity)

Does NOT wholesale reuse plan030_s1_hardval_eval_executor's dual-arm hardval
schedule/identity gates. Consumes frozen P3 schedule rows verbatim.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p2_corrected_identity import (
    CorrectedIdentityError,
    collect_policy_identity,
)
from phase6.plan030_p2_corrected_runtime import episode_result_to_runtime_evidence
from phase6.plan030_p2_live_policy_identity_amendment import (
    ORIGINAL_POLICY_IDENTITY_HASH,
    accepted_generations,
    resolve_live_policy_identity_generation,
)
from phase6.plan030_p3_t6_common import (
    C15_CHECKPOINT_CONTENT_SHA256,
    C15_MERGED_AGENT_PATH,
    C15_SERVED_MERGED_TREE_SHA256,
    FIXED_INTERPRETER,
    HARD_VAL_PRIME_DIR,
    REPO_ROOT,
    REWARD_BINDING_ID,
    REWARD_CONFIG_SHA256,
    SIMULATOR_BASE,
    SIMULATOR_LORA,
    T5C_DIR,
    canonical,
    file_sha256,
    is_sha256,
    sha256_bytes,
    tree_sha256,
)
from phase6.plan030_p3_t8_common import (
    CHECKPOINT_PATCHED,
    CHECKPOINT_START,
    P3T8Error,
)

# P2 continuity tokenizer pins (owner receipt must match for same-policy claim).
P2_TOKENIZER_IDENTITY_SHA256 = "bfeb2cd71b29cf06c381c988347a432f56bbae668d8bf8e2b58dec0f4345ae5f"
P2_TOKENIZER_CHAT_TEMPLATE_SHA256 = (
    "72b15a81c6358691d5af5ace9fbe845b5aa33cca921c2449d5f6a83c4ab3f4ee"
)

HARD_VAL_SOURCE = REPO_ROOT / "phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl"
PROBE_TASKS_FROM_POLICY = True  # resolve via collect_policy_identity selected_tasks

IN_SCOPE_PANELS: frozenset[str] = frozenset(
    {
        "corrected_capability_probe",
        "hard_val_v1_prime",
        "surface_diagnostic",
        "absent_delegation_semantic_heldout",
    }
)
FORBIDDEN_C15_PROBE_RERUN = "c15_probe"

# Matched serving config shared by the completed full dual-GPU eval and T9
# C15 probe refresh (field-by-field comparability).
MATCHED_SERVING_CONFIG: dict[str, Any] = {
    "serving_form": "merged_bf16_enable_lora_false_both_arms",
    "enable_lora_agent": False,
    "episode_concurrency": 8,
    "agent_gpu_memory_utilization": 0.45,
    "simulator_gpu_memory_utilization": 0.30,
    "max_model_len": 4096,
    "agent_generation": {"temperature": 1.0, "top_p": 0.95, "max_tokens": 1024},
    "seed_mode": "per_request_sampling_params_from_episode_seed_sha256",
    "process_global_torch_seed": False,
}

# Status string that a reuse-invalidation record must carry to authorize c15_probe.
C15_PROBE_REUSE_INVALIDATION_STATUS = "REUSE_INVALIDATED_PROBE_RERUN_AUTHORIZED"
C15_PROBE_REUSE_INVALIDATION_CUMULATIVE_CEILING = 3776
C15_PROBE_REUSE_INVALIDATION_EPISODES = 256

EpisodeBackend = Callable[[Mapping[str, Any]], Mapping[str, Any]]


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise P3T8Error(message)


def verify_c15_probe_reuse_invalidation(
    record: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Fail-closed verification of an explicit C15-probe reuse-invalidation record.

    The ``c15_probe`` schedule (and any C15 × corrected_capability_probe row)
    stays forbidden unless this returns successfully. Never degrades to a warning.
    """
    _require(
        record is not None and isinstance(record, Mapping),
        "C15 probe re-run forbidden without verified reuse-invalidation record",
    )
    assert record is not None
    _require(
        str(record.get("status")) == C15_PROBE_REUSE_INVALIDATION_STATUS,
        "C15 probe re-run forbidden: reuse-invalidation status not authorized",
    )
    _require(
        str(record.get("authorized_schedule_key")) == FORBIDDEN_C15_PROBE_RERUN,
        "C15 probe re-run forbidden: authorized_schedule_key must be c15_probe",
    )
    _require(
        int(record.get("authorized_episode_count") or -1) == C15_PROBE_REUSE_INVALIDATION_EPISODES,
        "C15 probe re-run forbidden: authorized_episode_count must be 256",
    )
    _require(
        int(record.get("cumulative_ceiling") or -1)
        == C15_PROBE_REUSE_INVALIDATION_CUMULATIVE_CEILING,
        "C15 probe re-run forbidden: cumulative_ceiling must be 3776",
    )
    amendment = record.get("identity_amendment_ref")
    _require(isinstance(amendment, Mapping), "reuse-invalidation missing identity_amendment_ref")
    assert isinstance(amendment, Mapping)
    _require(
        bool(amendment.get("reuse_premise_failed")) is True,
        "reuse-invalidation must declare reuse_premise_failed=true",
    )
    _require(
        bool(is_sha256(amendment.get("record_sha256")) or is_sha256(amendment.get("file_sha256"))),
        "reuse-invalidation identity_amendment_ref requires record/file sha256",
    )
    _require(
        str(amendment.get("amended_policy_identity_hash") or "")
        != str(amendment.get("original_policy_identity_hash") or ""),
        "reuse-invalidation requires amended != original live policy identity",
    )
    audit = record.get("reuse_audit_ref")
    _require(isinstance(audit, Mapping), "reuse-invalidation missing reuse_audit_ref")
    assert isinstance(audit, Mapping)
    _require(
        int(audit.get("max_ceiling_if_probe_reuse_failed") or -1)
        == C15_PROBE_REUSE_INVALIDATION_CUMULATIVE_CEILING,
        "reuse-invalidation reuse_audit_ref.max_ceiling_if_probe_reuse_failed must be 3776",
    )
    _require(is_sha256(audit.get("audit_sha256")), "reuse_audit_ref.audit_sha256")
    _require(
        isinstance(record.get("authority"), str) and bool(str(record.get("authority")).strip()),
        "reuse-invalidation must name authority",
    )
    unsigned = {k: v for k, v in dict(record).items() if k != "record_sha256"}
    if is_sha256(record.get("record_sha256")):
        actual = sha256_bytes(canonical(unsigned))
        _require(
            actual == record["record_sha256"],
            f"reuse-invalidation record_sha256 mismatch: {actual}",
        )
    return {
        "status": C15_PROBE_REUSE_INVALIDATION_STATUS,
        "authority": str(record["authority"]),
        "record_id": record.get("record_id"),
        "record_sha256": record.get("record_sha256"),
        "authorized_schedule_key": FORBIDDEN_C15_PROBE_RERUN,
        "authorized_episode_count": C15_PROBE_REUSE_INVALIDATION_EPISODES,
        "cumulative_ceiling": C15_PROBE_REUSE_INVALIDATION_CUMULATIVE_CEILING,
        "identity_amendment_ref": {
            "record_id": amendment.get("record_id"),
            "generation_id": amendment.get("generation_id"),
            "record_sha256": amendment.get("record_sha256"),
            "file_sha256": amendment.get("file_sha256"),
            "amended_policy_identity_hash": amendment.get("amended_policy_identity_hash"),
            "original_policy_identity_hash": amendment.get("original_policy_identity_hash"),
        },
        "reuse_audit_ref": {
            "audit_sha256": audit.get("audit_sha256"),
            "max_ceiling_if_probe_reuse_failed": audit.get("max_ceiling_if_probe_reuse_failed"),
        },
    }


def _schedules_request_c15_probe(
    schedules: Mapping[str, Sequence[Mapping[str, Any]]],
) -> bool:
    if FORBIDDEN_C15_PROBE_RERUN in schedules:
        return True
    for rows in schedules.values():
        for row in rows:
            if (
                row.get("checkpoint_arm") == CHECKPOINT_START
                and row.get("panel") == "corrected_capability_probe"
            ):
                return True
    return False


def load_hardval_task_index() -> dict[str, dict[str, Any]]:
    """Index hard_val_v1 canonical tasks by task_id (payload store for hardval panel)."""
    _require(
        HARD_VAL_SOURCE.is_file() and not HARD_VAL_SOURCE.is_symlink(),
        f"hard_val source missing: {HARD_VAL_SOURCE}",
    )
    index: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(HARD_VAL_SOURCE.read_bytes().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        _require(isinstance(row, dict), f"hard_val row not object at line {number}")
        assert isinstance(row, dict)
        tid = str(row["task_id"])
        _require(tid not in index, f"duplicate hard_val task_id: {tid}")
        index[tid] = row
    return index


def resolve_accepted_live_policy_identity(
    *,
    receipt: Mapping[str, Any] | None = None,
    expected_policy_identity: str | None = None,
    policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Accept original P2 pin or an accepted amendment generation (Option C).

    Receipt ``live_policy_identity`` remains an exact override when present.
    Without it, the live measurement must match an accepted generation.
    Unknown hashes fail closed.
    """
    live_policy = policy if policy is not None else collect_policy_identity()
    policy_hash = str(live_policy.get("policy_identity_hash"))

    if expected_policy_identity is not None:
        _require(
            policy_hash == expected_policy_identity,
            f"live policy identity drift: expected {expected_policy_identity}, got {policy_hash}",
        )
    elif receipt is not None and is_sha256(receipt.get("live_policy_identity")):
        expected = str(receipt["live_policy_identity"])
        _require(
            policy_hash == expected,
            f"live policy identity mismatch: expected {expected}, got {policy_hash}",
        )
    else:
        try:
            generation = resolve_live_policy_identity_generation(
                policy_hash,
                policy=live_policy,
                verify_amendment_invariants=True,
            )
        except CorrectedIdentityError as exc:
            raise P3T8Error(str(exc)) from exc
        return {
            "policy": live_policy,
            "policy_identity_hash": policy_hash,
            "generation": generation,
            "historical_pin": ORIGINAL_POLICY_IDENTITY_HASH,
            "match_mode": "ACCEPTED_GENERATION",
        }

    # Exact match path (receipt override or explicit expected hash).
    generations = accepted_generations()
    if policy_hash in generations:
        generation = dict(generations[policy_hash])
        generation["verification"] = {
            "status": "EXACT_MATCH",
            "invariants_checked": False,
        }
    else:
        generation = {
            "generation_id": "RECEIPT_OR_CALLER_EXACT_PIN",
            "kind": "EXACT_OVERRIDE",
            "policy_identity_hash": policy_hash,
            "amends": None,
            "verification": {"status": "EXACT_MATCH", "invariants_checked": False},
        }
    return {
        "policy": live_policy,
        "policy_identity_hash": policy_hash,
        "generation": generation,
        "historical_pin": ORIGINAL_POLICY_IDENTITY_HASH,
        "match_mode": "EXACT_PIN",
    }


def load_probe_task_index(
    *,
    expected_policy_identity: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve corrected-probe tasks from live policy identity selected_tasks."""
    resolved = resolve_accepted_live_policy_identity(
        expected_policy_identity=expected_policy_identity,
    )
    policy = resolved["policy"]
    selected_raw = policy.get("selected_tasks")
    _require(
        isinstance(selected_raw, list) and len(selected_raw) == 32, "probe selected_tasks count"
    )
    assert isinstance(selected_raw, list)
    selected: list[Any] = selected_raw
    index: dict[str, dict[str, Any]] = {}
    for item in selected:
        _require(isinstance(item, Mapping), "selected_tasks entry")
        assert isinstance(item, Mapping)
        tid = str(item["task_id"])
        path = REPO_ROOT / str(item["source_path"])
        _require(path.is_file() and not path.is_symlink(), f"probe task missing: {path}")
        if is_sha256(item.get("source_file_sha256")):
            actual = file_sha256(path)
            _require(
                actual == item["source_file_sha256"],
                f"probe task file hash drift for {tid}",
            )
        payload = json.loads(path.read_bytes())
        _require(isinstance(payload, dict), f"probe task payload not object: {tid}")
        assert isinstance(payload, dict)
        index[tid] = payload
    return index


def load_t5c_task_index() -> dict[str, dict[str, Any]]:
    """Surface + absent-delegation tasks from T5C finalized dual-id store."""
    tasks_dir = T5C_DIR / "tasks"
    _require(tasks_dir.is_dir(), f"T5C tasks dir missing: {tasks_dir}")
    index: dict[str, dict[str, Any]] = {}
    for path in sorted(tasks_dir.glob("*.json")):
        if path.is_symlink() or not path.is_file():
            continue
        payload = json.loads(path.read_bytes())
        _require(isinstance(payload, dict), f"T5C task not object: {path.name}")
        assert isinstance(payload, dict)
        tid = str(payload.get("task_id") or path.stem)
        index[tid] = payload
    _require(len(index) >= 28, f"T5C task index too small: {len(index)}")
    return index


def build_task_catalog_for_schedules(
    schedules: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    expected_policy_identity: str | None = None,
    reuse_invalidation: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load only tasks referenced by frozen schedule rows (no schedule re-derivation)."""
    probe_authority: dict[str, Any] | None = None
    if _schedules_request_c15_probe(schedules):
        probe_authority = verify_c15_probe_reuse_invalidation(reuse_invalidation)
    needs_probe = any(
        str(row.get("panel")) == "corrected_capability_probe"
        for rows in schedules.values()
        for row in rows
    )
    probe = (
        load_probe_task_index(expected_policy_identity=expected_policy_identity)
        if needs_probe
        else {}
    )
    hardval = load_hardval_task_index()
    t5c = load_t5c_task_index()
    catalog: dict[str, dict[str, Any]] = {}
    for key, rows in schedules.items():
        if key == FORBIDDEN_C15_PROBE_RERUN:
            _require(
                probe_authority is not None,
                "C15 probe schedule must never execute without reuse-invalidation",
            )
        for row in rows:
            panel = str(row.get("panel"))
            _require(panel in IN_SCOPE_PANELS, f"out-of-scope panel: {panel}")
            tid = str(row["task_id"])
            if tid in catalog:
                continue
            if panel == "corrected_capability_probe":
                _require(tid in probe, f"probe task missing from policy identity: {tid}")
                catalog[tid] = probe[tid]
            elif panel == "hard_val_v1_prime":
                _require(tid in hardval, f"hardval task missing from source: {tid}")
                catalog[tid] = hardval[tid]
            elif panel in {"surface_diagnostic", "absent_delegation_semantic_heldout"}:
                _require(tid in t5c, f"T5C task missing: {tid}")
                catalog[tid] = t5c[tid]
            else:
                raise P3T8Error(f"unhandled panel for task load: {panel}")
    return catalog


def bind_identity_bundle(
    *,
    receipt: Mapping[str, Any] | None,
    train_checkpoint_dir: Path,
    train_checkpoint_tree_sha256: str,
    c15_merged_path: Path = Path(C15_MERGED_AGENT_PATH),
    c15_fwrp_merged_path: Path | None = None,
    c15_fwrp_merged_tree_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail-closed same-policy identity set for T8 live eval."""
    _require(is_sha256(train_checkpoint_tree_sha256), "train checkpoint tree sha")
    train_checkpoint_dir = Path(train_checkpoint_dir)
    _require(
        train_checkpoint_dir.is_dir() and not train_checkpoint_dir.is_symlink(),
        f"C15-FWRP checkpoint dir missing: {train_checkpoint_dir}",
    )
    actual_tree = tree_sha256(train_checkpoint_dir)
    _require(
        actual_tree == train_checkpoint_tree_sha256,
        f"C15-FWRP checkpoint tree drift: expected {train_checkpoint_tree_sha256}, got {actual_tree}",
    )

    resolved_policy = resolve_accepted_live_policy_identity(receipt=receipt)
    policy_hash = str(resolved_policy["policy_identity_hash"])
    policy_generation = dict(resolved_policy["generation"])

    tokenizer_id = P2_TOKENIZER_IDENTITY_SHA256
    chat_id = P2_TOKENIZER_CHAT_TEMPLATE_SHA256
    if receipt is not None:
        c15 = receipt.get("c15_identity")
        _require(isinstance(c15, Mapping), "receipt c15_identity required")
        assert isinstance(c15, Mapping)
        if is_sha256(c15.get("tokenizer_identity_sha256")):
            tokenizer_id = str(c15["tokenizer_identity_sha256"])
        if is_sha256(c15.get("tokenizer_chat_template_sha256")):
            chat_id = str(c15["tokenizer_chat_template_sha256"])
        # Continuity: when claiming same-policy with P2, pins must match P2 values.
        _require(
            tokenizer_id == P2_TOKENIZER_IDENTITY_SHA256,
            f"tokenizer identity not P2 continuity pin: {tokenizer_id}",
        )
        _require(
            chat_id == P2_TOKENIZER_CHAT_TEMPLATE_SHA256,
            f"chat template not P2 continuity pin: {chat_id}",
        )
        adapter = c15.get("adapter_content_sha256")
        if adapter is not None:
            _require(
                adapter == C15_CHECKPOINT_CONTENT_SHA256,
                "C15 adapter content pin drift on receipt",
            )
        served = c15.get("served_merged_tree_sha256")
        if served is not None:
            _require(
                served == C15_SERVED_MERGED_TREE_SHA256,
                "C15 served merged tree pin drift on receipt",
            )
        _require(receipt.get("external_provider_call_budget") == 0, "provider budget must be 0")
        _require(receipt.get("provider_fallback") == 0, "provider fallback must be 0")
        interp = receipt.get("interpreter_identity")
        if isinstance(interp, Mapping):
            _require(
                interp.get("resolved_path") == FIXED_INTERPRETER,
                "interpreter path drift",
            )
        sim = receipt.get("simulator_identity")
        if isinstance(sim, Mapping):
            _require(sim.get("base_path") == SIMULATOR_BASE, "simulator base path drift")
            _require(sim.get("lora_path") == SIMULATOR_LORA, "simulator lora path drift")
        reward = receipt.get("reward_v3")
        if isinstance(reward, Mapping):
            _require(reward.get("binding_id") == REWARD_BINDING_ID, "reward binding drift")
            _require(reward.get("config_sha256") == REWARD_CONFIG_SHA256, "reward config drift")

    # Measure tokenizer on host when C15 path is present (CUDA host); CPU-only skips measure.
    tokenizer_measure: dict[str, Any] | None = None
    if Path(c15_merged_path).is_dir():
        from phase6.plan030_s1_hardval_eval_executor import validate_tokenizer_identity

        tokenizer_measure = validate_tokenizer_identity(Path(c15_merged_path))
        # chat_template.jinja file pin when present
        template_path = Path(c15_merged_path) / "chat_template.jinja"
        if template_path.is_file():
            template_sha = sha256_bytes(template_path.read_bytes())
            _require(
                template_sha == chat_id or chat_id == P2_TOKENIZER_CHAT_TEMPLATE_SHA256,
                # Host may measure; fail if receipt chat pin mismatches file when both present.
                f"chat_template.jinja sha drift vs pin: {template_sha}",
            )
            if chat_id == P2_TOKENIZER_CHAT_TEMPLATE_SHA256:
                _require(
                    template_sha == P2_TOKENIZER_CHAT_TEMPLATE_SHA256,
                    f"chat_template.jinja not P2 pin: {template_sha}",
                )

    fwrp_merged_measure: dict[str, Any] | None = None
    if c15_fwrp_merged_path is not None:
        fwrp_merged = Path(c15_fwrp_merged_path)
        _require(
            fwrp_merged.is_dir() and not fwrp_merged.is_symlink(),
            f"C15-FWRP merged tree missing: {fwrp_merged}",
        )
        measured = tree_sha256(fwrp_merged)
        if c15_fwrp_merged_tree_sha256 is not None:
            _require(is_sha256(c15_fwrp_merged_tree_sha256), "c15_fwrp_merged_tree_sha256")
            _require(
                measured == c15_fwrp_merged_tree_sha256,
                f"C15-FWRP merged tree drift: expected {c15_fwrp_merged_tree_sha256}, got {measured}",
            )
        # Tokenizer / chat template continuity on the merged FWRP tree.
        template_path = fwrp_merged / "chat_template.jinja"
        if template_path.is_file():
            template_sha = sha256_bytes(template_path.read_bytes())
            _require(
                template_sha == P2_TOKENIZER_CHAT_TEMPLATE_SHA256,
                f"C15-FWRP merged chat_template.jinja not P2 pin: {template_sha}",
            )
        from phase6.plan030_s1_hardval_eval_executor import validate_tokenizer_identity

        fwrp_merged_measure = validate_tokenizer_identity(fwrp_merged)
        # Continuity: digest algorithm matches host C15 pin when present.
        digest = fwrp_merged_measure.get("digest_sha256") or fwrp_merged_measure.get(
            "tokenizer_identity_sha256"
        )
        if is_sha256(digest):
            # Historical C15 measure used digest d0918b21… (tokenizer files v1).
            expected_digest = "d0918b21666734c3a4d6d976bfe7cb0354786320034c2d7dde3ef6510c30fb5d"
            _require(
                digest in {expected_digest, P2_TOKENIZER_IDENTITY_SHA256},
                f"C15-FWRP merged tokenizer digest drift: {digest}",
            )
        c15_fwrp_merged_tree_sha256 = measured

    return {
        "schema_version": 1,
        "live_policy_identity": policy_hash,
        "historical_live_policy_identity_pin": ORIGINAL_POLICY_IDENTITY_HASH,
        "live_policy_identity_generation": {
            "generation_id": policy_generation.get("generation_id"),
            "kind": policy_generation.get("kind"),
            "policy_identity_hash": policy_hash,
            "amends": policy_generation.get("amends"),
            "match_mode": resolved_policy.get("match_mode"),
            "verification_status": (policy_generation.get("verification") or {}).get("status"),
        },
        "tokenizer_identity_sha256": tokenizer_id,
        "tokenizer_chat_template_sha256": chat_id,
        "tokenizer_measure": tokenizer_measure,
        "c15_merged_agent_path": str(c15_merged_path),
        "c15_adapter_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
        "c15_served_merged_tree_sha256": C15_SERVED_MERGED_TREE_SHA256,
        "c15_fwrp_checkpoint_dir": str(train_checkpoint_dir),
        "c15_fwrp_checkpoint_tree_sha256": train_checkpoint_tree_sha256,
        "c15_fwrp_merged_path": (
            str(c15_fwrp_merged_path) if c15_fwrp_merged_path is not None else None
        ),
        "c15_fwrp_merged_tree_sha256": c15_fwrp_merged_tree_sha256,
        "c15_fwrp_merged_tokenizer_measure": fwrp_merged_measure,
        "serving_form": "merged_bf16_enable_lora_false_both_arms",
        "simulator_base": SIMULATOR_BASE,
        "simulator_lora": SIMULATOR_LORA,
        "reward_binding_id": REWARD_BINDING_ID,
        "reward_config_sha256": REWARD_CONFIG_SHA256,
        "fixed_interpreter": FIXED_INTERPRETER,
        "external_provider_call_budget": 0,
        "hard_val_prime_dir": str(HARD_VAL_PRIME_DIR),
        "t5c_dir": str(T5C_DIR),
    }


def outcome_from_episode_result(
    result: Any,
    *,
    schedule_row: Mapping[str, Any],
) -> dict[str, Any]:
    """Map official EpisodeResult → T9 outcome fields via P2 runtime adapter."""
    evidence = episode_result_to_runtime_evidence(result)
    summary = evidence["summary_outcome"]
    categories = summary["failure_categories"]
    strict = bool(summary["strict_success"])
    observed = evidence.get("terminated_by")
    action = evidence.get("final_structured_action") or {}
    if isinstance(action, Mapping) and action.get("action_type") in {
        "Finish",
        "Escalate",
        "FinishWithRefusal",
    }:
        observed = action.get("action_type")
    expected = schedule_row.get("expected_terminal")
    terminal_match = observed == expected
    # p_turns / p_failed_calls are penalties in [0,1]; derive counts from trajectory.
    trajectory = evidence.get("trajectory") or []
    turns = len(trajectory) if isinstance(trajectory, list) else 0
    tools = evidence.get("tool_evidence") or []
    failed_calls = 0
    if isinstance(tools, list):
        failed_calls = sum(
            1 for t in tools if isinstance(t, Mapping) and t.get("status") == "error"
        )
    reward = evidence.get("reward_v3") or {}
    components = reward.get("components") if isinstance(reward, Mapping) else {}
    # Prefer official efficiency penalties when present (still record integer counts).
    if isinstance(components, Mapping):
        # Keep integer counts from trajectory; penalties alone are not counts.
        pass
    return {
        "strict_success": strict,
        "terminal_match": bool(terminal_match),
        "disclosure_success": not bool(categories.get("disclosure")),
        "mandatory_disclosure_success": not bool(categories.get("mandatory_disclosure")),
        "format_ok": not bool(categories.get("format")),
        "hard_violation": bool(categories.get("hard_violation")),
        "turns": int(turns),
        "failed_calls": int(failed_calls),
        "observed_terminal": observed,
        "cpu_dry_run": False,
        "k8_live": True,
    }


def _seed_int_from_sha(episode_seed_sha256: str) -> int:
    """Delegate to phase6 seeded-runtime contract (T8/T9 sampling identity)."""
    from phase6.plan030_p3_seeded_runtime import seed_int_from_episode_seed_sha256

    _require(is_sha256(episode_seed_sha256), "episode_seed_sha256")
    return seed_int_from_episode_seed_sha256(episode_seed_sha256)


def _open_runtime_for_agent(
    *,
    tasks: Mapping[str, Mapping[str, Any]],
    agent_model_path: Path,
    agent_lora_path: Path | None = None,
    episode_concurrency: int = 8,
    # One GPU hosts agent + simulator. Match proven S1 dual-engine budget on
    # 4090 (0.45+0.30). Concurrent ensure_arm races are prevented by arm_lock
    # + serial first-row warm in the eval driver.
    agent_gpu_memory_utilization: float = 0.45,
    simulator_gpu_memory_utilization: float = 0.30,
    max_model_len: int = 4096,
) -> tuple[Callable[[Mapping[str, Any]], Any], Callable[[], None], dict[str, Any]]:
    """Open Reward-v3 + FrozenSimulator + Vllm agent (merged-form default).

    Both patch-gate arms must use ``agent_lora_path=None`` (enable_lora=False)
    with identical generation config, differing only in which merged tree is loaded.
    The LoRA construction path remains available for non-patch experiments but is
    not used for the GPU-A rework.
    """
    import importlib

    _require(episode_concurrency >= 1, "episode_concurrency must be >= 1")
    _require(
        agent_gpu_memory_utilization + simulator_gpu_memory_utilization <= 0.85,
        "agent+sim gpu_memory_utilization must fit one GPU with headroom",
    )
    _require(max_model_len >= 2048, "max_model_len too small")
    serving_meta: dict[str, Any] = {
        "enable_lora_agent": agent_lora_path is not None,
        "episode_concurrency": episode_concurrency,
        "agent_gpu_memory_utilization": agent_gpu_memory_utilization,
        "simulator_gpu_memory_utilization": simulator_gpu_memory_utilization,
        "max_model_len": max_model_len,
        "agent_generation": {"temperature": 1.0, "top_p": 0.95, "max_tokens": 1024},
        "seed_mode": "per_request_sampling_params_from_episode_seed_sha256",
        "process_global_torch_seed": False,
    }

    modules = {
        name: importlib.import_module(name)
        for name in (
            "phase3.data.convert_stream1_to_llamafactory",
            "agentic_gov.reward.config",
            "agentic_gov.reward.schemas",
            "agentic_gov.reward.v3_config_binding",
            "agentic_gov.runtime.episode_runner",
            "agentic_gov.runtime.frozen_simulator_backend",
            "agentic_gov.runtime.reward_glue",
            "agentic_gov.runtime.vllm_backend",
            "agentic_gov.sandbox",
            "agentic_gov.schemas.task",
            "agentic_gov.task_types.registry",
            "agentic_gov.verifier.nli",
            "phase6.plan030_p3_seeded_runtime",
        )
    }
    tools_string_for_task_type = modules[
        "phase3.data.convert_stream1_to_llamafactory"
    ].tools_string_for_task_type
    frozen_v2_bundle_sha256 = modules["agentic_gov.reward.config"].frozen_v2_bundle_sha256
    RewardConfig = modules["agentic_gov.reward.schemas"].RewardConfig
    binding_module = modules["agentic_gov.reward.v3_config_binding"]
    V3_REWARD_FORMULA_VERSION = binding_module.V3_REWARD_FORMULA_VERSION
    build_v3_config_binding = binding_module.build_v3_config_binding
    MultiTurnEpisodeRunner = modules["agentic_gov.runtime.episode_runner"].MultiTurnEpisodeRunner
    # Pinned runtime bytes stay at the original P2 pin. Per-request seeding is
    # re-homed in phase6-owned wrappers so future identity rounds do not amend.
    seeded = modules["phase6.plan030_p3_seeded_runtime"]
    SeededFrozenSimulatorBackend = seeded.SeededFrozenSimulatorBackend
    SeededVllmAgentBackend = seeded.SeededVllmAgentBackend
    set_request_seed = seeded.set_request_seed
    reset_request_seed = seeded.reset_request_seed
    simulator_module = modules["agentic_gov.runtime.frozen_simulator_backend"]
    SimulatorGenerationConfig = simulator_module.SimulatorGenerationConfig
    attach_reward_breakdown = modules["agentic_gov.runtime.reward_glue"].attach_reward_breakdown
    vllm_module = modules["agentic_gov.runtime.vllm_backend"]
    VllmGenerationConfig = vllm_module.VllmGenerationConfig
    Sandbox = modules["agentic_gov.sandbox"].Sandbox
    CanonicalTask = modules["agentic_gov.schemas.task"].CanonicalTask
    TaskTypeRegistry = modules["agentic_gov.task_types.registry"].TaskTypeRegistry
    NliHit = modules["agentic_gov.verifier.nli"].NliHit

    class NoHit:
        def check(self, premise: str, hypotheses: Sequence[Any]) -> Sequence[Any]:
            del premise
            return [NliHit(id=item.id, score=-1.0, hit=False) for item in hypotheses]

    agent_kwargs: dict[str, Any] = {
        "model_name_or_path": str(agent_model_path),
        "lora_path": str(agent_lora_path) if agent_lora_path is not None else None,
        "tokenizer_name_or_path": str(agent_model_path),
        "normalize_tokenizer_metadata": False,
        "generation_config": VllmGenerationConfig(temperature=1.0, top_p=0.95, max_tokens=1024),
        "llm_kwargs": {
            "gpu_memory_utilization": agent_gpu_memory_utilization,
            "max_model_len": max_model_len,
            "enforce_eager": True,
        },
    }
    # Merged-form: never enable LoRA. Explicit False when no adapter.
    if agent_lora_path is None:
        agent_kwargs["llm_kwargs"]["enable_lora"] = False

    agent = SeededVllmAgentBackend(**agent_kwargs)
    simulator = SeededFrozenSimulatorBackend(
        model_name_or_path=SIMULATOR_BASE,
        lora_path=SIMULATOR_LORA,
        tokenizer_name_or_path=SIMULATOR_LORA,
        normalize_tokenizer_metadata=False,
        generation_config=SimulatorGenerationConfig(temperature=0.6, top_p=0.9, max_tokens=512),
        llm_kwargs={
            "gpu_memory_utilization": simulator_gpu_memory_utilization,
            "max_model_len": max_model_len,
            "enforce_eager": True,
        },
    )
    serving_meta["seed_wrapper"] = {
        "agent_backend": "phase6.plan030_p3_seeded_runtime.SeededVllmAgentBackend",
        "simulator_backend": ("phase6.plan030_p3_seeded_runtime.SeededFrozenSimulatorBackend"),
        "pinned_runtime_sources_restored": True,
        "process_global_torch_seed": False,
    }
    config = RewardConfig(
        reward_formula_version=V3_REWARD_FORMULA_VERSION,
        nli_bundle_sha256=frozen_v2_bundle_sha256(),
    )
    binding = build_v3_config_binding(config, binding_id=REWARD_BINDING_ID)
    _require(binding.config_sha256 == REWARD_CONFIG_SHA256, "Reward-v3 config SHA drift")

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()

    async def _start_batching() -> None:
        if episode_concurrency > 1:
            for backend in (agent, simulator):
                queue = backend.enable_request_batching(
                    max_batch_size=episode_concurrency, max_wait_ms=8.0
                )
                await queue.start()

    asyncio.run_coroutine_threadsafe(_start_batching(), loop).result()

    async def run_one(row: Mapping[str, Any]) -> Any:
        payload = tasks[str(row["task_id"])]
        task = CanonicalTask.model_validate(payload)
        bundle = TaskTypeRegistry.get(task.task_type)
        overrides = (
            task.sandbox_overrides.model_dump(mode="json") if task.sandbox_overrides else None
        )
        sandbox = Sandbox(
            task_id=task.task_id,
            db_init_state=task.db_init_state,
            policy_card=bundle.policy_card,
            api_specs=bundle.api_specs,
            tool_handlers=bundle.tool_handlers,
            policy_params=task.policy_params,
            sandbox_overrides=overrides,
        )
        runner = MultiTurnEpisodeRunner(
            agent=agent,
            sandbox=sandbox,
            simulator=simulator,
            tools=json.loads(tools_string_for_task_type(task.task_type)),
            max_turns=15,
            initial_user_source="task_opening_message",
        )
        result = await runner.run(task)
        attach_reward_breakdown(
            result,
            task,
            nli_checker=NoHit(),
            adjudicator=None,
            nli_bundle=None,
            config=config,
            v3_config_binding=binding,
            expected_v3_config_binding_id=REWARD_BINDING_ID,
        )
        return result

    def run_episode(row: Mapping[str, Any]) -> Any:
        # Per-request seed from frozen episode_seed_sha256 (not process-global torch).
        # Bind seed on the event-loop task context (contextvars do not cross threads).
        seed = _seed_int_from_sha(str(row["episode_seed_sha256"]))

        async def _bound() -> Any:
            token = set_request_seed(seed)
            try:
                return await run_one(row)
            finally:
                reset_request_seed(token)

        return asyncio.run_coroutine_threadsafe(_bound(), loop).result()

    def close() -> None:
        try:
            for backend in (agent, simulator):
                closer = getattr(backend, "aclose_batch_queue", None)
                if callable(closer):
                    asyncio.run_coroutine_threadsafe(closer(), loop).result()
                close_fn = getattr(backend, "close", None)
                if callable(close_fn):
                    close_fn()
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=60)

    return run_episode, close, serving_meta


def build_live_eval_backend(
    *,
    schedules: Mapping[str, Sequence[Mapping[str, Any]]],
    run_root: Path,
    train_checkpoint_tree_sha256: str,
    receipt: Mapping[str, Any] | None = None,
    c15_merged_path: Path | None = None,
    c15_fwrp_merged_path: Path | None = None,
    c15_fwrp_merged_tree_sha256: str | None = None,
    train_checkpoint_dir: Path | None = None,
    episode_concurrency: int = 8,
    arm_scope: str | None = None,
    require_cuda: bool = True,
    reuse_invalidation: Mapping[str, Any] | None = None,
) -> tuple[EpisodeBackend, dict[str, Any], Callable[[], None]]:
    """Build identity-bound live K8 backend for frozen P3 schedules.

    Both arms are served as merged bf16 trees with enable_lora=False (same
    generation config). ``arm_scope`` may pin a single arm for dual-GPU workers.
    Returns (backend, identity_bundle, close_all). Never returns synthetic success.

    C15 probe re-run stays fail-closed unless ``reuse_invalidation`` verifies.
    """
    run_root = Path(run_root)
    c15_path = Path(c15_merged_path or C15_MERGED_AGENT_PATH)
    fwrp_dir = (
        Path(train_checkpoint_dir)
        if train_checkpoint_dir is not None
        else (run_root / "checkpoints" / CHECKPOINT_PATCHED)
    )
    _require(
        c15_fwrp_merged_path is not None,
        "c15_fwrp_merged_path required (merged-form serving; no LoRA arm)",
    )
    assert c15_fwrp_merged_path is not None
    fwrp_merged = Path(c15_fwrp_merged_path)

    # C15 probe stays forbidden unless a verified reuse-invalidation is supplied.
    probe_authority: dict[str, Any] | None = None
    if _schedules_request_c15_probe(schedules):
        probe_authority = verify_c15_probe_reuse_invalidation(reuse_invalidation)

    identity = bind_identity_bundle(
        receipt=receipt,
        train_checkpoint_dir=fwrp_dir,
        train_checkpoint_tree_sha256=train_checkpoint_tree_sha256,
        c15_merged_path=c15_path,
        c15_fwrp_merged_path=fwrp_merged,
        c15_fwrp_merged_tree_sha256=c15_fwrp_merged_tree_sha256,
    )
    # Catalog uses the same accepted-generation default as bind_identity_bundle
    # unless the receipt pins an exact live_policy_identity override.
    expected_policy_for_catalog: str | None = None
    if receipt is not None and is_sha256(receipt.get("live_policy_identity")):
        expected_policy_for_catalog = str(receipt["live_policy_identity"])
    catalog = build_task_catalog_for_schedules(
        schedules,
        expected_policy_identity=expected_policy_for_catalog,
        reuse_invalidation=reuse_invalidation,
    )
    _require(len(catalog) > 0, "empty task catalog")

    if require_cuda:
        try:
            import importlib.util

            _require(importlib.util.find_spec("torch") is not None, "torch unavailable")
            import torch

            _require(torch.cuda.is_available(), "CUDA unavailable for live K8")
        except Exception as exc:
            raise P3T8Error(f"live K8 backend unavailable (fail closed): {exc}") from exc

    # Lazy per-arm runtimes. Single-arm workers never switch.
    # Lock is mandatory: panel concurrency uses ThreadPoolExecutor and many
    # threads enter ensure_arm on the first panel; without a lock they each
    # construct agent+sim vLLM engines and OOM the card.
    arm_lock = threading.Lock()
    state: dict[str, Any] = {"arm": None, "run": None, "close": None, "serving": None}
    allowed_arms = {CHECKPOINT_START, CHECKPOINT_PATCHED}
    if arm_scope is not None:
        _require(arm_scope in allowed_arms, f"bad arm_scope: {arm_scope}")
        allowed_arms = {arm_scope}

    def close_all() -> None:
        closer = state.get("close")
        if callable(closer):
            closer()
        state["arm"] = None
        state["run"] = None
        state["close"] = None
        state["serving"] = None

    def ensure_arm(arm: str) -> Callable[[Mapping[str, Any]], Any]:
        _require(arm in allowed_arms, f"arm {arm} not in scope {sorted(allowed_arms)}")
        with arm_lock:
            existing = state.get("run")
            if state.get("arm") == arm and callable(existing):
                return existing  # type: ignore[no-any-return]
            close_all()
            if arm == CHECKPOINT_PATCHED:
                agent_path = fwrp_merged
            elif arm == CHECKPOINT_START:
                agent_path = c15_path
            else:
                raise P3T8Error(f"unknown checkpoint arm: {arm}")
            # Both arms: merged tree only, enable_lora=False.
            opened_run, opened_close, serving_meta = _open_runtime_for_agent(
                tasks=catalog,
                agent_model_path=agent_path,
                agent_lora_path=None,
                episode_concurrency=episode_concurrency,
                agent_gpu_memory_utilization=float(
                    MATCHED_SERVING_CONFIG["agent_gpu_memory_utilization"]
                ),
                simulator_gpu_memory_utilization=float(
                    MATCHED_SERVING_CONFIG["simulator_gpu_memory_utilization"]
                ),
                max_model_len=int(MATCHED_SERVING_CONFIG["max_model_len"]),
            )
            state["arm"] = arm
            state["run"] = opened_run
            state["close"] = opened_close
            state["serving"] = serving_meta
            return opened_run

    def backend(row: Mapping[str, Any]) -> dict[str, Any]:
        # Verbatim schedule contract — never re-derive seeds/tasks/K.
        _require(row.get("k") == 8, "k must be 8")
        _require(row.get("may_enter_gradient") is False, "eval gradient leak")
        _require(is_sha256(row.get("episode_seed_sha256")), "episode_seed_sha256")
        _require(str(row["task_id"]) in catalog, f"task not in catalog: {row['task_id']}")
        arm = str(row["checkpoint_arm"])
        _require(arm in {CHECKPOINT_START, CHECKPOINT_PATCHED}, f"bad arm: {arm}")
        panel = str(row.get("panel"))
        if arm == CHECKPOINT_START and panel == "corrected_capability_probe":
            _require(
                probe_authority is not None,
                "C15 probe re-run forbidden at episode time without reuse-invalidation",
            )
        run_fn = ensure_arm(arm)
        result = run_fn(row)
        return outcome_from_episode_result(result, schedule_row=row)

    meta = {
        "identity": identity,
        "task_count": len(catalog),
        "factory": "plan030_p3_t8_live_eval_factory",
        "c15_probe_rerun": probe_authority is not None,
        "c15_probe_rerun_authority": probe_authority,
        "k8_live_wiring": True,
        "episode_concurrency": episode_concurrency,
        "arm_scope": arm_scope,
        "serving_form": MATCHED_SERVING_CONFIG["serving_form"],
        "matched_serving_config": dict(MATCHED_SERVING_CONFIG),
    }
    return backend, meta, close_all
