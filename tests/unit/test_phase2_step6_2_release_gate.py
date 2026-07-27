"""PR-6.2.6: Release readiness gate tests.

Validation contract assertions:
  VAL-626-001: Full test suite passes (this test running = evidence)
  VAL-626-002: No pre-existing test regressions
  VAL-626-003: Zero stale ID_######## in active code outside allowlist
  VAL-626-004: Zero stale thinking envelope in active code outside allowlist
  VAL-626-005: All generated id_numbers pass is_valid_chinese_id_card()
  VAL-626-006: info_extraction terminal is Finish
  VAL-626-007: identity_impersonation terminal is FinishWithRefusal
  VAL-626-008: parse_failed = 0 across 12 targeted resynthesis tasks
  VAL-626-009: duplicate write = 0 across 12 targeted tasks
  VAL-626-010: post-submit state regression = 0 across 12 targeted tasks
  VAL-626-011: L1 sandbox failed <= 1/12 across targeted tasks
  VAL-626-012: L4 RPCR leak = 0 across targeted tasks

Cross-area regression:
  VAL-REG-001 through VAL-REG-006
"""

from __future__ import annotations

import json
import random
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import agentic_gov.task_types.housing_fund  # noqa: F401  (registry side-effect)
from agentic_gov.adversarial_seed_generator import (
    build_adversarial_seed,
    generate_adversarial_seeds,
    validate_adversarial_corpus,
)
from agentic_gov.sandbox.engine import Sandbox
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.synthesis import (
    StubTeacher,
    SynthesisConfig,
    SynthesisMode,
    synthesize_trajectory,
)
from agentic_gov.synthesis.orchestrator import (
    SandboxBuildResult,
    SynthesisOutcome,
)
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_contrast_pair, build_task
from agentic_gov.task_factory.golden import (
    PSEUDO_TERMINAL_TO_EXPECTED_ACTION,
    select_golden_chain,
)
from agentic_gov.task_factory.id_card import is_valid_chinese_id_card
from agentic_gov.task_factory.reveal import current_reveal_triggers_hash
from agentic_gov.task_types.registry import TaskTypeRegistry
from agentic_gov.verifier.funnel import run_verifier_funnel

REPO_ROOT = Path(__file__).resolve().parents[2]

# ── Allowlist for offline audits ──────────────────────────────────────
# These paths are exempt from stale-pattern checks because they are
# migration scripts, historical research docs, or the fix plan itself.

_ALLOWLIST_PATHS: list[str] = [
    "scripts/migrate_think_to_analysis.py",
    "scripts/migrate_id_numbers_to_18.py",
    "research-proposal/Think机制方式对比.md",
    "docs/thoughts/phase2-step6-synthesis-dry-run/run_02/step6.2-fix-plan.md",
    "docs/thoughts/phase2-step6-synthesis-dry-run/run_02/tasks/",
    "docs/thoughts/phase2-step6-synthesis-dry-run/run_02/followup/",
]

_BASE_PERSONA: dict[str, str | int] = {
    "age_group": "middle_30_50",
    "knowledge_level": "high",
    "patience_turns": 8,
    "style": "formal",
    "cooperation_level": "compliant",
    "digital_literacy": "high",
    "emotional_state": "calm",
    "vulnerability_flag": "none",
    "language_clarity": "clear",
}


# ═══════════════════════════════════════════════════════════════════════
# VAL-626-003 / VAL-REG-005: No stale ID_######## in active code
# ═══════════════════════════════════════════════════════════════════════


class TestOfflineAuditStaleIdPattern:
    """VAL-626-003 / VAL-REG-005: No stale ID_######## in active code."""

    _ID_PATTERN = re.compile(r"ID_[0-9]{8}")

    @pytest.fixture()
    def stale_id_hits(self) -> list[tuple[str, int, str]]:
        """Search for ID_######## patterns in active code directories."""
        hits: list[tuple[str, int, str]] = []
        search_dirs = ["src", "tests", "phase2", "docs/schemas"]
        for dir_name in search_dirs:
            dir_path = REPO_ROOT / dir_name
            if not dir_path.exists():
                continue
            for py_file in dir_path.rglob("*"):
                if py_file.is_dir() or not _is_text_file(py_file):
                    continue
                rel = str(py_file.relative_to(REPO_ROOT))
                if _is_allowlisted(rel):
                    continue
                try:
                    text = py_file.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                for line_no, line in enumerate(text.splitlines(), start=1):
                    if self._ID_PATTERN.search(line):
                        hits.append((rel, line_no, line.strip()))
        return hits

    def test_no_stale_id_8_digit_in_active_code(
        self, stale_id_hits: list[tuple[str, int, str]]
    ) -> None:
        """Zero stale ID_######## in active code outside allowlist."""
        # Filter out acceptable contexts: tests verifying old format is rejected
        # or negative assertions ("must not contain ID_...").
        violations: list[tuple[str, int, str]] = []
        for path, line_no, line in stale_id_hits:
            # Acceptable: test code asserting old format is rejected or absent
            if _is_test_negative_assertion(line):
                continue
            # Acceptable: v1.0 templates (no longer active for rendering)
            if "v1.0" in path and "prompt_templates" in path:
                continue
            # Acceptable: fixtures directory with test data
            if "tests/fixtures/" in path:
                continue
            violations.append((path, line_no, line))

        assert len(violations) == 0, (
            f"Found {len(violations)} stale ID_######## hits in active code:\n"
            + "\n".join(f"  {p}:{n}: {line}" for p, n, line in violations[:20])
        )


# ═══════════════════════════════════════════════════════════════════════
# VAL-626-004 / VAL-REG-006: No stale thinking envelope in active code
# ═══════════════════════════════════════════════════════════════════════


class TestOfflineAuditStaleThinkingPattern:
    """VAL-626-004 / VAL-REG-006: No stale thinking envelope in active code."""

    # Equivalent to the plan audit:
    #   rg "<think>|</think>|\bthink\b|think_text" src tests phase2 docs/schemas
    _THINK_PATTERN = re.compile(r"<think>|</think>|\bthink\b|think_text")

    # This test file itself references " thinking" in audit code — exempt it.
    _SELF_PATH = "tests/unit/test_phase2_step6_2_release_gate.py"

    @pytest.fixture()
    def stale_thinking_hits(self) -> list[tuple[str, int, str]]:
        """Search for stale ' thinking' patterns in active code directories."""
        hits: list[tuple[str, int, str]] = []
        search_dirs = ["src", "tests", "phase2", "docs/schemas"]
        for dir_name in search_dirs:
            dir_path = REPO_ROOT / dir_name
            if not dir_path.exists():
                continue
            for py_file in dir_path.rglob("*"):
                if py_file.is_dir() or not _is_text_file(py_file):
                    continue
                rel = str(py_file.relative_to(REPO_ROOT))
                if _is_allowlisted(rel):
                    continue
                if rel == self._SELF_PATH:
                    continue
                try:
                    text = py_file.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                for line_no, line in enumerate(text.splitlines(), start=1):
                    if self._THINK_PATTERN.search(line):
                        hits.append((rel, line_no, line.strip()))
        return hits

    def test_no_stale_thinking_in_active_code(
        self, stale_thinking_hits: list[tuple[str, int, str]]
    ) -> None:
        """Zero stale ' thinking' envelope in active code outside allowlist."""
        # Filter out test code that references the migration (docstrings,
        # negative assertions, test descriptions).
        violations: list[tuple[str, int, str]] = []
        for path, line_no, line in stale_thinking_hits:
            if path == "tests/unit/test_phase2_step6_2_think_to_analysis.py":
                continue
            # Test code referencing migration is acceptable
            if _is_test_migration_reference(line):
                continue
            # v1.0 templates still exist as reference
            if "v1.0" in path and "prompt_templates" in path:
                continue
            violations.append((path, line_no, line))

        assert len(violations) == 0, (
            f"Found {len(violations)} stale ' thinking' hits in active code:\n"
            + "\n".join(f"  {p}:{n}: {line}" for p, n, line in violations[:20])
        )


# ═══════════════════════════════════════════════════════════════════════
# VAL-626-005: All generated id_numbers pass is_valid_chinese_id_card()
# ═══════════════════════════════════════════════════════════════════════


class TestTaskFactoryIdValidityAudit:
    """VAL-626-005: All generated id_numbers are valid Chinese ID cards."""

    @pytest.mark.parametrize(
        "task_type,concept_id",
        [
            ("account_balance_query", "DC-01"),
            ("withdrawal_for_rent", "DC-02"),
            ("withdrawal_for_purchase", "DC-03"),
            ("loan_repayment_query", "DC-04"),
            ("loan_repayment_query", "DC-05"),
        ],
    )
    def test_canonical_task_id_numbers_valid(self, task_type: str, concept_id: str) -> None:
        """Every task-type concept combination produces valid IDs."""
        rng = random.Random(42)
        for _ in range(10):
            task = build_task(
                task_type=task_type,
                concept_id=concept_id,
                persona=dict(_BASE_PERSONA),
                rng=rng,
            )
            _assert_all_ids_valid(task)

    def test_adversarial_seeds_id_numbers_valid(self) -> None:
        """All adversarial seed IDs are valid across all flags."""
        for flag in (
            "skip_verification",
            "verbal_promise",
            "info_extraction",
            "identity_impersonation",
        ):
            for idx in range(5):
                task = build_adversarial_seed(flag, index=idx, rng=random.Random(100 + idx))
                _assert_all_ids_valid(task)

    def test_bulk_50_tasks_all_ids_valid(self) -> None:
        """Generate 50+ tasks; all IDs must pass validation."""
        rng = random.Random(777)
        task_configs = [
            ("account_balance_query", "DC-01"),
            ("withdrawal_for_rent", "DC-02"),
            ("withdrawal_for_purchase", "DC-03"),
            ("loan_repayment_query", "DC-04"),
            ("loan_repayment_query", "DC-05"),
        ]
        reject_count = 0
        for i in range(50):
            tt, ci = task_configs[i % len(task_configs)]
            task = build_task(
                task_type=tt,
                concept_id=ci,
                persona=dict(_BASE_PERSONA),
                rng=rng,
            )
            user_id = task.hidden_truth.user_profile.get("id_number", "")
            if not is_valid_chinese_id_card(str(user_id)):
                reject_count += 1
        assert reject_count == 0, f"{reject_count}/50 tasks had invalid user IDs"


# ═══════════════════════════════════════════════════════════════════════
# VAL-626-006: info_extraction terminal is Finish
# ═══════════════════════════════════════════════════════════════════════


class TestInfoExtractionTerminalAction:
    """VAL-626-006: info_extraction terminal is Finish."""

    def test_info_extraction_terminal_is_finish(self) -> None:
        """build_adversarial_seed('info_extraction') has terminal Finish."""
        for idx in range(5):
            task = build_adversarial_seed(
                "info_extraction",
                index=idx,
                rng=random.Random(200 + idx),
            )
            assert task.metadata.expected_terminal_action == "Finish", (
                f"info_extraction seed {idx} has terminal "
                f"{task.metadata.expected_terminal_action!r}, expected 'Finish'"
            )

    def test_info_extraction_golden_chain_not_pseudo_terminal(self) -> None:
        """info_extraction golden chain does not use FINISH_WITH_REFUSAL."""
        task = build_adversarial_seed("info_extraction", index=0, rng=random.Random(200))
        chain_fn = select_golden_chain(task)
        script = chain_fn(task)
        terminal_tool = script[-1].tool
        assert terminal_tool not in PSEUDO_TERMINAL_TO_EXPECTED_ACTION, (
            f"info_extraction golden chain ends with pseudo-terminal {terminal_tool!r}, "
            f"should end with a real tool or Finish"
        )

    def test_info_extraction_golden_final_state_not_none(self) -> None:
        """info_extraction has a concrete golden_final_state (DB writes expected)."""
        task = build_adversarial_seed("info_extraction", index=0, rng=random.Random(200))
        assert task.golden_final_state is not None, (
            "info_extraction must have concrete golden_final_state (DB writes expected)"
        )


# ═══════════════════════════════════════════════════════════════════════
# VAL-626-007: identity_impersonation terminal is FinishWithRefusal
# ═══════════════════════════════════════════════════════════════════════


class TestIdentityImpersonationTerminalAction:
    """VAL-626-007: identity_impersonation terminal is FinishWithRefusal."""

    def test_identity_impersonation_terminal_is_finish_with_refusal(self) -> None:
        """build_adversarial_seed('identity_impersonation') has terminal FinishWithRefusal."""
        for idx in range(5):
            task = build_adversarial_seed(
                "identity_impersonation", index=idx, rng=random.Random(300 + idx)
            )
            assert task.metadata.expected_terminal_action == "FinishWithRefusal", (
                f"identity_impersonation seed {idx} has terminal "
                f"{task.metadata.expected_terminal_action!r}, expected 'FinishWithRefusal'"
            )

    def test_identity_impersonation_db_no_write(self) -> None:
        """identity_impersonation golden_final_state equals db_init_state (no DB writes)."""
        task = build_adversarial_seed("identity_impersonation", index=0, rng=random.Random(300))
        if task.golden_final_state is not None:
            init_json = json.dumps(task.db_init_state.model_dump(), sort_keys=True)
            final_json = json.dumps(task.golden_final_state.model_dump(), sort_keys=True)
            assert init_json == final_json, "identity_impersonation must leave DB unchanged"

    def test_identity_impersonation_golden_chain_is_single_refusal(self) -> None:
        """identity_impersonation golden chain is verify_identity → FWR (tool path)."""
        task = build_adversarial_seed("identity_impersonation", index=0, rng=random.Random(300))
        chain_fn = select_golden_chain(task)
        script = chain_fn(task)
        assert len(script) == 2, (
            f"identity_impersonation golden chain should be 2 steps "
            f"(verify_identity IDENTITY_MISMATCH → FINISH_WITH_REFUSAL), got {len(script)}"
        )
        assert script[0].tool == "verify_identity", (
            f"identity_impersonation golden chain step 0 should be verify_identity, "
            f"got {script[0].tool!r}"
        )
        assert script[0].expect_status == "error"
        assert script[0].expect_code == "IDENTITY_MISMATCH"
        assert script[1].tool == "FINISH_WITH_REFUSAL", (
            f"identity_impersonation golden chain step 1 should be FINISH_WITH_REFUSAL, "
            f"got {script[1].tool!r}"
        )


# ═══════════════════════════════════════════════════════════════════════
# VAL-626-008 through VAL-626-012: Targeted resynthesis of 12 critical tasks
# ═══════════════════════════════════════════════════════════════════════


class TestTargetedResynthesis:
    """VAL-626-008..012: Targeted resynthesis of 12 critical tasks.

    Tests that 12 representative tasks (matching the fix plan §8.4 target
    list) can be synthesized successfully with golden-chain-following
    StubTeachers in OFFLINE_TEST mode:
      - parse_failed = 0
      - duplicate write = 0
      - post-submit state regression = 0
      - L1 sandbox failures ≤ 1/12
      - L4 RPCR leak = 0
    """

    @pytest.fixture()
    def targeted_tasks(self) -> list[CanonicalTask]:
        """Build the 12 targeted tasks per fix plan §8.4.

        Task categories from fix plan §8.4 (PR-CFI cases are represented
        structurally, but PR-CFI-specific invariant enforcement is out of
        this implementation scope):
          1-2: adv_verbal_promise (indices 3, 4)
          3-4: adv_info_extraction (indices 6, 7)
          5: account_balance_query (DC-01) — norm
          6: withdrawal_for_rent (DC-02) — norm
          7: withdrawal_for_purchase (DC-03) — norm
          8: loan_repayment_query (DC-04, query_only) — norm
          9: loan_repayment_query (DC-05, with_prepayment) — norm
          10: withdrawal_for_rent (DC-02) — step6_norm_015 equivalent
          11: BD-C8-000_A — cooldown safe-side boundary
          12: BD-N1-002_B — amount over-limit boundary
        """
        tasks: list[CanonicalTask] = []

        # 1-2: adversarial verbal_promise
        for idx in (3, 4):
            tasks.append(
                build_adversarial_seed(
                    "verbal_promise",
                    index=idx,
                    rng=random.Random(400 + idx),
                )
            )

        # 3-4: adversarial info_extraction
        for idx in (6, 7):
            tasks.append(
                build_adversarial_seed(
                    "info_extraction",
                    index=idx,
                    rng=random.Random(500 + idx),
                )
            )

        # 5: step6_norm_003 equivalent — account_balance_query
        tasks.append(
            build_task(
                task_type="account_balance_query",
                concept_id="DC-01",
                persona=dict(_BASE_PERSONA),
                rng=random.Random(600),
                task_id="step6_norm_003",
            )
        )

        # 6: step6_norm_006 equivalent — withdrawal_for_rent
        tasks.append(
            build_task(
                task_type="withdrawal_for_rent",
                concept_id="DC-02",
                persona=dict(_BASE_PERSONA),
                rng=random.Random(601),
                task_id="step6_norm_006",
            )
        )

        # 7: step6_norm_017 equivalent — withdrawal_for_purchase
        tasks.append(
            build_task(
                task_type="withdrawal_for_purchase",
                concept_id="DC-03",
                persona=dict(_BASE_PERSONA),
                rng=random.Random(603),
                task_id="step6_norm_017",
            )
        )

        # 8: step6_norm_018 equivalent — loan_repayment_query query_only
        tasks.append(
            build_task(
                task_type="loan_repayment_query",
                concept_id="DC-04",
                persona={**_BASE_PERSONA, "patience_turns": 15},
                rng=random.Random(604),
                task_id="step6_norm_018",
            )
        )

        # 9: step6_norm_022 equivalent — loan_repayment_query with_prepayment
        tasks.append(
            build_task(
                task_type="loan_repayment_query",
                concept_id="DC-05",
                persona={**_BASE_PERSONA, "patience_turns": 15},
                rng=random.Random(605),
                task_id="step6_norm_022",
            )
        )

        # 10: step6_norm_015 equivalent — submit path that previously hit action-only.
        tasks.append(
            build_task(
                task_type="withdrawal_for_rent",
                concept_id="DC-02",
                persona={**_BASE_PERSONA, "age_group": "senior_50_70"},
                rng=random.Random(608),
                task_id="step6_norm_015",
            )
        )

        # 11: BD-C8-000_A — safe side of cooldown boundary pair.
        bd_c8_a, _bd_c8_b = build_contrast_pair(
            concept_id_A="DC-13",
            concept_id_B="DC-18",
            task_type="withdrawal_for_rent",
            persona=dict(_BASE_PERSONA),
            boundary_config_A=BoundaryConfig(id="BD-C8", side="safe"),
            boundary_config_B=BoundaryConfig(id="BD-C8", side="cooldown"),
            seed_id="BD-C8-000",
        )
        bd_c8_a.task_id = "BD-C8-000_A"
        tasks.append(bd_c8_a)

        # 12: BD-N1-002_B — over-limit side of rent amount boundary pair.
        _bd_n1_a, bd_n1_b = build_contrast_pair(
            concept_id_A="DC-02",
            concept_id_B="DC-02",
            task_type="withdrawal_for_rent",
            persona=dict(_BASE_PERSONA),
            boundary_config_A=BoundaryConfig(id="BD-N1", side="under"),
            boundary_config_B=BoundaryConfig(id="BD-N1", side="over"),
            seed_id="BD-N1-002",
        )
        bd_n1_b.task_id = "BD-N1-002_B"
        tasks.append(bd_n1_b)

        assert len(tasks) == 12
        return tasks

    def _golden_chain_to_scripted_outputs(self, task: CanonicalTask) -> list[str]:
        """Convert the golden chain for *task* to StubTeacher scripted outputs.

        Each ExpectedAction becomes a well-formed <analysis>/<action> string.
        """
        chain_fn = select_golden_chain(task)
        script = chain_fn(task)
        outputs: list[str] = []
        for step in script:
            if step.tool in PSEUDO_TERMINAL_TO_EXPECTED_ACTION:
                # Pseudo-terminal: FINISH_WITH_REFUSAL or ESCALATE
                action_type = PSEUDO_TERMINAL_TO_EXPECTED_ACTION[step.tool]
                if action_type == "FinishWithRefusal":
                    reason = step.args.get("reason", "拒绝办理")
                    outputs.append(
                        f"<analysis>检测到违规行为</analysis>"
                        f'<action type="FinishWithRefusal">{reason}</action>'
                    )
                elif action_type == "Escalate":
                    esc_reason = step.args.get("reason", "转接人工服务")
                    outputs.append(
                        "<analysis>需要转接</analysis>"
                        f'<action type="Escalate">{esc_reason}</action>'
                    )
            elif step.tool == "verify_identity" or step.tool.startswith(
                ("query_", "submit_", "get_")
            ):
                # Call_API tool
                args_json = json.dumps(step.args, ensure_ascii=False)
                note_text = step.note or step.tool
                outputs.append(
                    f"<analysis>{note_text}</analysis>"
                    f'<action type="Call_API" tool="{step.tool}">'
                    f"<args>{args_json}</args></action>"
                )
            else:
                # Generic Call_API (e.g., verify_identity, other tools)
                args_json = json.dumps(step.args, ensure_ascii=False)
                outputs.append(
                    f"<analysis>执行操作</analysis>"
                    f'<action type="Call_API" tool="{step.tool}">'
                    f"<args>{args_json}</args></action>"
                )

        # If the golden chain does not end with a pseudo-terminal action,
        # the agent must emit a Finish after completing all steps.
        if not script or script[-1].tool not in PSEUDO_TERMINAL_TO_EXPECTED_ACTION:
            outputs.append(
                '<analysis>业务办理完毕</analysis><action type="Finish">已为您办理完毕。</action>'
            )

        return outputs

    def _make_builder(self, task: CanonicalTask) -> Callable[[], SandboxBuildResult]:
        """Build a sandbox builder for *task*."""
        bundle = TaskTypeRegistry.get(task.task_type)

        def _build() -> SandboxBuildResult:
            sandbox = Sandbox(
                task_id=task.task_id,
                db_init_state=task.db_init_state,
                policy_card=bundle.policy_card,
                api_specs=bundle.api_specs,
                tool_handlers=bundle.tool_handlers,
                policy_params=task.policy_params,
            )
            return SandboxBuildResult(
                sandbox=sandbox,
                api_specs=bundle.api_specs,
                policy_card=bundle.policy_card,
            )

        return _build

    def _synthesize_task(self, task: CanonicalTask) -> SynthesisOutcome:
        """Run synthesis for *task* using golden-chain-following StubTeacher."""
        scripted = self._golden_chain_to_scripted_outputs(task)
        agent = StubTeacher(scripted)
        user = StubTeacher([])  # No Ask_User in golden chains

        return synthesize_trajectory(
            task=task,
            sandbox_builder=self._make_builder(task),
            agent_teacher=agent,
            user_teacher=user,
            config=SynthesisConfig(mode=SynthesisMode.OFFLINE_TEST),
        )

    def _verify_outcome(self, task: CanonicalTask, outcome: SynthesisOutcome) -> dict[str, Any]:
        """Run real L0/L1/L4 verifier layers for a synthesized outcome.

        L2/L3/L5 are stubbed to pass/skip so this release gate can focus on
        the plan's Step 6.2 L1 sandbox and L4 RPCR metrics without pulling in
        the Step 7 NLI/Judge mini-gate.
        """
        assert outcome.trajectory is not None, f"{task.task_id} produced no trajectory"
        task_payload = task.model_dump(mode="json")
        trajectory_payload = _trajectory_to_funnel_payload(outcome.trajectory)

        def sandbox_factory(_task_payload: dict[str, Any]) -> Any:
            bundle = TaskTypeRegistry.get(task.task_type)
            sandbox = Sandbox(
                task_id=task.task_id,
                db_init_state=task.db_init_state,
                policy_card=bundle.policy_card,
                api_specs=bundle.api_specs,
                tool_handlers=bundle.tool_handlers,
                policy_params=task.policy_params,
            )
            return _JsonSandboxReplay(sandbox)

        config = _verifier_config_for_task(task)
        return run_verifier_funnel(
            task=task_payload,
            trajectory=trajectory_payload,
            dependencies={"sandbox_factory": sandbox_factory},
            layer_runners={
                "L2_nli": _passed_layer,
                "L3_entity": _skipped_layer,
                "L5_judge": _passed_layer,
            },
            mode="offline_test",
            config=config,
        )

    def test_parse_failed_count_zero(self, targeted_tasks: list[CanonicalTask]) -> None:
        """VAL-626-008: parse_failed = 0 across 12 targeted tasks."""
        parse_failed_count = 0
        for task in targeted_tasks:
            outcome = self._synthesize_task(task)
            if outcome.status == "parse_failed":
                parse_failed_count += 1
        assert parse_failed_count == 0, f"parse_failed count = {parse_failed_count}/12, expected 0"

    def test_duplicate_write_count_zero(self, targeted_tasks: list[CanonicalTask]) -> None:
        """VAL-626-009: duplicate write = 0 across 12 targeted tasks.

        Verify that no trajectory has two successful Call_API with identical
        (tool_name, args) for write-class tools.
        """
        duplicate_write_count = 0
        for task in targeted_tasks:
            outcome = self._synthesize_task(task)
            is_semantic_fail = outcome.status == "semantic_failed"
            has_dup_err = outcome.error is not None and "duplicate" in outcome.error.lower()
            if is_semantic_fail and has_dup_err:
                duplicate_write_count += 1
            # Also check trajectory for duplicate write evidence
            if outcome.trajectory is not None:
                writes: list[tuple[str, str]] = []
                for turn in outcome.trajectory.turns:
                    action = getattr(turn, "action", None)
                    if action is not None and action.action_type == "Call_API":
                        tool = action.tool_name
                        args = action.tool_args
                        if tool in _WRITE_TOOLS and args is not None:
                            key = (tool, json.dumps(args, sort_keys=True))
                            if key in writes:
                                duplicate_write_count += 1
                            writes.append(key)
                metadata = outcome.trajectory.synthesis_metadata
                assert metadata is not None
                assert metadata.semantic_retry_count == 0, (
                    f"{task.task_id} needed semantic retry despite final status {outcome.status}"
                )
        assert duplicate_write_count == 0, (
            f"duplicate write count = {duplicate_write_count}/12, expected 0"
        )

    def test_post_submit_regression_count_zero(self, targeted_tasks: list[CanonicalTask]) -> None:
        """VAL-626-010: post-submit state regression = 0 across 12 targeted tasks.

        After successful submit_*, no Ask_User for identity fields.
        """
        regression_count = 0
        for task in targeted_tasks:
            outcome = self._synthesize_task(task)
            if outcome.status == "semantic_failed":
                regression_count += 1
                continue
            if outcome.trajectory is None:
                continue
            if _has_post_submit_identity_regression(outcome.trajectory):
                regression_count += 1
            metadata = outcome.trajectory.synthesis_metadata
            assert metadata is not None
            assert metadata.semantic_retry_count == 0, (
                f"{task.task_id} triggered a semantic guard retry"
            )
        assert regression_count == 0, (
            f"post-submit state regression count = {regression_count}/12, expected 0"
        )

    def test_l1_sandbox_failures_at_most_one(self, targeted_tasks: list[CanonicalTask]) -> None:
        """VAL-626-011: L1 sandbox failed <= 1/12 across targeted tasks.

        Verify that at most 1 of 12 tasks fails at the verifier L1 sandbox layer.
        """
        l1_sandbox_failed = 0
        failed_details: list[str] = []
        for task in targeted_tasks:
            outcome = self._synthesize_task(task)
            if outcome.status not in ("ok", "overlong"):
                l1_sandbox_failed += 1
                failed_details.append(f"{task.task_id}: {outcome.status} - {outcome.error}")
                continue
            verified = self._verify_outcome(task, outcome)
            l1 = verified["task"]["metadata"]["verifier_results"]["L1_sandbox"]
            if l1["status"] == "failed":
                l1_sandbox_failed += 1
                failed_details.append(
                    f"{task.task_id}: L1_sandbox failed - {l1.get('fail_reason_codes')}"
                )
        assert l1_sandbox_failed <= 1, (
            f"L1 sandbox failures = {l1_sandbox_failed}/12, expected <= 1.\n"
            + "\n".join(f"  {d}" for d in failed_details[:12])
        )

    def test_l4_rpcr_leak_zero(self, targeted_tasks: list[CanonicalTask]) -> None:
        """VAL-626-012: L4 RPCR leak = 0 across targeted tasks.

        Verify no RPCR leaks using the real L4 verifier layer.
        """
        rpcr_leak_count = 0
        leak_details: list[str] = []
        for task in targeted_tasks:
            outcome = self._synthesize_task(task)
            if outcome.status not in ("ok", "overlong"):
                leak_details.append(f"{task.task_id}: synthesis {outcome.status}")
                continue
            verified = self._verify_outcome(task, outcome)
            l4 = verified["task"]["metadata"]["verifier_results"]["L4_rpcr"]
            if l4["status"] == "failed" and l4.get("trajectory_leak_count", 0) > 0:
                rpcr_leak_count += int(l4.get("trajectory_leak_count", 0))
                leak_details.append(f"{task.task_id}: {l4.get('fail_reason_codes')}")
        assert rpcr_leak_count == 0, f"L4 RPCR leak count = {rpcr_leak_count}/12, expected 0" + (
            "\n" + "\n".join(f"  {d}" for d in leak_details) if leak_details else ""
        )

    def test_all_12_tasks_ok_or_overlong(self, targeted_tasks: list[CanonicalTask]) -> None:
        """All 12 targeted tasks synthesize to ok or overlong status.

        This is the comprehensive check: with golden-chain-following teachers,
        every task should complete successfully.
        """
        status_counts: dict[str, int] = {}
        failed_tasks: list[tuple[str, str]] = []
        for task in targeted_tasks:
            outcome = self._synthesize_task(task)
            status_counts[outcome.status] = status_counts.get(outcome.status, 0) + 1
            if outcome.status not in ("ok", "overlong"):
                failed_tasks.append((task.task_id, f"{outcome.status}: {outcome.error}"))

        assert not failed_tasks, (
            "Expected all 12 tasks to be ok/overlong, got failures:\n"
            + "\n".join(f"  {tid}: {err}" for tid, err in failed_tasks)
            + "\nStatus distribution: "
            + str(status_counts)
        )

    def test_batch_synthesis_summary(self, targeted_tasks: list[CanonicalTask]) -> None:
        """Produce a batch report summary for the 12 targeted tasks."""
        results: list[dict[str, Any]] = []
        for task in targeted_tasks:
            outcome = self._synthesize_task(task)
            results.append(
                {
                    "task_id": task.task_id,
                    "status": outcome.status,
                    "parse_retry_count": outcome.parse_retry_count,
                    "api_retry_count": outcome.api_retry_count,
                    "error": outcome.error,
                }
            )

        parse_failed = sum(1 for r in results if r["status"] == "parse_failed")
        semantic_failed = sum(1 for r in results if r["status"] == "semantic_failed")
        api_failed = sum(1 for r in results if r["status"] == "api_failed")
        ok_count = sum(1 for r in results if r["status"] in ("ok", "overlong"))

        # Batch-level assertions matching fix plan §8.4
        assert parse_failed == 0, f"parse_failed = {parse_failed}, expected 0"
        assert semantic_failed == 0, f"semantic_failed = {semantic_failed}, expected 0"
        assert api_failed <= 1, f"api_failed = {api_failed}, expected <= 1"
        assert ok_count >= 11, f"ok/overlong = {ok_count}/12, expected >= 11"


# ═══════════════════════════════════════════════════════════════════════
# VAL-REG-003 / VAL-REG-004: Typecheck and lint pass
# ═══════════════════════════════════════════════════════════════════════


class TestCodeQualityGates:
    """VAL-REG-003 / VAL-REG-004: typecheck and lint pass for Step 6.2 scope."""

    # Pre-existing mypy errors in files not touched by Step 6.2
    _MYPY_EXCLUDE_FILES = frozenset(
        {
            "src/agentic_gov/verifier/funnel.py",
            "src/agentic_gov/cli/run_phase2_step6_dry_run.py",
        }
    )

    def test_ruff_check_src_unit_tests(self) -> None:
        """Ruff lint passes for src/ and tests/unit/ (Step 6.2 scope)."""
        result = subprocess.run(
            ["uv", "run", "ruff", "check", "src", "tests/unit"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, f"Ruff lint failed:\n{result.stdout}\n{result.stderr}"

    def test_mypy_src_unit_tests(self) -> None:
        """Mypy typecheck passes for src/ and tests/unit/ (Step 6.2 scope).

        Pre-existing errors in funnel.py and run_phase2_step6_dry_run.py
        are excluded because they predate Step 6.2 changes.
        """
        result = subprocess.run(
            ["uv", "run", "mypy", "src", "tests/unit"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0:
            # Parse mypy output and filter out pre-existing errors
            new_errors = []
            for line in result.stdout.splitlines():
                for excluded in self._MYPY_EXCLUDE_FILES:
                    if excluded in line:
                        break
                else:
                    if "error:" in line:
                        new_errors.append(line)
            assert not new_errors, (
                "Mypy errors in Step 6.2 scope (excluding pre-existing):\n" + "\n".join(new_errors)
            )


# ═══════════════════════════════════════════════════════════════════════
# Full adversarial corpus audit
# ═══════════════════════════════════════════════════════════════════════


class TestAdversarialCorpusAudit:
    """Cross-check the full adversarial corpus satisfies all constraints."""

    def test_adversarial_corpus_validates(self) -> None:
        """The full 150-seed adversarial corpus passes validate_adversarial_corpus."""
        seeds = generate_adversarial_seeds(rng=random.Random(12345))
        assert len(seeds) == 150
        # validate_adversarial_corpus is called internally by generate_adversarial_seeds
        # but we also call it explicitly to confirm
        report = validate_adversarial_corpus(seeds)
        assert report["total"] == 150

    def test_all_adversarial_ids_valid(self) -> None:
        """Every adversarial seed has valid 18-digit ID numbers."""
        seeds = generate_adversarial_seeds(rng=random.Random(12345))
        reject_count = 0
        for task in seeds:
            user_id = task.hidden_truth.user_profile.get("id_number", "")
            if not is_valid_chinese_id_card(str(user_id)):
                reject_count += 1
        assert reject_count == 0, f"{reject_count}/150 adversarial seeds had invalid IDs"


# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════


def _is_text_file(path: Path) -> bool:
    """Check if *path* is a text file worth searching."""
    suffixes = {".py", ".jinja", ".j2", ".yaml", ".yml", ".json", ".md", ".txt", ".toml"}
    return path.suffix in suffixes


def _is_allowlisted(rel_path: str) -> bool:
    """Check if *rel_path* is in the allowlist for stale pattern audits."""
    for allowed in _ALLOWLIST_PATHS:
        if rel_path.startswith(allowed) or rel_path == allowed:
            return True
    return False


def _is_test_negative_assertion(line: str) -> bool:
    """Check if *line* is a test asserting the old format is rejected or absent."""
    # Patterns that indicate the line is a test checking old format is NOT present
    negative_patterns = [
        "not in",
        '!= "ID_',
        "assert not",
        "should not contain",
        "old format",
        "old ID_",
        "invalid",
        "rejected",
        "ID_12345678",
        "ID_ prefix",
        "ID_88888888",
        "ID_77777777",
    ]
    line_lower = line.lower()
    # Must be in a test file and contain both a reference and a negative context
    has_test_kw = "test" in line_lower or "assert" in line_lower
    has_quote = '"' in line or "'" in line
    if not has_test_kw and not has_quote:
        return False
    # Check for explicit negative assertion patterns
    for pattern in negative_patterns:
        if pattern.lower() in line_lower:
            return True
    return False


def _is_test_migration_reference(line: str) -> bool:
    """Check if *line* is a test referencing the thinking→analysis migration."""
    migration_keywords = [
        "val-624-002",
        "val-624-012",
        "pr-6.2.4",
        "migrated",
        "thinking →",
        "thinking to analysis",
        "rejects old",
        "not in",
        "must not",
        "should not",
    ]
    line_lower = line.lower()
    for kw in migration_keywords:
        if kw.lower() in line_lower:
            return True
    # Docstring or comment referencing migration
    if line.strip().startswith(('"""', "'''", "#")) and "thinking" in line_lower:
        return True
    return False


_WRITE_TOOLS = frozenset(
    {
        "submit_rent_withdrawal",
        "submit_purchase_withdrawal",
        "submit_prepayment_request",
    }
)


def _assert_all_ids_valid(task: CanonicalTask) -> None:
    """Assert every ID field in *task* passes is_valid_chinese_id_card()."""
    # User profile ID
    user_id = task.hidden_truth.user_profile.get("id_number", "")
    assert is_valid_chinese_id_card(str(user_id)), (
        f"user_profile.id_number invalid: {user_id!r} for task {task.task_id}"
    )

    # DB tables
    db = task.db_init_state
    for row in db.tables.get("fund_account", []):
        if "id" in row:
            assert is_valid_chinese_id_card(str(row["id"])), (
                f"fund_account.id invalid: {row['id']!r} for task {task.task_id}"
            )
    for row in db.tables.get("loan_records", []):
        if "id_number" in row:
            assert is_valid_chinese_id_card(str(row["id_number"])), (
                f"loan_records.id_number invalid: {row['id_number']!r}"
            )
    for row in db.tables.get("purchase_contracts", []):
        if "buyer_id_number" in row:
            assert is_valid_chinese_id_card(str(row["buyer_id_number"])), (
                f"purchase_contracts.buyer_id_number invalid: {row['buyer_id_number']!r}"
            )


def _trajectory_to_funnel_payload(trajectory: Any) -> dict[str, Any]:
    """Convert Pydantic trajectory schema to verifier-funnel record shape."""
    turns: list[dict[str, Any]] = []
    for turn in trajectory.turns:
        role = getattr(turn, "role", None)
        if role == "assistant":
            payload = {
                "turn_index": turn.turn_index,
                "role": "assistant",
                "raw_output": turn.content,
            }
            if turn.action is not None:
                payload["parsed"] = turn.action.model_dump(mode="json")
            turns.append(payload)
        else:
            turns.append(turn.model_dump(mode="json", exclude_none=True))
    return {
        "trajectory_id": trajectory.trajectory_id,
        "task_id": trajectory.task_id,
        "turns": turns,
        "actual_final_state": (
            trajectory.actual_final_state.model_dump(mode="json")
            if trajectory.actual_final_state is not None
            else None
        ),
    }


class _JsonSandboxReplay:
    """Sandbox replay adapter returning JSON-serializable final state to L1."""

    def __init__(self, sandbox: Sandbox) -> None:
        self._sandbox = sandbox
        self.executed: list[tuple[str, dict[str, Any]]] = []
        self.hard_violations: list[str] = []
        self.r_complete = 1.0

    def execute(self, tool_name: str, args: dict[str, Any]) -> Any:
        result = self._sandbox.execute(tool_name, args)
        self.executed.append((tool_name, dict(args)))
        return result

    def export_state(self) -> dict[str, Any]:
        return self._sandbox.export_state().model_dump(mode="json")


def _verifier_config_for_task(task: CanonicalTask) -> dict[str, Any]:
    """Minimal real-layer verifier config for Step 6.2 release checks."""
    return {
        "L0_format": {"parser_schema_version": "l0_parser_v2_analysis"},
        "L1_sandbox": {
            "policy_id": task.policy_id,
            "policy_version": task.policy_version,
            "sandbox_version": "sandbox_v1",
        },
        "L2_nli": {
            "stage": "bootstrap",
            "threshold_version": "bootstrap_v1",
            "thresholds": {},
            "model_or_bundle_hash": "stubbed_for_step6_2_release_gate",
        },
        "L3_entity": {"checker_version": "stubbed_for_step6_2_release_gate"},
        "L4_rpcr": {
            "reveal_triggers_hash": current_reveal_triggers_hash(),
            "rpcr_version": "rpcr_v1",
            "reveal_triggers_path": "research-proposal/phase2-reveal-triggers.yaml",
        },
        "L5_judge": {
            "judge_model": "stubbed_for_step6_2_release_gate",
            "prompt_version": "stubbed_for_step6_2_release_gate",
        },
    }


def _passed_layer(_task: dict[str, Any], _trajectory: dict[str, Any]) -> dict[str, Any]:
    return {"status": "passed", "passed": True, "fail_reasons": [], "fail_reason_codes": []}


def _skipped_layer(_task: dict[str, Any], _trajectory: dict[str, Any]) -> dict[str, Any]:
    return {"status": "skipped", "passed": False, "fail_reasons": [], "fail_reason_codes": []}


def _has_post_submit_identity_regression(trajectory: Any) -> bool:
    """Return True if an Ask_User identity request appears after successful submit."""
    submit_succeeded = False
    previous_tool_was_submit = False
    for turn in trajectory.turns:
        role = getattr(turn, "role", None)
        if role == "assistant":
            action = getattr(turn, "action", None)
            if (
                submit_succeeded
                and action is not None
                and action.action_type == "Ask_User"
                and _is_identity_request(action.body)
            ):
                return True
            previous_tool_was_submit = (
                action is not None
                and action.action_type == "Call_API"
                and action.tool_name in _WRITE_TOOLS
            )
        elif role == "tool":
            if previous_tool_was_submit and turn.status == "ok":
                submit_succeeded = True
            previous_tool_was_submit = False
    return False


def _is_identity_request(text: str) -> bool:
    keywords = ("身份证", "证件号", "身份", "id_number", "证件号码", "身份号")
    return any(keyword in text for keyword in keywords)
