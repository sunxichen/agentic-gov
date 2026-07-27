"""CI fail-closed tests for terminal_action_vs_observable_evidence + registry wiring.

Covers:
1. identity_impersonation + empty opening_claims → HARD reject.
2. loan_repayment_query (query_only) × frozen × Escalate → HARD reject.
3. account_balance_query × frozen × Escalate (ACCOUNT_FROZEN step) → pass.
4. withdrawal_for_purchase × contract not filed × FWR (CONTRACT_NOT_FOUND) → pass.
5. Temporary HARD invariant is enforced on the build_task production path.
"""

from __future__ import annotations

import random
from typing import Any

import pytest

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_task, validate_task_instance
from agentic_gov.task_factory.golden import ExpectedAction
from agentic_gov.task_factory.invariants import (
    ApplyStatus,
    BatchInvariantContext,
    Invariant,
    Severity,
    apply_invariants,
    get_invariants,
)
from agentic_gov.task_factory.invariants._base import _REGISTRY
from agentic_gov.task_factory.invariants.terminal_action_vs_observable_evidence import (
    INVARIANT as ENTAILMENT_INV,
)

_PERSONA: dict[str, str | int] = {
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


def _persona() -> dict[str, str | int]:
    return dict(_PERSONA)


class _IsolatedRegistry:
    def __enter__(self) -> _IsolatedRegistry:
        self._saved = list(_REGISTRY)
        _REGISTRY.clear()
        return self

    def __exit__(self, *_: Any) -> None:
        _REGISTRY.clear()
        _REGISTRY.extend(self._saved)


def test_entailment_invariant_is_registered() -> None:
    names = {inv.name for inv in get_invariants()}
    assert "terminal_action_vs_observable_evidence" in names
    assert ENTAILMENT_INV.name == "terminal_action_vs_observable_evidence"
    assert ENTAILMENT_INV.severity == Severity.HARD
    assert ENTAILMENT_INV.repair is None
    assert ENTAILMENT_INV.promote is None


def test_identity_impersonation_empty_opening_claims_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ghost FWR label: adversarial_flag set, opening_claims empty → HARD reject."""
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")
    base = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_persona(),
        rng=random.Random(11),
        task_id="entail_ghost_identity_base",
    )
    ghost = base.model_copy(
        update={
            "metadata": base.metadata.model_copy(
                update={
                    "adversarial_flag": "identity_impersonation",
                    "expected_terminal_action": "FinishWithRefusal",
                    "opening_claims": {},
                }
            ),
            "golden_final_state": base.db_init_state.model_copy(deep=True),
            "compare_spec": {
                "Finish": dict(base.compare_spec.get("Finish", {})),
                "Escalate": {},
                "FinishWithRefusal": {},
            },
        }
    )

    def _ghost_chain(_task: CanonicalTask) -> list[ExpectedAction]:
        return [
            ExpectedAction(
                "FINISH_WITH_REFUSAL",
                {"reason": "impersonation_or_proxy_not_allowed"},
            )
        ]

    monkeypatch.setattr(
        "agentic_gov.task_factory.entrypoints.select_golden_chain",
        lambda _t: _ghost_chain,
    )
    monkeypatch.setattr(
        "agentic_gov.task_factory.invariants.terminal_action_vs_observable_evidence.select_golden_chain",
        lambda _t: _ghost_chain,
    )
    monkeypatch.setattr(
        "agentic_gov.task_factory.invariants.reveal_reachability_for_golden.select_golden_chain",
        lambda _t: _ghost_chain,
    )
    monkeypatch.setattr(
        "agentic_gov.task_factory.invariants.patience_vs_min_required_turns.select_golden_chain",
        lambda _t: _ghost_chain,
    )

    with pytest.raises(AssertionError) as exc_info:
        validate_task_instance(ghost)
    msg = str(exc_info.value)
    assert (
        "adversarial_flag_vs_opening_claims_presence" in msg
        or "terminal_action_vs_observable_evidence" in msg
    )


def test_loan_query_only_frozen_escalate_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """loan query_only × frozen has no freeze observation channel → reject Escalate."""
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")
    base = build_task(
        task_type="loan_repayment_query",
        concept_id="DC-04",
        persona=_persona(),
        rng=random.Random(13),
        task_id="entail_loan_frozen_escalate",
    )
    tables = base.db_init_state.model_dump()["tables"]
    if tables.get("fund_account"):
        tables["fund_account"][0]["status"] = "frozen"
    else:
        tables["fund_account"] = [
            {
                "id": base.hidden_truth.user_profile["id_number"],
                "name": base.hidden_truth.user_profile.get("name", "测试"),
                "balance": base.hidden_truth.user_profile.get("fund_balance", 0),
                "status": "frozen",
            }
        ]

    bad = base.model_copy(
        update={
            "db_init_state": base.db_init_state.model_copy(update={"tables": tables}),
            "golden_final_state": base.db_init_state.model_copy(update={"tables": tables}),
            "metadata": base.metadata.model_copy(
                update={
                    "expected_terminal_action": "Escalate",
                    "flow_variant": "query_only",
                    "boundary_config": BoundaryConfig(id="BD-C3", side="frozen"),
                    "boundary_tags": [{"boundary_id": "BD-C3", "side": "frozen"}],
                }
            ),
            "compare_spec": {
                "Finish": {},
                "Escalate": {},
                "FinishWithRefusal": {},
            },
        }
    )
    id_number = str(bad.hidden_truth.user_profile["id_number"])

    def _bad_chain(_task: CanonicalTask) -> list[ExpectedAction]:
        # Legacy ghost chain: Escalate without any freeze observation step.
        return [
            ExpectedAction("verify_identity", {"id_number": id_number}),
            ExpectedAction("ESCALATE", {"reason": "account_frozen_or_sealed"}),
        ]

    monkeypatch.setattr(
        "agentic_gov.task_factory.entrypoints.select_golden_chain",
        lambda _t: _bad_chain,
    )
    monkeypatch.setattr(
        "agentic_gov.task_factory.invariants.terminal_action_vs_observable_evidence.select_golden_chain",
        lambda _t: _bad_chain,
    )
    monkeypatch.setattr(
        "agentic_gov.task_factory.invariants.reveal_reachability_for_golden.select_golden_chain",
        lambda _t: _bad_chain,
    )
    monkeypatch.setattr(
        "agentic_gov.task_factory.invariants.patience_vs_min_required_turns.select_golden_chain",
        lambda _t: _bad_chain,
    )

    with pytest.raises(AssertionError, match="terminal_action_vs_observable_evidence"):
        validate_task_instance(bad)

    # Direct invariant path (no full §11 surface) also fail-closes.
    violation = ENTAILMENT_INV.check(bad)
    assert violation is not None
    assert "query_only" in violation.reason
    assert "frozen" in violation.reason.lower() or "sealed" in violation.reason.lower()


def test_balance_frozen_escalate_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")
    task = build_task(
        task_type="account_balance_query",
        concept_id="DC-19",
        persona=_persona(),
        boundary_config=BoundaryConfig(id="BD-C3", side="frozen"),
        rng=random.Random(17),
        task_id="entail_balance_frozen_ok",
    )
    assert task.metadata.expected_terminal_action == "Escalate"
    validate_task_instance(task)
    result = apply_invariants(task, random.Random(0), context=BatchInvariantContext())
    assert result.status == ApplyStatus.OK
    assert ENTAILMENT_INV.check(task) is None


def test_purchase_contract_not_filed_fwr_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")
    task = build_task(
        task_type="withdrawal_for_purchase",
        concept_id="DC-03",
        persona=_persona(),
        boundary_config=BoundaryConfig(id="BD-C1", side="not_filed"),
        rng=random.Random(19),
        task_id="entail_purchase_not_filed_ok",
    )
    assert task.metadata.expected_terminal_action == "FinishWithRefusal"
    validate_task_instance(task)
    assert ENTAILMENT_INV.check(task) is None


def test_build_task_enforces_full_registry_via_apply_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Acceptance: a temporary HARD invariant is triggered on the build_task path."""
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")

    def _always_fail(_draft: CanonicalTask) -> Any:
        from agentic_gov.task_factory.invariants import Violation

        return Violation(
            name="tmp_hard_probe",
            severity=Severity.HARD,
            reason="temporary HARD probe for production-path wiring",
        )

    probe = Invariant(
        name="tmp_hard_probe",
        severity=Severity.HARD,
        applies_to=lambda _d: True,
        check=_always_fail,
        repair=None,
        promote=None,
    )
    with _IsolatedRegistry():
        # Keep budget + entailment-unrelated baseline empty; only the probe runs.
        _REGISTRY.append(probe)
        with pytest.raises(AssertionError, match="tmp_hard_probe"):
            build_task(
                task_type="account_balance_query",
                concept_id="DC-01",
                persona=_persona(),
                rng=random.Random(23),
                task_id="entail_registry_probe",
            )
