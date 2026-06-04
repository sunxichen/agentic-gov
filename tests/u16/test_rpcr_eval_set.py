"""U16 RPCR Eval Independent Set — T-HC-17..24, 53a/b, 62, 66."""

from __future__ import annotations

import importlib
import inspect
import json
import random
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.release_imports import GATE_MODULES, U16_MODULES, require_attr


def _patch_registries(
    monkeypatch: pytest.MonkeyPatch, paths: list[str], task_types: dict[str, list[str]]
) -> Any:
    """Monkeypatch ALL_REVEALABLE_FIELD_PATHS and RPCR_EVAL_INTERLEAVED_FIELDS in u16 modules."""
    patched: list[Any] = []
    for mod_name in U16_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, "ALL_REVEALABLE_FIELD_PATHS"):
            monkeypatch.setattr(mod, "ALL_REVEALABLE_FIELD_PATHS", tuple(paths))
            patched.append(mod)
        if hasattr(mod, "RPCR_EVAL_INTERLEAVED_FIELDS"):
            monkeypatch.setattr(mod, "RPCR_EVAL_INTERLEAVED_FIELDS", dict(task_types))
            patched.append(mod)
    return patched


def _persona() -> dict[str, Any]:
    return {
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


def _modelish_to_dict(value: Any) -> Any:
    if isinstance(value, dict):
        return value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump(mode="json")
        if isinstance(dumped, dict):
            return dumped
    return value


def _read_nested(value: Any, *path: str) -> Any:
    current = _modelish_to_dict(value)
    for part in path:
        if isinstance(current, dict):
            current = current.get(part)
        else:
            current = getattr(current, part, None)
        current = _modelish_to_dict(current)
        if current is None:
            return None
    return current


def test_build_rpcr_eval_task_only_entry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """T-HC-17 / HC-17, HC-45: build_task must not accept reveal_policy/tag/agent_prompt_override;
    build_rpcr_eval_set must not call legacy build_task signature."""
    from agentic_gov.task_factory.entrypoints import build_task

    sig = inspect.signature(build_task)
    forbidden = {"reveal_policy", "tag", "agent_prompt_override"}
    present = forbidden & set(sig.parameters.keys())
    assert not present, f"build_task must not accept legacy override kwargs: {present}"

    # Conversely, build_rpcr_eval_task MUST exist.
    fn = require_attr("build_rpcr_eval_task", U16_MODULES)
    assert callable(fn)

    # Monkeypatch legacy build_task to fail-fast if called with old kwargs,
    # then actually call build_rpcr_eval_set to verify it doesn't call the
    # old entry and that build_set routes construction through build_rpcr_eval_task.
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)

    legacy_called = {"flag": False}
    rpcr_task_calls = {"n": 0}

    def _legacy_fail(*a: Any, **k: Any) -> Any:
        if any(kw in k for kw in ("reveal_policy", "tag", "agent_prompt_override")):
            legacy_called["flag"] = True
            raise RuntimeError("build_task called with legacy override kwargs")
        return build_task(*a, **k)

    def _rpcr_task_spy(*a: Any, **k: Any) -> Any:
        rpcr_task_calls["n"] += 1
        return fn(*a, **k)

    entrypoints_mod = importlib.import_module("agentic_gov.task_factory.entrypoints")
    monkeypatch.setattr(entrypoints_mod, "build_task", _legacy_fail)

    for mod_name in U16_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, "build_rpcr_eval_task"):
            monkeypatch.setattr(mod, "build_rpcr_eval_task", _rpcr_task_spy)
        for attr_name in vars(mod):
            if attr_name == "build_task" or attr_name.endswith(".build_task"):
                monkeypatch.setattr(mod, attr_name, _legacy_fail)

    build_set(out_dir=tmp_path / "rpcr_eval_guard", allow_offline_test=True)
    assert rpcr_task_calls["n"] >= 1, (
        "build_rpcr_eval_set must route task construction through build_rpcr_eval_task, "
        "not a separately bound build_task alias"
    )
    assert not legacy_called["flag"], (
        "build_rpcr_eval_set must not call build_task with legacy "
        "reveal_policy / tag / agent_prompt_override kwargs"
    )


def test_build_rpcr_eval_set_blocks_offline_mode_for_production(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")

    with pytest.raises(Exception, match="offline_test"):
        build_set(out_dir=tmp_path / "rpcr_eval")


def test_override_regenerates_opening(monkeypatch: pytest.MonkeyPatch) -> None:
    """T-HC-18a / HC-18.

    Override regenerates opening + verify_opening_entities + validate_task_instance.

    Must verify: (1) opening_message differs from original build_task output,
    (2) verify_opening_entities and validate_task_instance are actually called.
    """
    fn = require_attr("build_rpcr_eval_task", U16_MODULES)
    calls: dict[str, int] = {"verify": 0, "validate": 0}

    import agentic_gov.task_factory.entrypoints as ep_mod
    import agentic_gov.task_factory.reveal as reveal_mod
    from agentic_gov.task_factory.entrypoints import build_task

    original_task = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_persona(),
        rng=random.Random(11),
    )
    original_opening = (
        original_task.get("opening_message")
        if isinstance(original_task, dict)
        else getattr(original_task, "opening_message", None)
    )
    assert original_opening, "baseline build_task must produce a non-empty opening_message"

    real_verify = getattr(reveal_mod, "verify_opening_entities", None)
    real_validate = getattr(ep_mod, "validate_task_instance", None)

    def _verify_spy(*a: Any, **k: Any) -> Any:
        calls["verify"] += 1
        if real_verify:
            return real_verify(*a, **k)
        return None

    def _validate_spy(*a: Any, **k: Any) -> Any:
        calls["validate"] += 1
        if real_validate:
            return real_validate(*a, **k)
        return None

    if real_verify:
        monkeypatch.setattr(reveal_mod, "verify_opening_entities", _verify_spy)
    if real_validate:
        monkeypatch.setattr(ep_mod, "validate_task_instance", _validate_spy)

    override_rule = "reveal_in_opening"
    task = fn(
        task_type="account_balance_query",
        reveal_policy_override={"user_profile.id_number": override_rule},
        tag="test_override_001",
        allow_offline_test=True,
    )
    assert calls["verify"] >= 1, "verify_opening_entities must be called after override"
    assert calls["validate"] >= 1, "validate_task_instance must be called after override"
    opening = (
        task.get("opening_message")
        if isinstance(task, dict)
        else getattr(task, "opening_message", None)
    )
    hidden_truth = (
        task.get("hidden_truth") if isinstance(task, dict) else getattr(task, "hidden_truth", None)
    )
    reveal_policy = (
        task.get("reveal_policy")
        if isinstance(task, dict)
        else getattr(task, "reveal_policy", None)
    )
    assert opening, "override must regenerate opening_message"
    assert opening != original_opening, (
        "overridden opening_message must differ from original build_task output"
    )
    id_number = _read_nested(hidden_truth, "user_profile", "id_number")
    assert reveal_policy and reveal_policy.get("user_profile.id_number") == override_rule, (
        "override task must carry the requested reveal_policy_override for user_profile.id_number"
    )
    assert id_number, "override task baseline must expose a concrete hidden user_profile.id_number"
    assert str(id_number) in opening, (
        "opening regeneration must reflect override semantics by surfacing the "
        "overridden id_number in opening_message"
    )


def test_override_validation_failure_retries_then_failfast_without_partial_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-HC-18b / HC-18, HC-53: bounded retry; first-failure-then-success retry;
    retry-exhausted → fail-fast, no partial files; diagnostic report.

    Case 1: transient failure → retry succeeds → output must exist with
    full quota, retry counter must be in expected range.
    Case 2: persistent failure → retry exhausted → fail-fast, no partial
    file, diagnostic report must record failure.
    """
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)

    import agentic_gov.task_factory.reveal as reveal_mod

    # --- Case 1: transient failure → retry succeeds → full quota must be met ---
    # Patch registries to known sizes so expected total is computable.
    _transient_paths = ["user_profile.id_number", "case_context.requested_amount"]
    _transient_interleaved = {
        "withdrawal_for_purchase": ["case_context.requested_amount"],
        "loan_repayment_query": ["case_context.requested_amount"],
    }
    _patch_registries(monkeypatch, _transient_paths, _transient_interleaved)
    _expected_total = 30 * len(_transient_paths) + 400

    verify_attempts_by_candidate: dict[str, int] = {}
    targeted_candidate: dict[str, str | None] = {"id": None}

    def _candidate_id(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
        for key in ("tag", "task_id", "rpcr_eval_tag", "determinism_key"):
            value = kwargs.get(key)
            if value is not None:
                return str(value)
        for arg in args:
            if isinstance(arg, dict):
                for key in ("tag", "task_id", "rpcr_eval_tag"):
                    value = arg.get(key)
                    if value is not None:
                        return str(value)
            task_id = getattr(arg, "task_id", None)
            if task_id is not None:
                return str(task_id)
        return "__unknown_candidate__"

    def _transient_fail_then_succeed(*a: Any, **k: Any) -> Any:
        candidate = _candidate_id(a, k)
        if targeted_candidate["id"] is None:
            targeted_candidate["id"] = candidate
        verify_attempts_by_candidate[candidate] = verify_attempts_by_candidate.get(candidate, 0) + 1
        if candidate == targeted_candidate["id"] and verify_attempts_by_candidate[candidate] <= 2:
            raise RuntimeError("transient verify failure")
        return None

    transient_original = getattr(reveal_mod, "verify_opening_entities", None)
    monkeypatch.setattr(reveal_mod, "verify_opening_entities", _transient_fail_then_succeed)
    for mod_name in U16_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, "verify_opening_entities"):
            monkeypatch.setattr(mod, "verify_opening_entities", _transient_fail_then_succeed)
        if transient_original is not None:
            for attr_name, attr_value in vars(mod).items():
                if callable(attr_value) and attr_value is transient_original:
                    monkeypatch.setattr(mod, attr_name, _transient_fail_then_succeed)
    out_dir_transient = tmp_path / "rpcr_eval_transient"
    build_set(out_dir=out_dir_transient, allow_offline_test=True)
    main_file = out_dir_transient / "main.jsonl"
    assert main_file.exists(), "transient retry must eventually produce output file"
    rows = [line for line in main_file.read_text().splitlines() if line.strip()]
    assert len(rows) == _expected_total, (
        f"transient retry must produce full quota {_expected_total}, got {len(rows)}"
    )
    assert targeted_candidate["id"] is not None, "transient case must identify a retried candidate"
    assert verify_attempts_by_candidate[targeted_candidate["id"]] >= 3, (
        "bounded retry must retry the same candidate after transient validation failures "
        f"until it succeeds; attempts={verify_attempts_by_candidate}"
    )
    # --- Case 2: persistent failure → retry exhausted → fail-fast ---
    counter = {"n": 0}

    def _always_fail(*a: Any, **k: Any) -> Any:
        counter["n"] += 1
        raise RuntimeError("forced verify failure")

    persistent_original = getattr(reveal_mod, "verify_opening_entities", None)
    monkeypatch.setattr(reveal_mod, "verify_opening_entities", _always_fail)
    for mod_name in U16_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, "verify_opening_entities"):
            monkeypatch.setattr(mod, "verify_opening_entities", _always_fail)
        if persistent_original is not None:
            for attr_name, attr_value in vars(mod).items():
                if callable(attr_value) and attr_value is persistent_original:
                    monkeypatch.setattr(mod, attr_name, _always_fail)
    out_dir = tmp_path / "rpcr_eval"
    with pytest.raises(Exception):
        build_set(out_dir=out_dir, allow_offline_test=True)
    # Verify retry was attempted (not just single-attempt fail)
    assert counter["n"] > 1, "bounded retry must attempt multiple times before fail-fast"
    main_file = out_dir / "main.jsonl"
    assert not main_file.exists() or main_file.read_text().strip() == "", (
        "underfilled main.jsonl must not be published"
    )

    # Diagnostic report must exist recording the failure
    diag_path = out_dir / "_meta" / "diagnostic_report.yaml"
    if not diag_path.exists():
        diag_path = out_dir / "_meta" / "diagnostic_report.jsonl"
    # Implementation must produce some diagnostic record on retry exhaustion
    diag_candidates = (
        list((out_dir / "_meta").glob("*diagnostic*")) if (out_dir / "_meta").exists() else []
    )
    assert diag_path.exists() or diag_candidates, (
        "retry-exhausted fail-fast must produce a diagnostic report recording the failure"
    )


def test_total_count_formula_derives_from_revealable_paths_and_phase_d_registry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """T-HC-19 / HC-19, HC-24, HC-53: total = 30*N + 400 derived from revealable paths."""
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)
    paths = ["user_profile.id_number", "case_context.requested_amount"]
    interleaved = {
        "withdrawal_for_purchase": ["case_context.requested_amount"],
        "loan_repayment_query": ["case_context.requested_amount"],
    }
    _patch_registries(monkeypatch, paths, interleaved)
    out_dir = tmp_path / "rpcr_eval"
    build_set(out_dir=out_dir, allow_offline_test=True)
    rows = [line for line in (out_dir / "main.jsonl").read_text().splitlines() if line.strip()]
    expected = 30 * len(paths) + 400
    assert len(rows) == expected, f"expected {expected}, got {len(rows)}"


def test_phase_d_only_runs_for_registered_task_types(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """T-HC-20 / HC-20, HC-23: Phase D ⊆ RPCR_EVAL_INTERLEAVED_FIELDS keys."""
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)
    paths = ["user_profile.id_number"]
    interleaved = {"withdrawal_for_purchase": ["case_context.requested_amount"]}
    _patch_registries(monkeypatch, paths, interleaved)
    out_dir = tmp_path / "rpcr_eval"
    build_set(out_dir=out_dir, allow_offline_test=True)

    rows = [
        json.loads(line)
        for line in (out_dir / "main.jsonl").read_text().splitlines()
        if line.strip()
    ]
    phase_d = [r for r in rows if r.get("metadata", {}).get("rpcr_eval_phase") == "D"]
    seen_types = {r["task_type"] for r in phase_d}
    assert seen_types <= set(interleaved.keys())
    assert len(phase_d) == 100
    for tt in interleaved:
        assert sum(1 for r in phase_d if r["task_type"] == tt) > 0


def test_rpcr_eval_metadata_tag_and_no_prompt_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """T-HC-21 / HC-21: independent synthesis tag and no prompt override."""
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)
    paths = ["user_profile.id_number"]
    interleaved = {"withdrawal_for_purchase": ["case_context.requested_amount"]}
    _patch_registries(monkeypatch, paths, interleaved)
    out_dir = tmp_path / "rpcr_eval"
    build_set(out_dir=out_dir, allow_offline_test=True)

    rows = [
        json.loads(line)
        for line in (out_dir / "main.jsonl").read_text().splitlines()
        if line.strip()
    ]
    for r in rows:
        md = r["metadata"]
        assert md["synthesis_stage"] == "rpcr_eval_independent"
        assert md.get("rpcr_eval_tag")
        assert "agent_prompt_override" not in r and "agent_prompt_override" not in md


def test_rpcr_eval_disjoint_with_streams_1_5(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """T-HC-22 / HC-22, HC-47: rpcr_eval task_id mutually exclusive with Stream①/⑤."""
    check = require_attr("assert_rpcr_eval_disjoint", U16_MODULES + GATE_MODULES)
    rpcr = [{"task_id": "rpcr_only"}]
    s1 = [{"task_id": "rpcr_only"}]
    with pytest.raises(Exception):
        check(rpcr_tasks=rpcr, stream1_tasks=s1, stream5_tasks=[])


def test_phase_d_uses_real_fields_not_placeholders(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """T-HC-23 / HC-23: placeholder fields like case_context.field_A must raise."""
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)
    paths = ["user_profile.id_number"]
    interleaved = {"withdrawal_for_purchase": ["case_context.field_A"]}
    _patch_registries(monkeypatch, paths, interleaved)
    out_dir = tmp_path / "rpcr_eval"
    with pytest.raises(Exception):
        build_set(out_dir=out_dir, allow_offline_test=True)


def test_all_revealable_field_paths_derived_from_revealable_slots_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-HC-24 / HC-24: ALL_REVEALABLE_FIELD_PATHS must derive dynamically from registry."""
    derive = require_attr("derive_all_revealable_field_paths", U16_MODULES)
    base = derive()
    assert isinstance(base, (list, tuple)) and len(base) > 0

    # Patch a per-task-type revealable_slots registry source if available.
    registry_attr = None
    target_mod = None
    for mod_name in U16_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for name in ("REVEALABLE_SLOTS_REGISTRY", "TASK_TYPE_REVEALABLE_SLOTS"):
            if hasattr(mod, name):
                registry_attr = name
                target_mod = mod
                break
        if registry_attr:
            break

    if registry_attr is None or target_mod is None:
        pytest.fail(
            "U16 must expose a revealable_slots registry symbol used by "
            "derive_all_revealable_field_paths "
            "(e.g., REVEALABLE_SLOTS_REGISTRY); none found.",
            pytrace=False,
        )

    getattr(target_mod, registry_attr)
    monkeypatch.setattr(
        target_mod,
        registry_attr,
        {"account_balance_query": ["case_context.synthetic_field"]},
    )
    derived = derive()
    assert "case_context.synthetic_field" in derived
    # Removed field disappears.
    monkeypatch.setattr(target_mod, registry_attr, {"account_balance_query": []})
    derived2 = derive()
    assert "case_context.synthetic_field" not in derived2


def test_u16_phase_counts_and_per_field_coverage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """T-HC-53a / HC-19, HC-53: phase A (per-field 30), B 100, C 200, D 100."""
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)
    paths = ["user_profile.id_number", "case_context.requested_amount", "case_context.intent"]
    interleaved = {
        "withdrawal_for_purchase": ["case_context.requested_amount"],
        "loan_repayment_query": ["case_context.requested_amount"],
    }
    _patch_registries(monkeypatch, paths, interleaved)
    out_dir = tmp_path / "rpcr_eval"
    build_set(out_dir=out_dir, allow_offline_test=True)
    from collections import Counter

    rows = [
        json.loads(line)
        for line in (out_dir / "main.jsonl").read_text().splitlines()
        if line.strip()
    ]
    by_phase = Counter(r["metadata"].get("rpcr_eval_phase") for r in rows)
    assert by_phase.get("A") == 30 * len(paths)
    assert by_phase.get("B") == 100
    assert by_phase.get("C") == 200
    assert by_phase.get("D") == 100
    # Per-field Phase A
    phase_a = [r for r in rows if r["metadata"].get("rpcr_eval_phase") == "A"]
    a_fields = Counter(r["metadata"].get("rpcr_eval_field_path") for r in phase_a)
    for p in paths:
        assert a_fields.get(p) == 30, f"Phase A field {p}: count={a_fields.get(p)}"


def test_u16_validation_failures_do_not_publish_undercount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-HC-53b / HC-18, HC-53: retry exhaustion → fail-fast, no partial file;
    bounded retry count must be attempted; diagnostic report records failure."""
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)

    import agentic_gov.task_factory.entrypoints as ep_mod

    call_counter = {"n": 0}

    def _always_fail(*a: Any, **k: Any) -> Any:
        call_counter["n"] += 1
        raise RuntimeError("validate_task_instance forced fail")

    monkeypatch.setattr(ep_mod, "validate_task_instance", _always_fail)
    out_dir = tmp_path / "rpcr_eval"
    with pytest.raises(Exception):
        build_set(out_dir=out_dir, allow_offline_test=True)
    # Bounded retry must have been attempted (not just single call)
    assert call_counter["n"] > 1, (
        f"bounded retry must attempt multiple times, only {call_counter['n']} calls observed"
    )
    if (out_dir / "main.jsonl").exists():
        rows = [line for line in (out_dir / "main.jsonl").read_text().splitlines() if line.strip()]
        assert rows == [], "no underfilled rows must be published on retry exhaustion"
    # Diagnostic report must exist recording the failure
    meta_dir = out_dir / "_meta"
    diag_candidates = list(meta_dir.glob("*diagnostic*")) if meta_dir.exists() else []
    assert diag_candidates, (
        "retry-exhausted fail-fast must produce a diagnostic report in out_dir/_meta/ "
        "matching '*diagnostic*' — required by HC-53"
    )


def test_all_revealable_paths_are_two_segment_and_applicable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-HC-62 / HC-19, HC-24, HC-62: paths are two-segment and applicable."""
    derive = require_attr("derive_all_revealable_field_paths", U16_MODULES)

    # Patch the registry to introduce a malformed (non-two-segment) field.
    registry_attr = None
    target_mod = None
    for mod_name in U16_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for name in ("REVEALABLE_SLOTS_REGISTRY", "TASK_TYPE_REVEALABLE_SLOTS"):
            if hasattr(mod, name):
                registry_attr = name
                target_mod = mod
                break
        if registry_attr:
            break
    if registry_attr is None or target_mod is None:
        pytest.fail("U16 revealable_slots registry not exposed", pytrace=False)

    monkeypatch.setattr(target_mod, registry_attr, {"account_balance_query": ["field_A"]})
    with pytest.raises(Exception):
        derive()

    # Non-applicable two-segment field must also raise.
    monkeypatch.setattr(
        target_mod, registry_attr, {"account_balance_query": ["case_context.never_used"]}
    )
    fn = require_attr("validate_revealable_paths_applicable", U16_MODULES)
    with pytest.raises(Exception):
        fn(["case_context.never_used"], task_types=("account_balance_query",))


def test_u16_scope_formula_does_not_hardcode_phase_d(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """T-HC-66 / HC-19, HC-53: total = 30*N + 400, independent of phase-D width."""
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)
    paths = ["user_profile.id_number", "case_context.requested_amount"]
    interleaved = {
        "withdrawal_for_purchase": ["case_context.requested_amount"],
        "loan_repayment_query": ["case_context.requested_amount"],
        "withdrawal_for_rent": ["case_context.requested_amount"],
    }
    _patch_registries(monkeypatch, paths, interleaved)
    out_dir = tmp_path / "rpcr_eval"
    build_set(out_dir=out_dir, allow_offline_test=True)

    rows = [
        json.loads(line)
        for line in (out_dir / "main.jsonl").read_text().splitlines()
        if line.strip()
    ]
    expected_total = 30 * len(paths) + 400
    assert len(rows) == expected_total
    phase_d = [r for r in rows if r["metadata"].get("rpcr_eval_phase") == "D"]
    assert len(phase_d) == 100
    assert {r["task_type"] for r in phase_d} == set(interleaved)
