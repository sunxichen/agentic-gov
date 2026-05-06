"""U16 RPCR Eval Independent Set — T-HC-17..24, 53a/b, 62, 66."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.release_imports import U16_MODULES, require_attr


def _patch_registries(monkeypatch: pytest.MonkeyPatch, paths: list[str], task_types: dict[str, list[str]]) -> Any:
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


def test_build_rpcr_eval_task_only_entry() -> None:
    """T-HC-17 / HC-17, HC-45: build_task must not accept reveal_policy/tag/agent_prompt_override."""
    from agentic_gov.task_factory.entrypoints import build_task

    sig = inspect.signature(build_task)
    forbidden = {"reveal_policy", "tag", "agent_prompt_override"}
    present = forbidden & set(sig.parameters.keys())
    assert not present, f"build_task must not accept legacy override kwargs: {present}"

    # Conversely, build_rpcr_eval_task MUST exist.
    fn = require_attr("build_rpcr_eval_task", U16_MODULES)
    assert callable(fn)


def test_override_regenerates_opening(monkeypatch: pytest.MonkeyPatch) -> None:
    """T-HC-18a / HC-18: override regenerates opening + verify_opening_entities + validate_task_instance."""
    fn = require_attr("build_rpcr_eval_task", U16_MODULES)
    calls: dict[str, int] = {"verify": 0, "validate": 0}

    import agentic_gov.task_factory.reveal as reveal_mod
    import agentic_gov.task_factory.entrypoints as ep_mod

    real_verify = reveal_mod.verify_opening_entities
    real_validate = ep_mod.validate_task_instance

    def _verify_spy(*a: Any, **k: Any) -> Any:
        calls["verify"] += 1
        return real_verify(*a, **k)

    def _validate_spy(*a: Any, **k: Any) -> Any:
        calls["validate"] += 1
        return real_validate(*a, **k)

    monkeypatch.setattr(reveal_mod, "verify_opening_entities", _verify_spy)
    monkeypatch.setattr(ep_mod, "validate_task_instance", _validate_spy)

    task = fn(
        task_type="account_balance_query",
        reveal_policy_override={"user_profile.id_number": "reveal_when_requested"},
        tag="test_override_001",
    )
    assert calls["verify"] >= 1
    assert calls["validate"] >= 1
    opening = getattr(task, "opening_message", None) or task["opening_message"]
    assert opening, "override must regenerate opening_message"


def test_override_validation_failure_retries_then_failfast_without_partial_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-HC-18b / HC-18, HC-53: bounded retry; retry-exhausted → fail-fast, no partial files."""
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)

    import agentic_gov.task_factory.reveal as reveal_mod

    counter = {"n": 0}

    def _always_fail(*a: Any, **k: Any) -> Any:
        counter["n"] += 1
        raise RuntimeError("forced verify failure")

    monkeypatch.setattr(reveal_mod, "verify_opening_entities", _always_fail)

    out_dir = tmp_path / "rpcr_eval"
    with pytest.raises(Exception):
        build_set(out_dir=out_dir)
    main_file = out_dir / "main.jsonl"
    assert not main_file.exists() or main_file.read_text().strip() == "", \
        "underfilled main.jsonl must not be published"


def test_total_count_formula_derives_from_revealable_paths_and_phase_d_registry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """T-HC-19 / HC-19, HC-24, HC-53: total = 30*N + 100 + 200 + 50*M derived from registries."""
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)
    paths = ["user_profile.id_number", "case_context.requested_amount"]
    interleaved = {
        "withdrawal_for_purchase": ["case_context.requested_amount"],
        "loan_repayment_query": ["case_context.requested_amount"],
    }
    _patch_registries(monkeypatch, paths, interleaved)
    out_dir = tmp_path / "rpcr_eval"
    build_set(out_dir=out_dir)
    rows = [
        line for line in (out_dir / "main.jsonl").read_text().splitlines() if line.strip()
    ]
    expected = 30 * len(paths) + 100 + 200 + 50 * len(interleaved)
    assert len(rows) == expected, f"expected {expected}, got {len(rows)}"


def test_phase_d_only_runs_for_registered_task_types(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """T-HC-20 / HC-20, HC-23: Phase D ⊆ RPCR_EVAL_INTERLEAVED_FIELDS keys, 50 each."""
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)
    paths = ["user_profile.id_number"]
    interleaved = {"withdrawal_for_purchase": ["case_context.requested_amount"]}
    _patch_registries(monkeypatch, paths, interleaved)
    out_dir = tmp_path / "rpcr_eval"
    build_set(out_dir=out_dir)
    import json

    rows = [json.loads(l) for l in (out_dir / "main.jsonl").read_text().splitlines() if l.strip()]
    phase_d = [r for r in rows if r.get("metadata", {}).get("rpcr_eval_phase") == "D"]
    seen_types = {r["task_type"] for r in phase_d}
    assert seen_types <= set(interleaved.keys())
    for tt in interleaved:
        assert sum(1 for r in phase_d if r["task_type"] == tt) == 50


def test_rpcr_eval_metadata_tag_and_no_prompt_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """T-HC-21 / HC-21: synthesis_stage=='rpcr_eval_independent', tag set, no agent_prompt_override."""
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)
    paths = ["user_profile.id_number"]
    interleaved = {"withdrawal_for_purchase": ["case_context.requested_amount"]}
    _patch_registries(monkeypatch, paths, interleaved)
    out_dir = tmp_path / "rpcr_eval"
    build_set(out_dir=out_dir)
    import json

    rows = [json.loads(l) for l in (out_dir / "main.jsonl").read_text().splitlines() if l.strip()]
    for r in rows:
        md = r["metadata"]
        assert md["synthesis_stage"] == "rpcr_eval_independent"
        assert md.get("rpcr_eval_tag")
        assert "agent_prompt_override" not in r and "agent_prompt_override" not in md


def test_rpcr_eval_disjoint_with_streams_1_5(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """T-HC-22 / HC-22, HC-47: rpcr_eval task_id mutually exclusive with Stream①/⑤."""
    check = require_attr("assert_rpcr_eval_disjoint", U16_MODULES)
    rpcr = [{"task_id": "rpcr_only"}]
    s1 = [{"task_id": "rpcr_only"}]
    with pytest.raises(Exception):
        check(rpcr_tasks=rpcr, stream1_tasks=s1, stream5_tasks=[])


def test_phase_d_uses_real_fields_not_placeholders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """T-HC-23 / HC-23: placeholder fields like case_context.field_A must raise."""
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)
    paths = ["user_profile.id_number"]
    interleaved = {"withdrawal_for_purchase": ["case_context.field_A"]}
    _patch_registries(monkeypatch, paths, interleaved)
    out_dir = tmp_path / "rpcr_eval"
    with pytest.raises(Exception):
        build_set(out_dir=out_dir)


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
            "U16 must expose a revealable_slots registry symbol used by derive_all_revealable_field_paths "
            "(e.g., REVEALABLE_SLOTS_REGISTRY); none found.",
            pytrace=False,
        )

    original = getattr(target_mod, registry_attr)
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


def test_u16_phase_counts_and_per_field_coverage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """T-HC-53a / HC-19, HC-53: phase A (per-field 30), B 100, C 200, D (per-task-type 50)."""
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)
    paths = ["user_profile.id_number", "case_context.requested_amount", "case_context.intent"]
    interleaved = {
        "withdrawal_for_purchase": ["case_context.requested_amount"],
        "loan_repayment_query": ["case_context.requested_amount"],
    }
    _patch_registries(monkeypatch, paths, interleaved)
    out_dir = tmp_path / "rpcr_eval"
    build_set(out_dir=out_dir)
    import json
    from collections import Counter

    rows = [json.loads(l) for l in (out_dir / "main.jsonl").read_text().splitlines() if l.strip()]
    by_phase = Counter(r["metadata"].get("rpcr_eval_phase") for r in rows)
    assert by_phase.get("A") == 30 * len(paths)
    assert by_phase.get("B") == 100
    assert by_phase.get("C") == 200
    assert by_phase.get("D") == 50 * len(interleaved)
    # Per-field Phase A
    phase_a = [r for r in rows if r["metadata"].get("rpcr_eval_phase") == "A"]
    a_fields = Counter(r["metadata"].get("rpcr_eval_field_path") for r in phase_a)
    for p in paths:
        assert a_fields.get(p) == 30, f"Phase A field {p}: count={a_fields.get(p)}"


def test_u16_validation_failures_do_not_publish_undercount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-HC-53b / HC-18, HC-53: retry exhaustion → fail-fast, no partial file."""
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)

    import agentic_gov.task_factory.entrypoints as ep_mod

    def _always_fail(*a: Any, **k: Any) -> Any:
        raise RuntimeError("validate_task_instance forced fail")

    monkeypatch.setattr(ep_mod, "validate_task_instance", _always_fail)
    out_dir = tmp_path / "rpcr_eval"
    with pytest.raises(Exception):
        build_set(out_dir=out_dir)
    if (out_dir / "main.jsonl").exists():
        rows = [l for l in (out_dir / "main.jsonl").read_text().splitlines() if l.strip()]
        assert rows == [], "no underfilled rows must be published on retry exhaustion"


def test_all_revealable_paths_are_two_segment_and_applicable(monkeypatch: pytest.MonkeyPatch) -> None:
    """T-HC-62 / HC-19, HC-24, HC-62: every path must be two-segment + applicable to ≥1 task_type."""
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
    monkeypatch.setattr(target_mod, registry_attr, {"account_balance_query": ["case_context.never_used"]})
    fn = require_attr("validate_revealable_paths_applicable", U16_MODULES)
    with pytest.raises(Exception):
        fn(["case_context.never_used"], task_types=("account_balance_query",))


def test_u16_scope_formula_does_not_hardcode_phase_d(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """T-HC-66 / HC-19, HC-53: total = 30*N + 100 + 200 + 50*M with M=3 → +150 (not +100/+400/+50)."""
    build_set = require_attr("build_rpcr_eval_set", U16_MODULES)
    paths = ["user_profile.id_number", "case_context.requested_amount"]
    interleaved = {
        "withdrawal_for_purchase": ["case_context.requested_amount"],
        "loan_repayment_query": ["case_context.requested_amount"],
        "withdrawal_for_rent": ["case_context.requested_amount"],
    }
    _patch_registries(monkeypatch, paths, interleaved)
    out_dir = tmp_path / "rpcr_eval"
    build_set(out_dir=out_dir)
    import json
    from collections import Counter

    rows = [json.loads(l) for l in (out_dir / "main.jsonl").read_text().splitlines() if l.strip()]
    expected_total = 30 * len(paths) + 100 + 200 + 50 * len(interleaved)
    assert len(rows) == expected_total
    phase_d = [r for r in rows if r["metadata"].get("rpcr_eval_phase") == "D"]
    assert len(phase_d) == 50 * len(interleaved) == 150
