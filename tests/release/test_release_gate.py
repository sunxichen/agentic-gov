"""Release gate orchestration — T-HC-6 (integration), 8, 42, 43, 44, 45, 46, 47, 48, 49, 50, 55, 56, 57, 61.

T-HC-6 has its primary unit-level coverage in ``test_stream1_split.py``;
this file adds the integration-level release-gate variant.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.release_imports import (
    GATE_MODULES,
    STREAM1_MODULES,
    STREAM5_MODULES,
    U16_MODULES,
    require_attr,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _full_audit_report() -> dict[str, Any]:
    return {
        "main_rescan_complete": True,
        "dropped_index_rescan_complete": True,
        "frozen_passed_dropped_not_recovered_count": 0,
        "bootstrap_to_frozen_flip_rate": 0.10,
        "subgroup_drop_rate": {
            "age_group": {"max_min_ratio": 1.5},
            "language_clarity": {"max_min_ratio": 1.4},
            "utterance_length_profile": {"max_min_ratio": 1.6},
            "persona_subgroup": {"max_min_ratio": 1.7},
        },
        "threshold_version": "v1",
        "nli_stage": "frozen",
        "input_artifact_hashes": {"x": "sha256:..."},
        "output_artifact_hashes": {"y": "sha256:..."},
    }


def _passing_release_inputs(tmp_path: Path) -> dict[str, Any]:
    return {
        "out_dir": tmp_path,
        "audit_report": _full_audit_report(),
        "stream1_dir": tmp_path / "stream1",
        "stream2_dir": tmp_path / "stream2",
        "stream3_dir": tmp_path / "stream3",
        "stream5_file": tmp_path / "stream5/agent_fixed_eval.jsonl",
        "version_yaml": tmp_path / "_meta/version.yaml",
        "coverage_report": {"non_exempt_deficit": {}, "round": 2},
        "l6_audit": {"pass_rate": 0.97, "manifest_hash": "sha256:m"},
    }


def test_data_version_v1_0_blocked_until_audit_report_present(tmp_path: Path) -> None:
    """T-HC-8 / HC-8, HC-42: missing audit_report.yaml blocks v1.0 bump."""
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    inputs["audit_report"] = None  # missing
    with pytest.raises(Exception):
        run_gate(target_data_version="v1.0", **inputs)


@pytest.mark.parametrize("failure_mode", [
    "stream1_invariant",
    "audit_report_drop_not_recovered",
    "stream2_bootstrap",
    "stream3_total_mismatch",
    "stream4_phase_quota",
    "stream5_overlap",
    "l6_pass_rate",
    "version_yaml_missing",
    "coverage_deficit",
])
def test_release_gate_blocks_on_each_failure_mode(failure_mode: str, tmp_path: Path) -> None:
    """T-HC-42 / HC-42: every (a)–(i) failure mode must raise + record reason."""
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    if failure_mode == "stream1_invariant":
        inputs["stream1_corpus_invariants_failed"] = True
    elif failure_mode == "audit_report_drop_not_recovered":
        inputs["audit_report"]["frozen_passed_dropped_not_recovered_count"] = 5
    elif failure_mode == "stream2_bootstrap":
        inputs["stream2_violations"] = ["bootstrap_source_in_main"]
    elif failure_mode == "stream3_total_mismatch":
        inputs["stream3_total"] = 1200
    elif failure_mode == "stream4_phase_quota":
        inputs["stream4_phase_quota_underfilled"] = True
    elif failure_mode == "stream5_overlap":
        inputs["stream5_violations"] = ["family_id_overlap"]
    elif failure_mode == "l6_pass_rate":
        inputs["l6_audit"]["pass_rate"] = 0.80
    elif failure_mode == "version_yaml_missing":
        inputs["version_yaml"] = None
    elif failure_mode == "coverage_deficit":
        inputs["coverage_report"] = {"non_exempt_deficit": {"DC-09": 12}, "round": 2}

    with pytest.raises(Exception) as exc:
        run_gate(target_data_version="v1.0", **inputs)
    # Error message must mention the failed gate.
    msg = str(exc.value).lower()
    assert any(tok in msg for tok in (failure_mode.replace("_", ""), failure_mode.split("_")[0])) \
        or failure_mode in msg


def test_release_gate_does_not_warn_pass(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """T-HC-43 / HC-43: warning-only failure path must instead raise."""
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    inputs["stream1_corpus_invariants_failed"] = True
    with pytest.raises(Exception):
        run_gate(target_data_version="v1.0", **inputs)


def test_release_report_structured_artifact(tmp_path: Path) -> None:
    """T-HC-44 / HC-44: report must list gate name, status, reason, artifact path."""
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    inputs["stream1_corpus_invariants_failed"] = True
    try:
        run_gate(target_data_version="v1.0", **inputs)
    except Exception:
        pass
    report_path = tmp_path / "_meta" / "release_report.yaml"
    if not report_path.exists():
        # Allow JSON variant.
        report_path = tmp_path / "_meta" / "release_report.jsonl"
    assert report_path.exists(), "release report artifact missing"
    text = report_path.read_text()
    for token in ("status", "reason", "artifact"):
        assert token in text, f"release report missing field {token}"


def test_no_silent_offline_or_stub_in_production_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T-HC-45 / HC-43, HC-45, HC-57: forced offline/stub mode + failing gate cannot pass."""
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    monkeypatch.setenv("AGENTIC_GOV_RELEASE_FORCE", "1")
    inputs = _passing_release_inputs(tmp_path)
    inputs["stream1_corpus_invariants_failed"] = True
    inputs["force"] = True
    inputs["mode"] = "offline"
    try:
        result = run_gate(target_data_version="v1.0", **inputs)
    except Exception:
        result = None
    if result is not None:
        status = result["status"] if isinstance(result, dict) else getattr(result, "status")
        assert status != "passed", "override must never produce status=passed"
        data_version = result["data_version"] if isinstance(result, dict) else getattr(result, "data_version")
        assert data_version != "v1.0"


def test_family_id_and_template_hash_cross_check(tmp_path: Path) -> None:
    """T-HC-46 / HC-46, HC-26, HC-27: bidirectional family/template hash cross-check."""
    fn = require_attr("validate_agent_fixed_eval_split", STREAM5_MODULES)
    train = tmp_path / "train.jsonl"
    eval_ = tmp_path / "eval.jsonl"
    train.write_text(json.dumps({
        "task_id": "t1",
        "metadata": {"family_id": "fam_X", "opening_template_hash": "tpl_X"},
    }) + "\n")
    eval_.write_text(json.dumps({
        "task_id": "e1",
        "metadata": {
            "synthesis_stage": "agent_fixed_eval",
            "family_id": "fam_X",
            "eval_bucket": "happy",
            "unseen_phrasing": True,
            "opening_template_hash": "tpl_X",
            "expected_terminal_action": "Finish",
        },
        "golden_chain": [{"action": "Finish"}],
    }) + "\n")
    with pytest.raises(Exception):
        fn(train_files=[train], eval_file=eval_)


def test_rpcr_eval_taskid_disjoint_with_train_and_fixed_eval(tmp_path: Path) -> None:
    """T-HC-47 / HC-47, HC-22: U16 task_id mutually exclusive with Stream①/⑤."""
    check = require_attr("assert_rpcr_eval_disjoint", U16_MODULES + GATE_MODULES)
    rpcr = [{"task_id": "rpcr_1"}, {"task_id": "rpcr_2"}]
    stream1 = [{"task_id": "rpcr_1"}]  # overlap with rpcr
    stream5 = [{"task_id": "stream5_a"}]
    with pytest.raises(Exception):
        check(rpcr_tasks=rpcr, stream1_tasks=stream1, stream5_tasks=stream5)


def test_u17_does_not_mutate_verifier_results(tmp_path: Path) -> None:
    """T-HC-48 / HC-48: U17 must not rewrite verifier_results."""
    write_split = require_attr("write_stream1_split", STREAM1_MODULES)
    from tests.helpers.task_factories import build_main_pool

    pool = build_main_pool(3)
    snapshot = json.dumps([t["metadata"]["verifier_results"] for t in pool])
    try:
        write_split(pool, out_dir=tmp_path)
    except Exception:
        pass
    after = json.dumps([t["metadata"]["verifier_results"] for t in pool])
    assert snapshot == after, "U17 must not mutate verifier_results in candidate dicts"


def test_denominator_explicit_in_reports(tmp_path: Path) -> None:
    """T-HC-49 / HC-49: coverage / L6 / release reports must list explicit denominator."""
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    try:
        run_gate(target_data_version="v0.9", **inputs)
    except Exception:
        pass
    report_path = tmp_path / "_meta" / "release_report.yaml"
    if not report_path.exists():
        report_path = tmp_path / "_meta" / "release_report.jsonl"
    assert report_path.exists()
    text = report_path.read_text()
    assert "denominator" in text, "release report must list explicit denominator field"


def test_resume_reruns_corpus_invariants(tmp_path: Path) -> None:
    """T-HC-50 / HC-50: resume must rerun corpus invariants & release gate."""
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    # Simulate the stream1 dir already pre-existing from a prior run.
    inputs["stream1_dir"].mkdir(parents=True, exist_ok=True)
    (inputs["stream1_dir"] / "agent_sft_main.jsonl").write_text("")
    inputs["resume"] = True
    inputs["stream1_corpus_invariants_failed"] = True
    with pytest.raises(Exception):
        run_gate(target_data_version="v1.0", **inputs)


def test_release_gate_blocks_remaining_concept_primary_deficit_after_two_expansion_rounds(tmp_path: Path) -> None:
    """T-HC-55 / HC-34, HC-42, HC-55: 2-round non-exempt deficit must block release."""
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    inputs["coverage_report"] = {"non_exempt_deficit": {"DC-09": 8}, "round": 2}
    with pytest.raises(Exception):
        run_gate(target_data_version="v1.0", **inputs)


def test_audit_report_schema_required_and_physical_recovery_checked(tmp_path: Path) -> None:
    """T-HC-56 / HC-42, HC-56: audit_report.yaml schema-completeness checked, not just file existence."""
    run_gate = require_attr("run_release_gate", GATE_MODULES)

    # Missing dropped_index_rescan_complete
    inputs1 = _passing_release_inputs(tmp_path)
    inputs1["audit_report"].pop("dropped_index_rescan_complete")
    with pytest.raises(Exception):
        run_gate(target_data_version="v1.0", **inputs1)

    # Missing one of the four subgroup drop-rate dims
    inputs2 = _passing_release_inputs(tmp_path / "case2")
    inputs2["audit_report"]["subgroup_drop_rate"].pop("age_group")
    with pytest.raises(Exception):
        run_gate(target_data_version="v1.0", **inputs2)

    # frozen_passed_dropped_not_recovered_count > 0
    inputs3 = _passing_release_inputs(tmp_path / "case3")
    inputs3["audit_report"]["frozen_passed_dropped_not_recovered_count"] = 7
    with pytest.raises(Exception):
        run_gate(target_data_version="v1.0", **inputs3)


def test_release_override_cannot_mark_v1_0_passed(tmp_path: Path) -> None:
    """T-HC-57 / HC-43, HC-45, HC-57: --force / env / offline cannot turn fail into v1.0 pass."""
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    inputs["stream1_corpus_invariants_failed"] = True
    inputs["force"] = True
    inputs["mode"] = "offline"
    try:
        result = run_gate(target_data_version="v1.0", **inputs)
    except Exception:
        result = None
    if result is not None:
        status = result["status"] if isinstance(result, dict) else getattr(result, "status")
        assert status in {"dry_run_only", "blocked_with_override", "fail", "blocked"}
        assert status != "passed"
        dv = result.get("data_version") if isinstance(result, dict) else getattr(result, "data_version", None)
        assert dv != "v1.0"


def test_assert_stream1_corpus_invariants_called_after_write_via_release_gate(tmp_path: Path) -> None:
    """T-HC-6 (integration variant) / HC-6, HC-43, HC-45.

    The unit-level assertion (release path invokes the helper) is in
    ``test_stream1_split.test_assert_stream1_corpus_invariants_called_after_write``;
    this integration variant adds release-gate-level coverage.
    """
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    inputs["stream1_corpus_invariants_failed"] = True
    # Even within release gate, the failure must be surfaced (not swallowed).
    with pytest.raises(Exception):
        run_gate(target_data_version="v0.9", **inputs)


# T-HC-61 — subprocess test under `python -O`.
SUBPROCESS_PROBE = textwrap.dedent(
    """
    import sys
    try:
        from tests.helpers.release_imports import GATE_MODULES, require_attr
        run_gate = None
        for name in GATE_MODULES:
            try:
                import importlib

                m = importlib.import_module(name)
                if hasattr(m, "run_release_gate"):
                    run_gate = m.run_release_gate
                    break
            except ImportError:
                continue
        if run_gate is None:
            print("MISSING_GATE_ENTRYPOINT")
            sys.exit(2)
        try:
            run_gate(
                target_data_version="v1.0",
                out_dir=".",
                audit_report=None,
                stream1_corpus_invariants_failed=True,
            )
        except Exception as exc:
            print(f"RAISED:{type(exc).__name__}")
            sys.exit(0)
        print("DID_NOT_RAISE")
        sys.exit(3)
    except Exception as exc:
        print(f"OUTER:{exc}")
        sys.exit(4)
    """
).strip()


def test_release_gates_survive_python_optimized_mode(tmp_path: Path) -> None:
    """T-HC-61 / HC-43, HC-61: release gate must still raise under `python -O`."""
    script = tmp_path / "probe.py"
    script.write_text(SUBPROCESS_PROBE, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}"
    proc = subprocess.run(
        [sys.executable, "-O", str(script)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"Release gate did not raise under python -O. rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )
    assert proc.stdout.startswith("RAISED:")
