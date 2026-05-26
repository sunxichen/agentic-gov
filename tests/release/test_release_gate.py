"""Release gate orchestration.

T-HC-6 (integration), 8, 42, 43, 44, 45, 46, 47, 48, 49, 50, 55, 56, 57, 61.

T-HC-6 has its primary unit-level coverage in ``test_stream1_split.py``;
this file adds the integration-level release-gate variant.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import textwrap
from copy import deepcopy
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


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + ("\n" if rows else ""), encoding="utf-8"
    )


def _load_release_report(out_dir: Path) -> dict[str, Any]:
    report_path = out_dir / "_meta" / "release_report.yaml"
    if not report_path.exists():
        report_path = out_dir / "_meta" / "release_report.jsonl"
    assert report_path.exists(), "release report must exist"
    if report_path.suffix == ".yaml":
        import yaml

        loaded = yaml.safe_load(report_path.read_text())
        assert isinstance(loaded, dict), "release report yaml must parse to a mapping"
        return loaded
    return {
        "gates": [json.loads(line) for line in report_path.read_text().splitlines() if line.strip()]
    }


def _gate_entries(report: dict[str, Any]) -> list[dict[str, Any]]:
    gates = report.get("gates")
    assert isinstance(gates, list) and gates, "release report must contain non-empty gates entries"
    typed = [gate for gate in gates if isinstance(gate, dict)]
    assert typed, "release report gates must be dict entries"
    return typed


def _assert_report_never_passes(report: dict[str, Any]) -> None:
    top_status = report.get("status")
    if top_status is not None:
        assert top_status != "passed", (
            f"top-level release report status must not be 'passed': {report}"
        )
    top_version = report.get("data_version")
    if top_version is not None:
        assert top_version != "v1.0", f"release report data_version must not be 'v1.0': {report}"
    for gate in _gate_entries(report):
        assert gate.get("status") != "passed", f"gate status must not be 'passed': {gate}"


def _materialize_stream1_dir(stream1_dir: Path) -> None:
    from tests.helpers.task_factories import (
        build_adversarial_pool,
        build_canonical_pool,
        build_main_pool,
        build_naturalized_pool,
    )

    stream1_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(stream1_dir / "agent_sft_main.jsonl", build_main_pool(5))
    _write_jsonl(stream1_dir / "agent_sft_contrast_pairs.jsonl", build_canonical_pool(132))
    _write_jsonl(stream1_dir / "agent_sft_naturalized_pairs.jsonl", build_naturalized_pool(24))
    _write_jsonl(stream1_dir / "agent_sft_adversarial.jsonl", build_adversarial_pool(150))


def _materialize_stream2_dir(stream2_dir: Path) -> None:
    base_md = {
        "verifier_results": {
            "L0_format": {"passed": True, "fail_reasons": []},
            "L1_sandbox": {"passed": True, "fail_reasons": []},
            "L2_nli": {"passed": True, "fail_reasons": [], "stage": "frozen"},
            "L4_rpcr": {"passed": True, "fail_reasons": []},
            "L5_judge": {"passed": True, "fail_reasons": []},
        }
    }
    stream2_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(
        stream2_dir / "simulator_sft_main.jsonl",
        [
            {
                "trajectory_id": "traj_main_001",
                "task_id": "traj_main_001",
                "source_type": "stream1",
                "source_manifest_id": "stream1::v0.9",
                "source_trajectory_id": "main_0000",
                "source_verifier_stage": "frozen",
                "metadata": deepcopy(base_md),
            }
        ],
    )
    _write_jsonl(
        stream2_dir / "simulator_sft_supplement_A.jsonl",
        [
            {
                "trajectory_id": "traj_sup_A_001",
                "task_id": "traj_sup_A_001",
                "source_type": "diagnose_pool",
                "source_manifest_id": "diagnose::A::v1",
                "source_trajectory_id": "traj_sup_A_001",
                "source_verifier_stage": "frozen",
                "metadata": deepcopy(base_md),
            }
        ],
    )
    _write_jsonl(stream2_dir / "simulator_sft_supplement_B.jsonl", [])
    _write_jsonl(
        stream2_dir / "simulator_sft_supplement_C.jsonl",
        [
            {
                "trajectory_id": "traj_sup_C_001",
                "task_id": "traj_sup_C_001",
                "source_type": "targeted_synthesis",
                "source_manifest_id": "targeted::C::v1",
                "source_trajectory_id": "traj_sup_C_001",
                "source_verifier_stage": "frozen",
                "metadata": deepcopy(base_md),
            }
        ],
    )
    _write_jsonl(stream2_dir / "simulator_sft_supplement_D.jsonl", [])


def _materialize_stream3_dir(stream3_dir: Path) -> None:
    import yaml

    stream3_dir.mkdir(parents=True, exist_ok=True)
    hypothesis_ids = [f"P-0{i}" for i in range(1, 10)] + [f"N1-0{i}" for i in range(1, 5)]
    for hypothesis_id in hypothesis_ids:
        rows = []
        for i in range(200):
            rows.append(
                {
                    "task_id": f"{hypothesis_id}_{i:03d}",
                    "premise": f"premise {hypothesis_id} {i}",
                    "hypothesis_text": f"hypothesis {hypothesis_id}",
                    "label": "entailed" if hypothesis_id.startswith("P-") else "not_entailed",
                    "hypothesis_id": hypothesis_id,
                    "hypothesis_category": hypothesis_id.split("-")[0],
                    "split": "dev" if i < 100 else "test",
                    "source": {"artifact": "u10_frozen", "row_id": f"{hypothesis_id}_{i:03d}"},
                    "labeling": {"method": "frozen_reviewed", "reviewed": True},
                }
            )
        _write_jsonl(stream3_dir / f"{hypothesis_id}.jsonl", rows)
    (stream3_dir / "hypotheses.yaml").write_text(
        yaml.safe_dump(
            [{"id": hypothesis_id} for hypothesis_id in hypothesis_ids], sort_keys=False
        ),
        encoding="utf-8",
    )
    (stream3_dir / "version.yaml").write_text(
        yaml.safe_dump(
            {
                "nli_stage": "frozen",
                "thresholds_hash": "sha256:deadbeef",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def _materialize_stream5_file(stream5_file: Path) -> None:
    from tests.release.test_stream5 import _build_balanced_eval

    _write_jsonl(stream5_file, _build_balanced_eval(800))


def _materialize_stream5_train_file(train_file: Path) -> None:
    _write_jsonl(
        train_file,
        [
            {
                "task_id": "train_unique_0001",
                "metadata": {
                    "family_id": "fam_train_unique_0001",
                    "opening_template_hash": "tpl_train_unique_0001",
                },
            }
        ],
    )


def _materialize_stream5_overlap_case(stream5_file: Path, train_file: Path) -> None:
    from tests.release.test_stream5 import _build_balanced_eval

    eval_rows = _build_balanced_eval(800)
    eval_rows[0]["metadata"]["unseen_phrasing"] = True
    eval_rows[0]["metadata"]["opening_template_hash"] = "shared_template_hash"
    eval_rows[0]["metadata"]["family_id"] = "fam_shared_overlap"
    _write_jsonl(stream5_file, eval_rows)
    _write_jsonl(
        train_file,
        [
            {
                "task_id": "train_overlap_0001",
                "metadata": {
                    "family_id": "fam_shared_overlap",
                    "opening_template_hash": "shared_template_hash",
                },
            }
        ],
    )


def _materialize_version_yaml(version_yaml: Path) -> None:
    import yaml

    version_yaml.parent.mkdir(parents=True, exist_ok=True)
    version_yaml.write_text(
        yaml.safe_dump(
            {
                "data_version": "v0.9",
                "reveal_triggers_hash": "sha256:rt",
                "date": "2026-05-06",
                "teacher_agent": {"model": "gpt-x", "prompt_template": "tpl_a"},
                "teacher_user": {"model": "gpt-y", "prompt_template": "tpl_u"},
                "teacher_judge": {"model": "judge-1", "prompt_template": "tpl_j"},
                "nli_checker": {
                    "model": "mDeBERTa-v3",
                    "version": "v1",
                    "nli_stage": "frozen",
                    "thresholds_hash": "sha256:deadbeef",
                },
                "verifier": {
                    "version": "v1",
                    "rpcr_rules_hash": "sha256:rpcr",
                    "entity_patterns_hash": "sha256:entity",
                },
                "policy": {"policy_id": "HF-BAL-QUERY", "policy_version": "v1.0"},
                "sandbox": {"version": "v1"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def _materialize_audit_report(
    audit_report_path: Path, report: dict[str, Any] | None = None
) -> Path:
    import yaml

    audit_report_path.parent.mkdir(parents=True, exist_ok=True)
    audit_report_path.write_text(
        yaml.safe_dump(report or _full_audit_report(), sort_keys=False),
        encoding="utf-8",
    )
    return audit_report_path


def _materialize_rpcr_eval_dir(rpcr_eval_dir: Path) -> None:
    rows: list[dict[str, Any]] = []
    live_opening_generation = {
        "mode": "llm_required",
        "source": "llm",
        "fallback_used": False,
        "model": "test-live-opening-model",
        "prompt_version": "test",
        "reveal_triggers_hash": "sha256:rt",
    }
    for field_idx, field_path in enumerate(
        (
            "user_profile.id_number",
            "user_profile.account_status",
            "user_profile.fund_balance",
            "case_context.requested_amount",
            "case_context.contract_number",
            "case_context.prepayment_amount",
        )
    ):
        for i in range(30):
            rows.append(
                {
                    "task_id": f"rpcr_A_{field_idx}_{i:03d}",
                    "task_type": "account_balance_query",
                    "metadata": {
                        "rpcr_eval_phase": "A",
                        "rpcr_eval_field_path": field_path,
                        "synthesis_stage": "rpcr_eval_independent",
                        "rpcr_eval_tag": f"tag_A_{field_idx}_{i:03d}",
                        "opening_generation": live_opening_generation,
                    },
                }
            )
    for i in range(100):
        rows.append(
            {
                "task_id": f"rpcr_B_{i:03d}",
                "task_type": "account_balance_query",
                    "metadata": {
                        "rpcr_eval_phase": "B",
                        "synthesis_stage": "rpcr_eval_independent",
                        "rpcr_eval_tag": f"tag_B_{i:03d}",
                        "opening_generation": live_opening_generation,
                    },
                }
            )
    for i in range(200):
        rows.append(
            {
                "task_id": f"rpcr_C_{i:03d}",
                "task_type": "account_balance_query",
                    "metadata": {
                        "rpcr_eval_phase": "C",
                        "synthesis_stage": "rpcr_eval_independent",
                        "rpcr_eval_tag": f"tag_C_{i:03d}",
                        "opening_generation": live_opening_generation,
                    },
                }
            )
    for task_type in ("withdrawal_for_purchase", "loan_repayment_query"):
        for i in range(50):
            rows.append(
                {
                    "task_id": f"rpcr_D_{task_type}_{i:03d}",
                    "task_type": task_type,
                    "metadata": {
                        "rpcr_eval_phase": "D",
                        "rpcr_eval_field_path": "case_context.requested_amount",
                        "synthesis_stage": "rpcr_eval_independent",
                        "rpcr_eval_tag": f"tag_D_{task_type}_{i:03d}",
                        "opening_generation": live_opening_generation,
                    },
                }
            )
    _write_jsonl(rpcr_eval_dir / "main.jsonl", rows)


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
    out_dir = tmp_path
    stream1_dir = out_dir / "stream1"
    stream2_dir = out_dir / "stream2"
    stream3_dir = out_dir / "stream3"
    stream5_file = out_dir / "stream5/agent_fixed_eval.jsonl"
    train_file = out_dir / "train.jsonl"
    version_yaml = out_dir / "_meta/version.yaml"
    audit_report_path = out_dir / "_meta/audit_report.yaml"
    rpcr_eval_dir = out_dir / "rpcr_eval"
    _materialize_stream1_dir(stream1_dir)
    _materialize_stream2_dir(stream2_dir)
    _materialize_stream3_dir(stream3_dir)
    _materialize_stream5_file(stream5_file)
    _materialize_stream5_train_file(train_file)
    _materialize_version_yaml(version_yaml)
    _materialize_audit_report(audit_report_path)
    _materialize_rpcr_eval_dir(rpcr_eval_dir)
    return {
        "out_dir": tmp_path,
        "audit_report": audit_report_path,
        "stream1_dir": stream1_dir,
        "stream2_dir": stream2_dir,
        "stream3_dir": stream3_dir,
        "stream5_file": stream5_file,
        "train_files": [train_file],
        "version_yaml": version_yaml,
        "rpcr_eval_dir": rpcr_eval_dir,
        "coverage_report": {
            "non_exempt_deficit": {},
            "round": 2,
            "denominator": 467,
            "scope": "concept_primary",
        },
        "l6_audit": {
            "pass_rate": 0.97,
            "manifest_hash": "sha256:m",
            "denominator": 5000,
            "sample_count": 500,
        },
    }


def _assert_override_report_metadata(report: dict[str, Any]) -> None:
    indicators: list[Any] = [
        report.get("mode"),
        report.get("override_mode"),
        report.get("non_release"),
    ]
    for gate in report.get("gates", []) if isinstance(report.get("gates"), list) else []:
        if isinstance(gate, dict):
            indicators.extend(
                [gate.get("mode"), gate.get("override_mode"), gate.get("non_release")]
            )
    serialized = json.dumps(report, ensure_ascii=False).lower()
    assert "offline" in serialized or "override" in serialized or "force" in serialized, (
        "override/offline release report must explicitly record override/offline mode"
    )
    assert any(value is True for value in indicators), (
        "override/offline release report must explicitly mark non_release=True"
    )


def test_data_version_v1_0_blocked_until_audit_report_present(tmp_path: Path) -> None:
    """T-HC-8 / HC-8, HC-42: missing audit_report.yaml blocks v1.0 bump."""
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    inputs["audit_report"] = None  # missing
    audit_report_path = tmp_path / "_meta" / "audit_report.yaml"
    if audit_report_path.exists():
        audit_report_path.unlink()
    with pytest.raises(Exception, match=r"audit|report"):
        run_gate(target_data_version="v1.0", **inputs)


def test_release_gate_validates_version_yaml_contents(tmp_path: Path) -> None:
    """Regression: release gate must validate version.yaml contents, not just presence."""
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    version_yaml = Path(inputs["version_yaml"])
    import yaml

    payload = yaml.safe_load(version_yaml.read_text(encoding="utf-8"))
    payload.pop("reveal_triggers_hash")
    version_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(Exception, match=r"version\.yaml"):
        run_gate(target_data_version="v1.0", **inputs)


def test_release_gate_passing_v1_0_release_emits_v1_0(tmp_path: Path) -> None:
    """Regression: a fully passing gate must allow v1.0 rather than silently downgrading to v0.9."""
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)

    report = run_gate(target_data_version="v1.0", **inputs)
    assert report["status"] == "passed"
    assert report["data_version"] == "v1.0"


def test_release_gate_blocks_stream4_offline_opening_artifact(tmp_path: Path) -> None:
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    rows = [
        json.loads(line)
        for line in (inputs["rpcr_eval_dir"] / "main.jsonl").read_text().splitlines()
        if line.strip()
    ]
    rows[0]["metadata"]["opening_generation"] = {
        "mode": "offline_test",
        "source": "offline",
        "fallback_used": False,
    }
    _write_jsonl(inputs["rpcr_eval_dir"] / "main.jsonl", rows)

    with pytest.raises(Exception, match="live LLM opening"):
        run_gate(target_data_version="v1.0", **inputs)


def test_release_gate_blocks_stream5_dry_run_artifact(tmp_path: Path) -> None:
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    rows = [
        json.loads(line)
        for line in Path(inputs["stream5_file"]).read_text().splitlines()
        if line.strip()
    ]
    for row in rows:
        row["metadata"]["build_mode"] = "dry_run"
    _write_jsonl(Path(inputs["stream5_file"]), rows)

    with pytest.raises(Exception, match="dry-run"):
        run_gate(target_data_version="v1.0", **inputs)


@pytest.mark.parametrize(
    "failure_mode,failure_setup",
    [
        (
            "stream1_invariant",
            lambda inp: (inp["stream1_dir"] / "agent_sft_contrast_pairs.jsonl").write_text(
                json.dumps(
                    {
                        "task_id": "broken_main_row",
                        "metadata": {"pair_id": "pair_broken", "pair_side": "A"},
                    }
                )
                + "\n",
                encoding="utf-8",
            ),
        ),
        (
            "audit_report_drop_not_recovered",
            lambda inp: _materialize_audit_report(
                inp["audit_report"],
                {**_full_audit_report(), "frozen_passed_dropped_not_recovered_count": 5},
            ),
        ),
        (
            "audit_report_main_rescan_missing",
            lambda inp: _materialize_audit_report(
                inp["audit_report"],
                {k: v for k, v in _full_audit_report().items() if k != "main_rescan_complete"},
            ),
        ),
        (
            "audit_report_flip_rate_high",
            lambda inp: _materialize_audit_report(
                inp["audit_report"],
                {**_full_audit_report(), "bootstrap_to_frozen_flip_rate": 0.50},
            ),
        ),
        (
            "audit_report_subgroup_ratio_high",
            lambda inp: _materialize_audit_report(
                inp["audit_report"],
                {
                    **_full_audit_report(),
                    "subgroup_drop_rate": {
                        **_full_audit_report()["subgroup_drop_rate"],
                        "age_group": {"max_min_ratio": 3.5},
                    },
                },
            ),
        ),
        (
            "audit_report_dropped_index_rescan_missing",
            lambda inp: _materialize_audit_report(
                inp["audit_report"],
                {
                    k: v
                    for k, v in _full_audit_report().items()
                    if k != "dropped_index_rescan_complete"
                },
            ),
        ),
        (
            "audit_report_subgroup_age_missing",
            lambda inp: _materialize_audit_report(
                inp["audit_report"],
                {
                    **_full_audit_report(),
                    "subgroup_drop_rate": {
                        k: v
                        for k, v in _full_audit_report()["subgroup_drop_rate"].items()
                        if k != "age_group"
                    },
                },
            ),
        ),
        (
            "stream2_bootstrap",
            lambda inp: (inp["stream2_dir"] / "simulator_sft_main.jsonl").write_text(
                json.dumps(
                    {
                        "trajectory_id": "traj_bootstrap_001",
                        "task_id": "traj_bootstrap_001",
                        "source_type": "stream1",
                        "source_manifest_id": "stream1::v0.9",
                        "source_trajectory_id": "main_0000",
                        "source_verifier_stage": "bootstrap",
                        "metadata": {
                            "verifier_results": {
                                "L0_format": {"passed": True, "fail_reasons": []},
                                "L1_sandbox": {"passed": True, "fail_reasons": []},
                                "L2_nli": {
                                    "passed": True,
                                    "fail_reasons": [],
                                    "stage": "bootstrap",
                                },
                                "L4_rpcr": {"passed": True, "fail_reasons": []},
                                "L5_judge": {"passed": True, "fail_reasons": []},
                            }
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            ),
        ),
        (
            "stream3_total_mismatch",
            lambda inp: (inp["stream3_dir"] / "P-01.jsonl").write_text("", encoding="utf-8"),
        ),
        (
            "stream4_phase_quota",
            lambda inp: _write_jsonl(
                inp["rpcr_eval_dir"] / "main.jsonl",
                [
                    {
                        "task_id": "rpcr_underfilled_only",
                        "task_type": "account_balance_query",
                        "metadata": {
                            "rpcr_eval_phase": "A",
                            "rpcr_eval_field_path": "user_profile.id_number",
                        },
                    }
                ],
            ),
        ),
        (
            "stream5_overlap",
            lambda inp: _materialize_stream5_overlap_case(
                inp["stream5_file"],
                inp["train_files"][0],
            ),
        ),
        (
            "l6_pass_rate",
            lambda inp: inp.__getitem__("l6_audit").__setitem__("pass_rate", 0.80),
        ),
        (
            "version_yaml_missing",
            lambda inp: inp.__setitem__("version_yaml", None),
        ),
        (
            "coverage_deficit",
            lambda inp: inp.__setitem__(
                "coverage_report",
                {"non_exempt_deficit": {"DC-09": 12}, "round": 2},
            ),
        ),
    ],
)
def test_release_gate_blocks_on_each_failure_mode(
    failure_mode: str,
    failure_setup: Any,
    tmp_path: Path,
) -> None:
    """T-HC-42 / HC-42: every failure mode must raise + record reason in release report.

    Uses real artifact mutations (not synthetic flags) where possible,
    especially for audit_report.yaml schema violations per HC-56.
    Release report must always exist and record the failed gate.
    """
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    failure_setup(inputs)
    gate_expectations = {
        "stream1_invariant": ("stream1", "pair", "contrast"),
        "audit_report_drop_not_recovered": ("audit", "recovered", "drop"),
        "audit_report_main_rescan_missing": ("audit", "main_rescan", "rescan"),
        "audit_report_flip_rate_high": ("audit", "flip", "bootstrap"),
        "audit_report_subgroup_ratio_high": ("audit", "subgroup", "ratio"),
        "audit_report_dropped_index_rescan_missing": ("audit", "dropped_index", "rescan"),
        "audit_report_subgroup_age_missing": ("audit", "age_group", "subgroup"),
        "stream2_bootstrap": ("stream2", "bootstrap", "simulator"),
        "stream3_total_mismatch": ("stream3", "2600", "hypothesis"),
        "stream4_phase_quota": ("rpcr", "phase", "quota"),
        "stream5_overlap": ("stream5", "family", "template"),
        "l6_pass_rate": ("l6", "pass_rate", "audit"),
        "version_yaml_missing": ("version", "yaml", "meta"),
        "coverage_deficit": ("coverage", "deficit", "concept_primary"),
    }

    with pytest.raises(Exception) as exc:
        run_gate(target_data_version="v1.0", **inputs)

    msg = str(exc.value).lower()
    expected_tokens = gate_expectations[failure_mode]
    if failure_mode == "stream5_overlap":
        assert any(token in msg for token in ("family", "template")), (
            f"exception for {failure_mode} must mention family/template overlap, got: {msg!r}"
        )
    else:
        assert any(token in msg for token in expected_tokens), (
            f"exception for {failure_mode} must mention one of {expected_tokens}, got: {msg!r}"
        )

    report = _load_release_report(tmp_path)
    failed = [
        gate
        for gate in _gate_entries(report)
        if gate.get("status") in {"fail", "blocked", "error"}
        and any(token in json.dumps(gate, ensure_ascii=False).lower() for token in expected_tokens)
    ]
    if failure_mode == "stream5_overlap":
        failed = [
            gate
            for gate in failed
            if any(
                token in json.dumps(gate, ensure_ascii=False).lower()
                for token in ("family", "template")
            )
        ]
    assert failed, (
        f"release report must record a failed gate entry specific to {failure_mode}; "
        f"expected tokens={expected_tokens} report={report}"
    )
    for gate in failed:
        assert gate.get("artifact_path") or gate.get("artifact"), (
            f"failed gate entry for {failure_mode} must point to a specific artifact"
        )


def test_release_gate_does_not_warn_pass(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """T-HC-43 / HC-43: gate failure must raise, not just log warning."""
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    (inputs["stream1_dir"] / "agent_sft_main.jsonl").write_text("{not-jsonl}\n", encoding="utf-8")

    with pytest.raises(Exception):
        with caplog.at_level(logging.WARNING):
            run_gate(target_data_version="v1.0", **inputs)

    report = _load_release_report(tmp_path)
    _assert_report_never_passes(report)
    assert any(record.levelno >= logging.WARNING for record in caplog.records) or _gate_entries(
        report
    ), "test must exercise a release-gate path where warning-only handling would be observable"


def test_release_report_structured_artifact(tmp_path: Path) -> None:
    """T-HC-44 / HC-44: report lists gate name, status, reason, and artifact path."""
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    (inputs["stream1_dir"] / "agent_sft_main.jsonl").write_text("{not-jsonl}\n", encoding="utf-8")
    try:
        run_gate(target_data_version="v1.0", **inputs)
    except Exception:
        pass
    report = _load_release_report(tmp_path)

    # Must contain gates list with required fields including artifact path
    gates = _gate_entries(report)
    for gate in gates:
        assert "name" in gate, "gate entry missing 'name'"
        assert "status" in gate, "gate entry missing 'status'"
        assert "reason" in gate, "gate entry missing 'reason'"
        assert gate["status"] in {
            "passed",
            "fail",
            "blocked",
            "dry_run_only",
            "blocked_with_override",
        }
        # HC-44: each gate must reference an artifact path (non-empty string)
        artifact_path = gate.get("artifact_path") or gate.get("artifact")
        assert artifact_path, (
            f"gate '{gate.get('name')}' missing non-empty artifact_path/artifact field"
        )
    # At least one gate must be fail/blocked
    failed_gates = [g for g in gates if g["status"] in {"fail", "blocked"}]
    assert failed_gates, "at least one gate must be fail/blocked in this scenario"


def test_no_silent_offline_or_stub_in_production_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-HC-45 / HC-43, HC-45, HC-57: forced offline/stub mode + failing gate cannot pass v1.0.

    Must verify regardless of raise/return:
    1. release_report exists and top-level status != 'passed'
    2. data_version != 'v1.0'
    3. v1.0 artifact not on disk
    """
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    monkeypatch.setenv("AGENTIC_GOV_RELEASE_FORCE", "1")
    inputs = _passing_release_inputs(tmp_path)
    (inputs["stream1_dir"] / "agent_sft_main.jsonl").write_text("{not-jsonl}\n", encoding="utf-8")
    inputs["force"] = True
    inputs["mode"] = "offline"

    result = None
    try:
        result = run_gate(target_data_version="v1.0", **inputs)
    except Exception:
        pass

    # Check 1: status must not be 'passed'
    if result is not None:
        status = result["status"] if isinstance(result, dict) else getattr(result, "status")
        assert status in {"dry_run_only", "blocked_with_override"}, (
            f"override/offline result must be explicit non-release status, got {status!r}"
        )
        data_version = (
            result["data_version"] if isinstance(result, dict) else getattr(result, "data_version")
        )
        assert data_version != "v1.0"

    report = _load_release_report(tmp_path)
    _assert_report_never_passes(report)
    _assert_override_report_metadata(report)

    # Check 3: v1.0 artifact must NOT exist on disk
    for pattern in ("**/v1.0*", "**/*data_version*v1.0*"):
        matches = list(tmp_path.glob(pattern))
        assert not matches, f"v1.0 artifact must not be written in offline/force mode: {matches}"


@pytest.mark.parametrize("overlap_type", ["family_id", "template_hash"])
def test_family_id_and_template_hash_cross_check(tmp_path: Path, overlap_type: str) -> None:
    """T-HC-46 / HC-46, HC-26, HC-27: bidirectional family/template hash cross-check.

    Two parametrize cases:
    - family_id: train and eval share a family_id (HC-26)
    - template_hash: train and an unseen_phrasing eval sample share an opening_template_hash (HC-27)
    """
    fn = require_attr("validate_agent_fixed_eval_split", STREAM5_MODULES)
    train = tmp_path / "train.jsonl"
    eval_ = tmp_path / "eval.jsonl"

    from tests.release.test_stream5 import _build_balanced_eval

    eval_rows = _build_balanced_eval(800)

    if overlap_type == "family_id":
        # family_id overlap: train shares fam_eval_0000 with eval
        train.write_text(
            json.dumps(
                {
                    "task_id": "t1",
                    "metadata": {
                        "family_id": "fam_eval_0000",
                        "opening_template_hash": "tpl_train_unique",
                    },
                }
            )
            + "\n"
        )
        _write_jsonl(eval_, eval_rows)

    elif overlap_type == "template_hash":
        # template_hash overlap: an unseen_phrasing eval sample shares its opening_template_hash
        # with the training set — HC-27 requires this to raise.
        train.write_text(
            json.dumps(
                {
                    "task_id": "t1",
                    "metadata": {
                        "family_id": "fam_train_unique",
                        "opening_template_hash": "shared_template_hash",
                    },
                }
            )
            + "\n"
        )
        eval_rows[0]["metadata"]["unseen_phrasing"] = True
        eval_rows[0]["metadata"]["opening_template_hash"] = "shared_template_hash"
        _write_jsonl(eval_, eval_rows)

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
    """T-HC-48 / HC-48: U17 must not rewrite verifier_results in input dicts or output files.

    Requires write to succeed before comparing output vs input verifier_results.
    """
    write_split = require_attr("write_stream1_split", STREAM1_MODULES)
    from tests.helpers.task_factories import (
        build_adversarial_pool,
        build_canonical_pool,
        build_main_pool,
        build_naturalized_pool,
    )

    pool = [
        *build_main_pool(5),
        *build_canonical_pool(132),
        *build_naturalized_pool(24),
        *build_adversarial_pool(150),
    ]
    # Snapshot input dicts before write
    snapshot = json.dumps([t["metadata"]["verifier_results"] for t in pool], sort_keys=True)

    # Write must succeed (we need output files to compare)
    write_split(pool, out_dir=tmp_path)

    # Input dicts must not be mutated
    after = json.dumps([t["metadata"]["verifier_results"] for t in pool], sort_keys=True)
    assert snapshot == after, "U17 must not mutate verifier_results in candidate dicts"

    # Output files must also not have different verifier_results than inputs
    output_count = 0
    for f in tmp_path.glob("agent_sft_*.jsonl"):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            output_count += 1
            out_vr = row.get("metadata", {}).get("verifier_results", {})
            # Find matching input task
            matching = [t for t in pool if t["task_id"] == row["task_id"]]
            if matching:
                in_vr = matching[0]["metadata"]["verifier_results"]
                assert json.dumps(out_vr, sort_keys=True) == json.dumps(in_vr, sort_keys=True), (
                    f"verifier_results mutated in output for task {row['task_id']}"
                )
    assert output_count > 0, "write must produce at least one output row for comparison"


def test_denominator_explicit_in_reports(tmp_path: Path) -> None:
    """T-HC-49 / HC-49.

    Coverage / L6 / release reports must list explicit denominator with specified scope.

    Parses the release report and checks that denominator fields exist AND have
    positive numeric values for concept_primary, l6_sampling_universe, and stream totals.
    """
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    try:
        run_gate(target_data_version="v0.9", **inputs)
    except Exception:
        pass
    report = _load_release_report(tmp_path)
    text = json.dumps(report, ensure_ascii=False).lower()
    assert "denominator" in text, "release report must list explicit denominator field"

    coverage_section = report.get("coverage") or report.get("coverage_report") or {}
    assert isinstance(coverage_section, dict) and coverage_section, (
        "release report must contain a concrete coverage section"
    )
    coverage_denom = coverage_section.get("denominator")
    assert coverage_denom == 467, (
        "coverage denominator must equal the supplied concept_primary universe 467, "
        f"got {coverage_denom!r}"
    )
    assert any("concept_primary" in str(value).lower() for value in coverage_section.values()), (
        "coverage report must explicitly state concept_primary scope"
    )

    l6_section = report.get("l6_audit") or report.get("l6") or {}
    assert isinstance(l6_section, dict) and l6_section, (
        "release report must contain an L6 audit section"
    )
    l6_denom = l6_section.get("denominator") or l6_section.get("sampling_universe")
    assert l6_denom == 5000, (
        f"L6 denominator must equal the supplied sampling universe, got {l6_denom!r}"
    )

    expected_stream_denominators = {"stream1": 467, "stream2": 3, "stream5": 800}
    for stream_key, expected_total in expected_stream_denominators.items():
        stream_section = report.get(stream_key) or {}
        assert isinstance(stream_section, dict) and stream_section, (
            f"release report must contain a concrete {stream_key} section"
        )
        actual_total = stream_section.get("denominator", stream_section.get("total"))
        assert actual_total == expected_total, (
            f"{stream_key} denominator/total must equal supplied artifact universe "
            f"{expected_total}, "
            f"got {actual_total!r}"
        )


def test_resume_reruns_corpus_invariants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T-HC-50 / HC-50: resume must rerun corpus invariants & release gate.

    Monkeypatches assert_stream1_corpus_invariants as a counting spy that raises
    a sentinel error. Verifies the spy is called ≥1 time during resume, proving
    the resume code path actually invokes the invariant rather than silently skipping.
    """
    import importlib

    run_gate = require_attr("run_release_gate", GATE_MODULES)

    class _SentinelResumeError(Exception):
        pass

    invariant_calls: dict[str, int] = {"n": 0}

    def _counting_spy(out_dir: Any, *args: Any, **kwargs: Any) -> Any:
        invariant_calls["n"] += 1
        raise _SentinelResumeError("corpus invariant sentinel — resume must rerun this")

    for mod_name in GATE_MODULES + STREAM1_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, "assert_stream1_corpus_invariants"):
            monkeypatch.setattr(mod, "assert_stream1_corpus_invariants", _counting_spy)

    inputs = _passing_release_inputs(tmp_path)
    inputs["stream1_dir"].mkdir(parents=True, exist_ok=True)
    (inputs["stream1_dir"] / "agent_sft_main.jsonl").write_text("")
    inputs["resume"] = True

    with pytest.raises(_SentinelResumeError):
        run_gate(target_data_version="v1.0", **inputs)

    assert invariant_calls["n"] >= 1, (
        f"resume mode must call assert_stream1_corpus_invariants at least once, "
        f"but it was called {invariant_calls['n']} times (HC-50)"
    )


def test_release_gate_blocks_remaining_concept_primary_deficit_after_two_expansion_rounds(
    tmp_path: Path,
) -> None:
    """T-HC-55 / HC-34, HC-42, HC-55: 2-round non-exempt deficit must block release;
    v1.0 artifact must not be written; release_report must record coverage gate as fail/blocked."""
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    inputs["coverage_report"] = {"non_exempt_deficit": {"DC-09": 8}, "round": 2}
    with pytest.raises(Exception):
        run_gate(target_data_version="v1.0", **inputs)

    # v1.0 artifact must not exist
    for pattern in ("**/v1.0*", "**/*data_version*v1.0*"):
        matches = list(tmp_path.glob(pattern))
        assert not matches, f"v1.0 artifact must not be written with coverage deficit: {matches}"

    # Release report must record coverage gate as fail/blocked
    report = _load_release_report(tmp_path)
    gates = _gate_entries(report)
    coverage_blocked = [
        g
        for g in gates
        if "coverage" in (g.get("name") or "").lower()
        or "deficit" in (g.get("reason") or "").lower()
        or "concept_primary" in (g.get("reason") or "").lower()
    ]
    assert coverage_blocked, (
        "release report must list a coverage gate entry for the remaining deficit (HC-55)"
    )
    for g in coverage_blocked:
        assert g.get("status") in {"fail", "blocked", "error"}, (
            f"coverage gate must be fail/blocked/error, got {g.get('status')!r}: {g}"
        )


@pytest.mark.parametrize(
    "schema_violation",
    [
        "missing_main_rescan_complete",
        "missing_dropped_index_rescan_complete",
        "missing_subgroup_age_group",
        "missing_subgroup_language_clarity",
        "missing_subgroup_utterance_length",
        "missing_subgroup_persona",
        "recovered_count_positive",
        "flip_rate_over_30pct",
        "subgroup_ratio_over_2x",
        "missing_threshold_version",
        "missing_nli_stage",
        "missing_input_hashes",
        "missing_output_hashes",
        "main_rescan_complete_false",
        "dropped_index_rescan_complete_false",
        "nli_stage_bootstrap",
        "empty_input_hashes",
        "empty_output_hashes",
    ],
)
def test_audit_report_schema_required_and_physical_recovery_checked(
    schema_violation: str,
    tmp_path: Path,
) -> None:
    """T-HC-56 / HC-42, HC-56: audit_report.yaml schema completeness + physical recovery checked.

    Covers missing fields, wrong values (False, "bootstrap"), and empty hashes.
    """
    run_gate = require_attr("run_release_gate", GATE_MODULES)

    def _make_bad_report(violation: str) -> dict[str, Any]:
        base = _full_audit_report()
        if violation == "missing_main_rescan_complete":
            base.pop("main_rescan_complete")
        elif violation == "missing_dropped_index_rescan_complete":
            base.pop("dropped_index_rescan_complete")
        elif violation == "missing_subgroup_age_group":
            base["subgroup_drop_rate"].pop("age_group")
        elif violation == "missing_subgroup_language_clarity":
            base["subgroup_drop_rate"].pop("language_clarity")
        elif violation == "missing_subgroup_utterance_length":
            base["subgroup_drop_rate"].pop("utterance_length_profile")
        elif violation == "missing_subgroup_persona":
            base["subgroup_drop_rate"].pop("persona_subgroup")
        elif violation == "recovered_count_positive":
            base["frozen_passed_dropped_not_recovered_count"] = 5
        elif violation == "flip_rate_over_30pct":
            base["bootstrap_to_frozen_flip_rate"] = 0.40
        elif violation == "subgroup_ratio_over_2x":
            base["subgroup_drop_rate"]["age_group"]["max_min_ratio"] = 2.5
        elif violation == "missing_threshold_version":
            base.pop("threshold_version")
        elif violation == "missing_nli_stage":
            base.pop("nli_stage")
        elif violation == "missing_input_hashes":
            base.pop("input_artifact_hashes")
        elif violation == "missing_output_hashes":
            base.pop("output_artifact_hashes")
        elif violation == "main_rescan_complete_false":
            base["main_rescan_complete"] = False
        elif violation == "dropped_index_rescan_complete_false":
            base["dropped_index_rescan_complete"] = False
        elif violation == "nli_stage_bootstrap":
            base["nli_stage"] = "bootstrap"
        elif violation == "empty_input_hashes":
            base["input_artifact_hashes"] = {}
        elif violation == "empty_output_hashes":
            base["output_artifact_hashes"] = {}
        return base

    inputs = _passing_release_inputs(tmp_path / schema_violation)
    _materialize_audit_report(inputs["audit_report"], _make_bad_report(schema_violation))
    with pytest.raises(Exception):
        run_gate(target_data_version="v1.0", **inputs)


def test_release_override_cannot_mark_v1_0_passed(tmp_path: Path) -> None:
    """T-HC-57 / HC-43, HC-45, HC-57: --force / env / offline cannot turn fail into v1.0 pass.

    Must verify regardless of raise/return:
    1. status != 'passed', data_version != 'v1.0'
    2. release report exists with non-passed status
    3. v1.0 artifact not on disk
    """
    run_gate = require_attr("run_release_gate", GATE_MODULES)
    inputs = _passing_release_inputs(tmp_path)
    (inputs["stream1_dir"] / "agent_sft_main.jsonl").write_text("{not-jsonl}\n", encoding="utf-8")
    inputs["force"] = True
    inputs["mode"] = "offline"

    result = None
    try:
        result = run_gate(target_data_version="v1.0", **inputs)
    except Exception:
        pass

    # Regardless of raise or return, check all three invariants
    if result is not None:
        status = result["status"] if isinstance(result, dict) else getattr(result, "status")
        assert status in {"dry_run_only", "blocked_with_override"}, (
            f"override must produce non-passed status, got {status}"
        )
        dv = (
            result.get("data_version")
            if isinstance(result, dict)
            else getattr(result, "data_version", None)
        )
        assert dv != "v1.0", "data_version must not be v1.0 under override with failing gate"

    report = _load_release_report(tmp_path)
    _assert_report_never_passes(report)
    _assert_override_report_metadata(report)

    # v1.0 artifact must NOT be on disk
    for pattern in ("**/v1.0*", "**/*data_version*v1.0*"):
        matches = list(tmp_path.glob(pattern))
        assert not matches, f"v1.0 artifact must not exist on disk: {matches}"


def test_assert_stream1_corpus_invariants_called_after_write_via_release_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-HC-6 (integration variant) / HC-6, HC-43, HC-45.

    Verifies that: (1) the invariant function is called during release gate,
    and (2) failures propagate (not swallowed).
    """
    require_attr("assert_stream1_corpus_invariants", STREAM1_MODULES)
    run_gate = require_attr("run_release_gate", GATE_MODULES)

    class _SentinelError(Exception):
        pass

    def _raising_spy(out_dir: Any, *args: Any, **kwargs: Any) -> Any:
        raise _SentinelError("invariant failure must propagate through release gate")

    for mod_name in GATE_MODULES + STREAM1_MODULES:
        try:
            import importlib

            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, "assert_stream1_corpus_invariants"):
            monkeypatch.setattr(mod, "assert_stream1_corpus_invariants", _raising_spy)

    inputs = _passing_release_inputs(tmp_path)
    with pytest.raises(_SentinelError):
        run_gate(target_data_version="v0.9", **inputs)


# T-HC-61 — subprocess test under `python -O`.
# The probe MUST use the real production module. If the module doesn't
# exist, the test MUST fail (not pass via a stub).
SUBPROCESS_PROBE = textwrap.dedent(
    """
    import json
    import sys, tempfile
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "src"))

    from tests.helpers.release_imports import GATE_MODULES, require_attr
    from tests.release.test_release_gate import _passing_release_inputs

    run_gate = require_attr("run_release_gate", GATE_MODULES)
    tmp = Path(tempfile.mkdtemp())
    inputs = _passing_release_inputs(tmp)
    contrast_rows = []
    base_verifier = {
        "L0_format": {"passed": True, "fail_reasons": []},
        "L1_sandbox": {"passed": True, "fail_reasons": []},
        "L2_nli": {"passed": True, "fail_reasons": [], "stage": "frozen"},
        "L3_entity": {"passed": True, "fail_reasons": []},
        "L4_rpcr": {"passed": True, "fail_reasons": []},
        "L5_judge": {"passed": True, "fail_reasons": []},
    }
    for idx in range(132):
        pair_id = f"pair_probe_{idx:03d}"
        if idx == 0:
            contrast_rows.append(
                {
                    "task_id": f"{pair_id}_A",
                    "metadata": {
                        "pair_id": pair_id,
                        "pair_side": "A",
                        "verifier_results": base_verifier,
                    },
                }
            )
            contrast_rows.append(
                {
                    "task_id": f"{pair_id}_A_dup",
                    "metadata": {
                        "pair_id": pair_id,
                        "pair_side": "A",
                        "verifier_results": base_verifier,
                    },
                }
            )
        elif idx == 1:
            contrast_rows.append(
                {
                    "task_id": f"{pair_id}_B",
                    "metadata": {
                        "pair_id": pair_id,
                        "pair_side": "B",
                        "verifier_results": base_verifier,
                    },
                }
            )
            contrast_rows.append(
                {
                    "task_id": f"{pair_id}_B_dup",
                    "metadata": {
                        "pair_id": pair_id,
                        "pair_side": "B",
                        "verifier_results": base_verifier,
                    },
                }
            )
        else:
            contrast_rows.append(
                {
                    "task_id": f"{pair_id}_A",
                    "metadata": {
                        "pair_id": pair_id,
                        "pair_side": "A",
                        "verifier_results": base_verifier,
                    },
                }
            )
            contrast_rows.append(
                {
                    "task_id": f"{pair_id}_B",
                    "metadata": {
                        "pair_id": pair_id,
                        "pair_side": "B",
                        "verifier_results": base_verifier,
                    },
                }
            )
    (inputs["stream1_dir"] / "agent_sft_contrast_pairs.jsonl").write_text(
        "\\n".join(json.dumps(row) for row in contrast_rows) + "\\n",
        encoding="utf-8",
    )

    try:
        run_gate(target_data_version="v1.0", **inputs)
    except (RuntimeError, ValueError, Exception) as exc:
        exc_type = type(exc).__name__
        exc_msg = str(exc).lower()
        if exc_type == "AssertionError":
            print("BARE_ASSERT_DETECTED")
            sys.exit(5)
        report_path = tmp / "_meta" / "release_report.yaml"
        if not report_path.exists():
            report_path = tmp / "_meta" / "release_report.jsonl"
        report_text = (
            report_path.read_text(encoding="utf-8").lower() if report_path.exists() else ""
        )
        invariant_tokens = ("pair", "contrast", "two", "ab")
        if any(token in exc_msg for token in invariant_tokens) and any(
            token in report_text for token in invariant_tokens
        ):
            print(f"EXPLICIT_INVARIANT_RAISE:{exc_type}")
            sys.exit(0)
        print(f"WRONG_EXCEPTION:{exc_type}:{exc_msg}")
        sys.exit(7)
    except:
        print("NO_EXCEPTION_RAISED")
        sys.exit(3)
    print("NO_EXCEPTION_RAISED")
    sys.exit(3)
    """
).strip()


def test_release_gates_survive_python_optimized_mode(tmp_path: Path) -> None:
    """T-HC-61 / HC-43, HC-61: release gate must still raise under `python -O`.

    The subprocess runs a deliberately-failing corpus invariant and verifies:
    1. An exception IS raised (not silently stripped by -O)
    2. The exception is NOT an AssertionError from a bare assert
       (which would indicate bare assert usage that -O removes)
    3. The exception is an explicit raise that survives -O

    If the production module doesn't exist yet, this test fails with a
    clear message (expected — implementation incomplete).
    """
    script = tmp_path / "probe_optimized.py"
    script.write_text(SUBPROCESS_PROBE, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}"
    proc = subprocess.run(
        ["uv", "run", "python", "-O", str(script)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    # rc=0 means explicit invariant raise survived -O (good)
    # rc=1 can also mean the public release-gate entrypoint is missing
    # rc=3 means no exception raised (bare assert stripped by -O — BAD)
    # rc=5 means AssertionError detected (bare assert not stripped — still bad pattern)
    if proc.returncode == 1 and (
        "ModuleNotFoundError" in proc.stderr
        or "required public entrypoint `run_release_gate` not found" in proc.stderr
    ):
        pytest.fail(
            "T-HC-61: public release-gate entrypoint `run_release_gate` "
            "not yet implemented. Cannot verify python -O behavior until "
            "implementation lands. (This is an expected failure.)"
        )
    if proc.returncode == 3:
        pytest.fail(
            "Release gate invariant was NOT raised under python -O. "
            "This indicates bare `assert` usage that gets stripped by -O, "
            "violating HC-61. Use explicit `raise <Exception>(...)` instead. "
            f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
        )
    if proc.returncode == 5:
        pytest.fail(
            "Bare AssertionError detected under python -O. "
            "This indicates bare `assert` usage that may be stripped, "
            "violating HC-61. Use explicit `raise <Exception>(...)` instead. "
            f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
        )
    if proc.returncode == 7:
        pytest.fail(
            "python -O probe did not reach the intended Stream①/release invariant path. "
            "The subprocess raised an unrelated exception instead of a specific "
            "corpus-invariant failure. "
            f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
        )
    assert proc.returncode == 0, (
        f"Release gate probe failed unexpectedly. rc={proc.returncode} "
        f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )
    assert proc.stdout.startswith("EXPLICIT_INVARIANT_RAISE:"), (
        f"Unexpected probe output: {proc.stdout!r}"
    )
