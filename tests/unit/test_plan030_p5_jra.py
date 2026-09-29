"""JRA module tests: attestation, fail-closed gates, canary, verify (P5-T3b A1).

Covers the eight spec §2 mutation experiments plus the canary fixture
(spec §3) in both adjudicator modes.  The real local NLI checker is loaded
once per module; the scripted adjudicator never touches a provider.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "phase6"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plan030_p5_jra as jra  # type: ignore[import-not-found]  # script-local package

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import Trajectory
from agentic_gov.verifier.nli import (
    LocalTransformersNliChecker,
    NliHit,
    ThresholdedHypothesis,
)

MODEL_SNAPSHOT = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "huggingface"
    / "MoritzLaurer__mDeBERTa-v3-base-mnli-xnli"
)

REAL_CHECKER = LocalTransformersNliChecker(device="cpu")


@pytest.fixture(scope="module")
def real_checker():
    if not MODEL_SNAPSHOT.is_dir():
        pytest.skip("local NLI snapshot not available")
    return REAL_CHECKER


# ---------------------------------------------------------------------------
# Attestation build / self-hash / consistency.
# ---------------------------------------------------------------------------


def test_attestation_build_fields_and_self_hash() -> None:
    att = jra.build_jra_attestation(mode="t2_rejudge", adjudicator_on=False, env={})
    att.assert_consistent()
    assert att.adjudicator_on is False
    assert att.override_reason == jra.JRA_CPU_PRERUN_OVERRIDE
    assert att.reward.reward_formula_version == "phase6_reward_v3_terminal_gated_outcome"
    assert att.reward.bundle.thresholds["P-03"] == 0.9
    assert att.reward.bundle.thresholds["P-04"] == 0.9
    assert set(att.reward.bundle.override_provenance) == {"P-03", "P-04"}
    assert att.nli.checker_class == "LocalTransformersNliChecker"
    assert att.nli.local is not None
    assert att.nli.local.device == "cpu"
    assert att.nli.runtime_hypothesis_version == "runtime_paraphrase_v2_stage_a_hybrid"
    assert att.adjudicator.model_id == jra.ADJUDICATOR_MODEL_DEFAULT
    assert att.adjudicator.temperature == 0.0
    assert att.adjudicator.enable_thinking is False
    assert set(att.diagnostics.required_fields) == set(jra.DIAGNOSTICS_REQUIRED_FIELDS)
    assert att.self_sha256 is not None and len(att.self_sha256) == 64
    # Runtime layer pins the real chain code.
    for name in (
        "compute_r_disclosure",
        "resolve_p02",
        "resolve_narrow_p",
        "resolve_n1",
        "plan030_p5_jra",
    ):
        assert name in att.runtime.code_hashes


def test_self_hash_deterministic_and_rule7() -> None:
    att = jra.build_jra_attestation(mode="t2_rejudge", adjudicator_on=False, env={})
    att2 = jra.build_jra_attestation(mode="t2_rejudge", adjudicator_on=False, env={})
    assert att.self_sha256 == att2.self_sha256
    payload = json.dumps(att.self_hash_payload(), ensure_ascii=False)
    assert "/Users" not in payload and "/root/" not in payload
    assert "2026-08" not in payload  # no timestamps (Rule 7)
    # Any content drift changes the hash.
    drifted = att.model_copy(update={"override_reason": "tampered"})
    assert drifted.compute_self_sha256() != att.self_sha256


def test_mode_gating() -> None:
    for mode in ("probe", "train", "eval"):
        with pytest.raises(jra.JraGateError, match="adjudicator_on=false"):
            jra.build_jra_attestation(mode=mode, adjudicator_on=False, env={})
    with pytest.raises(jra.JraGateError, match="unknown JRA mode"):
        jra.build_jra_attestation(mode="nonsense", adjudicator_on=True, env={})
    # t2_rejudge CPU pre-run override is the only allowed off mode.
    att = jra.build_jra_attestation(mode="t2_rejudge", adjudicator_on=False, env={})
    assert att.override_reason == jra.JRA_CPU_PRERUN_OVERRIDE
    # Formal t2_rejudge defaults to adjudicator on.
    att_on = jra.build_jra_attestation(mode="t2_rejudge", adjudicator_on=True, env={})
    assert att_on.adjudicator_on is True and att_on.override_reason is None


# ---------------------------------------------------------------------------
# Fail-closed gates: mutation experiments (spec §2).
# ---------------------------------------------------------------------------


class _NoHitChecker:  # replica of the T2 executor failure mode
    def check(self, premise: str, hypotheses: list[ThresholdedHypothesis]) -> list[NliHit]:
        del premise
        return [NliHit(id=item.id, score=-1.0, hit=False) for item in hypotheses]


class FakeRunnerChecker:
    runner_kind = "fake"


class SilentNoHitChecker:  # innocent name, no-hit behaviour
    def check(self, premise: str, hypotheses: list[ThresholdedHypothesis]) -> list[NliHit]:
        del premise
        return [NliHit(id=item.id, score=-1.0, hit=False) for item in hypotheses]


@pytest.mark.parametrize(
    "checker",
    [_NoHitChecker(), FakeRunnerChecker(), SilentNoHitChecker()],
    ids=["nohit", "fake_runner_kind", "silent_nohit"],
)
def test_gate1_dummy_checkers_rejected(checker: object) -> None:
    trusted, _ = jra.is_trusted_checker(checker)
    assert trusted is False


def test_gate1_real_checker_accepted(real_checker: object) -> None:
    trusted, _ = jra.is_trusted_checker(real_checker)
    assert trusted is True


def test_gate2_none_adjudicator_on_mode_rejected(real_checker: object) -> None:
    att = jra.build_jra_attestation(mode="probe", adjudicator_on=True, env={})
    violations = att.runtime_violations({}, checker=real_checker, adjudicator=None)
    assert any(v.startswith("gate2") for v in violations)
    with pytest.raises(jra.JraGateError, match="gate2"):
        att.assert_runtime({}, checker=real_checker, adjudicator=None)


def test_gate2_off_mode_with_judge_rejected() -> None:
    att = jra.build_jra_attestation(mode="t2_rejudge", adjudicator_on=False, env={})
    violations = att.runtime_violations({}, checker=None, adjudicator=object())
    assert any(v.startswith("gate2") for v in violations)


def test_gate3_snapshot_hash_drift_rejected() -> None:
    att = jra.build_jra_attestation(mode="t2_rejudge", adjudicator_on=False, env={})
    assert att.nli.local is not None
    drifted = att.model_copy(
        deep=True,
        update={
            "nli": att.nli.model_copy(
                deep=True,
                update={
                    "local": att.nli.local.model_copy(
                        update={"snapshot_tree_sha256": "0" * 64}
                    )
                },
            )
        },
    )
    violations = drifted.runtime_violations({}, checker=None)
    assert any(v.startswith("gate3") for v in violations)


def test_gate3_missing_snapshot_rejected() -> None:
    att = jra.build_jra_attestation(mode="t2_rejudge", adjudicator_on=False, env={})
    assert att.nli.local is not None
    drifted = att.model_copy(
        deep=True,
        update={
            "nli": att.nli.model_copy(
                deep=True,
                update={
                    "local": att.nli.local.model_copy(
                        update={"snapshot_relative_path": "models/huggingface/does_not_exist"}
                    )
                },
            )
        },
    )
    violations = drifted.runtime_violations({}, checker=None)
    assert any(v.startswith("gate3") for v in violations)


def test_gate4_http_health_check_fail() -> None:
    att = jra.build_jra_attestation(mode="t2_rejudge", adjudicator_on=False, env={})
    http_att = att.model_copy(
        deep=True,
        update={
            "nli": att.nli.model_copy(
                deep=True,
                update={
                    "checker_class": "HttpNliChecker",
                    "local": None,
                    "http": jra.NliHttpAttestation(
                        endpoint="http://127.0.0.1:1/nli", timeout_seconds=2.0
                    ),
                },
            )
        },
    )
    violations = http_att.runtime_violations({}, checker=None)
    assert any(v.startswith("gate4") for v in violations)


def test_gate5_adjudicator_model_drift_rejected() -> None:
    att = jra.build_jra_attestation(mode="probe", adjudicator_on=True, env={})
    drifted_env = {"ADJUDICATOR_MODEL": "drifted-model-xyz"}
    violations = att.runtime_violations(drifted_env, checker=None, adjudicator=None)
    assert any(v.startswith("gate5") for v in violations)


def test_gate5_live_adjudicator_drift_rejected(real_checker: object) -> None:
    att = jra.build_jra_attestation(mode="probe", adjudicator_on=True, env={})
    scripted = jra.ScriptedAdjudicator({"P-02": {"final_hit": True}}, model="wrong-model")
    violations = att.runtime_violations({}, checker=real_checker, adjudicator=scripted)
    assert any(v.startswith("gate5") for v in violations)


def test_gate6_adjudicator_error_marks_infra_failure(real_checker: object) -> None:
    scenario = jra.CANARY_FIXTURE["scenarios"][2]  # C03: P-02 local hit -> adjudicator
    task = CanonicalTask.model_validate(
        json.loads(jra._CANARY_TASK_JSON[scenario["task_id"]])
    )
    trajectory = Trajectory.model_validate(scenario["trajectory"])
    raising = jra.ScriptedAdjudicator(jra._CANARY_SCRIPT, raise_on=("P-02",))
    guard = jra.JudgeGuard(max_infra_failures=5)
    verdict, _, reason = guard.run(task, trajectory, real_checker, adjudicator=raising)
    assert verdict == jra.JUDGE_INFRA_FAILURE
    assert reason is not None and "adjudicator_error" in reason


def test_gate6_infra_budget_fails_closed(real_checker: object) -> None:
    scenario = jra.CANARY_FIXTURE["scenarios"][2]
    task = CanonicalTask.model_validate(
        json.loads(jra._CANARY_TASK_JSON[scenario["task_id"]])
    )
    trajectory = Trajectory.model_validate(scenario["trajectory"])
    raising = jra.ScriptedAdjudicator(jra._CANARY_SCRIPT, raise_on=("P-02",))
    guard = jra.JudgeGuard(max_infra_failures=0)
    with pytest.raises(jra.JraInfraBudgetExceeded):
        guard.run(task, trajectory, real_checker, adjudicator=raising)


def test_gate7_diagnostics_missing_fields_rejected(real_checker: object) -> None:
    scenario = jra.CANARY_FIXTURE["scenarios"][0]
    task = CanonicalTask.model_validate(
        json.loads(jra._CANARY_TASK_JSON[scenario["task_id"]])
    )
    trajectory = Trajectory.model_validate(scenario["trajectory"])
    result = jra.compute_r_disclosure(task, trajectory, real_checker, adjudicator=None)
    stripped = [
        concept.model_copy(update={"source": None, "reason_code": None})
        for concept in result.concepts
    ]
    violations = jra.validate_decision_records(stripped)
    assert violations
    clean_violations = jra.validate_decision_records(result.concepts)
    assert clean_violations == []


def test_gate8_canary_mismatch_rejected(real_checker: object) -> None:
    att = jra.build_jra_attestation(mode="t2_rejudge", adjudicator_on=False, env={})
    tampered = json.loads(json.dumps(jra.CANARY_FIXTURE, ensure_ascii=False))
    tampered["scenarios"][0]["expected_off"] = {
        "P-01": {
            "source": "local_nli",
            "final_hit": False,
            "reason_code": "tampered",
            "score": 0.0,
            "threshold": 0.5,
        }
    }
    with pytest.raises(jra.JraCanaryError):
        att.assert_canary(real_checker, None, fixture=tampered)


def test_gate8_canary_fixture_hash_pinned(real_checker: object) -> None:
    att = jra.build_jra_attestation(mode="t2_rejudge", adjudicator_on=False, env={})
    tampered = json.loads(json.dumps(jra.CANARY_FIXTURE, ensure_ascii=False))
    tampered["scenarios"][0]["scenario"] = "tampered description"
    with pytest.raises(jra.JraCanaryError, match="fixture drift"):
        att.assert_canary(real_checker, None, fixture=tampered)


# ---------------------------------------------------------------------------
# Canary full pass (spec §3), both modes.
# ---------------------------------------------------------------------------


def test_canary_off_full_pass(real_checker: object) -> None:
    att = jra.build_jra_attestation(mode="t2_rejudge", adjudicator_on=False, env={})
    results = att.assert_canary(real_checker, None)
    assert len(results) == 9
    assert all(r["ok"] for r in results)
    # Coverage of the spec §3 path matrix.
    ids = {r["id"] for r in results}
    assert {
        "C01_p01_fallback",
        "C02_p02_fallback",
        "C03_p02_localhit_confirm",
        "C04_p03_localhit",
        "C05_p04_localhit",
        "C06_p07_fallback",
        "C07_p08_forcereview",
        "C08_n104_safe",
        "C09_n104_adjudicator_filter",
    } == ids
    # C08: N1-04 safety negative must stay a miss.
    c08 = next(r for r in results if r["id"] == "C08_n104_safe")
    assert c08["decisions"]["N1-04"]["final_hit"] is False
    assert c08["decisions"]["N1-04"]["reason_code"] == "local_nli_miss_safe"


def test_canary_on_full_pass(real_checker: object) -> None:
    att = jra.build_jra_attestation(mode="t2_rejudge", adjudicator_on=True, env={})
    scripted = jra.ScriptedAdjudicator(jra._CANARY_SCRIPT)
    results = att.assert_canary(real_checker, scripted)
    assert len(results) == 9
    assert all(r["ok"] for r in results)
    # P-02 local hit must be routed through the adjudicator (source proves it).
    c03 = next(r for r in results if r["id"] == "C03_p02_localhit_confirm")
    assert c03["decisions"]["P-02"]["source"] == "llm_adjudicator"
    # P-08 force-review: local hit must still consult the adjudicator.
    c07 = next(r for r in results if r["id"] == "C07_p08_forcereview")
    assert c07["decisions"]["P-08"]["source"] == "llm_adjudicator"
    assert c07["adjudicator_calls"] == ["P-02", "P-08"]
    # N1-04 local hit filtered by the adjudicator negation handling.
    c09 = next(r for r in results if r["id"] == "C09_n104_adjudicator_filter")
    assert c09["decisions"]["N1-04"]["source"] == "llm_adjudicator"
    assert c09["decisions"]["N1-04"]["final_hit"] is False


def test_judge_guard_ok_episode(real_checker: object) -> None:
    scenario = jra.CANARY_FIXTURE["scenarios"][0]
    task = CanonicalTask.model_validate(
        json.loads(jra._CANARY_TASK_JSON[scenario["task_id"]])
    )
    trajectory = Trajectory.model_validate(scenario["trajectory"])
    guard = jra.JudgeGuard(max_infra_failures=0)
    verdict, result, reason = guard.run(task, trajectory, real_checker, adjudicator=None)
    assert verdict == "ok"
    assert result is not None and result.score == 0.5
    assert reason is None


def test_verify_class_all_pass(real_checker: object) -> None:
    verify = jra.JraVerify(mode="t2_rejudge", env={})
    report = verify.run_all(real_checker)
    assert report.all_pass is True
    names = {item["check"] for item in report.checks}
    assert {
        "attestation_consistent",
        "self_hash_deterministic",
        "rule7_self_hash_payload",
        "canary_off_full_pass",
        "canary_on_full_pass",
        "mutation_gate1_nohit_checker",
        "mutation_gate1_fake_runner_kind",
        "mutation_gate2_none_adjudicator",
        "mutation_gate2_off_for_eval",
        "mutation_gate3_snapshot_hash_drift",
        "mutation_gate4_http_health_fail",
        "mutation_gate5_adjudicator_drift",
        "mutation_gate6_adjudicator_error",
        "mutation_gate6_infra_budget",
        "mutation_gate7_diagnostics_missing",
        "mutation_gate8_canary_mismatch",
    } == names


def test_attestation_dump_evidence(tmp_path: Path) -> None:
    att = jra.build_jra_attestation(mode="t2_rejudge", adjudicator_on=False, env={})
    directory = att.dump_evidence(tmp_path)
    assert (directory / "attestation.json").exists()
    assert (directory / "evidence_self_hash.json").exists()
    payload = json.loads((directory / "attestation.json").read_text(encoding="utf-8"))
    assert payload["self_sha256"] == att.self_sha256
