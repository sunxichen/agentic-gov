"""CPU-only gates for the freeze-specific Reward-v3 K=8 adapter/analyzer."""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from phase6.sr5_final_reward_v3_k8_analyzer import (
    GRADIENT_CANDIDATE,
    MONITORING_ONLY,
    NON_GRADIENT,
    UNKNOWN_FAIL_CLOSED,
    analyze_pair_payloads,
)

from agentic_gov.reward.schemas import RewardConfig
from agentic_gov.reward.v3_config_binding import V3_REWARD_FORMULA_VERSION, build_v3_config_binding
from agentic_gov.runtime.episode_runner import EpisodeResult
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import AssistantAction, AssistantTurn, Trajectory, UserTurn
from phase6 import sr5_final_reward_v3_k8_runtime as runtime

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/tasks/hf_rent_happy.json"


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _contract(candidate_count: int = 1) -> runtime.FreezeContract:
    skeleton, schedule = [], []
    for number in range(candidate_count):
        candidate, task_id = f"candidate-{number}", f"task-{number}"
        skeleton.append({"prepared_candidate_id": candidate, "expected_terminal_action": "Finish"})
        for replicate in range(8):
            schedule.append({
                "episode_id": f"episode-{number}-{replicate}", "prepared_candidate_id": candidate,
                "task_id": task_id, "rollout_index": replicate, "expected_terminal_action": "Finish",
            })
    return runtime.FreezeContract(
        runtime.EXPECTED_FREEZE_SHA256, runtime.EXPECTED_BINDING_ID, runtime.EXPECTED_CONFIG_SHA256,
        "skeleton-hash", "schedule-hash", tuple(skeleton), tuple(schedule),
    )


def _bound() -> tuple[RewardConfig, Any]:
    config = RewardConfig(reward_formula_version=V3_REWARD_FORMULA_VERSION)
    binding = build_v3_config_binding(config, binding_id=runtime.EXPECTED_BINDING_ID)
    assert binding.config_sha256 == runtime.EXPECTED_CONFIG_SHA256
    return config, binding


def _task(task_id: str) -> CanonicalTask:
    value = json.loads(FIXTURE.read_text(encoding="utf-8"))
    value["task_id"] = task_id
    value["metadata"]["expected_terminal_action"] = "Finish"
    return CanonicalTask.model_validate(value)


def _result(task: CanonicalTask, reported: str = "Finish", structured: str = "Finish") -> EpisodeResult:
    return EpisodeResult(
        trajectory=Trajectory(
            trajectory_id=f"trajectory:{task.task_id}", task_id=task.task_id, source="rl_rollout",
            turns=[UserTurn(turn_index=0, content="u"), AssistantTurn(turn_index=1, content="a", action=AssistantAction(action_type=structured))],
        ),
        actual_final_state=task.db_init_state,
        terminated_by=reported,  # type: ignore[arg-type]
    )


def _attach(score: float = 1.0, *, r_complete: float | None = None) -> Any:
    def attach(result: EpisodeResult, *_args: Any, **_kwargs: Any) -> Any:
        result.reward_breakdown = SimpleNamespace(
            diagnostics={"r_state": 1.0, "r_terminal": score, "terminal_validity_reason": "matched"},
            r_complete=score if r_complete is None else r_complete,
            success_strict=score == 1.0,
        )
        return result.reward_breakdown
    return attach


class FakeExecutor:
    def __init__(self, calls: list[int], *, reported: str = "Finish", structured: str = "Finish") -> None:
        self.calls, self.reported, self.structured = calls, reported, structured

    async def run(self, row: dict[str, Any], seed: int) -> tuple[CanonicalTask, EpisodeResult]:
        self.calls.append(seed)
        task = _task(row["task_id"])
        return task, _result(task, self.reported, self.structured)


def _factory(calls: list[int], **kwargs: Any) -> Any:
    return lambda _identity: FakeExecutor(calls, **kwargs)


def _run(**kwargs: Any) -> dict[str, int]:
    return asyncio.run(runtime.run_freeze_bound_k8_adapter(**kwargs))


def test_binding_gate_precedes_backend_initialization(tmp_path: Path) -> None:
    contract, identity = _contract(), runtime.fake_execution_identity()
    constructed = False

    def factory(_identity: Any) -> Any:
        nonlocal constructed
        constructed = True
        raise AssertionError("must not construct backend")

    with pytest.raises(runtime.FreezeRuntimeError, match="Reward-v3 config"):
        _run(output_dir=tmp_path, executor_factory=factory, config=None, binding=None, nli_checker=None,
             execution_identity=identity, allow_fake_identity=True, contract=contract)
    assert constructed is False


def test_exact_shipped_freeze_contract_is_cpu_valid() -> None:
    contract = runtime.load_freeze_contract()
    assert len(contract.skeleton) == 390
    assert len(contract.schedule) == 3120
    assert contract.freeze_sha256 == runtime.EXPECTED_FREEZE_SHA256


def test_owner_monitored_no_total_cap_is_required_and_partition_is_exact() -> None:
    identity = runtime.fake_execution_identity()
    assert identity["hard_wallclock_cap_seconds"] == runtime.OWNER_MONITORED_NO_TOTAL_CAP
    validated = runtime.validate_execution_identity(identity, allow_fake_identity=True)
    assert validated["hard_wallclock_cap_seconds"] == runtime.OWNER_MONITORED_NO_TOTAL_CAP
    broken = dict(identity)
    broken["hard_wallclock_cap_seconds"] = 14400
    with pytest.raises(runtime.FreezeRuntimeError, match="OWNER_MONITORED_NO_TOTAL_CAP"):
        runtime.validate_execution_identity(broken, allow_fake_identity=True)
    contract = runtime.load_freeze_contract()
    partition = runtime.deterministic_two_worker_partition(contract)
    assert len(partition["0"]) == 1560
    assert len(partition["1"]) == 1560
    assert set(partition["0"]).isdisjoint(partition["1"])
    assert set(partition["0"]) | set(partition["1"]) == {
        str(row["episode_id"]) for row in contract.schedule
    }


def test_happy_path_product_and_resume_skip(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    contract, identity = _contract(), runtime.fake_execution_identity()
    config, binding = _bound()
    monkeypatch.setattr(runtime, "attach_reward_breakdown", _attach())
    calls: list[int] = []
    first = _run(output_dir=tmp_path, executor_factory=_factory(calls), config=config, binding=binding,
                 nli_checker=None, execution_identity=identity, allow_fake_identity=True, contract=contract)
    assert first == {"written": 8, "rejected": 0, "resumed": 0, "scheduled": 8}
    assert len(calls) == 8
    pair = json.loads(next((tmp_path / "pairs").glob("*.json")).read_text())
    assert pair["detail"]["R_complete"] == pair["detail"]["R_state"] * pair["detail"]["R_terminal"]
    assert "success_count" not in json.dumps(pair)
    calls.clear()
    second = _run(output_dir=tmp_path, executor_factory=_factory(calls), config=config, binding=binding,
                  nli_checker=None, execution_identity=identity, allow_fake_identity=True, contract=contract)
    assert second == {"written": 0, "rejected": 0, "resumed": 8, "scheduled": 8}
    assert calls == []
    with pytest.raises(runtime.FreezeRuntimeError, match="fresh execution"):
        _run(output_dir=tmp_path, executor_factory=_factory([]), config=config, binding=binding,
             nli_checker=None, execution_identity=identity, allow_fake_identity=True, contract=contract, resume=False)


@pytest.mark.parametrize(("reported", "structured", "message"), [
    (None, "Finish", "mismatch"), ("max_turns", "Finish", "mismatch"), ("Finish", "Escalate", "mismatch"),
])
def test_terminal_missing_or_mismatch_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reported: Any, structured: str, message: str
) -> None:
    contract, identity = _contract(), runtime.fake_execution_identity()
    config, binding = _bound()
    monkeypatch.setattr(runtime, "attach_reward_breakdown", _attach())
    summary = _run(
        output_dir=tmp_path,
        executor_factory=_factory([], reported=reported, structured=structured),
        config=config,
        binding=binding,
        nli_checker=None,
        execution_identity=identity,
        allow_fake_identity=True,
        contract=contract,
    )
    # Fail closed for evidence: no valid pair is written; worker continues the schedule.
    assert summary["written"] == 0
    assert summary["rejected"] == 8
    assert not (tmp_path / "pairs").exists() or not any((tmp_path / "pairs").glob("*.json"))
    rejected = (tmp_path / "rejected_episodes.jsonl").read_text(encoding="utf-8")
    assert message in rejected


def test_missing_identity_fails_before_backend_initialization(tmp_path: Path) -> None:
    contract = _contract()
    config, binding = _bound()
    constructed = False

    def factory(_identity: Any) -> Any:
        nonlocal constructed
        constructed = True
        raise AssertionError("must not construct backend")

    with pytest.raises(runtime.FreezeRuntimeError, match="identity receipt"):
        _run(output_dir=tmp_path, executor_factory=factory, config=config, binding=binding, nli_checker=None,
             execution_identity=None, allow_fake_identity=True, contract=contract)
    assert constructed is False


def test_product_or_resume_pair_drift_fails_before_replay(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    contract, identity = _contract(), runtime.fake_execution_identity()
    config, binding = _bound()
    monkeypatch.setattr(runtime, "attach_reward_breakdown", _attach(0.5, r_complete=1.0))
    summary = _run(
        output_dir=tmp_path, executor_factory=_factory([]), config=config, binding=binding, nli_checker=None,
        execution_identity=identity, allow_fake_identity=True, contract=contract,
    )
    # Product invariant failures reject episode evidence without writing pairs.
    assert summary["written"] == 0
    assert summary["rejected"] == 8
    monkeypatch.setattr(runtime, "attach_reward_breakdown", _attach())
    _run(output_dir=tmp_path, executor_factory=_factory([]), config=config, binding=binding, nli_checker=None,
         execution_identity=identity, allow_fake_identity=True, contract=contract)
    pair_path = next((tmp_path / "pairs").glob("*.json"))
    pair = json.loads(pair_path.read_text())
    pair["detail"]["binding_id"] = "drift"
    pair["detail_sha256"] = _sha(pair["detail"])
    pair["pair_sha256"] = _sha({key: value for key, value in pair.items() if key != "pair_sha256"})
    pair_path.write_bytes(_canonical(pair))
    with pytest.raises(runtime.FreezeRuntimeError, match="binding_id drift"):
        _run(output_dir=tmp_path, executor_factory=_factory([]), config=config, binding=binding, nli_checker=None,
             execution_identity=identity, allow_fake_identity=True, contract=contract)


def test_resume_identity_drift_fails_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    contract, identity = _contract(), runtime.fake_execution_identity()
    config, binding = _bound()
    monkeypatch.setattr(runtime, "attach_reward_breakdown", _attach())
    _run(output_dir=tmp_path, executor_factory=_factory([]), config=config, binding=binding, nli_checker=None,
         execution_identity=identity, allow_fake_identity=True, contract=contract)
    drifted = runtime.fake_execution_identity()
    drifted["code_hashes"]["fake_backend"] = "1" * 64
    with pytest.raises(runtime.FreezeRuntimeError, match="execution_identity_sha256 drift"):
        _run(output_dir=tmp_path, executor_factory=_factory([]), config=config, binding=binding, nli_checker=None,
             execution_identity=drifted, allow_fake_identity=True, contract=contract)


def test_orphan_and_duplicate_resume_evidence_fail_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    contract, identity = _contract(), runtime.fake_execution_identity()
    config, binding = _bound()
    monkeypatch.setattr(runtime, "attach_reward_breakdown", _attach())
    (tmp_path / "details").mkdir()
    (tmp_path / "details/orphan.json").write_text("{}")
    with pytest.raises(runtime.FreezeRuntimeError, match="orphan"):
        _run(output_dir=tmp_path, executor_factory=_factory([]), config=config, binding=binding, nli_checker=None,
             execution_identity=identity, allow_fake_identity=True, contract=contract)
    (tmp_path / "details/orphan.json").unlink()
    (tmp_path / "details").rmdir()
    _run(output_dir=tmp_path, executor_factory=_factory([]), config=config, binding=binding, nli_checker=None,
         execution_identity=identity, allow_fake_identity=True, contract=contract)
    source = next((tmp_path / "pairs").glob("*.json"))
    (tmp_path / "pairs/duplicate.json").write_bytes(source.read_bytes())
    with pytest.raises(runtime.FreezeRuntimeError, match="duplicate"):
        _run(output_dir=tmp_path, executor_factory=_factory([]), config=config, binding=binding, nli_checker=None,
             execution_identity=identity, allow_fake_identity=True, contract=contract)


def _pair(contract: runtime.FreezeContract, identity: dict[str, Any], candidate: int, replicate: int, complete: float) -> dict[str, Any]:
    row = contract.schedule[candidate * 8 + replicate]
    task = _task(row["task_id"])
    result = _result(task)
    identity_sha = runtime.execution_identity_sha256(identity)
    detail = {
        "schema_version": 1, "record_type": "reward_v3_k8_detail", "episode_id": row["episode_id"],
        "prepared_candidate_id": row["prepared_candidate_id"], "replicate": replicate,
        "seed": runtime.episode_seed(contract, row["episode_id"]), "task_id": row["task_id"],
        "expected_terminal_action": "Finish", "reported_terminated_by": "Finish", "final_structured_action_type": "Finish",
        "R_state": 1.0, "R_terminal": complete, "R_complete": complete, "strict_success_fact": complete == 1.0,
        "freeze_sha256": contract.freeze_sha256, "schedule_sha256": contract.schedule_sha256,
        "binding_id": contract.binding_id, "config_sha256": contract.config_sha256,
        "execution_identity_sha256": identity_sha,
    }
    trajectory = {
        "schema_version": 1, "record_type": "reward_v3_k8_trajectory", "episode_id": row["episode_id"],
        "prepared_candidate_id": row["prepared_candidate_id"], "replicate": replicate,
        "seed": detail["seed"], "freeze_sha256": contract.freeze_sha256, "schedule_sha256": contract.schedule_sha256,
        "binding_id": contract.binding_id, "config_sha256": contract.config_sha256, "execution_identity_sha256": identity_sha,
        "trajectory": result.trajectory.model_copy(
            update={"actual_final_state": result.actual_final_state}
        ).model_dump(mode="json"),
    }
    pair = {"schema_version": 1, "record_type": "reward_v3_k8_atomic_pair", "detail": detail, "trajectory": trajectory,
            "detail_sha256": _sha(detail), "trajectory_sha256": _sha(trajectory)}
    pair["pair_sha256"] = _sha(pair)
    return pair


def test_generic_analyzer_exact_k8_buckets_and_fail_closed_invalids() -> None:
    contract, identity = _contract(6), runtime.fake_execution_identity()
    successes = [0, 1, 2, 6, 7, 8]
    pairs = [
        _pair(contract, identity, candidate, replicate, 1.0 if replicate < successes[candidate] else 0.0)
        for candidate in range(6) for replicate in range(8)
    ]
    report = analyze_pair_payloads(contract, identity, pairs)
    assert [row["classification"] for row in report["candidates"]] == [
        NON_GRADIENT, NON_GRADIENT, GRADIENT_CANDIDATE, GRADIENT_CANDIDATE, MONITORING_ONLY, MONITORING_ONLY,
    ]
    incomplete = analyze_pair_payloads(contract, identity, [pair for pair in pairs if pair["detail"]["episode_id"] != "episode-2-7"])
    assert incomplete["candidates"][2]["classification"] == UNKNOWN_FAIL_CLOSED
    duplicate = analyze_pair_payloads(contract, identity, [*pairs, pairs[0]])
    assert duplicate["candidates"][0]["classification"] == UNKNOWN_FAIL_CLOSED
    legacy = json.loads(json.dumps(pairs[1]))
    legacy["detail"]["success_count"] = 8
    legacy["detail_sha256"] = _sha(legacy["detail"])
    legacy["pair_sha256"] = _sha({key: value for key, value in legacy.items() if key != "pair_sha256"})
    blocked = analyze_pair_payloads(contract, identity, [pairs[0], legacy, *pairs[2:]])
    assert blocked["candidates"][0]["classification"] == UNKNOWN_FAIL_CLOSED
