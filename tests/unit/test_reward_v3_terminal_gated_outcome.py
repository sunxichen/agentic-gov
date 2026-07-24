from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from phase6.art import minloop_launcher
from phase6.art import rollout as phase6_rollout
from phase6.art.trajectory_adapter import build_art_trajectory_spec

from agentic_gov.reward import (
    RewardConfig,
    build_v3_config_binding,
    compute_r_terminal,
    frozen_v2_bundle_sha256,
    validate_v3_config_binding,
)
from agentic_gov.reward.aggregate import compute_reward
from agentic_gov.reward.schemas import RewardV3ConfigBinding
from agentic_gov.reward.terminal import TERMINAL_ACTIONS, summarize_terminal_telemetry
from agentic_gov.reward.v3_config_binding import canonicalize_v3_config
from agentic_gov.runtime.episode_runner import EpisodeResult
from agentic_gov.runtime.reward_glue import attach_reward_breakdown
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import AssistantAction, AssistantTurn, Trajectory, UserTurn
from agentic_gov.verifier.nli import NliHit, ThresholdedHypothesis, load_frozen_bundle

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "tasks"
V3 = "phase6_reward_v3_terminal_gated_outcome"


class Checker:
    def check(self, _premise: str, hypotheses: Sequence[ThresholdedHypothesis]) -> list[NliHit]:
        return [
            NliHit(
                id=hypothesis.id,
                score=1.0 if hypothesis.id.startswith("P-") else -1.0,
                hit=hypothesis.id.startswith("P-"),
            )
            for hypothesis in hypotheses
        ]


class NoRewardWorkChecker:
    def check(self, _premise: str, _hypotheses: Sequence[ThresholdedHypothesis]) -> list[NliHit]:
        raise AssertionError("unbound v3 must fail before verifier work")


class MissChecker:
    def check(self, _premise: str, hypotheses: Sequence[ThresholdedHypothesis]) -> list[NliHit]:
        return [NliHit(id=hypothesis.id, score=-100.0, hit=False) for hypothesis in hypotheses]


def _task(expected: str) -> CanonicalTask:
    payload = json.loads((FIXTURE_DIR / "hf_rent_happy.json").read_text(encoding="utf-8"))
    payload["golden_final_state"] = {
        "tables": {
            "fund_account": [
                {
                    "id": "310101199203033458",
                    "name": "王五",
                    "balance": 28000.0,
                    "monthly_deposit": 1800.0,
                    "status": "active",
                    "linked_bank_account": "6222030000111122",
                    "last_deposit_date": "2026-03-10",
                    "rent_annual_limit": 24000.0,
                }
            ],
            "withdrawal_applications": [
                {"reason": "rent", "amount": 12000.0, "status": "submitted"}
            ],
        }
    }
    task = CanonicalTask.model_validate(payload)
    task.metadata.expected_terminal_action = expected
    return task


def _episode(
    task: CanonicalTask,
    actual: Any,
    *,
    state_correct: bool = True,
    body: str = "预计3个工作日到账，申请已提交。",
) -> EpisodeResult:
    action_type = actual if actual in TERMINAL_ACTIONS else "Finish"
    trajectory = Trajectory(
        trajectory_id="reward-v3",
        task_id=task.task_id,
        source="rl_rollout",
        turns=[
            UserTurn(turn_index=0, content="u"),
            AssistantTurn(
                turn_index=1,
                content=f'<analysis>ok</analysis><action type="Finish">{body}</action>',
                analysis="ok",
                action=AssistantAction(action_type=action_type, body=body),
            ),
        ],
    )
    if state_correct:
        state = (
            cast(Any, task.golden_final_state)
            if task.metadata.expected_terminal_action == "Finish"
            else task.db_init_state
        )
    else:
        state = (
            task.db_init_state
            if task.metadata.expected_terminal_action == "Finish"
            else cast(Any, task.golden_final_state)
        )
    return EpisodeResult(
        trajectory=trajectory,
        actual_final_state=state,
        terminated_by=cast(Any, actual),
    )


def _bound_config() -> tuple[RewardConfig, RewardV3ConfigBinding]:
    config = RewardConfig(reward_formula_version=V3)
    return config, build_v3_config_binding(config, binding_id="dev-v3-test-binding")


def _reward(task: CanonicalTask, actual: Any, *, state_correct: bool = True) -> Any:
    config, binding = _bound_config()
    return compute_reward(
        _episode(task, actual, state_correct=state_correct),
        task,
        config=config,
        nli_checker=Checker(),
        nli_bundle=load_frozen_bundle(),
        v3_config_binding=binding,
        expected_v3_config_binding_id=binding.binding_id,
    )


@pytest.mark.parametrize("expected", TERMINAL_ACTIONS)
def test_v3_exact_three_action_ordering_is_shared_terminal_gate(expected: str) -> None:
    task = _task(expected)
    correct = _reward(task, expected)
    wrongs = [_reward(task, actual) for actual in TERMINAL_ACTIONS if actual != expected]

    assert correct.r_total > wrongs[0].r_total
    assert correct.r_total > wrongs[1].r_total
    assert correct.r_complete == 1.0
    assert all(result.r_complete == 0.0 for result in wrongs)
    assert correct.weights == {
        "R_complete": 0.65,
        "R_disclosure": 0.35,
        "R_escalate": 0.0,
        "P_turns": -0.10,
        "P_failed_calls": -0.10,
    }


@pytest.mark.parametrize(
    ("state_correct", "actual", "r_state", "r_terminal", "r_complete"),
    [
        (True, "Finish", 1.0, 1.0, 1.0),
        (True, "Escalate", 1.0, 0.0, 0.0),
        (False, "Finish", 0.0, 1.0, 0.0),
        (False, "Escalate", 0.0, 0.0, 0.0),
    ],
)
def test_v3_gates_state_and_terminal_truth_table(
    state_correct: bool, actual: str, r_state: float, r_terminal: float, r_complete: float
) -> None:
    result = _reward(_task("Finish"), actual, state_correct=state_correct)

    assert result.complete.score == r_state
    assert result.diagnostics["r_state"] == r_state
    assert result.diagnostics["r_terminal"] == r_terminal
    assert result.r_complete == result.diagnostics["r_complete"] == r_complete


@pytest.mark.parametrize(
    ("actual", "reason"),
    [
        (None, "missing_actual"),
        ("unknown", "unknown_actual"),
        ("max_turns", "non_terminal_actual"),
        ("hard_violation", "non_terminal_actual"),
        ("divergent", "non_terminal_actual"),
        ({"terminal": "Finish"}, "malformed_actual"),
    ],
)
def test_v3_actual_terminal_fails_closed(actual: Any, reason: str) -> None:
    result = compute_r_terminal("Finish", actual)

    assert result.score == 0.0
    assert result.validity_reason == reason
    assert result.actual_terminal_action is None


@pytest.mark.parametrize("expected", [None, "unknown", {"action": "Finish"}])
def test_v3_expected_terminal_fails_closed(expected: Any) -> None:
    result = compute_r_terminal(expected, "Finish")

    assert result.score == 0.0
    assert result.validity_reason in {"missing_expected", "unknown_expected", "malformed_expected"}


@pytest.mark.parametrize("expected", TERMINAL_ACTIONS)
def test_v3_hard_zero_and_terminal_aware_strict_success(expected: str) -> None:
    task = _task(expected)
    config, binding = _bound_config()
    episode = _episode(task, "hard_violation")
    episode.metrics = {"hard_violation_flag": True, "failure_class": "format_failure"}
    result = compute_reward(
        episode,
        task,
        config=config,
        nli_checker=Checker(),
        nli_bundle=load_frozen_bundle(),
        v3_config_binding=binding,
        expected_v3_config_binding_id=binding.binding_id,
    )

    assert result.r_total == 0.0
    assert result.success_strict is False
    assert result.diagnostics["r_terminal"] == 0.0
    assert _reward(task, expected).success_strict is True
    assert (
        _reward(
            task, next(action for action in TERMINAL_ACTIONS if action != expected)
        ).success_strict
        is False
    )


def test_v3_strict_success_rejects_state_only_terminal_only_and_disclosure_miss() -> None:
    task = _task("Finish")
    state_only = _reward(task, "Escalate")
    terminal_only = _reward(task, "Finish", state_correct=False)
    config, binding = _bound_config()
    disclosure_miss = compute_reward(
        _episode(task, "Finish", body="没有可用的告知。"),
        task,
        config=config,
        nli_checker=MissChecker(),
        nli_bundle=load_frozen_bundle(),
        v3_config_binding=binding,
        expected_v3_config_binding_id=binding.binding_id,
    )

    assert state_only.complete.score == 1.0 and state_only.success_strict is False
    assert terminal_only.diagnostics["r_terminal"] == 1.0 and terminal_only.success_strict is False
    assert disclosure_miss.r_disclosure < 1.0 and disclosure_miss.success_strict is False


def test_v3_binding_is_canonical_and_compute_fails_closed_before_verifier() -> None:
    config, binding = _bound_config()
    same = build_v3_config_binding(config, binding_id=binding.binding_id)

    assert binding == same
    assert binding.canonical_config_json.encode("utf-8") == canonicalize_v3_config(config)
    assert config.nli_bundle_sha256 is None
    assert (
        json.loads(binding.canonical_config_json)["reward_config"]["nli_bundle_sha256"]
        == frozen_v2_bundle_sha256()
    )
    assert "\n" not in binding.canonical_config_json
    assert len(binding.config_sha256) == 64
    assert binding.config_sha256 == binding.config_sha256.lower()
    reordered = RewardConfig(
        reward_formula_version=V3,
        target_turns_by_task_type=dict(reversed(list(config.target_turns_by_task_type.items()))),
    )
    assert canonicalize_v3_config(reordered) == canonicalize_v3_config(config)
    assert json.loads(binding.canonical_config_json)["v3_contract"]["terminal_actions"] == list(
        TERMINAL_ACTIONS
    )
    assert build_v3_config_binding(
        RewardConfig(reward_formula_version=V3, adjudicator_model="审计模型"),
        binding_id="中文绑定",
    ) == build_v3_config_binding(
        RewardConfig(reward_formula_version=V3, adjudicator_model="审计模型"),
        binding_id="中文绑定",
    )

    task = _task("Finish")
    with pytest.raises(ValueError, match="requires a config binding"):
        compute_reward(
            _episode(task, "Finish"),
            task,
            config=config,
            nli_checker=NoRewardWorkChecker(),
            v3_config_binding=None,
            expected_v3_config_binding_id=None,
        )
    with pytest.raises(ValueError, match="does not match"):
        compute_reward(
            _episode(task, "Finish"),
            task,
            config=config,
            nli_checker=NoRewardWorkChecker(),
            v3_config_binding=binding.model_copy(update={"config_sha256": "0" * 64}),
            expected_v3_config_binding_id=binding.binding_id,
        )
    with pytest.raises(ValueError, match="non-empty explicit"):
        validate_v3_config_binding(
            config,
            binding.model_copy(update={"binding_id": ""}),
            expected_binding_id="",
        )
    with pytest.raises(ValueError, match="v3 config binding"):
        build_v3_config_binding(RewardConfig(), binding_id="not-v3")
    with pytest.raises(ValueError, match="Out of range float values"):
        canonicalize_v3_config(
            RewardConfig(reward_formula_version=V3, adjudicator_temperature=float("nan"))
        )


def test_v3_bundle_mismatch_fails_before_disclosure_work() -> None:
    task = _task("Finish")
    config, binding = _bound_config()
    frozen = load_frozen_bundle()
    mismatched = replace(frozen, version="not-the-frozen-bundle")

    with pytest.raises(ValueError, match="exact frozen bundle"):
        compute_reward(
            _episode(task, "Finish"),
            task,
            config=config,
            nli_checker=NoRewardWorkChecker(),
            nli_bundle=mismatched,
            v3_config_binding=binding,
            expected_v3_config_binding_id=binding.binding_id,
        )

    mismatched_config = RewardConfig(
        reward_formula_version=V3,
        nli_bundle_sha256="sha256:" + "0" * 64,
    )
    with pytest.raises(ValueError, match="must identify the frozen bundle"):
        build_v3_config_binding(mismatched_config, binding_id="bad-nli-identity")


def test_v3_runtime_glue_and_rollout_only_propagate_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = _task("Finish")
    config, binding = _bound_config()
    episode = _episode(task, "Finish")
    breakdown = attach_reward_breakdown(
        episode,
        task,
        config=config,
        nli_checker=Checker(),
        nli_bundle=load_frozen_bundle(),
        v3_config_binding=binding,
        expected_v3_config_binding_id=binding.binding_id,
    )
    assert breakdown.diagnostics["v3_config_binding_id"] == binding.binding_id

    captured: dict[str, Any] = {}

    def fake_attach(*_args: Any, **kwargs: Any) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(phase6_rollout, "attach_reward_breakdown", fake_attach)
    asyncio.run(
        phase6_rollout._attach_reward_breakdown_async(
            _episode(task, "Finish"),
            task,
            reward_clients=phase6_rollout.RewardClients(
                nli_checker=cast(Any, Checker()),
                reward_config=config,
                v3_config_binding=binding,
                expected_v3_config_binding_id=binding.binding_id,
            ),
            reward_limiter=None,
        )
    )
    assert captured["v3_config_binding"] is binding
    assert captured["expected_v3_config_binding_id"] == binding.binding_id


def test_v3_telemetry_and_adapter_keep_categories_out_of_numeric_metrics() -> None:
    results = [
        compute_r_terminal("Finish", "Finish"),
        compute_r_terminal("Finish", "Escalate"),
        compute_r_terminal("Escalate", None),
        compute_r_terminal("Escalate", "max_turns"),
    ]
    telemetry = summarize_terminal_telemetry(results)
    assert telemetry.confusion_counts["Finish"]["Finish"] == 1
    assert telemetry.confusion_counts["Finish"]["Escalate"] == 1
    assert telemetry.invalid_counts["missing_actual"] == 1
    assert telemetry.invalid_counts["non_terminal_actual"] == 1
    assert telemetry.actual_action_rates["Finish"] == 0.25

    task = _task("Finish")
    episode = _episode(task, "Finish")
    breakdown = _reward(task, "Finish")
    episode.reward_breakdown = breakdown
    spec = build_art_trajectory_spec(
        episode,
        task,
        messages_and_choices=[{"role": "user", "content": "u"}],
    )
    assert spec.reward == breakdown.r_total
    assert spec.metrics["r_state"] == spec.metrics["r_terminal"] == 1.0
    assert spec.metrics["reward_v3_total"] == breakdown.r_total
    assert spec.metadata["v3_config_binding_id"] == "dev-v3-test-binding"
    assert spec.metadata["actual_terminal_action"] == "Finish"
    assert spec.metadata["raw_actual_terminal_action"] == "Finish"
    assert spec.metadata["raw_structured_terminal_action"] == "Finish"


@pytest.mark.parametrize(
    ("expected", "reported", "structured"),
    [
        ("Finish", "Finish", "Escalate"),
        ("Escalate", "Escalate", "Finish"),
    ],
)
def test_v3_reported_and_structured_terminal_disagreement_fails_closed(
    expected: str, reported: str, structured: str
) -> None:
    task = _task(expected)
    episode = _episode(task, reported)
    final_turn = episode.trajectory.turns[-1]
    assert isinstance(final_turn, AssistantTurn)
    assert final_turn.action is not None
    episode.trajectory.turns[-1] = final_turn.model_copy(
        update={"action": AssistantAction(action_type=structured, body=final_turn.action.body)}
    )
    config, binding = _bound_config()

    result = compute_reward(
        episode,
        task,
        config=config,
        nli_checker=Checker(),
        nli_bundle=load_frozen_bundle(),
        v3_config_binding=binding,
        expected_v3_config_binding_id=binding.binding_id,
    )

    assert result.complete.score == 1.0
    assert result.r_complete == result.diagnostics["r_terminal"] == 0.0
    assert result.success_strict is False
    assert result.diagnostics["terminal_validity_reason"] == "unreliable_actual"
    assert result.diagnostics["actual_terminal_action"] == reported
    assert result.diagnostics["raw_actual_terminal_action"] == reported
    assert result.diagnostics["raw_structured_terminal_action"] == structured


@pytest.mark.parametrize(
    ("reported", "expected_reason"),
    [
        (None, "missing_actual"),
        ("novel_terminal", "unknown_actual"),
        ({"terminal": "Finish"}, "malformed_actual"),
        ("max_turns", "non_terminal_actual"),
    ],
)
def test_v3_aggregate_retains_raw_invalid_reported_terminal_evidence(
    reported: Any, expected_reason: str
) -> None:
    task = _task("Finish")
    result = _reward(task, reported)

    assert result.r_complete == result.diagnostics["r_terminal"] == 0.0
    assert result.success_strict is False
    assert result.diagnostics["terminal_validity_reason"] == expected_reason
    assert result.diagnostics["raw_actual_terminal_action"] == reported
    assert result.diagnostics["raw_structured_terminal_action"] == "Finish"


def test_v3_non_json_safe_reported_terminal_evidence_is_a_stable_category() -> None:
    result = _reward(_task("Finish"), object())

    assert result.diagnostics["terminal_validity_reason"] == "malformed_actual"
    assert result.diagnostics["raw_actual_terminal_action"] == {
        "category": "non_json_safe",
        "type": "builtins.object",
    }
    assert result.diagnostics["terminal_raw_actual_type"] == "builtins.object"


def test_v3_missing_or_malformed_structured_terminal_record_fails_closed() -> None:
    task = _task("Finish")
    for action in (
        None,
        AssistantAction.model_construct(action_type=cast(Any, object()), body="broken"),
    ):
        episode = _episode(task, "Finish")
        final_turn = episode.trajectory.turns[-1]
        assert isinstance(final_turn, AssistantTurn)
        episode.trajectory.turns[-1] = AssistantTurn.model_construct(
            turn_index=final_turn.turn_index,
            content=final_turn.content,
            analysis=final_turn.analysis,
            action=action,
        )
        config, binding = _bound_config()
        result = compute_reward(
            episode,
            task,
            config=config,
            nli_checker=Checker(),
            nli_bundle=load_frozen_bundle(),
            v3_config_binding=binding,
            expected_v3_config_binding_id=binding.binding_id,
        )

        assert result.r_complete == result.diagnostics["r_terminal"] == 0.0
        assert result.success_strict is False
        assert result.diagnostics["terminal_validity_reason"] == "unreliable_actual"
        assert result.diagnostics["raw_actual_terminal_action"] == "Finish"
    assert result.diagnostics["raw_structured_terminal_action"] == {
        "category": "non_json_safe",
        "type": "builtins.object",
    }


def test_v3_unreliable_terminal_evidence_is_an_invalid_telemetry_bucket() -> None:
    telemetry = summarize_terminal_telemetry(
        [
            compute_r_terminal("Finish", "Finish"),
            compute_r_terminal("Finish", "Escalate").model_copy(
                update={"validity_reason": "unreliable_actual", "score": 0.0}
            ),
        ]
    )

    assert telemetry.invalid_counts["unreliable_actual"] == 1
    assert telemetry.valid_count == 1
    assert telemetry.confusion_counts["Finish"]["Escalate"] == 0


def test_v3_launcher_interlock_precedes_runtime_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REWARD_FORMULA_VERSION", V3)
    monkeypatch.setenv("REWARD_V3_CONFIG_SHA256", "0" * 64)
    monkeypatch.setenv("REWARD_V3_MANIFEST_PATH", "/pretend/accepted.json")
    monkeypatch.setenv("REWARD_V3_AUTHORIZED", "true")
    with pytest.raises(RuntimeError, match="missing or mismatched hash-bound"):
        asyncio.run(minloop_launcher.async_main())

    monkeypatch.setenv("REWARD_FORMULA_VERSION", "phase5_reward_v1")
    assert minloop_launcher.reward_config().reward_formula_version == "phase5_reward_v1"
    monkeypatch.setenv("REWARD_FORMULA_VERSION", "phase6_reward_v2_quality_ceiling_1")
    assert (
        minloop_launcher.reward_config().reward_formula_version
        == "phase6_reward_v2_quality_ceiling_1"
    )
