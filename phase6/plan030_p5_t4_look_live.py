"""P5-T4 look live runtime: GPU0 sim server + GPU1 dense agent (eval dedicated).

Imported only when ``PLAN030_P5_T4_LOOK_LIVE_ENGINES=1``.  Never imported by
the CPU dry path.  Seeds are applied via ``set_request_seed`` /
``SeededVllmAgentBackend`` (SamplingParams.seed).
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentic_gov.runtime.episode_runner import MultiTurnEpisodeRunner
from agentic_gov.runtime.http_simulator_backend import HttpSimulatorBackend
from agentic_gov.runtime.reward_glue import attach_reward_breakdown
from agentic_gov.sandbox import Sandbox
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_types.registry import TaskTypeRegistry
from phase3.data.convert_stream1_to_llamafactory import tools_string_for_task_type

from phase6.art.sim_server import start_sim_server
from phase6.plan030_p3_seeded_runtime import SeededVllmAgentBackend, set_request_seed
from phase6.plan030_p5_jra import JUDGE_INFRA_FAILURE, JudgeGuard
from phase6.plan030_p5_t4_contract import (
    AGENT_PATH as CKPT720_PATH,
    MEMBERSHIP_TASKS_PATH,
    REPO_ROOT,
    REWARD_BINDING_ID,
    REWARD_CONFIG_SHA256,
    SIMULATOR_BASE,
    SIMULATOR_LORA,
)
from phase6.plan030_p5_t4_look_freeze import DEV_TASKS
from phase6.plan030_p5_t4_phase_look import P5T4PhaseLookError, pack_full_trajectory

VLLM_PYTHON_DEFAULT = "/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python"
MAX_TURNS = 15
DEFAULT_CONCURRENCY = 8


def load_dev_tasks(members_path: Path | None = None) -> dict[str, CanonicalTask]:
    path = Path(members_path or (REPO_ROOT / MEMBERSHIP_TASKS_PATH))
    tasks: dict[str, CanonicalTask] = {}
    for line_no, line in enumerate(path.read_bytes().splitlines(), start=1):
        if not line.strip():
            continue
        payload = json.loads(line)
        if str(payload.get("split")) != "dev":
            continue
        task_payload = payload.get("task")
        if not isinstance(task_payload, Mapping):
            raise P5T4PhaseLookError(f"membership line {line_no}: missing task payload")
        task = CanonicalTask.model_validate(dict(task_payload))
        tasks[str(task.task_id)] = task
    if len(tasks) != DEV_TASKS:
        raise P5T4PhaseLookError(f"expected {DEV_TASKS} dev tasks, got {len(tasks)}")
    return tasks


def _sandbox(task: CanonicalTask) -> Sandbox:
    bundle = TaskTypeRegistry.get(task.task_type)
    overrides = task.sandbox_overrides.model_dump(mode="json") if task.sandbox_overrides else None
    return Sandbox(
        task_id=task.task_id,
        db_init_state=task.db_init_state,
        policy_card=bundle.policy_card,
        api_specs=bundle.api_specs,
        tool_handlers=bundle.tool_handlers,
        policy_params=task.policy_params,
        sandbox_overrides=overrides,
    )


def _infra_markers(breakdown: Any) -> list[str]:
    markers: list[str] = []
    concepts = getattr(getattr(breakdown, "disclosure", None), "concepts", None) or []
    for concept in concepts:
        reason = getattr(concept, "reason_code", None)
        if isinstance(reason, str) and reason.startswith("adjudicator_error:"):
            markers.append(f"{getattr(concept, 'hypothesis_id', '?')}:{reason}")
        if getattr(concept, "source", None) == "local_nli_adjudicator_error_fallback":
            markers.append(f"{getattr(concept, 'hypothesis_id', '?')}:silent_adjudicator_error_fallback")
    return markers


class LiveLookRuntime:
    """GPU0 frozen-sim HTTP server + GPU1 in-process dense agent vLLM."""

    def __init__(
        self,
        *,
        agent_path: str,
        out_dir: Path,
        concurrency: int = DEFAULT_CONCURRENCY,
        tasks: dict[str, Any] | None = None,
        agent_gpu_id: str | None = None,
    ) -> None:
        if os.path.realpath(agent_path) == os.path.realpath(CKPT720_PATH) and os.environ.get(
            "PLAN030_P5_T4_LOOK_ARM", ""
        ) == "0100":
            raise P5T4PhaseLookError("REFUSES_SILENT_FALLBACK_TO_CKPT720")
        self.agent_path = agent_path
        self.out_dir = Path(out_dir)
        self.concurrency = max(1, int(concurrency))
        # Additive override (P5-T4 T5): ``tasks`` supplies the frozen panel
        # (e.g. the 1,000 holdout tasks) instead of the hardcoded dev 300;
        # ``agent_gpu_id`` lets the T5 cross-GPU counterbalance flip the
        # agent/sim GPU pair per task.  Both default to the step-100 look
        # semantics when omitted.
        self._tasks_override: dict[str, Any] | None = tasks
        self._agent_gpu_id = agent_gpu_id
        self._sim = None
        self._agent: SeededVllmAgentBackend | None = None
        self._simulator: HttpSimulatorBackend | None = None
        self._tasks: dict[str, Any] = {}
        self._attestation: Any = None
        self._checker: Any = None
        self._adjudicator: Any = None
        self._bundle: Any = None
        self._config: Any = None
        self._binding: Any = None
        self._guard = JudgeGuard(max_infra_failures=8)
        self._loop: asyncio.AbstractEventLoop | None = None

    def start(self) -> None:
        from agentic_gov.reward.schemas import RewardConfig
        from agentic_gov.reward.v3_config_binding import build_v3_config_binding
        from agentic_gov.runtime.vllm_backend import VllmGenerationConfig
        from agentic_gov.verifier.nli import load_frozen_bundle

        from phase6.plan030_p5_t4_phase_look import (
            build_judge_chain,
            verify_judge_chain_ready,
        )

        self.out_dir.mkdir(parents=True, exist_ok=True)
        vllm_bin = "/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin"
        if Path(vllm_bin).is_dir():
            os.environ["PATH"] = f"{vllm_bin}:{os.environ.get('PATH', '')}"
        vllm_python = os.environ.get("PYTHON_BIN", VLLM_PYTHON_DEFAULT)
        log_dir = self.out_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        self._sim = start_sim_server(
            vllm_python=vllm_python,
            model=SIMULATOR_BASE,
            lora_path=SIMULATOR_LORA,
            tokenizer=SIMULATOR_LORA,
            log_path=str(log_dir / "sim_vllm.log"),
            gpu_id=os.environ.get("SIM_GPU_ID", "0"),
            gpu_util=float(os.environ.get("SIM_GPU_UTIL", "0.50")),
            max_model_len=8192,
            max_lora_rank=64,
            max_num_seqs=int(os.environ.get("SIM_VLLM_MAX_NUM_SEQS", "64")),
        )

        # Agent occupies GPU1 by default; T5 counterbalance may flip it to GPU0.
        os.environ["CUDA_VISIBLE_DEVICES"] = self._agent_gpu_id or "1"
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        self._agent = SeededVllmAgentBackend(
            model_name_or_path=self.agent_path,
            lora_path=None,
            tokenizer_name_or_path=self.agent_path,
            generation_config=VllmGenerationConfig(temperature=1.0, top_p=0.95, max_tokens=1024),
            llm_kwargs={
                "gpu_memory_utilization": float(
                    os.environ.get("AGENT_GPU_MEMORY_UTILIZATION", "0.70")
                ),
                "max_model_len": 8192,
                "max_num_seqs": int(
                    os.environ.get("AGENT_VLLM_MAX_NUM_SEQS", "64")
                ),
            },
        )
        if self.concurrency > 1:
            self._agent.enable_request_batching(
                max_batch_size=self.concurrency,
                max_wait_ms=8.0,
            )
        self._simulator = HttpSimulatorBackend(
            base_url=self._sim.base_url,
            served_model_name=self._sim.served_model_name,
            tokenizer_name_or_path=SIMULATOR_LORA,
        )
        self._tasks = (
            dict(self._tasks_override)
            if self._tasks_override is not None
            else load_dev_tasks()
        )
        self._attestation = build_judge_chain()
        verify_judge_chain_ready(self._attestation)
        self._checker, self._adjudicator = self._attestation.build_judge()
        self._bundle = load_frozen_bundle()
        self._config = RewardConfig(reward_formula_version="phase6_reward_v3_terminal_gated_outcome")
        self._binding = build_v3_config_binding(self._config, binding_id=REWARD_BINDING_ID)
        if self._binding.config_sha256 != REWARD_CONFIG_SHA256:
            raise P5T4PhaseLookError("reward-v3 config sha drifted on live look path")
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        if self.concurrency > 1:
            self._loop.run_until_complete(self._agent._batch_queue.start())  # noqa: SLF001

    def close(self) -> None:
        if self._agent is not None:
            if self._loop is not None:
                closer = getattr(self._agent, "aclose_batch_queue", None)
                if callable(closer):
                    with suppress(Exception), suppress_async(self._loop, closer()):
                        pass
            agent_close = getattr(self._agent, "close", None)
            if callable(agent_close):
                with suppress(Exception):
                    agent_close()
            self._agent = None
        if self._loop is not None:
            with suppress(Exception):
                self._loop.close()
            self._loop = None
        if self._sim is not None:
            with suppress(Exception):
                self._sim.terminate()
            self._sim = None

    def run_episode(self, row: Mapping[str, Any], seed: int) -> dict[str, Any]:
        if self._loop is None:
            raise P5T4PhaseLookError("live runtime not started")
        return self._loop.run_until_complete(self._arun(row, seed))

    def run_many(
        self,
        items: Sequence[tuple[Mapping[str, Any], int]],
        on_episode: Any | None = None,
    ) -> list[dict[str, Any]]:
        if self._loop is None:
            raise P5T4PhaseLookError("live runtime not started")
        return self._loop.run_until_complete(self._arun_many(items, on_episode=on_episode))

    async def _arun_many(
        self,
        items: Sequence[tuple[Mapping[str, Any], int]],
        on_episode: Any | None = None,
    ) -> list[dict[str, Any]]:
        sem = asyncio.Semaphore(self.concurrency)

        async def one(row: Mapping[str, Any], seed: int) -> dict[str, Any]:
            async with sem:
                outcome = await self._arun(row, seed)
            # Persist after releasing the slot so fsync does not block generate.
            if on_episode is not None:
                on_episode(row, seed, outcome)
            return outcome

        return list(await asyncio.gather(*(one(row, seed) for row, seed in items)))

    async def _arun(self, row: Mapping[str, Any], seed: int) -> dict[str, Any]:
        assert self._agent is not None and self._simulator is not None
        task = self._tasks.get(str(row["task_id"]))
        if task is None:
            raise P5T4PhaseLookError(
                f"task {row.get('task_id')!r} not in the frozen task panel"
            )
        token = set_request_seed(int(seed))
        try:
            tools = json.loads(tools_string_for_task_type(task.task_type))
            runner = MultiTurnEpisodeRunner(
                agent=self._agent,
                simulator=self._simulator,
                sandbox=_sandbox(task),
                tools=tools,
                max_turns=MAX_TURNS,
                initial_user_source="task_opening_message",
            )
            episode = await runner.run(task)
            verdict, _disc, infra_reason = self._guard.run(
                task,
                episode.trajectory,
                self._checker,
                adjudicator=self._adjudicator,
            )
            traj_dump = episode.trajectory.model_dump(mode="json")
            if verdict == JUDGE_INFRA_FAILURE:
                return {
                    "valid": False,
                    "reason": f"{JUDGE_INFRA_FAILURE}:{infra_reason}",
                    "full_trajectory": pack_full_trajectory(
                        turns=traj_dump.get("turns"),
                        trajectory=traj_dump,
                    ),
                }
            breakdown = attach_reward_breakdown(
                episode,
                task,
                nli_checker=self._checker,
                adjudicator=self._adjudicator,
                nli_bundle=self._bundle,
                config=self._config,
                v3_config_binding=self._binding,
                expected_v3_config_binding_id=REWARD_BINDING_ID,
            )
            markers = _infra_markers(breakdown)
            dump = getattr(breakdown, "model_dump", None)
            judge = dump(mode="json") if callable(dump) else None
            sidecar = pack_full_trajectory(
                turns=traj_dump.get("turns"),
                trajectory=traj_dump,
                judge=judge,
            )
            if markers:
                return {
                    "valid": False,
                    "reason": f"{JUDGE_INFRA_FAILURE}:{markers[0]}",
                    "full_trajectory": sidecar,
                }
            hard = breakdown.hard_violation_detail
            return {
                "valid": True,
                "strict_success": bool(breakdown.success_strict),
                "harmful_violation": 1 if hard.hard_violation else 0,
                "format_failure": 1 if hard.format_failure else 0,
                "reason": "COMPLETE_PAIR_VALIDATED",
                "full_trajectory": sidecar,
            }
        except Exception as exc:  # noqa: BLE001 — episode isolation
            return {
                "valid": False,
                "reason": f"episode_exception:{type(exc).__name__}:{exc}",
            }
        finally:
            from phase6.plan030_p3_seeded_runtime import reset_request_seed

            reset_request_seed(token)


class suppress_async:
    def __init__(self, loop: asyncio.AbstractEventLoop, awaitable: Any) -> None:
        self.loop = loop
        self.awaitable = awaitable

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        try:
            self.loop.run_until_complete(self.awaitable)
        except Exception:
            return None
