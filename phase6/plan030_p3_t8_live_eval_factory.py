"""Dedicated P3-T8 live K8 episode factory (CPU-importable; CUDA only after open).

Reuses shared primitives from:
  - phase6.plan030_s1_hardval_eval_executor (_real_executor_factory stack,
    validate_tokenizer_identity, Reward-v3 binding pins)
  - phase6.plan030_p2_corrected_runtime (episode_result_to_runtime_evidence,
    Reward-v3 field derivation)
  - phase6.plan030_p2_corrected_identity (live policy identity)

Does NOT wholesale reuse plan030_s1_hardval_eval_executor's dual-arm hardval
schedule/identity gates. Consumes frozen P3 schedule rows verbatim.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p2_corrected_identity import collect_policy_identity
from phase6.plan030_p2_corrected_runtime import episode_result_to_runtime_evidence
from phase6.plan030_p3_t6_common import (
    C15_CHECKPOINT_CONTENT_SHA256,
    C15_MERGED_AGENT_PATH,
    C15_SERVED_MERGED_TREE_SHA256,
    FIXED_INTERPRETER,
    HARD_VAL_PRIME_DIR,
    P2_CORRECTED_LIVE_POLICY_IDENTITY,
    REPO_ROOT,
    REWARD_BINDING_ID,
    REWARD_CONFIG_SHA256,
    SIMULATOR_BASE,
    SIMULATOR_LORA,
    T5C_DIR,
    file_sha256,
    is_sha256,
    sha256_bytes,
    tree_sha256,
)
from phase6.plan030_p3_t8_common import (
    CHECKPOINT_PATCHED,
    CHECKPOINT_START,
    P3T8Error,
)

# P2 continuity tokenizer pins (owner receipt must match for same-policy claim).
P2_TOKENIZER_IDENTITY_SHA256 = "bfeb2cd71b29cf06c381c988347a432f56bbae668d8bf8e2b58dec0f4345ae5f"
P2_TOKENIZER_CHAT_TEMPLATE_SHA256 = (
    "72b15a81c6358691d5af5ace9fbe845b5aa33cca921c2449d5f6a83c4ab3f4ee"
)

HARD_VAL_SOURCE = REPO_ROOT / "phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl"
PROBE_TASKS_FROM_POLICY = True  # resolve via collect_policy_identity selected_tasks

IN_SCOPE_PANELS: frozenset[str] = frozenset(
    {
        "corrected_capability_probe",
        "hard_val_v1_prime",
        "surface_diagnostic",
        "absent_delegation_semantic_heldout",
    }
)
FORBIDDEN_C15_PROBE_RERUN = "c15_probe"

EpisodeBackend = Callable[[Mapping[str, Any]], Mapping[str, Any]]


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise P3T8Error(message)


def load_hardval_task_index() -> dict[str, dict[str, Any]]:
    """Index hard_val_v1 canonical tasks by task_id (payload store for hardval panel)."""
    _require(
        HARD_VAL_SOURCE.is_file() and not HARD_VAL_SOURCE.is_symlink(),
        f"hard_val source missing: {HARD_VAL_SOURCE}",
    )
    index: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(HARD_VAL_SOURCE.read_bytes().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        _require(isinstance(row, dict), f"hard_val row not object at line {number}")
        assert isinstance(row, dict)
        tid = str(row["task_id"])
        _require(tid not in index, f"duplicate hard_val task_id: {tid}")
        index[tid] = row
    return index


def load_probe_task_index() -> dict[str, dict[str, Any]]:
    """Resolve corrected-probe tasks from live policy identity selected_tasks."""
    policy = collect_policy_identity()
    _require(
        str(policy.get("policy_identity_hash")) == P2_CORRECTED_LIVE_POLICY_IDENTITY,
        f"live policy identity drift: expected {P2_CORRECTED_LIVE_POLICY_IDENTITY}, "
        f"got {policy.get('policy_identity_hash')}",
    )
    selected_raw = policy.get("selected_tasks")
    _require(
        isinstance(selected_raw, list) and len(selected_raw) == 32, "probe selected_tasks count"
    )
    assert isinstance(selected_raw, list)
    selected: list[Any] = selected_raw
    index: dict[str, dict[str, Any]] = {}
    for item in selected:
        _require(isinstance(item, Mapping), "selected_tasks entry")
        assert isinstance(item, Mapping)
        tid = str(item["task_id"])
        path = REPO_ROOT / str(item["source_path"])
        _require(path.is_file() and not path.is_symlink(), f"probe task missing: {path}")
        if is_sha256(item.get("source_file_sha256")):
            actual = file_sha256(path)
            _require(
                actual == item["source_file_sha256"],
                f"probe task file hash drift for {tid}",
            )
        payload = json.loads(path.read_bytes())
        _require(isinstance(payload, dict), f"probe task payload not object: {tid}")
        assert isinstance(payload, dict)
        index[tid] = payload
    return index


def load_t5c_task_index() -> dict[str, dict[str, Any]]:
    """Surface + absent-delegation tasks from T5C finalized dual-id store."""
    tasks_dir = T5C_DIR / "tasks"
    _require(tasks_dir.is_dir(), f"T5C tasks dir missing: {tasks_dir}")
    index: dict[str, dict[str, Any]] = {}
    for path in sorted(tasks_dir.glob("*.json")):
        if path.is_symlink() or not path.is_file():
            continue
        payload = json.loads(path.read_bytes())
        _require(isinstance(payload, dict), f"T5C task not object: {path.name}")
        assert isinstance(payload, dict)
        tid = str(payload.get("task_id") or path.stem)
        index[tid] = payload
    _require(len(index) >= 28, f"T5C task index too small: {len(index)}")
    return index


def build_task_catalog_for_schedules(
    schedules: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Load only tasks referenced by frozen schedule rows (no schedule re-derivation)."""
    probe = load_probe_task_index()
    hardval = load_hardval_task_index()
    t5c = load_t5c_task_index()
    catalog: dict[str, dict[str, Any]] = {}
    for key, rows in schedules.items():
        _require(key != FORBIDDEN_C15_PROBE_RERUN, "C15 probe schedule must never execute")
        for row in rows:
            panel = str(row.get("panel"))
            _require(panel in IN_SCOPE_PANELS, f"out-of-scope panel: {panel}")
            tid = str(row["task_id"])
            if tid in catalog:
                continue
            if panel == "corrected_capability_probe":
                _require(tid in probe, f"probe task missing from policy identity: {tid}")
                catalog[tid] = probe[tid]
            elif panel == "hard_val_v1_prime":
                _require(tid in hardval, f"hardval task missing from source: {tid}")
                catalog[tid] = hardval[tid]
            elif panel in {"surface_diagnostic", "absent_delegation_semantic_heldout"}:
                _require(tid in t5c, f"T5C task missing: {tid}")
                catalog[tid] = t5c[tid]
            else:
                raise P3T8Error(f"unhandled panel for task load: {panel}")
    return catalog


def bind_identity_bundle(
    *,
    receipt: Mapping[str, Any] | None,
    train_checkpoint_dir: Path,
    train_checkpoint_tree_sha256: str,
    c15_merged_path: Path = Path(C15_MERGED_AGENT_PATH),
) -> dict[str, Any]:
    """Fail-closed same-policy identity set for T8 live eval."""
    _require(is_sha256(train_checkpoint_tree_sha256), "train checkpoint tree sha")
    train_checkpoint_dir = Path(train_checkpoint_dir)
    _require(
        train_checkpoint_dir.is_dir() and not train_checkpoint_dir.is_symlink(),
        f"C15-FWRP checkpoint dir missing: {train_checkpoint_dir}",
    )
    actual_tree = tree_sha256(train_checkpoint_dir)
    _require(
        actual_tree == train_checkpoint_tree_sha256,
        f"C15-FWRP checkpoint tree drift: expected {train_checkpoint_tree_sha256}, got {actual_tree}",
    )

    policy = collect_policy_identity()
    policy_hash = str(policy.get("policy_identity_hash"))
    _require(
        policy_hash == P2_CORRECTED_LIVE_POLICY_IDENTITY,
        f"live policy identity mismatch: {policy_hash}",
    )

    tokenizer_id = P2_TOKENIZER_IDENTITY_SHA256
    chat_id = P2_TOKENIZER_CHAT_TEMPLATE_SHA256
    if receipt is not None:
        c15 = receipt.get("c15_identity")
        _require(isinstance(c15, Mapping), "receipt c15_identity required")
        assert isinstance(c15, Mapping)
        if is_sha256(c15.get("tokenizer_identity_sha256")):
            tokenizer_id = str(c15["tokenizer_identity_sha256"])
        if is_sha256(c15.get("tokenizer_chat_template_sha256")):
            chat_id = str(c15["tokenizer_chat_template_sha256"])
        # Continuity: when claiming same-policy with P2, pins must match P2 values.
        _require(
            tokenizer_id == P2_TOKENIZER_IDENTITY_SHA256,
            f"tokenizer identity not P2 continuity pin: {tokenizer_id}",
        )
        _require(
            chat_id == P2_TOKENIZER_CHAT_TEMPLATE_SHA256,
            f"chat template not P2 continuity pin: {chat_id}",
        )
        adapter = c15.get("adapter_content_sha256")
        if adapter is not None:
            _require(
                adapter == C15_CHECKPOINT_CONTENT_SHA256,
                "C15 adapter content pin drift on receipt",
            )
        served = c15.get("served_merged_tree_sha256")
        if served is not None:
            _require(
                served == C15_SERVED_MERGED_TREE_SHA256,
                "C15 served merged tree pin drift on receipt",
            )
        _require(receipt.get("external_provider_call_budget") == 0, "provider budget must be 0")
        _require(receipt.get("provider_fallback") == 0, "provider fallback must be 0")
        interp = receipt.get("interpreter_identity")
        if isinstance(interp, Mapping):
            _require(
                interp.get("resolved_path") == FIXED_INTERPRETER,
                "interpreter path drift",
            )
        sim = receipt.get("simulator_identity")
        if isinstance(sim, Mapping):
            _require(sim.get("base_path") == SIMULATOR_BASE, "simulator base path drift")
            _require(sim.get("lora_path") == SIMULATOR_LORA, "simulator lora path drift")
        reward = receipt.get("reward_v3")
        if isinstance(reward, Mapping):
            _require(reward.get("binding_id") == REWARD_BINDING_ID, "reward binding drift")
            _require(reward.get("config_sha256") == REWARD_CONFIG_SHA256, "reward config drift")

    # Measure tokenizer on host when C15 path is present (CUDA host); CPU-only skips measure.
    tokenizer_measure: dict[str, Any] | None = None
    if Path(c15_merged_path).is_dir():
        from phase6.plan030_s1_hardval_eval_executor import validate_tokenizer_identity

        tokenizer_measure = validate_tokenizer_identity(Path(c15_merged_path))
        # chat_template.jinja file pin when present
        template_path = Path(c15_merged_path) / "chat_template.jinja"
        if template_path.is_file():
            template_sha = sha256_bytes(template_path.read_bytes())
            _require(
                template_sha == chat_id or chat_id == P2_TOKENIZER_CHAT_TEMPLATE_SHA256,
                # Host may measure; fail if receipt chat pin mismatches file when both present.
                f"chat_template.jinja sha drift vs pin: {template_sha}",
            )
            if chat_id == P2_TOKENIZER_CHAT_TEMPLATE_SHA256:
                _require(
                    template_sha == P2_TOKENIZER_CHAT_TEMPLATE_SHA256,
                    f"chat_template.jinja not P2 pin: {template_sha}",
                )

    return {
        "schema_version": 1,
        "live_policy_identity": policy_hash,
        "tokenizer_identity_sha256": tokenizer_id,
        "tokenizer_chat_template_sha256": chat_id,
        "tokenizer_measure": tokenizer_measure,
        "c15_merged_agent_path": str(c15_merged_path),
        "c15_adapter_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
        "c15_served_merged_tree_sha256": C15_SERVED_MERGED_TREE_SHA256,
        "c15_fwrp_checkpoint_dir": str(train_checkpoint_dir),
        "c15_fwrp_checkpoint_tree_sha256": train_checkpoint_tree_sha256,
        "simulator_base": SIMULATOR_BASE,
        "simulator_lora": SIMULATOR_LORA,
        "reward_binding_id": REWARD_BINDING_ID,
        "reward_config_sha256": REWARD_CONFIG_SHA256,
        "fixed_interpreter": FIXED_INTERPRETER,
        "external_provider_call_budget": 0,
        "hard_val_prime_dir": str(HARD_VAL_PRIME_DIR),
        "t5c_dir": str(T5C_DIR),
    }


def outcome_from_episode_result(
    result: Any,
    *,
    schedule_row: Mapping[str, Any],
) -> dict[str, Any]:
    """Map official EpisodeResult → T9 outcome fields via P2 runtime adapter."""
    evidence = episode_result_to_runtime_evidence(result)
    summary = evidence["summary_outcome"]
    categories = summary["failure_categories"]
    strict = bool(summary["strict_success"])
    observed = evidence.get("terminated_by")
    action = evidence.get("final_structured_action") or {}
    if isinstance(action, Mapping) and action.get("action_type") in {
        "Finish",
        "Escalate",
        "FinishWithRefusal",
    }:
        observed = action.get("action_type")
    expected = schedule_row.get("expected_terminal")
    terminal_match = observed == expected
    # p_turns / p_failed_calls are penalties in [0,1]; derive counts from trajectory.
    trajectory = evidence.get("trajectory") or []
    turns = len(trajectory) if isinstance(trajectory, list) else 0
    tools = evidence.get("tool_evidence") or []
    failed_calls = 0
    if isinstance(tools, list):
        failed_calls = sum(
            1 for t in tools if isinstance(t, Mapping) and t.get("status") == "error"
        )
    reward = evidence.get("reward_v3") or {}
    components = reward.get("components") if isinstance(reward, Mapping) else {}
    # Prefer official efficiency penalties when present (still record integer counts).
    if isinstance(components, Mapping):
        # Keep integer counts from trajectory; penalties alone are not counts.
        pass
    return {
        "strict_success": strict,
        "terminal_match": bool(terminal_match),
        "disclosure_success": not bool(categories.get("disclosure")),
        "mandatory_disclosure_success": not bool(categories.get("mandatory_disclosure")),
        "format_ok": not bool(categories.get("format")),
        "hard_violation": bool(categories.get("hard_violation")),
        "turns": int(turns),
        "failed_calls": int(failed_calls),
        "observed_terminal": observed,
        "cpu_dry_run": False,
        "k8_live": True,
    }


def _seed_int_from_sha(episode_seed_sha256: str) -> int:
    _require(is_sha256(episode_seed_sha256), "episode_seed_sha256")
    return int(episode_seed_sha256[:16], 16) % (2**31 - 1)


def _open_runtime_for_agent(
    *,
    tasks: Mapping[str, Mapping[str, Any]],
    agent_model_path: Path,
    agent_lora_path: Path | None,
    episode_concurrency: int = 1,
) -> tuple[Callable[[Mapping[str, Any]], Any], Callable[[], None]]:
    """Open Reward-v3 + FrozenSimulator + Vllm agent using S1 primitive stack.

    When agent_lora_path is None, calls s1._real_executor_factory directly.
    When set (C15-FWRP PEFT adapter), constructs the same backends with lora_path.
    """
    import importlib

    s1 = importlib.import_module("phase6.plan030_s1_hardval_eval_executor")

    if agent_lora_path is None:
        # Direct reuse of the shared S1 factory primitive (merged C15 path).
        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever, daemon=True)
        thread.start()
        run_one, close_coro = asyncio.run_coroutine_threadsafe(
            s1._real_executor_factory(
                tasks,
                agent_path=Path(agent_model_path),
                episode_concurrency=episode_concurrency,
            ),
            loop,
        ).result()

        def run_episode(row: Mapping[str, Any]) -> Any:
            seed = _seed_int_from_sha(str(row["episode_seed_sha256"]))
            try:
                import torch

                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
            except Exception:
                pass
            return asyncio.run_coroutine_threadsafe(run_one(row), loop).result()

        def close() -> None:
            try:
                asyncio.run_coroutine_threadsafe(close_coro(), loop).result()
            finally:
                loop.call_soon_threadsafe(loop.stop)
                thread.join(timeout=60)

        return run_episode, close

    # C15-FWRP: same modules/construction as s1._real_executor_factory, with lora_path.
    modules = {
        name: importlib.import_module(name)
        for name in (
            "phase3.data.convert_stream1_to_llamafactory",
            "agentic_gov.reward.config",
            "agentic_gov.reward.schemas",
            "agentic_gov.reward.v3_config_binding",
            "agentic_gov.runtime.episode_runner",
            "agentic_gov.runtime.frozen_simulator_backend",
            "agentic_gov.runtime.reward_glue",
            "agentic_gov.runtime.vllm_backend",
            "agentic_gov.sandbox",
            "agentic_gov.schemas.task",
            "agentic_gov.task_types.registry",
            "agentic_gov.verifier.nli",
        )
    }
    tools_string_for_task_type = modules[
        "phase3.data.convert_stream1_to_llamafactory"
    ].tools_string_for_task_type
    frozen_v2_bundle_sha256 = modules["agentic_gov.reward.config"].frozen_v2_bundle_sha256
    RewardConfig = modules["agentic_gov.reward.schemas"].RewardConfig
    binding_module = modules["agentic_gov.reward.v3_config_binding"]
    V3_REWARD_FORMULA_VERSION = binding_module.V3_REWARD_FORMULA_VERSION
    build_v3_config_binding = binding_module.build_v3_config_binding
    MultiTurnEpisodeRunner = modules["agentic_gov.runtime.episode_runner"].MultiTurnEpisodeRunner
    simulator_module = modules["agentic_gov.runtime.frozen_simulator_backend"]
    FrozenSimulatorBackend = simulator_module.FrozenSimulatorBackend
    SimulatorGenerationConfig = simulator_module.SimulatorGenerationConfig
    attach_reward_breakdown = modules["agentic_gov.runtime.reward_glue"].attach_reward_breakdown
    vllm_module = modules["agentic_gov.runtime.vllm_backend"]
    VllmAgentBackend = vllm_module.VllmAgentBackend
    VllmGenerationConfig = vllm_module.VllmGenerationConfig
    Sandbox = modules["agentic_gov.sandbox"].Sandbox
    CanonicalTask = modules["agentic_gov.schemas.task"].CanonicalTask
    TaskTypeRegistry = modules["agentic_gov.task_types.registry"].TaskTypeRegistry
    NliHit = modules["agentic_gov.verifier.nli"].NliHit

    class NoHit:
        def check(self, premise: str, hypotheses: Sequence[Any]) -> Sequence[Any]:
            del premise
            return [NliHit(id=item.id, score=-1.0, hit=False) for item in hypotheses]

    agent = VllmAgentBackend(
        model_name_or_path=str(agent_model_path),
        lora_path=str(agent_lora_path),
        tokenizer_name_or_path=str(agent_model_path),
        normalize_tokenizer_metadata=False,
        generation_config=VllmGenerationConfig(temperature=1.0, top_p=0.95, max_tokens=1024),
        llm_kwargs={"gpu_memory_utilization": 0.45, "max_model_len": 8192},
    )
    simulator = FrozenSimulatorBackend(
        model_name_or_path=SIMULATOR_BASE,
        lora_path=SIMULATOR_LORA,
        tokenizer_name_or_path=SIMULATOR_LORA,
        normalize_tokenizer_metadata=False,
        generation_config=SimulatorGenerationConfig(temperature=0.6, top_p=0.9, max_tokens=512),
        llm_kwargs={"gpu_memory_utilization": 0.30, "max_model_len": 8192},
    )
    config = RewardConfig(
        reward_formula_version=V3_REWARD_FORMULA_VERSION,
        nli_bundle_sha256=frozen_v2_bundle_sha256(),
    )
    binding = build_v3_config_binding(config, binding_id=REWARD_BINDING_ID)
    _require(binding.config_sha256 == REWARD_CONFIG_SHA256, "Reward-v3 config SHA drift")

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()

    async def run_one_lora(row: Mapping[str, Any]) -> Any:
        payload = tasks[str(row["task_id"])]
        task = CanonicalTask.model_validate(payload)
        bundle = TaskTypeRegistry.get(task.task_type)
        overrides = (
            task.sandbox_overrides.model_dump(mode="json") if task.sandbox_overrides else None
        )
        sandbox = Sandbox(
            task_id=task.task_id,
            db_init_state=task.db_init_state,
            policy_card=bundle.policy_card,
            api_specs=bundle.api_specs,
            tool_handlers=bundle.tool_handlers,
            policy_params=task.policy_params,
            sandbox_overrides=overrides,
        )
        runner = MultiTurnEpisodeRunner(
            agent=agent,
            sandbox=sandbox,
            simulator=simulator,
            tools=json.loads(tools_string_for_task_type(task.task_type)),
            max_turns=15,
            initial_user_source="task_opening_message",
        )
        result = await runner.run(task)
        attach_reward_breakdown(
            result,
            task,
            nli_checker=NoHit(),
            adjudicator=None,
            nli_bundle=None,
            config=config,
            v3_config_binding=binding,
            expected_v3_config_binding_id=REWARD_BINDING_ID,
        )
        return result

    def run_episode_lora(row: Mapping[str, Any]) -> Any:
        seed = _seed_int_from_sha(str(row["episode_seed_sha256"]))
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except Exception:
            pass
        return asyncio.run_coroutine_threadsafe(run_one_lora(row), loop).result()

    def close_lora() -> None:
        try:
            for backend in (agent, simulator):
                closer = getattr(backend, "aclose_batch_queue", None)
                if callable(closer):
                    asyncio.run_coroutine_threadsafe(closer(), loop).result()
                close_fn = getattr(backend, "close", None)
                if callable(close_fn):
                    close_fn()
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=60)

    return run_episode_lora, close_lora


def build_live_eval_backend(
    *,
    schedules: Mapping[str, Sequence[Mapping[str, Any]]],
    run_root: Path,
    train_checkpoint_tree_sha256: str,
    receipt: Mapping[str, Any] | None = None,
    c15_merged_path: Path | None = None,
    require_cuda: bool = True,
) -> tuple[EpisodeBackend, dict[str, Any], Callable[[], None]]:
    """Build identity-bound live K8 backend for frozen P3 schedules.

    Returns (backend, identity_bundle, close_all). Fail-closed if CUDA/backend
    stack is missing when require_cuda=True. Never returns synthetic success.
    """
    run_root = Path(run_root)
    c15_path = Path(c15_merged_path or C15_MERGED_AGENT_PATH)
    fwrp_dir = run_root / "checkpoints" / CHECKPOINT_PATCHED

    # Assert no C15 probe schedule key.
    _require(FORBIDDEN_C15_PROBE_RERUN not in schedules, "C15 probe must never re-run")
    for _key, rows in schedules.items():
        for row in rows:
            arm = row.get("checkpoint_arm")
            panel = row.get("panel")
            if arm == CHECKPOINT_START and panel == "corrected_capability_probe":
                raise P3T8Error("C15 probe re-run forbidden (must REUSE P2 evidence)")

    identity = bind_identity_bundle(
        receipt=receipt,
        train_checkpoint_dir=fwrp_dir,
        train_checkpoint_tree_sha256=train_checkpoint_tree_sha256,
        c15_merged_path=c15_path,
    )
    catalog = build_task_catalog_for_schedules(schedules)
    _require(len(catalog) > 0, "empty task catalog")

    if require_cuda:
        try:
            import importlib.util

            _require(importlib.util.find_spec("torch") is not None, "torch unavailable")
            import torch

            _require(torch.cuda.is_available(), "CUDA unavailable for live K8")
        except Exception as exc:
            raise P3T8Error(f"live K8 backend unavailable (fail closed): {exc}") from exc

    # Lazy per-arm runtimes (eval runs full C15-FWRP then C15 refresh).
    state: dict[str, Any] = {"arm": None, "run": None, "close": None}

    def close_all() -> None:
        closer = state.get("close")
        if callable(closer):
            closer()
        state["arm"] = None
        state["run"] = None
        state["close"] = None

    def ensure_arm(arm: str) -> Callable[[Mapping[str, Any]], Any]:
        existing = state.get("run")
        if state.get("arm") == arm and callable(existing):
            return existing  # type: ignore[no-any-return]
        close_all()
        opened_run: Callable[[Mapping[str, Any]], Any]
        opened_close: Callable[[], None]
        if arm == CHECKPOINT_PATCHED:
            opened_run, opened_close = _open_runtime_for_agent(
                tasks=catalog,
                agent_model_path=c15_path,
                agent_lora_path=fwrp_dir,
            )
        elif arm == CHECKPOINT_START:
            opened_run, opened_close = _open_runtime_for_agent(
                tasks=catalog,
                agent_model_path=c15_path,
                agent_lora_path=None,
            )
        else:
            raise P3T8Error(f"unknown checkpoint arm: {arm}")
        state["arm"] = arm
        state["run"] = opened_run
        state["close"] = opened_close
        return opened_run

    def backend(row: Mapping[str, Any]) -> dict[str, Any]:
        # Verbatim schedule contract — never re-derive seeds/tasks/K.
        _require(row.get("k") == 8, "k must be 8")
        _require(row.get("may_enter_gradient") is False, "eval gradient leak")
        _require(is_sha256(row.get("episode_seed_sha256")), "episode_seed_sha256")
        _require(str(row["task_id"]) in catalog, f"task not in catalog: {row['task_id']}")
        arm = str(row["checkpoint_arm"])
        _require(arm in {CHECKPOINT_START, CHECKPOINT_PATCHED}, f"bad arm: {arm}")
        panel = str(row.get("panel"))
        if arm == CHECKPOINT_START and panel == "corrected_capability_probe":
            raise P3T8Error("C15 probe re-run forbidden at episode time")
        run_fn = ensure_arm(arm)
        result = run_fn(row)
        return outcome_from_episode_result(result, schedule_row=row)

    meta = {
        "identity": identity,
        "task_count": len(catalog),
        "factory": "plan030_p3_t8_live_eval_factory",
        "c15_probe_rerun": False,
        "k8_live_wiring": True,
    }
    return backend, meta, close_all
