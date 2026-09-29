"""CPU-only tests for phase6 per-request seed wrappers (Option C part 2).

No CUDA, model load, provider, or network.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import inspect
from pathlib import Path
from typing import Any

import pytest
from phase6.plan030_p2_corrected_identity import collect_policy_identity
from phase6.plan030_p2_live_policy_identity_amendment import (
    ORIGINAL_POLICY_IDENTITY_HASH,
    RUNTIME_DIGEST_TRANSITIONS_G1,
    assert_runtime_digest_transitions,
)
from phase6.plan030_p3_seeded_runtime import (
    SeededFrozenSimulatorBackend,
    SeededVllmAgentBackend,
    get_request_seed,
    reset_request_seed,
    seed_int_from_episode_seed_sha256,
    set_request_seed,
)
from phase6.plan030_p3_t6_freeze import build_reuse_audit
from phase6.plan030_p3_t8_live_eval_factory import (
    MATCHED_SERVING_CONFIG,
    _open_runtime_for_agent,
    _seed_int_from_sha,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

PINNED_VLLM = REPO_ROOT / "src/agentic_gov/runtime/vllm_backend.py"
PINNED_SIM = REPO_ROOT / "src/agentic_gov/runtime/frozen_simulator_backend.py"
ORIGINAL_VLLM_SHA = RUNTIME_DIGEST_TRANSITIONS_G1["vllm_prompt_renderer"]["old_sha256"]
ORIGINAL_SIM_SHA = RUNTIME_DIGEST_TRANSITIONS_G1["frozen_simulator_runtime"]["old_sha256"]
ORIGINAL_IDENTITY = "fea82a0b3d8bdda6cadce0901ae5536da533b4374d4310ebf6281440ae3b6f16"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_pinned_runtime_files_match_original_digests() -> None:
    assert PINNED_VLLM.is_file() and not PINNED_VLLM.is_symlink()
    assert PINNED_SIM.is_file() and not PINNED_SIM.is_symlink()
    assert _file_sha256(PINNED_VLLM) == ORIGINAL_VLLM_SHA
    assert _file_sha256(PINNED_SIM) == ORIGINAL_SIM_SHA
    assert PINNED_VLLM.stat().st_size == 10239
    assert PINNED_SIM.stat().st_size == 8411
    digests = assert_runtime_digest_transitions(expect_new=False)
    assert digests["vllm_prompt_renderer"]["sha256"] == ORIGINAL_VLLM_SHA
    assert digests["frozen_simulator_runtime"]["sha256"] == ORIGINAL_SIM_SHA


def test_live_policy_identity_restored_to_original_pin() -> None:
    policy = collect_policy_identity()
    assert policy["policy_identity_hash"] == ORIGINAL_IDENTITY
    assert policy["policy_identity_hash"] == ORIGINAL_POLICY_IDENTITY_HASH
    audit = build_reuse_audit()
    assert audit["current_corrected_probe_policy_identity"] == ORIGINAL_POLICY_IDENTITY_HASH
    assert audit["p2_corrected_live_policy_identity_pin"] == ORIGINAL_POLICY_IDENTITY_HASH


def test_seed_int_from_episode_seed_sha256_contract() -> None:
    sha_a = "a" * 64
    sha_b = "b" * 64
    seed_a = seed_int_from_episode_seed_sha256(sha_a)
    seed_b = seed_int_from_episode_seed_sha256(sha_b)
    assert isinstance(seed_a, int)
    assert 0 <= seed_a < 2**31 - 1
    assert seed_a != seed_b
    # Factory helper must match the shared contract.
    assert _seed_int_from_sha(sha_a) == seed_a
    with pytest.raises(ValueError, match="64 lowercase hex"):
        seed_int_from_episode_seed_sha256("not-a-hash")


def test_contextvar_seed_isolation_across_concurrent_tasks() -> None:
    """Distinct episode seeds must not bleed across concurrent async tasks."""

    async def _bound(seed: int) -> int | None:
        token = set_request_seed(seed)
        try:
            await asyncio.sleep(0.01)
            return get_request_seed()
        finally:
            reset_request_seed(token)

    async def _run() -> None:
        results = await asyncio.gather(
            _bound(111),
            _bound(222),
            _bound(333),
        )
        assert results == [111, 222, 333]
        assert get_request_seed() is None

    asyncio.run(_run())


def test_no_process_global_torch_seed_in_wrapper_or_factory_source() -> None:
    """Sampling contract forbids process-global torch.manual_seed calls."""
    wrapper = (REPO_ROOT / "phase6/plan030_p3_seeded_runtime.py").read_text(encoding="utf-8")
    factory = (REPO_ROOT / "phase6/plan030_p3_t8_live_eval_factory.py").read_text(encoding="utf-8")
    for src in (wrapper, factory):
        # Docstrings may mention the forbidden pattern; code must not call it.
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "manual_seed":
                raise AssertionError("found torch.manual_seed attribute use in source AST")
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr == "manual_seed":
                    raise AssertionError("found manual_seed(...) call in source AST")
                if isinstance(func, ast.Name) and func.id == "manual_seed":
                    raise AssertionError("found bare manual_seed(...) call in source AST")
    assert MATCHED_SERVING_CONFIG["process_global_torch_seed"] is False
    assert (
        MATCHED_SERVING_CONFIG["seed_mode"]
        == "per_request_sampling_params_from_episode_seed_sha256"
    )


def test_seeded_generate_batch_applies_distinct_per_prompt_seeds() -> None:
    """Per-prompt SamplingParams.seed for concurrent episodes in one batch."""

    class _FakeSamplingParams:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.seed = kwargs.get("seed")

    class _Out:
        def __init__(self, text: str) -> None:
            self.outputs = [type("O", (), {"text": text})()]

    class _LLM:
        def __init__(self) -> None:
            self.calls: list[tuple[list[str], Any]] = []

        def generate(self, prompts: list[str], params: Any, lora_request: Any = None) -> list[_Out]:
            del lora_request
            self.calls.append((list(prompts), params))
            return [_Out(f"out:{p}") for p in prompts]

    # Bypass VllmAgentBackend.__init__ (would require vLLM).
    backend = object.__new__(SeededVllmAgentBackend)
    backend._SamplingParams = _FakeSamplingParams  # type: ignore[attr-defined]
    backend.generation_config = type(
        "Cfg",
        (),
        {"temperature": 1.0, "top_p": 0.95, "max_tokens": 16, "stop": None},
    )()
    backend.lora_request = None
    backend.llm = _LLM()

    texts = backend.generate_batch(["p0", "p1", "p2"], seeds=[10, 20, 30])
    assert texts == ["out:p0", "out:p1", "out:p2"]
    assert len(backend.llm.calls) == 1
    prompts, params = backend.llm.calls[0]
    assert prompts == ["p0", "p1", "p2"]
    assert isinstance(params, list)
    assert [p.seed for p in params] == [10, 20, 30]


def test_seeded_generate_batch_uses_contextvar_when_seeds_omitted() -> None:
    class _FakeSamplingParams:
        def __init__(self, **kwargs: Any) -> None:
            self.seed = kwargs.get("seed")

    class _Out:
        def __init__(self, text: str) -> None:
            self.outputs = [type("O", (), {"text": text})()]

    class _LLM:
        def __init__(self) -> None:
            self.last_params: Any = None

        def generate(self, prompts: list[str], params: Any, lora_request: Any = None) -> list[_Out]:
            del lora_request
            self.last_params = params
            return [_Out("x") for _ in prompts]

    backend = object.__new__(SeededVllmAgentBackend)
    backend._SamplingParams = _FakeSamplingParams  # type: ignore[attr-defined]
    backend.generation_config = type(
        "Cfg",
        (),
        {"temperature": 0.0, "top_p": 1.0, "max_tokens": 8, "stop": None},
    )()
    backend.lora_request = None
    backend.llm = _LLM()

    token = set_request_seed(4242)
    try:
        backend.generate_batch(["only"])
    finally:
        reset_request_seed(token)
    assert backend.llm.last_params.seed == 4242


def test_seeded_simulator_generate_batch_distinct_seeds() -> None:
    class _FakeSamplingParams:
        def __init__(self, **kwargs: Any) -> None:
            self.seed = kwargs.get("seed")

    class _Out:
        def __init__(self, text: str) -> None:
            self.outputs = [type("O", (), {"text": text})()]

    class _LLM:
        def __init__(self) -> None:
            self.params: Any = None

        def generate(self, prompts: list[str], params: Any, lora_request: Any = None) -> list[_Out]:
            del lora_request
            self.params = params
            return [_Out(f"u:{p}") for p in prompts]

    backend = object.__new__(SeededFrozenSimulatorBackend)
    backend._SamplingParams = _FakeSamplingParams  # type: ignore[attr-defined]
    backend.generation_config = type(
        "Cfg",
        (),
        {"temperature": 0.6, "top_p": 0.9, "max_tokens": 32, "stop": None},
    )()
    backend.lora_request = None
    backend.llm = _LLM()

    texts = backend.generate_batch(["a", "b"], seeds=[7, 8])
    assert texts == ["u:a", "u:b"]
    assert [p.seed for p in backend.llm.params] == [7, 8]


def test_live_factory_source_constructs_seeded_wrappers() -> None:
    """Factory must construct phase6 wrappers, not bare pinned backends."""
    factory_path = REPO_ROOT / "phase6/plan030_p3_t8_live_eval_factory.py"
    src = factory_path.read_text(encoding="utf-8")
    assert "SeededVllmAgentBackend" in src
    assert "SeededFrozenSimulatorBackend" in src
    assert "plan030_p3_seeded_runtime" in src
    open_src = inspect.getsource(_open_runtime_for_agent)
    assert "SeededVllmAgentBackend(**agent_kwargs)" in open_src
    assert "SeededFrozenSimulatorBackend(" in open_src
    assert "set_request_seed" in open_src
    assert "phase6.plan030_p3_seeded_runtime" in open_src
    # Bare pinned backends must not be the constructed class names.
    assert "agent = VllmAgentBackend(" not in open_src
    assert "simulator = FrozenSimulatorBackend(" not in open_src


def test_batch_queue_forwards_distinct_seeds_to_seeded_generate_fn() -> None:
    """Integration: BatchedGenerateQueue + seed-accepting generate_fn."""
    from agentic_gov.runtime.batch_generate_queue import BatchedGenerateQueue

    captured: list[tuple[list[str], list[int | None]]] = []

    def gen(prompts: list[str], *, seeds: list[int | None] | None = None) -> list[str]:
        captured.append((list(prompts), list(seeds or [])))
        return [f"{p}:{s}" for p, s in zip(prompts, seeds or [], strict=True)]

    async def _run() -> None:
        q = BatchedGenerateQueue(gen, max_batch_size=8, max_wait_ms=30.0, name="t")
        await q.start()
        outs = await asyncio.gather(
            q.submit("e0", seed=seed_int_from_episode_seed_sha256("1" * 64)),
            q.submit("e1", seed=seed_int_from_episode_seed_sha256("2" * 64)),
            q.submit("e2", seed=seed_int_from_episode_seed_sha256("3" * 64)),
        )
        await q.stop()
        assert len(outs) == 3
        assert outs[0] != outs[1] != outs[2]
        # At least one batch carried multiple distinct seeds.
        multi = [seeds for _p, seeds in captured if len(seeds) > 1]
        assert multi
        for seeds in multi:
            assert len(set(seeds)) == len(seeds)

    asyncio.run(_run())


def test_wrapper_module_api_surface() -> None:
    import phase6.plan030_p3_seeded_runtime as mod

    assert callable(mod.set_request_seed)
    assert callable(mod.reset_request_seed)
    assert callable(mod.seed_int_from_episode_seed_sha256)
    assert issubclass(mod.SeededVllmAgentBackend, object)
    assert issubclass(mod.SeededFrozenSimulatorBackend, object)
    # No torch import at module level (CPU-safe).
    assert "torch" not in mod.__dict__
