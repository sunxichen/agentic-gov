"""CPU unit tests for T5 live backend runtime cleanup guard on start/mid-run failures.

Verifies:
1. When LiveLookRuntime.start() fails during _new_runtime(), runtime.close() is
   invoked before re-raising the exception (cleaning up any partial initialization,
   such as simulator server child processes).
2. When LiveLookRuntime.run_many() fails mid-run, runtime.close() is invoked
   in the finally block before propagating the exception.
3. Happy path: both layouts (0 and 1) construct their runtime, receive counterbalanced
   task batches, and each runtime is properly closed.
4. Gate enforcement and clean error handling without resource leak.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import phase6.plan030_p5_t4_look_live as look_live_mod
import pytest
from phase6.plan030_p5_t4_t5 import (
    ARM_B,
    ENV_T5_EXECUTE,
    ENV_T5_LIVE,
    T5Error,
    T5LiveBackend,
)


class FakeLiveLookRuntime:
    instances: ClassVar[list[FakeLiveLookRuntime]] = []

    def __init__(
        self,
        *,
        agent_path: str,
        out_dir: Path,
        concurrency: int = 96,
        tasks: dict[str, Any] | None = None,
        agent_gpu_id: str | None = None,
        fail_start: bool = False,
        fail_run_many: bool = False,
    ) -> None:
        self.agent_path = agent_path
        self.out_dir = out_dir
        self.concurrency = concurrency
        self.tasks = tasks
        self.agent_gpu_id = agent_gpu_id
        self.fail_start = fail_start
        self.fail_run_many = fail_run_many
        self.start_calls = 0
        self.close_calls = 0
        self.run_many_calls = 0
        self.received_items: list[tuple[Any, int]] = []
        FakeLiveLookRuntime.instances.append(self)

    def start(self) -> None:
        self.start_calls += 1
        if self.fail_start:
            raise RuntimeError("sim_vllm server start failed: memory exhaustion")

    def close(self) -> None:
        self.close_calls += 1

    def run_many(
        self,
        items: list[tuple[Any, int]],
        on_episode: Any | None = None,
    ) -> list[dict[str, Any]]:
        self.run_many_calls += 1
        self.received_items = list(items)
        if self.fail_run_many:
            raise RuntimeError("generation exploded during run_many")
        return []


@pytest.fixture(autouse=True)
def _clear_fake_instances() -> None:
    FakeLiveLookRuntime.instances.clear()


def test_new_runtime_closes_on_start_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If LiveLookRuntime.start() raises, _new_runtime must invoke close() and re-raise."""
    def factory(*args: Any, **kwargs: Any) -> FakeLiveLookRuntime:
        return FakeLiveLookRuntime(*args, fail_start=True, **kwargs)

    monkeypatch.setattr(look_live_mod, "LiveLookRuntime", factory)

    backend = T5LiveBackend(
        ARM_B,
        agent_path=str(tmp_path / "mock_agent"),
        env={ENV_T5_EXECUTE: "1", ENV_T5_LIVE: "1"},
    )
    backend.start(out_dir=tmp_path / "out")

    with pytest.raises(RuntimeError, match="sim_vllm server start failed"):
        backend._new_runtime(agent_gpu=1)

    assert len(FakeLiveLookRuntime.instances) == 1
    fake = FakeLiveLookRuntime.instances[0]
    assert fake.start_calls == 1
    assert fake.close_calls == 1


def test_run_many_closes_on_mid_run_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If runtime.run_many() raises, the finally block in backend.run_many must invoke close()."""
    def factory(*args: Any, **kwargs: Any) -> FakeLiveLookRuntime:
        return FakeLiveLookRuntime(*args, fail_run_many=True, **kwargs)

    monkeypatch.setattr(look_live_mod, "LiveLookRuntime", factory)

    backend = T5LiveBackend(
        ARM_B,
        agent_path=str(tmp_path / "mock_agent"),
        env={ENV_T5_EXECUTE: "1", ENV_T5_LIVE: "1"},
    )
    backend.start(out_dir=tmp_path / "out")

    items = [
        ({"task_index": 0, "task_id": "h_0000"}, 42),
    ]

    with pytest.raises(RuntimeError, match="generation exploded during run_many"):
        backend.run_many(items)

    assert len(FakeLiveLookRuntime.instances) == 1
    fake = FakeLiveLookRuntime.instances[0]
    assert fake.start_calls == 1
    assert fake.run_many_calls == 1
    assert fake.close_calls == 1


def test_run_many_happy_path_both_layouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Happy path: layout 0 and layout 1 each initialize, run, and close cleanly."""
    monkeypatch.setattr(look_live_mod, "LiveLookRuntime", FakeLiveLookRuntime)

    backend = T5LiveBackend(
        ARM_B,
        agent_path=str(tmp_path / "mock_agent"),
        env={ENV_T5_EXECUTE: "1", ENV_T5_LIVE: "1"},
    )
    backend.start(out_dir=tmp_path / "out")

    # task_index 0 -> layout 0 (agent@GPU1, sim@GPU0)
    # task_index 1 -> layout 1 (agent@GPU0, sim@GPU1)
    items = [
        ({"task_index": 0, "task_id": "h_0000"}, 100),
        ({"task_index": 1, "task_id": "h_0001"}, 101),
        ({"task_index": 2, "task_id": "h_0002"}, 102),
        ({"task_index": 3, "task_id": "h_0003"}, 103),
    ]

    outcomes = backend.run_many(items)
    assert outcomes == []

    assert len(FakeLiveLookRuntime.instances) == 2
    inst_layout0, inst_layout1 = FakeLiveLookRuntime.instances

    # Layout 0
    assert inst_layout0.agent_gpu_id == "1"
    assert inst_layout0.start_calls == 1
    assert inst_layout0.run_many_calls == 1
    assert inst_layout0.close_calls == 1
    assert [r["task_index"] for r, _ in inst_layout0.received_items] == [0, 2]

    # Layout 1
    assert inst_layout1.agent_gpu_id == "0"
    assert inst_layout1.start_calls == 1
    assert inst_layout1.run_many_calls == 1
    assert inst_layout1.close_calls == 1
    assert [r["task_index"] for r, _ in inst_layout1.received_items] == [1, 3]


def test_start_env_gates_and_no_leak_on_failure(tmp_path: Path) -> None:
    """Validate start() gates reject un-armed backend without leaks."""
    backend_no_exec = T5LiveBackend(
        ARM_B,
        agent_path=str(tmp_path / "mock_agent"),
        env={},
    )
    with pytest.raises(T5Error, match=f"{ENV_T5_EXECUTE}=1 is required"):
        backend_no_exec.start(out_dir=tmp_path / "out")

    backend_no_live = T5LiveBackend(
        ARM_B,
        agent_path=str(tmp_path / "mock_agent"),
        env={ENV_T5_EXECUTE: "1"},
    )
    with pytest.raises(T5Error, match="live engines not armed"):
        backend_no_live.start(out_dir=tmp_path / "out")

    # Unstarted run_many must fail closed immediately
    with pytest.raises(T5Error, match="live backend not started"):
        backend_no_live.run_many([])

    assert len(FakeLiveLookRuntime.instances) == 0
