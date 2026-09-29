"""CPU unit tests for LiveLookRuntime.close() agent vLLM engine shutdown.

Verifies:
- Unstarted runtime close() is a safe, idempotent no-op.
- Started / fake-attached runtime close() calls agent.close().
- close() calls sim.terminate() even when _agent is None.
- Order is preserved: aclose_batch_queue -> agent.close -> loop.close -> sim.terminate.
- Exceptions during closer / close / terminate / loop close are suppressed (best-effort).
- Repeated calls to close() are idempotent and do not repeat shutdown calls.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from phase6.plan030_p5_t4_look_live import LiveLookRuntime


class FakeAgent:
    def __init__(self, *, raise_on_close: bool = False, has_batch_queue: bool = True) -> None:
        self.close_calls = 0
        self.aclose_batch_queue_calls = 0
        self.raise_on_close = raise_on_close
        self.has_batch_queue = has_batch_queue

    async def aclose_batch_queue(self) -> None:
        if not self.has_batch_queue:
            raise AttributeError("no batch queue")
        self.aclose_batch_queue_calls += 1

    def close(self) -> None:
        self.close_calls += 1
        if self.raise_on_close:
            raise RuntimeError("Fake agent close exploded")


class FakeSim:
    def __init__(self, *, raise_on_terminate: bool = False) -> None:
        self.terminate_calls = 0
        self.raise_on_terminate = raise_on_terminate

    def terminate(self) -> None:
        self.terminate_calls += 1
        if self.raise_on_terminate:
            raise RuntimeError("Fake sim terminate exploded")


def test_unstarted_runtime_close_is_noop_and_idempotent(tmp_path: Path) -> None:
    agent_dir = tmp_path / "mock_agent"
    agent_dir.mkdir()
    runtime = LiveLookRuntime(agent_path=str(agent_dir), out_dir=tmp_path / "out")
    # Must not raise on unstarted runtime
    runtime.close()
    # Must not raise on second call (idempotent)
    runtime.close()
    assert runtime._agent is None
    assert runtime._loop is None
    assert runtime._sim is None


def test_runtime_close_invokes_agent_close(tmp_path: Path) -> None:
    agent_dir = tmp_path / "mock_agent"
    agent_dir.mkdir()
    runtime = LiveLookRuntime(agent_path=str(agent_dir), out_dir=tmp_path / "out")

    fake_agent = FakeAgent()
    loop = asyncio.new_event_loop()
    runtime._agent = fake_agent  # type: ignore[assignment]
    runtime._loop = loop

    runtime.close()

    assert fake_agent.aclose_batch_queue_calls == 1
    assert fake_agent.close_calls == 1
    assert runtime._agent is None
    assert runtime._loop is None
    assert loop.is_closed()

    # Second call is idempotent and does not invoke agent.close again
    runtime.close()
    assert fake_agent.close_calls == 1


def test_runtime_close_invokes_sim_terminate_when_agent_is_none(tmp_path: Path) -> None:
    agent_dir = tmp_path / "mock_agent"
    agent_dir.mkdir()
    runtime = LiveLookRuntime(agent_path=str(agent_dir), out_dir=tmp_path / "out")

    fake_sim = FakeSim()
    runtime._sim = fake_sim  # type: ignore[assignment]
    assert runtime._agent is None
    assert runtime._loop is None

    runtime.close()

    assert fake_sim.terminate_calls == 1
    assert runtime._sim is None

    # Second call is idempotent and does not invoke sim.terminate again
    runtime.close()
    assert fake_sim.terminate_calls == 1


def test_runtime_close_suppresses_exceptions(tmp_path: Path) -> None:
    agent_dir = tmp_path / "mock_agent"
    agent_dir.mkdir()
    runtime = LiveLookRuntime(agent_path=str(agent_dir), out_dir=tmp_path / "out")

    fake_agent = FakeAgent(raise_on_close=True)
    fake_sim = FakeSim(raise_on_terminate=True)
    loop = asyncio.new_event_loop()
    runtime._agent = fake_agent  # type: ignore[assignment]
    runtime._sim = fake_sim  # type: ignore[assignment]
    runtime._loop = loop

    # Neither agent close error nor sim terminate error should bubble up
    runtime.close()

    assert fake_agent.close_calls == 1
    assert fake_sim.terminate_calls == 1
    assert runtime._agent is None
    assert runtime._sim is None
    assert runtime._loop is None
    assert loop.is_closed()


def test_runtime_close_execution_order(tmp_path: Path) -> None:
    events: list[str] = []

    class OrderTrackingAgent:
        async def aclose_batch_queue(self) -> None:
            events.append("aclose_batch_queue")

        def close(self) -> None:
            events.append("agent_close")

    class OrderTrackingSim:
        def terminate(self) -> None:
            events.append("sim_terminate")

    agent_dir = tmp_path / "mock_agent"
    agent_dir.mkdir()
    runtime = LiveLookRuntime(agent_path=str(agent_dir), out_dir=tmp_path / "out")

    loop = asyncio.new_event_loop()

    # Track when loop is closed
    original_close = loop.close

    def tracking_loop_close() -> None:
        events.append("loop_close")
        original_close()

    loop.close = tracking_loop_close  # type: ignore[method-assign]

    runtime._agent = OrderTrackingAgent()  # type: ignore[assignment]
    runtime._sim = OrderTrackingSim()  # type: ignore[assignment]
    runtime._loop = loop

    runtime.close()

    assert events == [
        "aclose_batch_queue",
        "agent_close",
        "loop_close",
        "sim_terminate",
    ]
