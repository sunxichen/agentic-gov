"""Per-stage rollout busy-time accounting for Phase 6 throughput diagnosis.

The runner spends rollout wall time in four stages: agent generation, simulator
response, sandbox/tool execution, and reward attach (NLI + adjudicator).  This
module accumulates per-stage busy-time across all concurrent rollouts of one
train step so we can see *where* the time goes before changing anything.

IMPORTANT interpretation note: rollouts run concurrently on one event loop, so
the summed busy-time across stages will exceed the step wall-clock.  The useful
signal is the *ratio* between stages (which one dominates), not the absolute
total vs wall.  ``add`` is only ever called on the event-loop thread between
awaits, so no lock is needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

STAGES: tuple[str, ...] = ("agent", "simulator", "sandbox", "reward")


@dataclass(slots=True)
class AgentCallStats:
    """Per-call agent-generation telemetry for one train/val collection.

    ``active`` is mutated only on the rollout event loop: increment immediately
    before awaiting the OpenAI/vLLM call and decrement immediately after it
    returns or raises.  Therefore no lock is needed.
    """

    latencies: list[float] = field(default_factory=list)
    prompt_tokens_sum: int = 0
    completion_tokens_sum: int = 0
    inflight_at_submit: list[int] = field(default_factory=list)
    inflight_at_return: list[int] = field(default_factory=list)
    active: int = 0

    def begin_call(self) -> int:
        """Mark one agent request as submitted and return live in-flight count."""

        self.active += 1
        self.inflight_at_submit.append(self.active)
        return self.active

    def end_call(
        self,
        *,
        latency: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> int:
        """Record a completed agent request and return post-return in-flight count."""

        self.latencies.append(latency)
        self.prompt_tokens_sum += max(int(prompt_tokens), 0)
        self.completion_tokens_sum += max(int(completion_tokens), 0)
        self.active = max(self.active - 1, 0)
        self.inflight_at_return.append(self.active)
        return self.active

    @property
    def call_count(self) -> int:
        return len(self.latencies)

    def percentile(self, p: float) -> float:
        """Nearest-rank percentile; cheap and stable for diagnostic summaries."""

        if not self.latencies:
            return 0.0
        ordered = sorted(self.latencies)
        rank = max(1, math.ceil(p * len(ordered)))
        return ordered[min(rank - 1, len(ordered) - 1)]

    @staticmethod
    def _mean(values: list[int]) -> float:
        return float(sum(values) / len(values)) if values else 0.0

    def metrics(self, prefix: str = "rollout_stage") -> dict[str, float]:
        prompt_tokens = float(self.prompt_tokens_sum)
        completion_tokens = float(self.completion_tokens_sum)
        latency_sum = float(sum(self.latencies))
        return {
            f"{prefix}/agent_call_count": float(self.call_count),
            f"{prefix}/agent_latency_p50": self.percentile(0.50),
            f"{prefix}/agent_latency_p90": self.percentile(0.90),
            f"{prefix}/agent_latency_p99": self.percentile(0.99),
            f"{prefix}/agent_prompt_tokens_sum": prompt_tokens,
            f"{prefix}/agent_completion_tokens_sum": completion_tokens,
            f"{prefix}/agent_time_per_completion_token": (
                latency_sum / completion_tokens if completion_tokens > 0 else 0.0
            ),
            f"{prefix}/agent_time_per_prompt_token": (
                latency_sum / prompt_tokens if prompt_tokens > 0 else 0.0
            ),
            f"{prefix}/agent_inflight_at_submit": self._mean(self.inflight_at_submit),
            f"{prefix}/agent_inflight_at_return": self._mean(self.inflight_at_return),
        }

    def summary_fields(self) -> str:
        metrics = self.metrics(prefix="")
        return (
            f"agent_call_count={int(metrics['/agent_call_count'])} "
            f"agent_latency_p50={metrics['/agent_latency_p50']:.2f}s "
            f"p90={metrics['/agent_latency_p90']:.2f}s "
            f"p99={metrics['/agent_latency_p99']:.2f}s "
            f"agent_prompt_tokens_sum={int(metrics['/agent_prompt_tokens_sum'])} "
            f"agent_completion_tokens_sum={int(metrics['/agent_completion_tokens_sum'])} "
            f"agent_time_per_completion_token={metrics['/agent_time_per_completion_token']:.4f}s "
            f"agent_time_per_prompt_token={metrics['/agent_time_per_prompt_token']:.4f}s "
            f"agent_inflight_at_submit={metrics['/agent_inflight_at_submit']:.1f} "
            f"agent_inflight_at_return={metrics['/agent_inflight_at_return']:.1f}"
        )


@dataclass(slots=True)
class StageBreakdown:
    """Accumulates busy-seconds and call counts per rollout stage."""

    seconds: dict[str, float] = field(default_factory=lambda: {s: 0.0 for s in STAGES})
    counts: dict[str, int] = field(default_factory=lambda: {s: 0 for s in STAGES})
    agent_calls: AgentCallStats = field(default_factory=AgentCallStats)

    def add(self, stage: str, dt: float) -> None:
        self.seconds[stage] = self.seconds.get(stage, 0.0) + dt
        self.counts[stage] = self.counts.get(stage, 0) + 1

    def begin_agent_call(self) -> int:
        return self.agent_calls.begin_call()

    def end_agent_call(
        self,
        *,
        latency: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> int:
        return self.agent_calls.end_call(
            latency=latency,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    @property
    def total(self) -> float:
        return sum(self.seconds.values())

    def metrics(self, prefix: str = "rollout_stage") -> dict[str, float]:
        """Flatten into wandb-friendly metrics (seconds, fraction, call count)."""

        total = self.total or 1.0
        out: dict[str, float] = {}
        for stage in STAGES:
            out[f"{prefix}/{stage}_s"] = self.seconds.get(stage, 0.0)
            out[f"{prefix}/{stage}_frac"] = self.seconds.get(stage, 0.0) / total
            out[f"{prefix}/{stage}_calls"] = float(self.counts.get(stage, 0))
        out[f"{prefix}/total_busy_s"] = self.total
        out.update(self.agent_calls.metrics(prefix=prefix))
        return out

    def summary_line(self) -> str:
        total = self.total or 1.0
        parts = [
            f"{stage}={self.seconds.get(stage, 0.0):.1f}s"
            f"({self.seconds.get(stage, 0.0) / total * 100:.0f}%)"
            for stage in STAGES
        ]
        agent_fields = ""
        if self.agent_calls.call_count:
            agent_fields = " " + self.agent_calls.summary_fields()
        return (
            "rollout stage busy-time: "
            + " ".join(parts)
            + f" total={self.total:.1f}s"
            + agent_fields
        )


__all__ = ["STAGES", "AgentCallStats", "StageBreakdown"]
