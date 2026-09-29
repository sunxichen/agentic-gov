from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from phase6.art.bench_adjudicator import (
    CorpusItem,
    compute_burst_metrics,
    load_corpus,
    prepare_work,
    run_burst,
    run_cache_ab,
    run_sweep,
)

from agentic_gov.verifier.adjudicator import AdjudicatorRequest


class FakeAdjudicator:
    def __init__(self, *, hit: int = 30, miss: int = 70) -> None:
        self.hit = hit
        self.miss = miss
        self.calls = 0

    def adjudicate(self, request: AdjudicatorRequest) -> dict[str, Any]:
        self.calls += 1
        return {
            "result": {"final_hit": True, "reason_code": "ok"},
            "finish_reason": "stop",
            "usage": {
                "prompt_tokens": self.hit + self.miss,
                "completion_tokens": 7,
                "total_tokens": self.hit + self.miss + 7,
                "prompt_cache_hit_tokens": self.hit,
                "prompt_cache_miss_tokens": self.miss,
            },
        }


def _item(group_id: str, idx: int) -> CorpusItem:
    return CorpusItem(
        group_id=group_id,
        kind="p02",
        request=AdjudicatorRequest(
            system_prompt="sys",
            user_prompt=f"user {group_id} {idx}",
            required_keys=("final_hit", "reason_code"),
        ),
    )


def test_load_corpus_parses_grouped_exact_adjudicator_requests(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.json"
    corpus_path.write_text(
        json.dumps(
            {
                "groups": [
                    {
                        "group_id": "scenario-a",
                        "requests": [
                            {
                                "kind": "n1",
                                "system_prompt": "system prompt",
                                "user_prompt": "user prompt",
                                "required_keys": ["final_hit", "reason_code", "hazard"],
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    corpus = load_corpus(corpus_path)

    assert len(corpus) == 1
    assert corpus[0].group_id == "scenario-a"
    assert corpus[0].kind == "n1"
    assert corpus[0].request.system_prompt == "system prompt"
    assert corpus[0].request.user_prompt == "user prompt"
    assert tuple(corpus[0].request.required_keys) == ("final_hit", "reason_code", "hazard")


def test_prepare_work_offset_lets_warmup_avoid_exact_prompt_replay() -> None:
    corpus = [_item("g0", idx) for idx in range(4)]

    work = prepare_work(corpus, 3, offset=1)

    assert [item.request.user_prompt for item in work] == ["user g0 1", "user g0 2", "user g0 3"]


def test_sweep_reports_cache_fraction_p99_finish_reason_and_warmup_discard() -> None:
    corpus = [_item("g0", 0), _item("g0", 1), _item("g0", 2)]
    fake = FakeAdjudicator(hit=25, miss=75)

    runs = run_sweep(
        corpus=corpus,
        requests=2,
        concurrencies=[2],
        timeout=1.0,
        repeats=1,
        warmup=1,
        adjudicator=fake,
    )

    assert len(runs) == 1
    run = runs[0]
    assert run["requests"] == 2
    assert run["ok"] == 2
    assert run["warmup_discarded"] == 1
    assert run["latency_s"]["p99"] >= 0.0
    assert run["finish_reason"] == {"stop": 2}
    assert run["tokens"]["prompt_cache_hit"] == 50
    assert run["tokens"]["prompt_cache_miss"] == 150
    assert run["tokens"]["measured_f_cache"] == 0.25


def test_burst_reports_makespan_epsilon_and_timeout_fallback_flag() -> None:
    corpus = [_item("g0", idx) for idx in range(4)]

    run = run_burst(
        corpus=corpus,
        burst_requests=4,
        concurrency=2,
        timeout=1.0,
        t_overlap_s=100.0,
        t_rollout_s=200.0,
        t_window_s=100.0,
        adjudicator=FakeAdjudicator(),
    )

    assert run["mode"] == "burst"
    assert run["burst_requests"] == 4
    assert run["within_t_window"] is True
    assert run["judge_extra_s"] == 0.0
    assert run["epsilon"] == 0.0
    assert run["timeout_requires_production_fallback_check"] is False


def test_burst_metric_calculation_is_explicit() -> None:
    assert compute_burst_metrics(makespan_s=125.0, t_overlap_s=25.0, t_rollout_s=500.0) == {
        "makespan_s": 125.0,
        "judge_extra_s": 100.0,
        "epsilon": 0.2,
    }


def test_cache_ab_splits_groups_to_avoid_exact_prompt_replay() -> None:
    corpus = [
        _item("g0", 0),
        _item("g0", 1),
        _item("g1", 0),
        _item("g1", 1),
        _item("g2", 0),
        _item("g2", 1),
    ]

    report = run_cache_ab(corpus=corpus, concurrency=2, timeout=1.0, adjudicator=FakeAdjudicator())

    assert report["mode"] == "cache-ab"
    assert report["arms"]["concurrent"]["groups"] == 2
    assert report["arms"]["staged_first_then_rest"]["groups"] == 1
    assert report["arms"]["concurrent"]["tokens"]["measured_f_cache"] == 0.3
