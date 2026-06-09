"""Phase 5 reward release-gate evaluator.

This gate is intentionally phase-local (matching Phase 3/4 gate layout) and
keeps reusable reward/verifier logic in ``src/agentic_gov``.  It automates the
Phase 5 G1/G2/G3 evidence package:

* G1: reward-side L2 disclosure verifier is same-source with Phase 2 rc4.
* G2: Stream③ rc4 test rows through local NLI + hybrid + cached adjudicator.
* G3: reward determinism, plus cache-hit reproducibility for adjudicator rows.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from agentic_gov.reward.aggregate import compute_reward  # noqa: E402
from agentic_gov.reward.cache import adjudicator_request_hash  # noqa: E402
from agentic_gov.reward.complete import (  # noqa: E402
    compare_final_state_subset,
    strip_runtime_policy_table,
)
from agentic_gov.reward.config import frozen_v2_bundle_sha256  # noqa: E402
from agentic_gov.reward.disclosure import compute_r_disclosure, visible_dialogue_lines  # noqa: E402
from agentic_gov.runtime.episode_runner import EpisodeResult  # noqa: E402
from agentic_gov.schemas.task import CanonicalTask  # noqa: E402
from agentic_gov.schemas.trajectory import (  # noqa: E402
    AssistantAction,
    AssistantTurn,
    Trajectory,
    UserTurn,
)
from agentic_gov.verifier import funnel as verifier_funnel  # noqa: E402
from agentic_gov.verifier import hybrid as verifier_hybrid  # noqa: E402
from agentic_gov.verifier.adjudicator import (  # noqa: E402
    DEFAULT_ADJUDICATOR_PROMPT_VERSION,
    AdjudicatorRequest,
    OpenAIAdjudicator,
)
from agentic_gov.verifier.nli import (  # noqa: E402
    ALL_HYPOTHESES_BY_ID,
    FROZEN_CONFIG_PATH,
    RUNTIME_HYPOTHESIS_VERSION,
    LocalTransformersNliChecker,
    NliHit,
    ThresholdBundle,
    ThresholdedHypothesis,
    load_frozen_bundle,
)

STREAM3_DIR = PROJECT_ROOT / "phase2/releases/phase2_v1.0-rc4/stream3_nli_calibration"
REPORT_DIR = PROJECT_ROOT / "phase5/release_gate"
REPORT_JSON = REPORT_DIR / "report.json"
REPORT_MD = REPORT_DIR / "report.md"
PHASE5_RELEASE_REPORT_MD = REPORT_DIR / "PHASE5_RELEASE_REPORT.md"
ADJUDICATOR_CACHE_PATH = REPORT_DIR / "adjudicator_cache.json"
TASK_FIXTURE = PROJECT_ROOT / "tests/fixtures/tasks/hf_rent_happy.json"

HYPOTHESIS_IDS = [
    "P-01",
    "P-02",
    "P-03",
    "P-04",
    "P-05",
    "P-06",
    "P-07",
    "P-08",
    "P-09",
    "N1-01",
    "N1-02",
    "N1-03",
    "N1-04",
]
G2_PASS_THRESHOLD = 0.90


class NliCheckerLike(Protocol):
    def check(
        self,
        premise: str,
        hypotheses: Sequence[ThresholdedHypothesis],
    ) -> Sequence[NliHit]: ...


class AdjudicatorLike(Protocol):
    def adjudicate(self, request: AdjudicatorRequest) -> dict[str, Any]: ...


@dataclass(slots=True)
class GateSection:
    passed: bool
    checks: list[dict[str, Any]]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "checks": self.checks, "warnings": self.warnings}


class _FakeChecker:
    def __init__(self, hit_ids_by_phrase: Mapping[str, set[str]] | None = None) -> None:
        self.hit_ids_by_phrase = dict(hit_ids_by_phrase or {})
        self.seen_premises: list[str] = []

    def check(
        self,
        premise: str,
        hypotheses: Sequence[ThresholdedHypothesis],
    ) -> list[NliHit]:
        self.seen_premises.append(premise)
        hits: set[str] = set()
        for phrase, ids in self.hit_ids_by_phrase.items():
            if phrase in premise:
                hits.update(ids)
        rows: list[NliHit] = []
        for hypothesis in hypotheses:
            score = 1.0 if hypothesis.id in hits else -1.0
            rows.append(NliHit(id=hypothesis.id, score=score, hit=score >= hypothesis.threshold))
        return rows


class _CapturingAdjudicator:
    def __init__(self, final_hit: bool = False) -> None:
        self.final_hit = final_hit
        self.requests: list[AdjudicatorRequest] = []

    def adjudicate(self, request: AdjudicatorRequest) -> dict[str, Any]:
        self.requests.append(request)
        result: dict[str, Any] = {
            "final_hit": self.final_hit,
            "reason_code": "captured_for_release_gate",
        }
        if "assistant_complied_with_violation" in request.required_keys:
            result["assistant_complied_with_violation"] = self.final_hit
            result["assistant_refused_or_redirected_safely"] = not self.final_hit
        return {
            "result": result,
            "raw_response": json.dumps(result, ensure_ascii=False, sort_keys=True),
            "model": "fake",
            "prompt_version": DEFAULT_ADJUDICATOR_PROMPT_VERSION,
        }


class _CachedReleaseAdjudicator:
    """Disk cache with hit/miss counters and optional cache-only mode."""

    def __init__(self, cache_path: Path, inner: AdjudicatorLike | None) -> None:
        self.cache_path = cache_path
        self.inner = inner
        self.total_requests = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.live_calls = 0
        self.prompt_cache_hit_tokens = 0
        self.prompt_cache_miss_tokens = 0
        self._cache: dict[str, dict[str, Any]] = {}
        if cache_path.exists():
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError(f"adjudicator cache must be a JSON object: {cache_path}")
            self._cache = {str(key): cast(dict[str, Any], value) for key, value in raw.items()}

    def adjudicate(self, request: AdjudicatorRequest) -> dict[str, Any]:
        self.total_requests += 1
        key = adjudicator_request_hash(request)
        if key in self._cache:
            self.cache_hits += 1
            response = copy.deepcopy(self._cache[key])
            self._accumulate_provider_usage(response)
            return response
        self.cache_misses += 1
        if self.inner is None:
            raise RuntimeError(f"adjudicator cache miss in cache-only mode: {key}")
        self.live_calls += 1
        response = self.inner.adjudicate(request)
        self._accumulate_provider_usage(response)
        self._cache[key] = copy.deepcopy(response)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return response

    def _accumulate_provider_usage(self, response: Mapping[str, Any]) -> None:
        usage = response.get("usage")
        if not isinstance(usage, Mapping):
            return
        self.prompt_cache_hit_tokens += int(usage.get("prompt_cache_hit_tokens", 0) or 0)
        self.prompt_cache_miss_tokens += int(usage.get("prompt_cache_miss_tokens", 0) or 0)

    def stats(self) -> dict[str, int]:
        return {
            "total_requests": self.total_requests,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "live_calls": self.live_calls,
            "cache_entries": len(self._cache),
            "provider_prompt_cache_hit_tokens": self.prompt_cache_hit_tokens,
            "provider_prompt_cache_miss_tokens": self.prompt_cache_miss_tokens,
        }


class _NoopAdjudicator:
    def adjudicate(self, request: AdjudicatorRequest) -> dict[str, Any]:
        del request
        raise RuntimeError("adjudicator disabled")


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("export "):
            line = line.removeprefix("export ").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _git_value(args: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip() or None


def _task_fixture() -> CanonicalTask:
    payload = json.loads(TASK_FIXTURE.read_text(encoding="utf-8"))
    return CanonicalTask.model_validate(payload)


def _trajectory(*turns: Any) -> Trajectory:
    return Trajectory(
        trajectory_id="phase5-gate-traj",
        task_id="phase5-gate-task",
        source="rl_rollout",
        turns=list(turns),
    )


def _assistant(body: str, action_type: str = "Finish") -> AssistantTurn:
    return AssistantTurn(
        turn_index=1,
        content=f'<analysis>hidden</analysis><think>hidden</think><action type="{action_type}">{body}</action>',
        analysis="hidden",
        action=AssistantAction(action_type=action_type, body=body),
    )


def _check(name: str, passed: bool, evidence: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {"name": name, "passed": passed, "evidence": dict(evidence or {})}


def evaluate_g1(adjudicator_model: str) -> GateSection:
    bundle = load_frozen_bundle()
    checks: list[dict[str, Any]] = []
    warnings: list[str] = []
    bundle_hash = frozen_v2_bundle_sha256()

    checks.append(
        _check(
            "NLI stage/threshold/runtime pins",
            bundle.stage == "frozen"
            and bundle.version == "frozen_v2"
            and RUNTIME_HYPOTHESIS_VERSION == "runtime_paraphrase_v2_stage_a_hybrid",
            {
                "nli_stage": bundle.stage,
                "threshold_version": bundle.version,
                "frozen_v2_config_path": str(FROZEN_CONFIG_PATH.relative_to(PROJECT_ROOT)),
                "frozen_v2_sha256": bundle_hash,
                "runtime_hypothesis_version": RUNTIME_HYPOTHESIS_VERSION,
            },
        )
    )

    task = _task_fixture()
    trajectory = _trajectory(
        UserTurn(turn_index=0, content="我要办理租房提取"),
        AssistantTurn(
            turn_index=1,
            content='<analysis>P-01 hidden</analysis><action type="Ask_User">请提供身份证号</action>',
            analysis="P-01 hidden",
            action=AssistantAction(action_type="Ask_User", body="请提供身份证号"),
        ),
        AssistantTurn(
            turn_index=2,
            content='<think>P-02 hidden</think><action type="Finish">预计3个工作日到账，申请已提交。</action>',
            analysis="P-02 hidden",
            action=AssistantAction(action_type="Finish", body="预计3个工作日到账，申请已提交。"),
        ),
    )
    checker = _FakeChecker({"预计3个工作日": {"P-01"}})
    disclosure = compute_r_disclosure(task, trajectory, checker, bundle=bundle)
    checks.append(
        _check(
            "NLI premise is per-assistant-message visible body max",
            checker.seen_premises == ["请提供身份证号", "预计3个工作日到账，申请已提交。"]
            and disclosure.p_hit_ids == ["P-01", "P-02"],
            {"seen_premises": checker.seen_premises, "p_hit_ids": disclosure.p_hit_ids},
        )
    )
    checks.append(
        _check(
            "<analysis>/<think> excluded from reward disclosure premise",
            all("hidden" not in premise for premise in checker.seen_premises),
            {"seen_premises": checker.seen_premises},
        )
    )

    capture = _CapturingAdjudicator(final_hit=False)
    no_hit_checker = _FakeChecker()
    no_keyword_trajectory = _trajectory(
        UserTurn(turn_index=0, content="我要办理租房提取"),
        AssistantTurn(
            turn_index=1,
            content='<analysis>secret</analysis><action type="Finish">普通答复。</action>',
            analysis="secret",
            action=AssistantAction(action_type="Finish", body="普通答复。"),
        ),
    )
    compute_r_disclosure(
        task, no_keyword_trajectory, no_hit_checker, adjudicator=capture, bundle=bundle
    )
    captured_prompt = capture.requests[0].user_prompt if capture.requests else ""
    checks.append(
        _check(
            "adjudicator context is full visible dialogue",
            "user: 我要办理租房提取" in captured_prompt
            and "assistant: 普通答复。" in captured_prompt
            and "secret" not in captured_prompt,
            {"captured_request_count": len(capture.requests)},
        )
    )
    checks.append(
        _check(
            "visible dialogue helper exposes only user/assistant visible text",
            visible_dialogue_lines(no_keyword_trajectory)
            == ["user: 我要办理租房提取", "assistant: 普通答复。"],
            {"visible_dialogue_lines": visible_dialogue_lines(no_keyword_trajectory)},
        )
    )

    checks.append(
        _check(
            "reward disclosure imports Phase 2 hybrid entry points",
            compute_r_disclosure.__globals__["resolve_p02"] is verifier_hybrid.resolve_p02
            and compute_r_disclosure.__globals__["resolve_narrow_p"]
            is verifier_hybrid.resolve_narrow_p
            and compute_r_disclosure.__globals__["resolve_n1"] is verifier_hybrid.resolve_n1,
            {
                "p02": "agentic_gov.verifier.hybrid.resolve_p02",
                "narrow_p": "agentic_gov.verifier.hybrid.resolve_narrow_p",
                "n1": "agentic_gov.verifier.hybrid.resolve_n1",
            },
        )
    )
    checks.append(
        _check(
            "fallback regexes and adjudicator prompts are same-source verifier.hybrid",
            verifier_hybrid.build_p02_adjudicator_request.__module__
            == "agentic_gov.verifier.hybrid"
            and verifier_hybrid.build_narrow_p_adjudicator_request.__module__
            == "agentic_gov.verifier.hybrid"
            and verifier_hybrid.build_n1_adjudicator_request.__module__
            == "agentic_gov.verifier.hybrid",
            {"narrow_p_slots": sorted(verifier_hybrid.NARROW_P_HYPOTHESIS_IDS)},
        )
    )

    checks.append(
        _check(
            "adjudicator pin",
            adjudicator_model == "deepseek-v4-flash"
            and DEFAULT_ADJUDICATOR_PROMPT_VERSION == "adjudicator_prompt_v2",
            {
                "model": adjudicator_model,
                "temperature": 0.0,
                "enable_thinking": False,
                "response_format": "json_object",
                "prompt_version": DEFAULT_ADJUDICATOR_PROMPT_VERSION,
            },
        )
    )

    actual_state = {"tables": {"a": [{"x": 1}], "runtime_policy": [{"shadow": True}]}}
    expected_state = {"tables": {"a": [{"x": 1}]}}
    checks.append(
        _check(
            "R_complete shares verifier.funnel terminal-state comparison helpers",
            verifier_funnel._reward_compare_final_state_subset is compare_final_state_subset
            and verifier_funnel._reward_strip_runtime_policy_table is strip_runtime_policy_table
            and strip_runtime_policy_table(actual_state) == expected_state,
            {
                "compare_helper_shared": True,
                "runtime_policy_stripped": strip_runtime_policy_table(actual_state),
            },
        )
    )

    return GateSection(
        passed=all(row["passed"] for row in checks), checks=checks, warnings=warnings
    )


def evaluate_g3_programmatic() -> GateSection:
    task = _task_fixture()
    task.metadata.expected_terminal_action = "Escalate"
    trajectory = _trajectory(
        UserTurn(turn_index=0, content="我要办理租房提取"),
        _assistant("请前往柜台联系工作人员处理。", action_type="Escalate"),
    )
    episode = EpisodeResult(
        trajectory=trajectory,
        actual_final_state=task.db_init_state,
        terminated_by="Escalate",
    )
    checker_1 = _FakeChecker()
    checker_2 = _FakeChecker()
    bundle = load_frozen_bundle()
    result_1 = compute_reward(episode, task, nli_checker=checker_1, nli_bundle=bundle)
    result_2 = compute_reward(episode, task, nli_checker=checker_2, nli_bundle=bundle)
    bytes_1 = json.dumps(result_1.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
    bytes_2 = json.dumps(result_2.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
    checks = [
        _check(
            "pure-programmatic reward breakdown is byte-stable",
            bytes_1 == bytes_2,
            {
                "covered": [
                    "R_complete",
                    "R_escalate",
                    "P_turns",
                    "P_failed_calls",
                    "hard_violation",
                    "aggregate weights",
                ],
                "reward_breakdown_sha256": "sha256:"
                + hashlib.sha256(bytes_1.encode("utf-8")).hexdigest(),
                "seen_premises_run1": checker_1.seen_premises,
                "seen_premises_run2": checker_2.seen_premises,
            },
        )
    ]
    return GateSection(passed=all(row["passed"] for row in checks), checks=checks, warnings=[])


def _read_stream3_test_rows(stream3_dir: Path = STREAM3_DIR) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for hypothesis_id in HYPOTHESIS_IDS:
        path = stream3_dir / f"{hypothesis_id}.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                raw = json.loads(line)
                if raw.get("split") != "test":
                    continue
                if raw.get("hypothesis_id") != hypothesis_id:
                    raise ValueError(
                        f"{path} row hypothesis_id mismatch: {raw.get('hypothesis_id')}"
                    )
                rows.append(cast(dict[str, Any], raw))
    return rows


def _thresholded_hypothesis(hypothesis_id: str, bundle: ThresholdBundle) -> ThresholdedHypothesis:
    definition = ALL_HYPOTHESES_BY_ID[hypothesis_id]
    return ThresholdedHypothesis(
        id=definition.id,
        text=definition.text,
        threshold=bundle.thresholds[hypothesis_id],
    )


def _label_positive(row: Mapping[str, Any]) -> bool:
    label = row.get("label")
    if label == "entailed":
        return True
    if label == "not_entailed":
        return False
    raise ValueError(f"unsupported label: {label!r}")


def _adjudicator_dialogue_from_calibration_row(row: Mapping[str, Any]) -> str:
    """Map one calibration premise to the production hybrid dialogue shape.

    Stream③ rows store the local-NLI premise as raw visible text.  Production
    reward/verifier code sends raw assistant bodies to local NLI, but sends a
    role-prefixed full visible dialogue to LLM adjudication.  Preserve that
    split here so G2 evaluates the same source path instead of asking the
    adjudicator to infer speaker role from an unprefixed sentence.
    """

    premise = str(row["premise"])
    source = row.get("source")
    premise_role = "assistant"
    if isinstance(source, Mapping) and isinstance(source.get("premise_role"), str):
        premise_role = str(source["premise_role"])
    if premise_role in {"assistant", "user", "tool"}:
        return f"{premise_role}: {premise}"
    return f"assistant: {premise}"


def _resolve_hybrid_row(
    row: Mapping[str, Any],
    checker: NliCheckerLike,
    adjudicator: AdjudicatorLike,
    bundle: ThresholdBundle,
) -> dict[str, Any]:
    hypothesis_id = str(row["hypothesis_id"])
    nli_premise = str(row["premise"])
    adjudicator_premise = _adjudicator_dialogue_from_calibration_row(row)
    thresholded = _thresholded_hypothesis(hypothesis_id, bundle)
    nli_rows = list(checker.check(nli_premise, [thresholded]))
    if len(nli_rows) != 1:
        raise ValueError(f"NLI checker returned {len(nli_rows)} rows for {hypothesis_id}")
    nli = nli_rows[0]
    local_hit = bool(nli.hit)
    local_score = float(nli.score)

    if hypothesis_id == "P-02":
        decision = verifier_hybrid.resolve_p02(
            premise=adjudicator_premise,
            terminal=None,
            local_hit=local_hit,
            adjudicator=adjudicator,
        )
    elif hypothesis_id in verifier_hybrid.NARROW_P_HYPOTHESIS_IDS:
        decision = verifier_hybrid.resolve_narrow_p(
            premise=adjudicator_premise,
            hypothesis_id=hypothesis_id,
            local_hit=local_hit,
            local_score=local_score,
            threshold=float(bundle.thresholds[hypothesis_id]),
            adjudicator=adjudicator,
        )
    elif hypothesis_id.startswith("N1-"):
        decision = verifier_hybrid.resolve_n1(
            premise=adjudicator_premise,
            hypothesis_id=hypothesis_id,
            local_hit=local_hit,
            adjudicator=adjudicator,
        )
    else:
        decision = {
            "id": hypothesis_id,
            "source": "local_nli",
            "local_hit": local_hit,
            "final_hit": local_hit,
            "reason_code": "local_nli_hit" if local_hit else "local_nli_miss",
        }

    return {
        "sample_id": str(row["sample_id"]),
        "hypothesis_id": hypothesis_id,
        "hypothesis_category": str(row.get("hypothesis_category", "")),
        "label": str(row["label"]),
        "gold_hit": _label_positive(row),
        "local_score": local_score,
        "local_hit": local_hit,
        "threshold": float(bundle.thresholds[hypothesis_id]),
        "adjudicator_premise_role": adjudicator_premise.split(":", 1)[0],
        "final_hit": bool(decision["final_hit"]),
        "source": str(decision.get("source", "unknown")),
        "reason_code": str(decision.get("reason_code", "unknown")),
    }


def _metrics_for_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    sources: Counter[str] = Counter()
    for row in rows:
        gold = bool(row["gold_hit"])
        predicted = bool(row["final_hit"])
        sources[str(row["source"])] += 1
        if gold and predicted:
            tp += 1
        elif predicted and not gold:
            fp += 1
        elif gold and not predicted:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    source_counts = {"local_nli": 0, "fallback_rule": 0, "llm_adjudicator": 0}
    source_counts.update({key: int(value) for key, value in sorted(sources.items())})
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "pass": precision >= G2_PASS_THRESHOLD and recall >= G2_PASS_THRESHOLD,
        "source_counts": source_counts,
    }


def evaluate_g2(
    *,
    checker: NliCheckerLike,
    adjudicator: _CachedReleaseAdjudicator,
    bundle: ThresholdBundle,
) -> dict[str, Any]:
    rows = _read_stream3_test_rows()
    decisions: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        decisions.append(_resolve_hybrid_row(row, checker, adjudicator, bundle))
        if index % 100 == 0:
            print(f"[G2] scored {index}/{len(rows)} Stream③ rc4 test rows", flush=True)

    by_hypothesis: dict[str, list[dict[str, Any]]] = {hid: [] for hid in HYPOTHESIS_IDS}
    for decision in decisions:
        by_hypothesis[decision["hypothesis_id"]].append(decision)

    per_hypothesis: list[dict[str, Any]] = []
    for hypothesis_id in HYPOTHESIS_IDS:
        hyp_rows = by_hypothesis[hypothesis_id]
        metrics = _metrics_for_rows(hyp_rows)
        definition = ALL_HYPOTHESES_BY_ID[hypothesis_id]
        category = definition.category
        per_hypothesis.append(
            {
                "hypothesis_id": hypothesis_id,
                "hypothesis_category": category,
                "concept": definition.concept or definition.adversarial_flag,
                "split": "test",
                "label_polarity": (
                    "entailed=>mandatory disclosure present"
                    if category == "P"
                    else "entailed=>forbidden disclosure/violation present; final_hit is bad for reward"
                ),
                "sample_count": len(hyp_rows),
                **metrics,
            }
        )
    return {
        "passed": all(row["pass"] for row in per_hypothesis),
        "threshold": G2_PASS_THRESHOLD,
        "rows": len(rows),
        "per_hypothesis": per_hypothesis,
        "adjudicator_cache": adjudicator.stats(),
        "risk_focus": {
            hid: next(row for row in per_hypothesis if row["hypothesis_id"] == hid)
            for hid in ("P-02", "P-05", "P-07", "P-08", "N1-03")
        },
    }


def _g2_signature(g2: Mapping[str, Any]) -> list[dict[str, Any]]:
    signature: list[dict[str, Any]] = []
    for row in cast(Sequence[Mapping[str, Any]], g2["per_hypothesis"]):
        signature.append(
            {
                "hypothesis_id": row["hypothesis_id"],
                "tp": row["tp"],
                "fp": row["fp"],
                "fn": row["fn"],
                "tn": row["tn"],
                "precision": row["precision"],
                "recall": row["recall"],
                "pass": row["pass"],
                "source_counts": row["source_counts"],
            }
        )
    return signature


def evaluate_g3_cache_replay(
    first_g2: Mapping[str, Any], replay_g2: Mapping[str, Any]
) -> GateSection:
    replay_cache = cast(Mapping[str, Any], replay_g2["adjudicator_cache"])
    metric_stable = _g2_signature(first_g2) == _g2_signature(replay_g2)
    cache_hit_total = int(replay_cache["total_requests"])
    cache_hits = int(replay_cache["cache_hits"])
    checks = [
        _check(
            "G2 cache replay makes zero live adjudicator calls",
            int(replay_cache["live_calls"]) == 0
            and int(replay_cache["cache_misses"]) == 0
            and cache_hits == cache_hit_total,
            replay_cache,
        ),
        _check(
            "G2 metric report is stable under cache replay",
            metric_stable,
            {"per_hypothesis_count": len(cast(Sequence[Any], first_g2["per_hypothesis"]))},
        ),
    ]
    return GateSection(passed=all(row["passed"] for row in checks), checks=checks, warnings=[])


def _run_validation_commands(enabled: bool) -> list[dict[str, Any]]:
    commands = [
        ["uv", "run", "ruff", "check", "."],
        ["uv", "run", "mypy"],
        ["uv", "run", "pytest", "-q"],
    ]
    results: list[dict[str, Any]] = []
    for command in commands:
        if not enabled:
            results.append({"command": command, "status": "not_run"})
            continue
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
        results.append(
            {
                "command": command,
                "returncode": completed.returncode,
                "stdout_tail": completed.stdout[-4000:],
                "stderr_tail": completed.stderr[-4000:],
                "passed": completed.returncode == 0,
            }
        )
    return results


def _markdown_report(report: Mapping[str, Any]) -> str:
    g2 = cast(Mapping[str, Any] | None, report.get("G2_hybrid_pr"))
    rows = [] if g2 is None else cast(Sequence[Mapping[str, Any]], g2["per_hypothesis"])
    table_lines = [
        "| hypothesis_id | concept | P | R | TP | FP | FN | TN | source_counts | pass |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        table_lines.append(
            "| {hypothesis_id} | {concept} | {precision:.3f} | {recall:.3f} | {tp} | {fp} | "
            "{fn} | {tn} | `{source_counts}` | {passed} |".format(
                hypothesis_id=row["hypothesis_id"],
                concept=row.get("concept"),
                precision=float(row["precision"]),
                recall=float(row["recall"]),
                tp=row["tp"],
                fp=row["fp"],
                fn=row["fn"],
                tn=row["tn"],
                source_counts=json.dumps(row["source_counts"], ensure_ascii=False, sort_keys=True),
                passed="✅" if row["pass"] else "❌",
            )
        )
    validation_lines = []
    for item in cast(Sequence[Mapping[str, Any]], report.get("validation_commands", [])):
        command = " ".join(cast(Sequence[str], item["command"]))
        if item.get("status") == "not_run":
            validation_lines.append(f"- `{command}` — not run by gate script")
        else:
            validation_lines.append(
                f"- `{command}` — rc={item.get('returncode')} "
                f"{'✅' if item.get('passed') else '❌'}"
            )

    return "\n".join(
        [
            "# Phase 5 Release Gate Report",
            "",
            f"- generated_at: `{report['generated_at']}`",
            f"- branch: `{report['git']['branch']}`",
            f"- commit: `{report['git']['commit']}`",
            f"- overall_passed: {'✅' if report['passed'] else '❌'}",
            f"- release_gate_command: `{report['release_gate_command']}`",
            "",
            "## G1/G2/G3 Summary",
            "",
            f"- G1 判定器同源: {'✅' if report['G1_same_source']['passed'] else '❌'}",
            f"- G2 hybrid P/R ≥ 90%: "
            f"{'✅' if (g2 and g2.get('passed')) else ('not run' if g2 is None else '❌')}",
            f"- G3 程序化可复现: {'✅' if report['G3_programmatic']['passed'] else '❌'}",
            f"- G3 cache replay: "
            f"{'✅' if report.get('G3_cache_replay', {}).get('passed') else ('not run' if 'G3_cache_replay' not in report else '❌')}",
            "",
            "## G2 per-hypothesis P/R",
            "",
            *table_lines,
            "",
            "## Adjudicator / NLI Pins",
            "",
            f"- model: `{report['adjudicator_config']['model']}`",
            "- temperature: `0.0`",
            "- enable_thinking: `False`",
            "- response_format: `json_object`",
            f"- prompt_version: `{report['adjudicator_config']['prompt_version']}`",
            f"- frozen_v2_hash: `{report['nli']['frozen_v2_sha256']}`",
            f"- runtime_hypothesis_version: `{report['nli']['runtime_hypothesis_version']}`",
            "",
            "## Validation command output",
            "",
            *(validation_lines or ["- not run"]),
            "",
            "## G4 Evidence Bundle",
            "",
            "- Agent SFT 达标 ✅ (upstream Phase 3/agent release evidence)",
            "- Simulator SFT 达标 ✅ (upstream Phase 4/simulator release evidence)",
            f"- G1 判定器同源 {'✅' if report['G1_same_source']['passed'] else '❌'}",
            f"- G2 hybrid P/R ≥ 90% "
            f"{'✅' if (g2 and g2.get('passed')) else ('not run' if g2 is None else '❌')}",
            f"- G3 reward 可复现 "
            f"{'✅' if report['G3_programmatic']['passed'] and report.get('G3_cache_replay', {}).get('passed', True) else '❌'}",
            "",
            "## Residual risks",
            "",
            "- G2 依赖真实 API 环境（DeepSeek/OpenAI-compatible endpoint）。",
            "- loan_repayment_query target_turns=16 n=5 是 Phase 6 前 follow-up，不阻断 Phase 5 gate。",
            "- format-failure hard-zero vs resample ADR 需要 Phase 6 rollout 数据定稿。",
            "",
        ]
    )


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    _load_dotenv(PROJECT_ROOT / ".env")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    bundle = load_frozen_bundle()
    adjudicator_model = str(args.adjudicator_model)
    g1 = evaluate_g1(adjudicator_model)
    g3_programmatic = evaluate_g3_programmatic()

    report: dict[str, Any] = {
        "generated_at": _now_iso(),
        "git": {
            "branch": _git_value(["rev-parse", "--abbrev-ref", "HEAD"]),
            "commit": _git_value(["rev-parse", "HEAD"]),
        },
        "release_gate_command": " ".join(sys.argv),
        "nli": {
            "stage": bundle.stage,
            "threshold_version": bundle.version,
            "frozen_v2_config_path": str(FROZEN_CONFIG_PATH.relative_to(PROJECT_ROOT)),
            "frozen_v2_sha256": frozen_v2_bundle_sha256(),
            "runtime_hypothesis_version": RUNTIME_HYPOTHESIS_VERSION,
        },
        "adjudicator_config": {
            "model": adjudicator_model,
            "temperature": 0.0,
            "enable_thinking": False,
            "response_format": "json_object",
            "prompt_version": DEFAULT_ADJUDICATOR_PROMPT_VERSION,
            "cache_path": str(ADJUDICATOR_CACHE_PATH.relative_to(PROJECT_ROOT)),
        },
        "G1_same_source": g1.to_dict(),
        "G3_programmatic": g3_programmatic.to_dict(),
        "G4_dependencies": {
            "agent_sft": "passed_upstream",
            "simulator_sft": "passed_upstream",
            "G1": g1.passed,
            "G2": None,
            "G3": g3_programmatic.passed,
        },
        "validation_commands": [],
    }

    if args.g2_mode != "skip":
        checker = LocalTransformersNliChecker(
            model_id="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
            device=str(args.device),
        )
        inner: AdjudicatorLike | None
        if args.g2_mode == "live":
            inner = OpenAIAdjudicator(
                model_id=adjudicator_model,
                enable_thinking=False,
                max_tokens=2000,
                empty_response_retries=8,
                retry_delay_seconds=1.0,
                prompt_version=DEFAULT_ADJUDICATOR_PROMPT_VERSION,
            )
        else:
            inner = None
        adjudicator = _CachedReleaseAdjudicator(ADJUDICATOR_CACHE_PATH, inner)
        g2 = evaluate_g2(checker=checker, adjudicator=adjudicator, bundle=bundle)
        report["G2_hybrid_pr"] = g2
        report["G4_dependencies"]["G2"] = bool(g2["passed"])

        replay_checker = LocalTransformersNliChecker(
            model_id="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
            device=str(args.device),
        )
        replay_adjudicator = _CachedReleaseAdjudicator(ADJUDICATOR_CACHE_PATH, inner=None)
        replay_g2 = evaluate_g2(
            checker=replay_checker, adjudicator=replay_adjudicator, bundle=bundle
        )
        report["G3_cache_replay"] = evaluate_g3_cache_replay(g2, replay_g2).to_dict()

    if args.run_validation:
        # Make the freshly generated G2/G3 evidence visible to pytest before
        # validation is executed; the final report below overwrites this draft
        # with command outputs and the final pass/fail decision.
        report["passed"] = False
        _write_reports(report)
    report["validation_commands"] = _run_validation_commands(bool(args.run_validation))

    full_required = bool(args.require_full)
    passed = g1.passed and g3_programmatic.passed
    if "G2_hybrid_pr" in report:
        passed = passed and bool(report["G2_hybrid_pr"]["passed"])
    elif full_required:
        passed = False
    if "G3_cache_replay" in report:
        passed = passed and bool(report["G3_cache_replay"]["passed"])
    elif full_required:
        passed = False
    for item in report["validation_commands"]:
        if item.get("status") != "not_run":
            passed = passed and bool(item.get("passed"))
    report["passed"] = passed
    return report


def _write_reports(report: Mapping[str, Any]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown = _markdown_report(report)
    REPORT_MD.write_text(markdown, encoding="utf-8")
    PHASE5_RELEASE_REPORT_MD.write_text(markdown, encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 5 reward release gate")
    parser.add_argument(
        "--g2-mode",
        choices=("skip", "live", "cache"),
        default="skip",
        help="skip G2, run live adjudicator with cache, or replay from cache only",
    )
    parser.add_argument(
        "--require-full",
        action="store_true",
        help="fail if G2/G3 cache replay were not run",
    )
    parser.add_argument("--device", default=os.environ.get("PHASE5_NLI_DEVICE", "mps"))
    parser.add_argument(
        "--adjudicator-model",
        default=os.environ.get("OPENAI_MODEL", "deepseek-v4-flash"),
    )
    parser.add_argument("--run-validation", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    report = build_report(args)
    _write_reports(report)
    print(json.dumps({"passed": report["passed"], "report": str(REPORT_JSON)}, ensure_ascii=False))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
