"""T2 pairs re-judge tool — P5-T3b Stage A1.

Binding contract: ``phase6/handoff/p5_t3b_jra_spec.md`` §5.  Re-scores the
1,152 T2 probe atomic pairs with the JRA-attested judge chain (real local NLI
``LocalTransformersNliChecker`` + frozen bundle + optional adjudicator) and
produces the ``old_vs_parity`` report: per-hypothesis source/decision counts,
cell×level old/new strict-band migration matrix, per-cell funnel
(valid → R_state → R_terminal → R_complete → disclosure → strict), and
episode-level details.

Stage A1 runs ``--adjudicator off`` (CPU only, 0 provider calls); the parity
requirement is that the OFF-mode strict results match the orchestrator's
independent recompute (``recomputed_rows.jsonl``) row by row — same checker,
same bundle, same call path.  Any mismatch raises ``JraConsistencyError``
(difference == bug).  ``--adjudicator on`` is the A2 path (needs bounded
provider authorization; wired but not executed in A1).

Evidence (all deterministic, Rule 7: no timestamps / absolute paths):
``phase6/artifacts/plan030_p5_t2_rejudge_evidence/`` + self-hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

# Runtime: script-local sibling module (phase6/ is on sys.path when run as a script).
import plan030_p5_jra as jra  # type: ignore[import-not-found]  # script-local package
from pydantic import BaseModel, ConfigDict, Field

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import Trajectory

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PAIRS_DIR = Path("/tmp/p5t2_pairs/pairs")
DEFAULT_MANIFEST = (
    REPO_ROOT / "phase6" / "data" / "plan030_p5_t3a_pilot_live_v1" / "tasks.jsonl"
)
DEFAULT_REFERENCE = (
    REPO_ROOT
    / "phase6"
    / "artifacts"
    / "plan030_p5_t2_judge_chain_recompute_evidence"
    / "recomputed_rows.jsonl"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "phase6" / "artifacts" / "plan030_p5_t2_rejudge_evidence"

EVIDENCE_SCHEMA = "p5_t3b_t2_rejudge_evidence_v1"

TERMINAL_LABELS = ("Finish", "FinishWithRefusal", "Escalate")


def band(count: int) -> str:
    """Band classification identical to the orchestrator recompute (§2.1)."""
    if count == 0:
        return "dead_pool"
    if count == 1:
        return "one_of_eight"
    if 2 <= count <= 6:
        return "learnable_band"
    return "saturated"


@dataclass(frozen=True)
class PairRecord:
    path: str
    episode_id: str
    task_id: str
    replicate: int
    expected: str
    r_state: float
    r_terminal: float
    r_complete: float
    strict_old: bool
    binding_id: str
    config_sha256: str
    trajectory: Trajectory


@dataclass(frozen=True)
class EpisodeOutcome:
    record: PairRecord
    cell: str
    level: str
    disc_score: float
    strict_new: bool
    verdict: str
    infra_reason: str | None
    miss_ids: list[str]
    decisions: dict[str, dict[str, Any]]
    adjudicator_calls: list[dict[str, Any]]


class ConsistencyReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reference_path: str
    reference_rows: int
    matched: int
    mismatched: int
    strict_mismatches: list[str] = Field(default_factory=list)
    disc_score_mismatches: list[str] = Field(default_factory=list)
    missing_in_reference: list[str] = Field(default_factory=list)


class RejudgeSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = EVIDENCE_SCHEMA
    mode: str
    adjudicator_on: bool
    pairs_dir: str
    manifest_path: str
    total_episodes: int
    valid_episodes: int
    infra_failures: int
    strict_old: int
    strict_new: int
    by_terminal: dict[str, dict[str, int]] = Field(default_factory=dict)
    by_cell: dict[str, dict[str, int]] = Field(default_factory=dict)
    per_hypothesis: dict[str, dict[str, Any]] = Field(default_factory=dict)
    migration_matrix: dict[str, dict[str, dict[str, int]]] = Field(default_factory=dict)
    migration_overall: dict[str, dict[str, int]] = Field(default_factory=dict)
    funnel: dict[str, dict[str, int]] = Field(default_factory=dict)
    funnel_by_cell_level: dict[str, dict[str, dict[str, int]]] = Field(default_factory=dict)
    consistency: ConsistencyReport | None = None
    attestation_self_sha256: str = ""
    canary_ok: bool = False
    canary_scenarios: int = 0
    evidence_self_sha256: str = ""


# ---------------------------------------------------------------------------
# Input loading.
# ---------------------------------------------------------------------------


def load_manifest(manifest_path: Path) -> dict[str, tuple[dict[str, Any], CanonicalTask]]:
    tasks: dict[str, tuple[dict[str, Any], CanonicalTask]] = {}
    with manifest_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            task_id = str(row["task_id"])
            tasks[task_id] = (row, CanonicalTask.model_validate(row["task"]))
    if not tasks:
        raise jra.JraGateError(f"manifest has no tasks: {manifest_path}")
    return tasks


def load_pairs(pairs_dir: Path) -> list[PairRecord]:
    files = sorted(pairs_dir.glob("*.json"))
    if not files:
        raise jra.JraGateError(f"no pair files under {pairs_dir}")
    records: list[PairRecord] = []
    for path in files:
        raw = json.loads(path.read_text(encoding="utf-8"))
        detail = raw.get("detail")
        if not isinstance(detail, Mapping):
            raise jra.JraGateError(f"{path.name}: missing detail record")
        try:
            trajectory = Trajectory.model_validate(raw["trajectory"]["trajectory"])
        except (KeyError, TypeError) as exc:
            raise jra.JraGateError(f"{path.name}: malformed trajectory") from exc
        records.append(
            PairRecord(
                path=path.name,
                episode_id=str(detail["episode_id"]),
                task_id=str(detail["task_id"]),
                replicate=int(detail.get("replicate", -1)),
                expected=str(detail["expected_terminal_action"]),
                r_state=float(detail["R_state"]),
                r_terminal=float(detail["R_terminal"]),
                r_complete=float(detail["R_complete"]),
                strict_old=bool(detail["strict_success_fact"]),
                binding_id=str(detail["binding_id"]),
                config_sha256=str(detail["config_sha256"]),
                trajectory=trajectory,
            )
        )
    return records


def check_uniform_binding(records: Sequence[PairRecord]) -> tuple[str, str]:
    binding_ids = {r.binding_id for r in records}
    config_shas = {r.config_sha256 for r in records}
    if len(binding_ids) != 1 or len(config_shas) != 1:
        raise jra.JraGateError(
            "pairs are not uniform in reward binding: "
            f"binding_ids={sorted(binding_ids)} config_shas={sorted(config_shas)}"
        )
    return next(iter(binding_ids)), next(iter(config_shas))


# ---------------------------------------------------------------------------
# Episode scoring.
# ---------------------------------------------------------------------------


def score_episode(
    guard: jra.JudgeGuard,
    task: CanonicalTask,
    record: PairRecord,
    checker: Any,
    adjudicator: Any | None,
) -> EpisodeOutcome:
    verdict, result, infra_reason = guard.run(
        task, record.trajectory, checker, adjudicator=adjudicator
    )
    if result is None:
        return EpisodeOutcome(
            record=record,
            cell="",
            level="",
            disc_score=0.0,
            strict_new=False,
            verdict=verdict,
            infra_reason=infra_reason,
            miss_ids=[],
            decisions={},
            adjudicator_calls=jra.adjudicator_call_records(adjudicator),
        )
    decisions: dict[str, dict[str, Any]] = {}
    for concept in result.concepts:
        decisions[concept.hypothesis_id] = {
            "score": concept.score,
            "threshold": concept.threshold,
            "hit": concept.hit,
            "source": concept.source,
            "reason_code": concept.reason_code,
        }
    return EpisodeOutcome(
        record=record,
        cell="",
        level="",
        disc_score=result.score,
        strict_new=bool(record.r_complete == 1.0 and result.score == 1.0),
        verdict=verdict,
        infra_reason=infra_reason,
        miss_ids=list(result.p_miss_ids or []),
        decisions=decisions,
        adjudicator_calls=jra.adjudicator_call_records(adjudicator),
    )


# ---------------------------------------------------------------------------
# Aggregates.
# ---------------------------------------------------------------------------


def _strict_counts(rows: Sequence[EpisodeOutcome]) -> tuple[int, int]:
    return sum(1 for r in rows if r.record.strict_old), sum(1 for r in rows if r.strict_new)


def compute_aggregates(
    rows: Sequence[EpisodeOutcome],
    task_rows: dict[str, tuple[dict[str, Any], CanonicalTask]],
) -> RejudgeSummary:
    enriched: list[EpisodeOutcome] = []
    by_terminal: dict[str, list[EpisodeOutcome]] = defaultdict(list)
    by_cell: dict[str, list[EpisodeOutcome]] = defaultdict(list)
    by_cell_level: dict[str, list[EpisodeOutcome]] = defaultdict(list)
    derived_by_id: dict[str, list[EpisodeOutcome]] = defaultdict(list)
    for row in rows:
        _, task = task_rows[row.record.task_id]
        metadata = task.metadata
        terminal = metadata.expected_terminal_action or "unknown"
        # Cell/level come from the manifest row (matches the recompute script).
        manifest_row, _ = task_rows[row.record.task_id]
        cell = str(manifest_row["cell"])
        level = str(manifest_row["difficulty_level"])
        row = EpisodeOutcome(
            record=row.record,
            cell=cell,
            level=level,
            disc_score=row.disc_score,
            strict_new=row.strict_new,
            verdict=row.verdict,
            infra_reason=row.infra_reason,
            miss_ids=row.miss_ids,
            decisions=row.decisions,
            adjudicator_calls=row.adjudicator_calls,
        )
        enriched.append(row)
        by_terminal[terminal].append(row)
        by_cell[cell].append(row)
        by_cell_level[f"{cell}|{level}"].append(row)
        for hypothesis_id in row.decisions:
            derived_by_id[hypothesis_id].append(row)
    rows = enriched

    summary = RejudgeSummary(
        mode="t2_rejudge",
        adjudicator_on=False,
        pairs_dir="",
        manifest_path="",
        total_episodes=len(rows),
        valid_episodes=sum(1 for r in rows if r.verdict == "ok"),
        infra_failures=sum(1 for r in rows if r.verdict != "ok"),
        strict_old=sum(1 for r in rows if r.record.strict_old),
        strict_new=sum(1 for r in rows if r.strict_new),
    )

    for terminal in TERMINAL_LABELS:
        sub = by_terminal.get(terminal, [])
        old, new = _strict_counts(sub)
        summary.by_terminal[terminal] = {"episodes": len(sub), "strict_old": old, "strict_new": new}

    for cell in sorted(by_cell):
        sub = by_cell[cell]
        old, new = _strict_counts(sub)
        summary.by_cell[cell] = {"episodes": len(sub), "strict_old": old, "strict_new": new}

    # Per-hypothesis source/decision counts.
    for hypothesis_id in sorted(derived_by_id):
        sub = derived_by_id[hypothesis_id]
        sources: Counter[str] = Counter()
        hit_true = 0
        for row in sub:
            decision = row.decisions[hypothesis_id]
            sources[str(decision.get("source") or "unknown")] += 1
            if decision["hit"]:
                hit_true += 1
        summary.per_hypothesis[hypothesis_id] = {
            "episodes_derived": len(sub),
            "by_source": dict(sources),
            "final_hit": hit_true,
            "final_miss": len(sub) - hit_true,
        }

    # Migration matrix: per cell×level, band over the 8 episodes of each task.
    by_task: dict[str, list[EpisodeOutcome]] = defaultdict(list)
    for row in rows:
        by_task[row.record.task_id].append(row)
    cell_level_tasks: dict[str, dict[str, list[EpisodeOutcome]]] = defaultdict(dict)
    for task_id, sub in by_task.items():
        first = sub[0]
        key = f"{first.cell}|{first.level}"
        cell_level_tasks[key][task_id] = sub

    overall: dict[str, Counter[str]] = defaultdict(Counter)
    matrix: dict[str, dict[str, dict[str, int]]] = {}
    for key in sorted(cell_level_tasks):
        cell, level = key.split("|")
        transitions: Counter[tuple[str, str]] = Counter()
        for _task_id, sub in cell_level_tasks[key].items():
            old_band = band(sum(1 for r in sub if r.record.strict_old))
            new_band = band(sum(1 for r in sub if r.strict_new))
            transitions[(old_band, new_band)] += 1
            overall[old_band][new_band] += 1
        matrix[key] = {
            old: {new: transitions[(old, new)] for new in BAND_ORDER}
            for old in BAND_ORDER
        }
    summary.migration_matrix = matrix
    summary.migration_overall = {
        old: dict(overall[old]) for old in BAND_ORDER
    }

    # Funnel per cell and per cell×level (valid → state → terminal → complete
    # → disclosure → strict).  Infra-failed episodes count as valid only if
    # their pair parsed; they never advance past stage 1.
    def funnel_for(sub: Sequence[EpisodeOutcome]) -> dict[str, int]:
        ok_rows = [r for r in sub if r.verdict == "ok"]
        return {
            "valid": len(sub),
            "R_state": sum(1 for r in ok_rows if r.record.r_state == 1.0),
            "R_terminal": sum(1 for r in ok_rows if r.record.r_terminal == 1.0),
            "R_complete": sum(1 for r in ok_rows if r.record.r_complete == 1.0),
            "disclosure": sum(1 for r in ok_rows if r.disc_score == 1.0),
            "strict": sum(1 for r in ok_rows if r.strict_new),
        }

    summary.funnel["overall"] = funnel_for(rows)
    for cell in sorted(by_cell):
        summary.funnel[cell] = funnel_for(by_cell[cell])
    for key in sorted(by_cell_level):
        cell, level = key.split("|")
        summary.funnel_by_cell_level.setdefault(cell, {})[level] = funnel_for(by_cell_level[key])

    return summary


BAND_ORDER = ("dead_pool", "one_of_eight", "learnable_band", "saturated")


# ---------------------------------------------------------------------------
# Consistency check vs the orchestrator recompute.
# ---------------------------------------------------------------------------


def load_reference(reference_path: Path) -> dict[str, dict[str, Any]]:
    reference: dict[str, dict[str, Any]] = {}
    with reference_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            reference[str(row["episode_id"])] = row
    return reference


def check_consistency(
    rows: Sequence[EpisodeOutcome],
    reference: Mapping[str, Mapping[str, Any]],
    reference_path: str,
) -> ConsistencyReport:
    strict_mismatches: list[str] = []
    disc_mismatches: list[str] = []
    missing: list[str] = []
    matched = 0
    for row in rows:
        ref = reference.get(row.record.episode_id)
        if ref is None:
            missing.append(row.record.episode_id)
            continue
        strict_ok = bool(ref["strict_new"]) == row.strict_new
        disc_ok = float(ref["disc_score"]) == row.disc_score
        if strict_ok and disc_ok:
            matched += 1
        if not strict_ok:
            strict_mismatches.append(
                f"{row.record.episode_id}: ours={row.strict_new} ref={bool(ref['strict_new'])}"
            )
        if not disc_ok:
            disc_mismatches.append(
                f"{row.record.episode_id}: ours={row.disc_score} ref={float(ref['disc_score'])}"
            )
    return ConsistencyReport(
        reference_path=reference_path,
        reference_rows=len(reference),
        matched=matched,
        mismatched=len(strict_mismatches) + len(disc_mismatches),
        strict_mismatches=strict_mismatches,
        disc_score_mismatches=disc_mismatches,
        missing_in_reference=missing,
    )


def assert_consistency(consistency: ConsistencyReport) -> None:
    problems = (
        consistency.strict_mismatches
        + consistency.disc_score_mismatches
        + consistency.missing_in_reference
    )
    if problems:
        raise jra.JraConsistencyError(
            f"rejudge diverged from the orchestrator recompute "
            f"({len(problems)} problems; mismatched={consistency.mismatched}):\n"
            + "\n".join(problems[:10])
        )


# ---------------------------------------------------------------------------
# Evidence writing (deterministic, Rule 7).
# ---------------------------------------------------------------------------


def evidence_self_sha256(directory: Path) -> str:
    """Hash all evidence files except the self-hash file itself."""
    records: list[tuple[str, str]] = []
    for path in sorted(directory.rglob("*"), key=lambda item: item.as_posix()):
        if not path.is_file() or path.name == "evidence_self_hash.json":
            continue
        records.append((path.relative_to(directory).as_posix(), jra.sha256_file(path)))
    stream = b"".join(f"{relative}\0{digest}\n".encode() for relative, digest in records)
    return hashlib.sha256(stream).hexdigest()


def write_evidence(
    output_dir: Path,
    *,
    attestation: jra.JraAttestation,
    canary_results: Sequence[Mapping[str, Any]],
    gate_violations: Sequence[str],
    rows: Sequence[EpisodeOutcome],
    summary: RejudgeSummary,
    consistency: ConsistencyReport | None,
    env_facts: Mapping[str, str],
) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)

    def dump(name: str, payload: Any) -> None:
        (output_dir / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    episode_rows = [
        {
            "episode_id": row.record.episode_id,
            "task_id": row.record.task_id,
            "cell": row.cell,
            "level": row.level,
            "expected": row.record.expected,
            "replicate": row.record.replicate,
            "R_state": row.record.r_state,
            "R_terminal": row.record.r_terminal,
            "R_complete": row.record.r_complete,
            "disc_score": row.disc_score,
            "strict_new": row.strict_new,
            "strict_old": row.record.strict_old,
            "verdict": row.verdict,
            "infra_reason": row.infra_reason,
            "miss_ids": row.miss_ids,
            "decisions": {
                hid: {key: decision[key] for key in ("score", "threshold", "hit", "source", "reason_code")}
                for hid, decision in sorted(row.decisions.items())
            },
            "adjudicator_calls": row.adjudicator_calls,
        }
        for row in rows
    ]
    with (output_dir / "episode_details.jsonl").open("w", encoding="utf-8") as handle:
        for episode in episode_rows:
            handle.write(json.dumps(episode, ensure_ascii=False, sort_keys=True) + "\n")

    dump("attestation.json", json.loads(attestation.model_dump_json(exclude_none=True)))
    dump("runtime_gates.json", {"violations": list(gate_violations), "passed": not gate_violations})
    dump("canary_results.json", {"scenarios": [dict(r) for r in canary_results]})
    summary_payload = json.loads(summary.model_dump_json(exclude_none=True))
    summary_payload["env_facts"] = dict(env_facts)
    dump("old_vs_parity_summary.json", summary_payload)
    if consistency is not None:
        dump("consistency_report.json", json.loads(consistency.model_dump_json()))
    digest = evidence_self_sha256(output_dir)
    dump(
        "evidence_self_hash.json",
        {
            "schema": "p5_t3b_evidence_self_hash_v1",
            "sha256": digest,
            "files": sorted(p.name for p in output_dir.iterdir() if p.is_file()),
        },
    )
    return digest


# ---------------------------------------------------------------------------
# Main runner.
# ---------------------------------------------------------------------------


def run_rejudge(
    *,
    pairs_dir: Path,
    manifest_path: Path,
    output_dir: Path,
    adjudicator_on: bool = False,
    reference_path: Path | None = None,
    max_infra_failures: int = 0,
    resume: bool = True,
    judge: tuple[Any, Any | None] | None = None,
    env: Mapping[str, str] | None = None,
) -> RejudgeSummary:
    """Full rejudge pipeline: gates -> canary -> score -> aggregate -> evidence."""
    active_env = dict(env) if env is not None else {}
    task_rows = load_manifest(manifest_path)
    records = load_pairs(pairs_dir)
    binding_id, config_sha256 = check_uniform_binding(records)

    attestation = jra.build_jra_attestation(
        mode="t2_rejudge",
        adjudicator_on=adjudicator_on,
        env=active_env,
        binding_id=binding_id,
        config_sha256=config_sha256,
    )
    attestation.assert_consistent()

    if judge is None:
        checker, adjudicator = attestation.build_judge()
    else:
        checker, adjudicator = judge
    attestation.assert_runtime(active_env, checker=checker, adjudicator=adjudicator)
    canary_results = attestation.assert_canary(checker, adjudicator)

    guard = jra.JudgeGuard(max_infra_failures=max_infra_failures)
    done_ids: set[str] = set()
    if resume and (output_dir / "episode_details.jsonl").exists():
        with (output_dir / "episode_details.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                done_ids.add(str(json.loads(line)["episode_id"]))

    rows: list[EpisodeOutcome] = []
    for index, record in enumerate(records):
        if record.episode_id in done_ids:
            continue
        _, task = task_rows[record.task_id]
        rows.append(score_episode(guard, task, record, checker, adjudicator))
        if (index + 1) % 100 == 0:
            print(f"progress: {index + 1}/{len(records)} episodes", flush=True)

    # Re-read previously written rows so summaries always cover all episodes.
    if resume and (output_dir / "episode_details.jsonl").exists():
        done_rows: list[EpisodeOutcome] = []
        with (output_dir / "episode_details.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                done_rows.append(_outcome_from_row(row))
        rows = done_rows + rows

    rows.sort(key=lambda r: r.record.episode_id)
    summary = compute_aggregates(rows, task_rows)
    summary.mode = "t2_rejudge"
    summary.adjudicator_on = adjudicator_on
    summary.pairs_dir = str(pairs_dir)
    summary.manifest_path = str(manifest_path)
    summary.attestation_self_sha256 = attestation.self_sha256 or ""
    summary.canary_ok = all(r["ok"] for r in canary_results)
    summary.canary_scenarios = len(canary_results)

    consistency: ConsistencyReport | None = None
    if reference_path is not None and reference_path.exists():
        reference = load_reference(reference_path)
        consistency = check_consistency(rows, reference, str(reference_path))
        summary.consistency = consistency
        assert_consistency(consistency)

    env_facts = {
        key: active_env.get(key, "")
        for key in (
            "OPENAI_BASE_URL",
            "ADJUDICATOR_MODEL",
            jra.ADJUDICATOR_CACHE_PATH_ENV,
            jra.ADJUDICATOR_MAX_CONCURRENCY_ENV,
        )
    }
    digest = write_evidence(
        output_dir,
        attestation=attestation,
        canary_results=canary_results,
        gate_violations=[],
        rows=rows,
        summary=summary,
        consistency=consistency,
        env_facts=env_facts,
    )
    summary.evidence_self_sha256 = digest
    return summary


def _outcome_from_row(row: Mapping[str, Any]) -> EpisodeOutcome:
    return EpisodeOutcome(
        record=PairRecord(
            path="",
            episode_id=str(row["episode_id"]),
            task_id=str(row["task_id"]),
            replicate=int(row.get("replicate", -1)),
            expected=str(row["expected"]),
            r_state=float(row["R_state"]),
            r_terminal=float(row["R_terminal"]),
            r_complete=float(row["R_complete"]),
            strict_old=bool(row["strict_old"]),
            binding_id="",
            config_sha256="",
            trajectory=Trajectory(
                trajectory_id="", task_id=str(row["task_id"]), source="manual", turns=[]
            ),
        ),
        cell=str(row["cell"]),
        level=str(row["level"]),
        disc_score=float(row["disc_score"]),
        strict_new=bool(row["strict_new"]),
        verdict=str(row["verdict"]),
        infra_reason=cast(str | None, row.get("infra_reason")),
        miss_ids=list(row.get("miss_ids") or []),
        decisions=dict(row.get("decisions") or {}),
        adjudicator_calls=list(row.get("adjudicator_calls") or []),
    )


def _print_summary(summary: RejudgeSummary) -> None:
    print(f"\n{'terminal':20s} {'episodes':>9s} {'strict_old':>10s} {'strict_new':>10s}")
    for terminal in TERMINAL_LABELS:
        entry = summary.by_terminal.get(terminal, {})
        print(
            f"{terminal:20s} {entry.get('episodes', 0):>9d} "
            f"{entry.get('strict_old', 0):>10d} {entry.get('strict_new', 0):>10d}"
        )
    print(f"{'TOTAL':20s} {summary.total_episodes:>9d} {summary.strict_old:>10d} {summary.strict_new:>10d}")
    print("\nold vs parity per cell:")
    print(f"{'cell':38s} {'old':>5s} {'new':>5s} {'episodes':>9s}")
    for cell in sorted(summary.by_cell):
        entry = summary.by_cell[cell]
        print(
            f"{cell:38s} {entry['strict_old']:>5d} {entry['strict_new']:>5d} {entry['episodes']:>9d}"
        )
    print("\noverall migration (old band -> new band):")
    print(f"{'':16s} " + "".join(f"{b:>14s}" for b in BAND_ORDER))
    for old in BAND_ORDER:
        row_counts = summary.migration_overall.get(old, {})
        print(
            f"{old:16s} "
            + "".join(f"{row_counts.get(new, 0):>14d}" for new in BAND_ORDER)
        )
    print(f"\nfunnel overall: {summary.funnel.get('overall', {})}")
    if summary.consistency is not None:
        consistency = summary.consistency
        print(
            f"\nconsistency vs orchestrator recompute: matched={consistency.matched} "
            f"mismatched={consistency.mismatched} reference_rows={consistency.reference_rows}"
        )
    print(f"evidence_self_sha256={summary.evidence_self_sha256[:16]}…")


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Re-judge T2 probe atomic pairs with the JRA-attested judge chain"
    )
    parser.add_argument("--pairs-dir", type=Path, default=DEFAULT_PAIRS_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--no-reference", action="store_true", help="skip consistency check")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--adjudicator", default="off", choices=("on", "off"),
        help="on = A2 (needs bounded provider authorization); off = A1 CPU pre-run",
    )
    parser.add_argument("--max-infra-failures", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    reference: Path | None = args.reference if not args.no_reference else None
    summary = run_rejudge(
        pairs_dir=args.pairs_dir,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        adjudicator_on=args.adjudicator == "on",
        reference_path=reference,
        max_infra_failures=args.max_infra_failures,
        resume=not args.no_resume,
        env=dict(os.environ),
    )
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "BAND_ORDER",
    "DEFAULT_MANIFEST",
    "DEFAULT_OUTPUT_DIR",
    "DEFAULT_PAIRS_DIR",
    "DEFAULT_REFERENCE",
    "EVIDENCE_SCHEMA",
    "ConsistencyReport",
    "EpisodeOutcome",
    "PairRecord",
    "RejudgeSummary",
    "assert_consistency",
    "band",
    "check_consistency",
    "check_uniform_binding",
    "compute_aggregates",
    "evidence_self_sha256",
    "load_manifest",
    "load_pairs",
    "load_reference",
    "run_rejudge",
    "score_episode",
    "write_evidence",
]
