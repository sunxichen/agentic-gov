"""S4-R2 SR3 Dev orchestration: feasibility, packet freeze, validators.

Fail-closed against the owner-approved SR2 contract. Does not run CUDA, does
not generate final holdout, and does not mutate immutable S4/S4-R1 evidence.

Pre-generation concentration is never a synthetic proxy PASS. Status is
PLAN_ONLY_UNPROVEN until a recipe-grounded offline structural proof passes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agentic_gov.hard_train_v2 import (
    HARD_V2_DEFAULT_SEED,
    HARD_V2_DEFAULT_TARGET_COUNT,
    HARD_V2_FAMILY_PREFIX,
    HARD_V2_MIN_PER_CELL,
    HARD_V2_SOURCE_ARTIFACT,
    HARD_V2_TASK_ID_PREFIX,
    allocate_cell_quotas,
    assert_hard_train_v2_invariants,
    build_generation_plan,
    extract_concept_template_prefix,
    generate_structural_pool,
    load_exclusion_families,
    prefix_counts_from_tasks,
    sha256_file,
)
from agentic_gov.sr3_probe_gate import PROBE_K, S1_RECHECK_K
from phase6.s4r2_final_eval_contract import (
    CONCENTRATION_HARD_GATES,
    SOURCE_RANGES,
    TARGET_CELLS,
    TASK_TYPE_SHARES,
    TERMINAL_ACTION_SHARES,
    valid_source_mix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "phase6" / "data" / "hard_train_v2"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6" / "artifacts" / "s4r2_sr3_dev_evidence"
DEFAULT_PACKET_DIR = REPO_ROOT / "phase6" / "cuda-packets" / "S4-R2-SR3-PROBE"

PROBE_CHECKPOINT = "pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720"
PASS_CRITERION = "strict_success"
PROBE_DATE_PLACEHOLDER = "TBD_ON_CUDA_POWER_ON"
PACKET_STATUS_DRAFT = "DRAFT_NOT_CUDA_READY"
PACKET_STATUS_READY = "CUDA_PACKET_FROZEN_AWAITING_POWER_ON"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def planned_source_mix_feasibility(
    *,
    hard_train_v2_share: float = 0.50,
    historical_t2_share: float = 0.25,
    historical_t7_hard_v1_share: float = 0.15,
    curriculum_share: float = 0.10,
    curriculum_claimed: bool = True,
) -> dict[str, Any]:
    """Fail-closed SR2 source-mix feasibility for a prospective selected mix."""

    mix = {
        "historical_t2": historical_t2_share,
        "historical_t7_hard_v1": historical_t7_hard_v1_share,
        "hard_train_v2": hard_train_v2_share,
        "curriculum": curriculum_share if curriculum_claimed else 0.0,
    }
    ok = valid_source_mix(mix, curriculum_claimed=curriculum_claimed)
    return {
        "ok": ok,
        "mix": mix,
        "curriculum_claimed": curriculum_claimed,
        "source_ranges": SOURCE_RANGES,
        "assertion": (
            "One selected mix must sum to 1.0; no silent normalization. "
            "Curriculum in range only when claimed, else exactly 0."
        ),
    }


def concentration_feasibility(
    concept_prefix_counts: Mapping[str, int],
    *,
    family_repeat_exposure_max: int = 1,
) -> dict[str, Any]:
    """Check SR2 concentration hard gates on an explicit count map."""

    total = sum(concept_prefix_counts.values())
    if total <= 0:
        return {
            "ok": False,
            "reason": "empty denominator",
            "denominator": 0,
            "single_concept_prefix_share": None,
            "top7_concept_prefix_share": None,
        }
    ranked = sorted(concept_prefix_counts.values(), reverse=True)
    top1 = ranked[0] / total
    top7 = sum(ranked[:7]) / total
    gates: dict[str, Any] = dict(CONCENTRATION_HARD_GATES)
    max_family = int(gates["max_family_repeat_exposure"])
    single_cfg = gates["max_single_concept_prefix_share"]
    top7_cfg = gates["max_top7_concept_prefix_share"]
    assert isinstance(single_cfg, dict) and isinstance(top7_cfg, dict)
    single_gate = float(single_cfg["max"])
    top7_gate = float(top7_cfg["max"])
    ok = family_repeat_exposure_max <= max_family and top1 <= single_gate and top7 <= top7_gate
    return {
        "ok": ok,
        "denominator": total,
        "max_family_repeat_exposure": family_repeat_exposure_max,
        "max_family_repeat_exposure_gate": max_family,
        "single_concept_prefix_share": top1,
        "single_concept_prefix_gate": single_gate,
        "top7_concept_prefix_share": top7,
        "top7_concept_prefix_gate": top7_gate,
        "distinct_concept_template_prefixes": len(concept_prefix_counts),
        "top_prefixes": sorted(concept_prefix_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:12],
    }


def target_cell_feasibility(
    cell_counts: Mapping[str, int],
    *,
    min_per_cell: int = HARD_V2_MIN_PER_CELL,
) -> dict[str, Any]:
    """Ensure every approved target cell has a non-empty hard-train-v2 pool."""

    expected = {f"{c['task_type']}|{c['action']}" for c in TARGET_CELLS}
    present = {k for k, v in cell_counts.items() if int(v) > 0}
    missing = sorted(expected - present)
    short = sorted(k for k in expected if int(cell_counts.get(k, 0)) < min_per_cell)
    total = sum(int(v) for v in cell_counts.values())
    task_type_counts: Counter[str] = Counter()
    terminal_counts: Counter[str] = Counter()
    for key, n in cell_counts.items():
        tt, act = key.split("|", 1)
        task_type_counts[tt] += int(n)
        terminal_counts[act] += int(n)
    type_shares = {k: v / total for k, v in task_type_counts.items()} if total else {}
    term_shares = {k: v / total for k, v in terminal_counts.items()} if total else {}
    return {
        "ok": not missing and not short and len(present) == 12,
        "missing_cells": missing,
        "below_min_cells": short,
        "min_per_cell": min_per_cell,
        "cell_counts": dict(sorted((k, int(v)) for k, v in cell_counts.items())),
        "task_type_shares_observed": type_shares,
        "terminal_action_shares_observed": term_shares,
        "task_type_share_ranges": TASK_TYPE_SHARES,
        "terminal_action_share_ranges": TERMINAL_ACTION_SHARES,
        "note": (
            "Generation-pool shares are not the final selected shares. "
            "Final shares are enforced by sampler-v3 after probe routing."
        ),
    }


def _serialize_exclusion_meta(exclusion: Mapping[str, Any]) -> dict[str, Any]:
    """JSON-safe exclusion metadata (never embed the raw reserved set).

    Path fields are expected to already be repo-relative from
    ``load_exclusion_families``; absolute leftovers are rewritten.
    """

    def _rel(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        if value.startswith("/"):
            from agentic_gov.hard_train_v2 import _repo_relative

            return _repo_relative(Path(value), REPO_ROOT)
        return value.replace("\\", "/")

    return {
        "hard_v1_families": exclusion["hard_v1_families"],
        "hard_val_families": exclusion["hard_val_families"],
        "stream1_val_eval_families": exclusion["stream1_val_eval_families"],
        "total_reserved": exclusion["total_reserved"],
        "component_sum": exclusion.get("component_sum"),
        "pairwise_disjoint": exclusion.get("pairwise_disjoint"),
        "stream1_root": _rel(exclusion.get("stream1_root")),
        "hard_v1_manifest": _rel(exclusion.get("hard_v1_manifest")),
        "hard_val_manifest": _rel(exclusion.get("hard_val_manifest")),
        "final_holdout_generated": False,
        "final_holdout_families_loaded": 0,
        "require_complete": exclusion.get("require_complete", True),
    }


def run_offline_structural_proof(
    *,
    target_count: int = HARD_V2_DEFAULT_TARGET_COUNT,
    seed: int = HARD_V2_DEFAULT_SEED,
    min_per_cell: int = HARD_V2_MIN_PER_CELL,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Recipe-grounded offline structural proof against the go-generate exclusion set.

    Loads the same fail-closed exclusion families as paid generation (hard_v1 +
    hard_val + stream1 val/eval_holdout). Serializes family_disjoint with the
    derived reserved_family_count (not 0). No paid provider calls.
    """

    root = repo_root if repo_root is not None else REPO_ROOT
    exclusion = load_exclusion_families(repo_root=root, require_complete=True)
    reserved = exclusion["reserved"]
    expected_total = int(exclusion["total_reserved"])
    # Derived identity check: component union size must match total_reserved.
    if exclusion.get("pairwise_disjoint") and exclusion.get("component_sum") != expected_total:
        raise AssertionError(
            "exclusion component_sum != total_reserved despite pairwise_disjoint: "
            f"{exclusion.get('component_sum')} != {expected_total}"
        )

    previous = os.environ.get("AGENTIC_GOV_OPENING_MODE")
    os.environ["AGENTIC_GOV_OPENING_MODE"] = "offline_test"
    try:
        result = generate_structural_pool(
            target_count=target_count,
            seed=seed,
            min_per_cell=min_per_cell,
            reserved_families=reserved,
            exclusion_meta=exclusion,
        )
        # family_disjoint must report the full reserved count, not 0.
        fd = result.family_disjoint
        if int(fd.get("reserved_family_count") or 0) != expected_total:
            raise AssertionError(
                "family_disjoint.reserved_family_count mismatch: "
                f"got {fd.get('reserved_family_count')} expected {expected_total}"
            )
        if int(fd.get("overlap_count") or 0) != 0 or not fd.get("ok"):
            raise AssertionError(f"family_disjoint failed: {fd}")

        invariants = assert_hard_train_v2_invariants(
            result.accepted,
            reserved_families=reserved,
            expected_count=target_count,
        )
        prefixes = prefix_counts_from_tasks(result.accepted)
        for prefix in prefixes:
            for term in ("Finish", "Escalate", "FinishWithRefusal"):
                if term in prefix:
                    raise AssertionError(f"prefix embeds terminal action: {prefix}")
        conc = concentration_feasibility(prefixes, family_repeat_exposure_max=1)
        cells = target_cell_feasibility(result.cell_counts, min_per_cell=min_per_cell)
        source = planned_source_mix_feasibility()
        budget = (
            result.provider_budget.to_jsonable()
            if result.provider_budget is not None
            else {"flash_calls": 0, "pro_calls": 0, "total_calls": 0}
        )
        if budget.get("flash_calls") or budget.get("pro_calls"):
            raise AssertionError(f"offline proof must not record paid calls: {budget}")
        ok = bool(conc["ok"] and cells["ok"] and source["ok"] and invariants.get("ok"))
        return {
            "status": "PASS" if ok else "FAIL",
            "proof_kind": "recipe_grounded_offline_structural_n300_with_full_exclusion",
            "provider_calls": 0,
            "provider_call_budget": budget,
            "opening_mode": "offline_test",
            "target_count": target_count,
            "seed": seed,
            "structural_attempted": result.structural_attempted,
            "structural_accepted": result.structural_accepted,
            "structural_rejected": result.structural_rejected,
            "cell_counts": result.cell_counts,
            "concentration": conc,
            "target_cells": cells,
            "source": source,
            "invariants": invariants,
            "family_disjoint": fd,
            "exclusion": _serialize_exclusion_meta(exclusion),
            "concept_template_prefix_counts": dict(prefixes),
            "final_holdout_generated": False,
        }
    finally:
        if previous is None:
            os.environ.pop("AGENTIC_GOV_OPENING_MODE", None)
        else:
            os.environ["AGENTIC_GOV_OPENING_MODE"] = previous


def build_cuda_probe_packet(
    *,
    candidate_count: int,
    candidate_manifest_rel: str,
    hard_tasks_rel: str,
    generation_manifest_rel: str,
    cell_counts: Mapping[str, int],
    input_hashes: Mapping[str, str],
    implementation_base: str | None,
    n_shards: int = 2,
    status: str = PACKET_STATUS_DRAFT,
) -> dict[str, Any]:
    """Draft or frozen K=8 probe packet (never claims CUDA-ready without review)."""

    total_rollouts = candidate_count * PROBE_K
    shard_size = math.ceil(candidate_count / n_shards) if candidate_count else 0
    return {
        "status": status,
        "ticket": "SR3",
        "execution_unit": "S4-R2-SR3-K8-STRATIFIED-PROBE",
        "cuda_power": "OFF",
        "cuda_ready": False,
        "do_not_run_until": ("Post-generation review + orchestrator CUDA power-on + lease grant"),
        "probe": {
            "checkpoint": PROBE_CHECKPOINT,
            "k": PROBE_K,
            "pass_criterion": PASS_CRITERION,
            "pass_criterion_expr": "strict_success==1",
            "probe_date": PROBE_DATE_PLACEHOLDER,
            "max_turns": 15,
            "agent_temperature": 1.0,
            "agent_top_p": 0.95,
            "agent_max_tokens": 1024,
            "simulator_temperature": 0.6,
            "simulator_top_p": 0.9,
            "simulator_max_tokens": 512,
            "max_model_len": 8192,
            "agent_gpu_memory_utilization": 0.45,
            "simulator_gpu_memory_utilization": 0.30,
            "episode_concurrency": 8,
            "batch_max_wait_ms": 8,
            "total_candidates": candidate_count,
            "total_rollouts": total_rollouts,
            "n_shards": n_shards,
            "approx_shard_size": shard_size,
        },
        "s1_recheck": {
            "trigger": "K=8 success_count==1",
            "k": S1_RECHECK_K,
            "rule": ">=1 success stays direct_rl core; 0 routes curriculum",
            "status": "interface_frozen_not_executed",
        },
        "routing": {
            "direct_rl": "success_count 2..6",
            "s1_recheck": "success_count == 1",
            "curriculum": "success_count == 0",
            "canary": "success_count 7..8 (never gradient)",
            "cell_rule": "never fill approved cells with easy tasks",
        },
        "paths": {
            "candidate_manifest": candidate_manifest_rel,
            "hard_tasks": hard_tasks_rel,
            "generation_manifest": generation_manifest_rel,
            "merge_route_script": "phase6/artifacts/s4r2_sr3_dev_evidence/scripts/merge_and_route_sr3.py",
            "task_packet": "phase6/cuda-packets/S4-R2-SR3-PROBE/task_packet.md",
        },
        "models": {
            "agent": "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720",
            "agent_tokenizer": "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720",
            "simulator_base": "/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B",
            "simulator_lora": "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070",
            "simulator_tokenizer": "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070",
        },
        "cell_counts": dict(sorted(cell_counts.items())),
        # Empty until post-generation review populates real artifact hashes.
        "input_hashes": dict(sorted(input_hashes.items())),
        "implementation_base": implementation_base,
        "implementation_base_status": (
            "uncommitted_until_post_generation_review" if not implementation_base else "set"
        ),
        "final_holdout_generated": False,
        "shard_commands_template": [
            {
                "shard": i,
                "env": {"CUDA_VISIBLE_DEVICES": str(i)},
                "command": (
                    "python phase6/free_rollout_eval.py "
                    f"--stream1-dir $RUN_DIR/stream1_staging "
                    f"--manifest $RUN_DIR/shard{i}_manifest.jsonl "
                    f"--out-dir $RUN_DIR/shard{i} "
                    f"--agent-model <AGENT> --agent-tokenizer <AGENT> "
                    f"--simulator-model <SIM_BASE> "
                    f"--simulator-lora-path <SIM_LORA> "
                    f"--simulator-tokenizer <SIM_LORA> "
                    f"--rollouts-per-task {PROBE_K} --max-turns 15 "
                    f"--probe-checkpoint {PROBE_CHECKPOINT} "
                    f"--pass-criterion {PASS_CRITERION} "
                    f"--probe-date <PROBE_DATE> --resume"
                ),
            }
            for i in range(n_shards)
        ],
        "merge_route": {
            "script": "phase6/artifacts/s4r2_sr3_dev_evidence/scripts/merge_and_route_sr3.py",
            "outputs": [
                "direct_rl_manifest.jsonl",
                "s1_recheck_queue.jsonl",
                "curriculum_manifest.jsonl",
                "canary_manifest.jsonl",
                "rejected_manifest.jsonl",
                "classification_summary.json",
                "classification_count_table.json",
            ],
        },
    }


_MERGE_ROUTE_SCRIPT = '''#!/usr/bin/env python3
"""Merge SR3 K=8 shard sidecars and route under A5 learnability semantics.

Intended to run on CUDA after both probe shards succeed. Fail-closed.
Repo root is phase6/artifacts/s4r2_sr3_dev_evidence/scripts → parents[4].
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# scripts/ -> s4r2_sr3_dev_evidence/ -> artifacts/ -> phase6/ -> REPO
REPO = Path(__file__).resolve().parents[4]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--probe-checkpoint",
        default="pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720",
    )
    parser.add_argument("--k", type=int, default=8)
    args = parser.parse_args()

    from agentic_gov.sr3_probe_gate import (
        SR3CandidateRow,
        classify_sr3_candidates,
        validate_sr3_candidate_manifest,
        write_sr3_classification_outputs,
    )
    from agentic_gov.t7_probe_gate import _read_jsonl

    rows = _read_jsonl(args.candidate_manifest)
    if not rows:
        raise SystemExit("empty candidate manifest")
    fields = set(SR3CandidateRow.__dataclass_fields__)
    candidates = []
    for r in rows:
        payload = {k: r.get(k) for k in fields}
        candidates.append(SR3CandidateRow(**payload))

    summary = validate_sr3_candidate_manifest(candidates, require_all_12_cells=True)
    sidecars: list[dict] = []
    for path in args.sidecar:
        sidecars.extend(_read_jsonl(path))
    result = classify_sr3_candidates(
        candidates,
        sidecars,
        expected_probe_checkpoint=args.probe_checkpoint,
        expected_k=args.k,
        strict=True,
    )
    paths = write_sr3_classification_outputs(result, args.output_dir)
    print(
        json.dumps(
            {
                "ok": result.ok,
                "repo_root": str(REPO),
                "total_admitted": result.total_admitted,
                "direct_rl": len(result.direct_rl),
                "s1_recheck": len(result.s1_recheck),
                "curriculum": len(result.curriculum),
                "canary": len(result.canary),
                "rejected": len(result.rejected),
                "candidate_validation": summary,
                "outputs": {k: str(v) for k, v in paths.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if result.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
'''


def freeze_dev_evidence(
    *,
    data_dir: Path,
    evidence_dir: Path,
    packet_dir: Path,
    implementation_base: str | None = None,
    plan: Mapping[str, Any] | None = None,
    generated: bool = False,
    run_offline_proof: bool = True,
) -> dict[str, Any]:
    """Write SR3 Dev evidence. Concentration is never a synthetic proxy PASS."""

    evidence_dir.mkdir(parents=True, exist_ok=True)
    packet_dir.mkdir(parents=True, exist_ok=True)
    scripts_dir = evidence_dir / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    gen_plan = plan or build_generation_plan().to_jsonable()
    quotas = allocate_cell_quotas(int(gen_plan["target_count"]))
    cell_counts = {f"{tt}|{act}": n for (tt, act), n in sorted(quotas.items())}
    source_feas = planned_source_mix_feasibility()
    cell_feas = target_cell_feasibility(cell_counts)

    offline_proof: dict[str, Any] | None = None
    conc_feas: dict[str, Any]
    if run_offline_proof and not generated:
        offline_proof = run_offline_structural_proof(
            target_count=int(gen_plan["target_count"]),
            seed=int(gen_plan["seed"]),
            min_per_cell=int(gen_plan["min_per_cell"]),
        )
        conc_feas = offline_proof["concentration"]
        cell_counts = offline_proof["cell_counts"]
        cell_feas = offline_proof["target_cells"]
        if offline_proof["status"] == "PASS":
            feas_status = "PASS_OFFLINE_STRUCTURAL_PROOF"
        else:
            feas_status = "FAIL"
    elif generated:
        tasks = _read_jsonl(data_dir / "hard_tasks_v2.jsonl")
        if not tasks:
            conc_feas = {
                "ok": False,
                "reason": "generated=true but hard_tasks_v2.jsonl missing/empty",
            }
            feas_status = "FAIL"
        else:
            prefixes = Counter(extract_concept_template_prefix(t) for t in tasks)
            conc_feas = concentration_feasibility(prefixes, family_repeat_exposure_max=1)
            cell_table = data_dir / "cell_count_table.json"
            if cell_table.is_file():
                raw = json.loads(cell_table.read_text(encoding="utf-8"))
                cell_counts = {k: int(v) for k, v in raw.get("cell_counts", {}).items()}
                cell_feas = target_cell_feasibility(cell_counts)
            feas_status = (
                "PASS" if (source_feas["ok"] and cell_feas["ok"] and conc_feas["ok"]) else "FAIL"
            )
    else:
        # Explicit non-claim: no synthetic proxy.
        conc_feas = {
            "ok": False,
            "reason": "PLAN_ONLY_UNPROVEN: no recipe-grounded offline proof run",
            "single_concept_prefix_share": None,
            "top7_concept_prefix_share": None,
        }
        feas_status = "PLAN_ONLY_UNPROVEN"

    # Packet remains draft until post-generation review; input_hashes stay empty
    # pre-generation. implementation_base left null/uncommitted by default.
    input_hashes: dict[str, str] = {}
    packet_status = PACKET_STATUS_DRAFT
    if generated and feas_status == "PASS":
        # Still not CUDA-ready until orchestrator post-generation review.
        packet_status = PACKET_STATUS_DRAFT
        for name, rel in (
            ("hard_tasks", data_dir / "hard_tasks_v2.jsonl"),
            ("generation_manifest", data_dir / "generation_manifest.jsonl"),
            ("candidate_manifest", data_dir / "sr3_candidate_manifest.jsonl"),
        ):
            if rel.is_file():
                input_hashes[name] = sha256_file(rel)

    packet = build_cuda_probe_packet(
        candidate_count=int(gen_plan["target_count"]),
        candidate_manifest_rel="phase6/data/hard_train_v2/sr3_candidate_manifest.jsonl",
        hard_tasks_rel="phase6/data/hard_train_v2/hard_tasks_v2.jsonl",
        generation_manifest_rel="phase6/data/hard_train_v2/generation_manifest.jsonl",
        cell_counts=cell_counts,
        input_hashes=input_hashes,
        implementation_base=implementation_base,
        status=packet_status,
    )

    if generated:
        feas_note = (
            "No synthetic concentration proxy is used. "
            "generated=true: hard-train-v2 production pool is present and "
            "post-generation review has accepted the pool for commit packaging. "
            "CUDA packet remains DRAFT_NOT_CUDA_READY until freeze/commit B; "
            "no GO_GENERATE remains for this pool."
        )
    elif feas_status == "PASS_OFFLINE_STRUCTURAL_PROOF":
        feas_note = (
            "No synthetic concentration proxy is used. "
            "PASS_OFFLINE_STRUCTURAL_PROOF means recipe-grounded offline n=300 "
            "structures satisfy SR2 gates; paid openings still require "
            "ORCHESTRATOR_GO_GENERATE before production materialization."
        )
    else:
        feas_note = (
            "No synthetic concentration proxy is used. "
            "PLAN_ONLY_UNPROVEN / FAIL until recipe-grounded offline proof or "
            "accepted generation is present."
        )

    # Attach truthful provider/structural accounting when generated artifacts exist.
    budget_path = data_dir / "provider_call_budget.json"
    structural_path = data_dir / "structural_fill_report.json"
    provider_accounting: dict[str, Any] | None = None
    if budget_path.is_file():
        provider_accounting = json.loads(budget_path.read_text(encoding="utf-8"))
    elif structural_path.is_file():
        provider_accounting = json.loads(structural_path.read_text(encoding="utf-8")).get(
            "provider_call_budget"
        )

    feasibility = {
        "status": feas_status,
        "source": source_feas,
        "target_cells": cell_feas,
        "concentration": conc_feas,
        "offline_structural_proof": offline_proof,
        "generated": generated,
        "final_holdout_generated": False,
        "hard_constraints": ["target cells", "source", "three concentration gates"],
        "provider_call_accounting": provider_accounting,
        "note": feas_note,
        "post_generation_review": ("ACCEPTED" if generated and feas_status == "PASS" else None),
    }

    (evidence_dir / "generation_plan.json").write_text(
        json.dumps(gen_plan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (evidence_dir / "sr3_feasibility_report.json").write_text(
        json.dumps(feasibility, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if offline_proof is not None:
        (evidence_dir / "sr3_offline_structural_proof.json").write_text(
            json.dumps(offline_proof, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    (evidence_dir / "sr3_cuda_probe_packet.json").write_text(
        json.dumps(packet, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    merge_script = scripts_dir / "merge_and_route_sr3.py"
    merge_script.write_text(_MERGE_ROUTE_SCRIPT, encoding="utf-8")
    merge_script.chmod(0o755)

    packet_md = packet_dir / "task_packet.md"
    packet_md.write_text(_packet_markdown(packet, feasibility, gen_plan), encoding="utf-8")

    hashes = {
        "generation_plan.json": sha256_file(evidence_dir / "generation_plan.json"),
        "sr3_feasibility_report.json": sha256_file(evidence_dir / "sr3_feasibility_report.json"),
        "sr3_cuda_probe_packet.json": sha256_file(evidence_dir / "sr3_cuda_probe_packet.json"),
        "task_packet.md": sha256_file(packet_md),
        "merge_and_route_sr3.py": sha256_file(merge_script),
    }
    if offline_proof is not None:
        hashes["sr3_offline_structural_proof.json"] = sha256_file(
            evidence_dir / "sr3_offline_structural_proof.json"
        )
    for name, digest in input_hashes.items():
        hashes[f"data:{name}"] = digest
    (evidence_dir / "sr3_evidence_hashes.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    status_md = evidence_dir / "sr3_dev_status.md"
    conc = feasibility["concentration"]
    status_md.write_text(
        "\n".join(
            [
                "# SR3 Dev Status",
                "",
                f"- feasibility: **{feasibility['status']}**",
                f"- packet: **{packet['status']}** (cuda_ready={packet['cuda_ready']})",
                f"- generated: `{generated}`",
                "- final_holdout_generated: `false`",
                "- CUDA power: **OFF**",
                f"- target_count: {gen_plan['target_count']}",
                f"- structural mode: `{gen_plan.get('generation_mode')}`",
                f"- Flash/Pro upper: {gen_plan.get('estimated_flash_calls')}/"
                f"{gen_plan.get('estimated_pro_retry_calls')} "
                f"(total ≤ {gen_plan.get('estimated_total_model_calls_upper')})",
                f"- single_prefix_share: {conc['single_concept_prefix_share'] if isinstance(conc, dict) else None}",
                f"- top7_prefix_share: {conc['top7_concept_prefix_share'] if isinstance(conc, dict) else None}",
                f"- namespaces: `{HARD_V2_FAMILY_PREFIX}` / `{HARD_V2_TASK_ID_PREFIX}`",
                f"- source artifact: `{HARD_V2_SOURCE_ARTIFACT}`",
                f"- implementation_base: `{implementation_base}` "
                f"({packet['implementation_base_status']})",
                f"- input_hashes_empty: `{not bool(input_hashes)}`",
                "",
                (
                    "Post-generation pool accepted; CUDA power-on only after packet "
                    "freeze/commit promotion."
                    if generated
                    else "CUDA power-on only after paid generation + post-generation review."
                ),
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {
        "feasibility": feasibility,
        "packet": packet,
        "plan": gen_plan,
        "hashes": hashes,
        "evidence_dir": str(evidence_dir),
        "packet_dir": str(packet_dir),
        "offline_proof": offline_proof,
    }


def _packet_markdown(
    packet: Mapping[str, Any],
    feasibility: Mapping[str, Any],
    plan: Mapping[str, Any],
) -> str:
    probe = packet["probe"]
    return "\n".join(
        [
            "# Phase 6 S4-R2 SR3 CUDA Task Packet — Stratified K=8 Probe (DRAFT)",
            "",
            f"> **Status: `{packet['status']}`.** Not CUDA-ready. Do not claim a lease.",
            "",
            "## Scope",
            "",
            "Draft packet for the SR3 hard-train-v2 stratified K=8 probe.",
            "Do not train, run SR4–SR8, generate final holdout, or alter S4/S4-R1.",
            "",
            f"- Ticket: `{packet['ticket']}`",
            f"- Execution unit: `{packet['execution_unit']}`",
            f"- Dev feasibility: `{feasibility['status']}`",
            f"- implementation_base: `{packet.get('implementation_base')}` "
            f"({packet.get('implementation_base_status')})",
            "",
            "## Frozen probe contract (draft)",
            "",
            f"- Checkpoint: `{probe['checkpoint']}`",
            f"- K: **{probe['k']}**",
            f"- Pass criterion: `{probe['pass_criterion']}`",
            f"- Candidates: **{probe['total_candidates']}**",
            f"- Total rollouts: **{probe['total_rollouts']}**",
            f"- Shards: **{probe['n_shards']}**",
            "",
            "## Inputs",
            "",
            f"- Candidate manifest: `{packet['paths']['candidate_manifest']}`",
            f"- Hard tasks: `{packet['paths']['hard_tasks']}`",
            f"- Merge/route: `{packet['paths']['merge_route_script']}`",
            "",
            "### Input hashes",
            "",
            (
                "\n".join(
                    f"- `{k}`: `{v}`" for k, v in sorted(packet.get("input_hashes", {}).items())
                )
                or "- _(empty until post-generation review)_"
            ),
            "",
            "## Generation plan (structural-first)",
            "",
            f"- target_count: {plan.get('target_count')}",
            f"- generation_mode: {plan.get('generation_mode')}",
            f"- structural_attempts (offline): {plan.get('planned_structural_attempts')}",
            f"- Flash calls (paid, accepted structures only): {plan.get('estimated_flash_calls')}",
            f"- Pro retry max: {plan.get('estimated_pro_retry_calls')}",
            f"- Total provider upper: {plan.get('estimated_total_model_calls_upper')}",
            "",
            "## Routing (A5)",
            "",
            f"- direct_rl: `{packet['routing']['direct_rl']}`",
            f"- s1_recheck: `{packet['routing']['s1_recheck']}` (K={packet['s1_recheck']['k']})",
            f"- curriculum: `{packet['routing']['curriculum']}`",
            f"- canary: `{packet['routing']['canary']}`",
            "",
        ]
    )


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SR3 Dev feasibility + draft CUDA packet")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument("--packet-dir", type=Path, default=DEFAULT_PACKET_DIR)
    parser.add_argument("--target-count", type=int, default=HARD_V2_DEFAULT_TARGET_COUNT)
    parser.add_argument("--seed", type=int, default=HARD_V2_DEFAULT_SEED)
    parser.add_argument("--min-per-cell", type=int, default=HARD_V2_MIN_PER_CELL)
    parser.add_argument(
        "--implementation-base",
        default="",
        help="Leave empty (uncommitted) until post-generation review",
    )
    parser.add_argument("--generated", action="store_true")
    parser.add_argument("--skip-offline-proof", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)

    plan = build_generation_plan(
        target_count=args.target_count,
        min_per_cell=args.min_per_cell,
        seed=args.seed,
    ).to_jsonable()
    if args.plan_only:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    impl = args.implementation_base.strip() or None
    result = freeze_dev_evidence(
        data_dir=args.data_dir,
        evidence_dir=args.evidence_dir,
        packet_dir=args.packet_dir,
        implementation_base=impl,
        plan=plan,
        generated=args.generated,
        run_offline_proof=not args.skip_offline_proof,
    )
    print(
        json.dumps(
            {
                "event": "sr3_dev_freeze",
                "feasibility_status": result["feasibility"]["status"],
                "packet_status": result["packet"]["status"],
                "cuda_ready": result["packet"]["cuda_ready"],
                "evidence_dir": result["evidence_dir"],
                "packet_dir": result["packet_dir"],
                "hashes": result["hashes"],
                "generated": args.generated,
                "final_holdout_generated": False,
                "cuda_power": "OFF",
                "concentration": result["feasibility"]["concentration"],
                "structural": {
                    "attempted": (result.get("offline_proof") or {}).get("structural_attempted"),
                    "accepted": (result.get("offline_proof") or {}).get("structural_accepted"),
                    "rejected": (result.get("offline_proof") or {}).get("structural_rejected"),
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    status = result["feasibility"]["status"]
    return 0 if status in {"PASS", "PASS_OFFLINE_STRUCTURAL_PROOF"} else 2


if __name__ == "__main__":
    raise SystemExit(cli())
