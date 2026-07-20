"""Full SR3 Dev validators: plan gate, honest feasibility, merge path, draft packet."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from phase6.s4r2_final_eval_contract import TARGET_CELLS, valid_source_mix
from phase6.s4r3_hard_train_v2 import (
    PACKET_STATUS_DRAFT,
    PROBE_CHECKPOINT,
    build_cuda_probe_packet,
    concentration_feasibility,
    freeze_dev_evidence,
    planned_source_mix_feasibility,
    run_offline_structural_proof,
)

from agentic_gov.hard_train_v2 import (
    HARD_V2_DEFAULT_TARGET_COUNT,
    HARD_V2_TOTAL_PROVIDER_CALL_UPPER,
    build_generation_plan,
)
from agentic_gov.sr3_probe_gate import PROBE_K, S1_RECHECK_K

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_sr2_contract_still_has_12_target_cells() -> None:
    assert len(TARGET_CELLS) == 12


def test_source_mix_feasibility_fail_closed() -> None:
    ok = planned_source_mix_feasibility(
        hard_train_v2_share=0.50,
        historical_t2_share=0.25,
        historical_t7_hard_v1_share=0.15,
        curriculum_share=0.10,
        curriculum_claimed=True,
    )
    assert ok["ok"] is True
    bad = planned_source_mix_feasibility(
        hard_train_v2_share=0.50,
        historical_t2_share=0.30,
        historical_t7_hard_v1_share=0.20,
        curriculum_share=0.0,
        curriculum_claimed=True,
    )
    assert bad["ok"] is False
    assert not valid_source_mix(
        {
            "historical_t2": 0.25,
            "historical_t7_hard_v1": 0.15,
            "hard_train_v2": 0.50,
            "curriculum": 0.05,
        },
        curriculum_claimed=False,
    )


def test_no_synthetic_proxy_without_offline_proof(tmp_path: Path) -> None:
    plan = build_generation_plan(target_count=HARD_V2_DEFAULT_TARGET_COUNT).to_jsonable()
    result = freeze_dev_evidence(
        data_dir=tmp_path / "data",
        evidence_dir=tmp_path / "evidence",
        packet_dir=tmp_path / "packet",
        implementation_base=None,
        plan=plan,
        generated=False,
        run_offline_proof=False,
    )
    assert result["feasibility"]["status"] == "PLAN_ONLY_UNPROVEN"
    assert result["feasibility"]["concentration"]["ok"] is False
    assert "PLAN_ONLY_UNPROVEN" in result["feasibility"]["concentration"]["reason"]
    assert result["packet"]["status"] == PACKET_STATUS_DRAFT
    assert result["packet"]["cuda_ready"] is False
    assert result["packet"]["input_hashes"] == {}
    assert result["packet"]["implementation_base"] is None


def test_offline_structural_proof_passes_concentration() -> None:
    proof = run_offline_structural_proof(target_count=300, seed=20260719, min_per_cell=10)
    assert proof["status"] == "PASS", proof
    assert proof["provider_calls"] == 0
    assert proof["structural_accepted"] == 300
    assert proof["structural_rejected"] >= 0
    assert proof["structural_attempted"] >= 300
    conc = proof["concentration"]
    assert conc["ok"] is True
    assert conc["single_concept_prefix_share"] <= 0.12
    assert conc["top7_concept_prefix_share"] <= 0.40
    assert conc["denominator"] == 300
    # Full go-generate exclusion set (derived, not hardcoded zero).
    excl = proof["exclusion"]
    assert excl["hard_v1_families"] == 400
    assert excl["hard_val_families"] == 180
    assert excl["stream1_val_eval_families"] == 312
    assert excl["total_reserved"] == 892
    assert proof["family_disjoint"]["reserved_family_count"] == 892
    assert proof["family_disjoint"]["overlap_count"] == 0
    for prefix in proof["concept_template_prefix_counts"]:
        for term in ("Finish", "Escalate", "FinishWithRefusal"):
            assert term not in prefix


def test_freeze_with_offline_proof_is_pass_offline(tmp_path: Path) -> None:
    plan = build_generation_plan(target_count=300, seed=20260719).to_jsonable()
    result = freeze_dev_evidence(
        data_dir=tmp_path / "data",
        evidence_dir=tmp_path / "evidence",
        packet_dir=tmp_path / "packet",
        implementation_base=None,
        plan=plan,
        generated=False,
        run_offline_proof=True,
    )
    assert result["feasibility"]["status"] == "PASS_OFFLINE_STRUCTURAL_PROOF"
    assert (
        "GO_GENERATE" in result["feasibility"]["note"]
        or "paid openings" in result["feasibility"]["note"]
    )
    assert result["packet"]["status"] == PACKET_STATUS_DRAFT
    assert result["packet"]["cuda_ready"] is False
    assert result["packet"]["input_hashes"] == {}
    assert (tmp_path / "evidence" / "sr3_offline_structural_proof.json").is_file()
    assert (tmp_path / "evidence" / "scripts" / "merge_and_route_sr3.py").is_file()
    proof = json.loads(
        (tmp_path / "evidence" / "sr3_offline_structural_proof.json").read_text(encoding="utf-8")
    )
    for key in ("hard_v1_manifest", "hard_val_manifest", "stream1_root"):
        assert not str(proof["exclusion"][key]).startswith("/")


def test_cuda_packet_draft_not_ready() -> None:
    packet = build_cuda_probe_packet(
        candidate_count=300,
        candidate_manifest_rel="phase6/data/hard_train_v2/sr3_candidate_manifest.jsonl",
        hard_tasks_rel="phase6/data/hard_train_v2/hard_tasks_v2.jsonl",
        generation_manifest_rel="phase6/data/hard_train_v2/generation_manifest.jsonl",
        cell_counts={f"{c['task_type']}|{c['action']}": 25 for c in TARGET_CELLS},
        input_hashes={},
        implementation_base=None,
    )
    assert packet["status"] == PACKET_STATUS_DRAFT
    assert packet["cuda_ready"] is False
    assert packet["probe"]["k"] == PROBE_K == 8
    assert packet["probe"]["checkpoint"] == PROBE_CHECKPOINT
    assert packet["input_hashes"] == {}
    assert packet["implementation_base"] is None
    assert packet["s1_recheck"]["k"] == S1_RECHECK_K == 16


def test_provider_budget_hard_cap() -> None:
    plan = build_generation_plan(target_count=300)
    assert plan.estimated_total_model_calls_upper <= HARD_V2_TOTAL_PROVIDER_CALL_UPPER
    assert plan.estimated_flash_calls == 300
    assert plan.estimated_pro_retry_calls == 30
    assert plan.estimated_total_model_calls_upper == 330
    assert plan.estimated_flash_calls <= 360
    assert plan.estimated_pro_retry_calls <= 50


def test_merge_and_route_script_repo_root_and_import(tmp_path: Path) -> None:
    """merge_and_route_sr3.py parents[4] must be repo root; imports must work.

    Uses a temp evidence tree only — never overwrites the real offline proof
    under phase6/artifacts/s4r2_sr3_dev_evidence/.
    """

    evidence = tmp_path / "artifacts" / "s4r2_sr3_dev_evidence"
    packet = tmp_path / "cuda-packets" / "S4-R2-SR3-PROBE"
    freeze_dev_evidence(
        data_dir=tmp_path / "data",
        evidence_dir=evidence,
        packet_dir=packet,
        implementation_base=None,
        run_offline_proof=False,
    )
    script = evidence / "scripts" / "merge_and_route_sr3.py"
    text = script.read_text(encoding="utf-8")
    assert "parents[4]" in text
    assert "parents[3]" not in text

    # Mirror production depth: REPO/phase6/artifacts/s4r2_sr3_dev_evidence/scripts/
    mirror_root = tmp_path / "mirror_repo"
    mirror_script = (
        mirror_root
        / "phase6"
        / "artifacts"
        / "s4r2_sr3_dev_evidence"
        / "scripts"
        / "merge_and_route_sr3.py"
    )
    mirror_script.parent.mkdir(parents=True)
    mirror_script.write_text(text, encoding="utf-8")
    assert mirror_script.resolve().parents[4] == mirror_root.resolve()

    # Import smoke against the real repo (no mutation of real evidence).
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json, sys; "
                f"sys.path[:0]=[{str(REPO_ROOT / 'src')!r}, {str(REPO_ROOT)!r}]; "
                "import agentic_gov.sr3_probe_gate as g; "
                "print(json.dumps({'ok': True, "
                "'route0': g.route_from_success_count(0), 'k': g.PROBE_K}))"
            ),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["route0"] == "curriculum"
    assert payload["k"] == 8


def test_plan_only_cli_emits_waiting_marker() -> None:
    proc = subprocess.run(
        [
            "uv",
            "run",
            "python",
            "scripts/generate_phase6_hard_train_v2.py",
            "--target-count",
            "300",
            "--min-per-cell",
            "10",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "WAITING_FOR_ORCHESTRATOR_GO_GENERATE" in proc.stdout
    assert '"exact_task_count": 300' in proc.stdout
    assert '"generation_mode": "structural_first"' in proc.stdout
    assert '"estimated_total_model_calls_upper": 330' in proc.stdout or (
        '"estimated_total_model_calls_upper":' in proc.stdout
    )
    assert "generation_done" not in proc.stdout


def test_concentration_top7_fail_closed_on_monopoly() -> None:
    mono = concentration_feasibility({"hard_v2_only": 300}, family_repeat_exposure_max=1)
    assert mono["ok"] is False
    assert mono["top7_concept_prefix_share"] == 1.0
