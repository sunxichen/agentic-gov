"""Focused fail-closed tests for SR3 K=16 s1_recheck overlay."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
OVERLAY_SCRIPT = (
    REPO_ROOT
    / "phase6"
    / "artifacts"
    / "s4r2_sr3_dev_evidence"
    / "k16_s1_recheck_draft"
    / "scripts"
    / "overlay_s1_k16_routes.py"
)
CKPT = "pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720"
PROBE_DATE = "2026-07-20"
SAMPLING = {
    "agent_max_tokens": 1024,
    "agent_temperature": 1.0,
    "agent_top_p": 0.95,
    "max_turns": 15,
    "rollouts_per_task": 16,
    "simulator_max_tokens": 512,
    "simulator_temperature": 0.6,
    "simulator_top_p": 0.9,
}


def _load_overlay_module() -> Any:
    assert OVERLAY_SCRIPT.is_file()
    assert OVERLAY_SCRIPT.resolve().parents[5] == REPO_ROOT.resolve()
    # Do not write __pycache__ under the draft packet tree.
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("overlay_s1_k16_routes", OVERLAY_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cand(
    i: int, task_type: str = "loan_repayment_query", action: str = "Finish"
) -> dict[str, Any]:
    tid = f"hard_v2_test_task_{i:04d}"
    return {
        "adversarial_flag": None,
        "concept_id": "DC-01",
        "concept_template_prefix": "hard_v2_test_DC-01_plain",
        "expected_terminal_action": action,
        "family_id": f"fam_hard_v2_test_{i:04d}",
        "flow_variant": "query_only",
        "generator_seed": 20260719,
        "naturalization_of": None,
        "pair_id": None,
        "pair_side": None,
        "policy_id": "HF-LOAN-REPAY",
        "policy_version": "v1.0",
        "recovery_code": None,
        "source_artifact": "hard_train_v2",
        "source_version": "v2",
        "synthesis_dimension": "test",
        "task_id": tid,
        "task_type": task_type,
    }


def _classified_row(
    cand: dict[str, Any], *, sc: int, k: int, bucket: str, dest: str
) -> dict[str, Any]:
    return {
        **cand,
        "destination": dest,
        "gradient_eligible": bucket == "direct_rl",
        "k": k,
        "learnability_semantics": {},
        "pass_criterion": "strict_success==1",
        "pass_rate": sc / float(k),
        "probe_checkpoint": CKPT,
        "route_bucket": bucket,
        "success_count": sc,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def _make_k8_classification(tmp: Path, n_s1: int = 18) -> Path:
    """Build minimal K=8 classification dir: 90/18/86/106/0 routes via synthetic ids."""
    k8 = tmp / "classification"
    k8.mkdir(parents=True)

    # 18 s1
    s1 = [
        _classified_row(_cand(i), sc=1, k=8, bucket="s1_recheck", dest="s1_recheck_queue")
        for i in range(n_s1)
    ]
    # 90 direct, 86 curriculum, 106 canary (synthetic, non-overlapping ids)
    direct = [
        _classified_row(_cand(1000 + i), sc=3, k=8, bucket="direct_rl", dest="direct_rl_manifest")
        for i in range(90)
    ]
    curriculum = [
        _classified_row(_cand(2000 + i), sc=0, k=8, bucket="curriculum", dest="curriculum_manifest")
        for i in range(86)
    ]
    canary = [
        _classified_row(_cand(3000 + i), sc=8, k=8, bucket="canary", dest="canary_manifest")
        for i in range(106)
    ]
    _write_jsonl(k8 / "s1_recheck_queue.jsonl", s1)
    _write_jsonl(k8 / "direct_rl_manifest.jsonl", direct)
    _write_jsonl(k8 / "curriculum_manifest.jsonl", curriculum)
    _write_jsonl(k8 / "canary_manifest.jsonl", canary)
    _write_jsonl(k8 / "rejected_manifest.jsonl", [])
    return k8


def _sidecar_row(tid: str, sc: int, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "task_id": tid,
        "task_type": "loan_repayment_query",
        "expected_terminal_action": "Finish",
        "success_count": sc,
        "pass_rate": sc / 16.0,
        "k": 16,
        "probe_checkpoint": CKPT,
        "pass_criterion": "strict_success==1",
        "probe_date": PROBE_DATE,
        "sampling_params": dict(SAMPLING),
        "learnability_bucket": "borderline" if sc == 1 else "learnable",
    }
    row.update(overrides)
    return row


def _details_for_tasks(task_ids: list[str], success_counts: dict[str, int]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for tid in task_ids:
        sc = success_counts[tid]
        for idx in range(16):
            ok = idx < sc
            rows.append(
                {
                    "task_id": tid,
                    "task_type": "loan_repayment_query",
                    "rollout_index": idx,
                    "strict_success": ok,
                    "expected_terminal_action": "Finish",
                    "fail_reasons": [] if ok else ["terminal_action_mismatch"],
                    "terminated_by": "Finish",
                    "turn_count": 5,
                    "r_complete": 1.0 if ok else 0.0,
                    "probe_checkpoint": CKPT,
                    "pass_criterion": "strict_success==1",
                    "probe_date": PROBE_DATE,
                    "k": 16,
                }
            )
    return rows


def _run_overlay(
    k8: Path,
    sidecar: Path,
    detail: Path,
    out: Path,
    *,
    extra: list[str] | None = None,
    env_pythonpath_unset: bool = False,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        str(OVERLAY_SCRIPT),
        "--k8-classification-dir",
        str(k8),
        "--k16-sidecar",
        str(sidecar),
        "--detail",
        str(detail),
        "--output-dir",
        str(out),
        "--expected-s1-count",
        "18",
    ]
    if extra:
        cmd.extend(extra)
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if env_pythonpath_unset:
        env.pop("PYTHONPATH", None)
    return subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(REPO_ROOT))


def _good_artifacts(tmp: Path, sc_fn) -> tuple[Path, Path, Path, list[str]]:
    k8 = _make_k8_classification(tmp)
    s1 = [
        json.loads(line)
        for line in (k8 / "s1_recheck_queue.jsonl").read_text().splitlines()
        if line.strip()
    ]
    tids = sorted(r["task_id"] for r in s1)
    sc_map = {tid: sc_fn(i, tid) for i, tid in enumerate(tids)}
    side = tmp / "side.jsonl"
    det = tmp / "detail.jsonl"
    _write_jsonl(side, [_sidecar_row(tid, sc_map[tid]) for tid in tids])
    _write_jsonl(det, _details_for_tasks(tids, sc_map))
    return k8, side, det, tids


def test_repo_root_parents5_and_standalone_help() -> None:
    assert OVERLAY_SCRIPT.resolve().parents[5] == REPO_ROOT.resolve()
    text = OVERLAY_SCRIPT.read_text(encoding="utf-8")
    assert "parents[5]" in text
    assert "parents[4]" not in text or "parents[5]" in text
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, str(OVERLAY_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        env=env,
        cwd="/",
    )
    assert proc.returncode == 0, proc.stderr
    assert "--detail" in proc.stdout
    assert "fail-closed" in proc.stdout.lower() or "K=16" in proc.stdout


def test_refuse_output_equal_and_nested_under_k8(tmp_path: Path) -> None:
    k8, side, det, _ = _good_artifacts(tmp_path, lambda i, tid: 1)
    # equal
    proc = _run_overlay(k8, side, det, k8)
    assert proc.returncode != 0
    assert "nest under" in (proc.stderr + proc.stdout) or "equal or nest" in (
        proc.stderr + proc.stdout
    )
    # nested
    nested = k8 / "nested_overlay"
    proc2 = _run_overlay(k8, side, det, nested)
    assert proc2.returncode != 0
    assert "nest under" in (proc2.stderr + proc2.stdout) or "equal or nest" in (
        proc2.stderr + proc2.stdout
    )


def test_missing_sidecar_task(tmp_path: Path) -> None:
    k8, side, det, _tids = _good_artifacts(tmp_path, lambda i, tid: 1)
    rows = [json.loads(line) for line in side.read_text().splitlines() if line.strip()]
    _write_jsonl(side, rows[:-1])
    proc = _run_overlay(k8, side, det, tmp_path / "out")
    assert proc.returncode != 0
    assert "mismatch" in (proc.stderr + proc.stdout)


def test_duplicate_sidecar_task(tmp_path: Path) -> None:
    k8, side, det, _tids = _good_artifacts(tmp_path, lambda i, tid: 1)
    rows = [json.loads(line) for line in side.read_text().splitlines() if line.strip()]
    rows.append(dict(rows[0]))
    _write_jsonl(side, rows)
    proc = _run_overlay(k8, side, det, tmp_path / "out")
    assert proc.returncode != 0
    assert "duplicate" in (proc.stderr + proc.stdout)


def test_wrong_k_checkpoint_criterion_sampling_pass_rate_date(tmp_path: Path) -> None:
    cases: list[dict[str, Any]] = [
        {"k": 8},
        {"probe_checkpoint": "wrong-ckpt"},
        {"pass_criterion": "reward>=0.5"},
        {"sampling_params": {**SAMPLING, "agent_temperature": 0.0}},
        {"pass_rate": 0.5, "success_count": 1},  # 1/16 != 0.5
        {"probe_date": "TBD_ON_CUDA_POWER_ON"},
        {"probe_date": "TBD"},
    ]
    for override in cases:
        k8, side, det, _tids = _good_artifacts(
            tmp_path / json.dumps(override, sort_keys=True)[:40], lambda i, tid: 1
        )
        rows = [json.loads(line) for line in side.read_text().splitlines() if line.strip()]
        rows[0] = {**rows[0], **override}
        if "success_count" in override and "pass_rate" not in override:
            rows[0]["pass_rate"] = int(override["success_count"]) / 16.0
        _write_jsonl(side, rows)
        proc = _run_overlay(
            k8, side, det, tmp_path / "out" / str(hash(json.dumps(override, sort_keys=True)))
        )
        assert proc.returncode != 0, f"expected fail for {override}: {proc.stdout}"


def test_inconsistent_probe_date_across_sidecars(tmp_path: Path) -> None:
    k8, side, det, _tids = _good_artifacts(tmp_path, lambda i, tid: 1)
    rows = [json.loads(line) for line in side.read_text().splitlines() if line.strip()]
    rows[0]["probe_date"] = "2026-07-20"
    rows[1]["probe_date"] = "2026-07-21"
    _write_jsonl(side, rows)
    proc = _run_overlay(k8, side, det, tmp_path / "out")
    assert proc.returncode != 0
    assert "probe_date" in (proc.stderr + proc.stdout)


def test_missing_and_duplicate_details(tmp_path: Path) -> None:
    k8, side, det, tids = _good_artifacts(tmp_path, lambda i, tid: 2)
    rows = [json.loads(line) for line in det.read_text().splitlines() if line.strip()]
    # missing one row
    _write_jsonl(det, rows[:-1])
    proc = _run_overlay(k8, side, det, tmp_path / "out_missing")
    assert proc.returncode != 0
    assert "detail" in (proc.stderr + proc.stdout).lower() or "288" in (proc.stderr + proc.stdout)

    # duplicate rollout_index
    k8, side, det, tids = _good_artifacts(tmp_path / "dup", lambda i, tid: 2)
    rows = [json.loads(line) for line in det.read_text().splitlines() if line.strip()]
    # corrupt first task: two rows with index 0, drop 15
    tid0 = tids[0]
    task_rows = [r for r in rows if r["task_id"] == tid0]
    other = [r for r in rows if r["task_id"] != tid0]
    task_rows[1]["rollout_index"] = 0
    _write_jsonl(det, other + task_rows)
    proc2 = _run_overlay(k8, side, det, tmp_path / "out_dup")
    assert proc2.returncode != 0
    assert "duplicate" in (proc2.stderr + proc2.stdout) or "rollout_index" in (
        proc2.stderr + proc2.stdout
    )


def test_all_direct_effective_totals(tmp_path: Path) -> None:
    k8, side, det, _tids = _good_artifacts(tmp_path, lambda i, tid: 1)  # all >=1 → direct
    out = tmp_path / "out"
    proc = _run_overlay(k8, side, det, out)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    summary = json.loads((out / "classification_summary.json").read_text())
    assert summary["direct_rl"] == 108  # 90+18
    assert summary["curriculum"] == 86
    assert summary["s1_recheck"] == 0
    assert summary["canary"] == 106
    prov = json.loads((out / "overlay_provenance.json").read_text())
    assert "k8_input_sha256" in prov
    assert "k16_sidecar_sha256" in prov
    assert "k16_detail_sha256" in prov
    assert prov["probe_date"] == PROBE_DATE
    assert len(list((k8).glob("s1_recheck_queue.jsonl"))) == 1
    assert (
        len(
            [
                line
                for line in (k8 / "s1_recheck_queue.jsonl").read_text().splitlines()
                if line.strip()
            ]
        )
        == 18
    )


def test_all_curriculum_effective_totals(tmp_path: Path) -> None:
    k8, side, det, _tids = _good_artifacts(tmp_path, lambda i, tid: 0)
    out = tmp_path / "out"
    proc = _run_overlay(k8, side, det, out)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    summary = json.loads((out / "classification_summary.json").read_text())
    assert summary["direct_rl"] == 90
    assert summary["curriculum"] == 104  # 86+18
    assert summary["s1_recheck"] == 0
    assert summary["canary"] == 106


def test_detail_success_count_mismatch(tmp_path: Path) -> None:
    k8, side, det, tids = _good_artifacts(tmp_path, lambda i, tid: 3)
    rows = [json.loads(line) for line in det.read_text().splitlines() if line.strip()]
    # flip one success off so sum != sidecar
    for r in rows:
        if r["task_id"] == tids[0] and r["rollout_index"] == 0:
            r["strict_success"] = False
            break
    _write_jsonl(det, rows)
    proc = _run_overlay(k8, side, det, tmp_path / "out")
    assert proc.returncode != 0
    assert "strict_success sum" in (proc.stderr + proc.stdout)


def test_module_helpers_nested_and_sampling(tmp_path: Path) -> None:
    mod = _load_overlay_module()
    parent = tmp_path / "k8_cls"
    parent.mkdir()
    assert mod._is_under(parent, parent)
    assert mod._is_under(parent / "nested" / "x", parent)
    assert not mod._is_under(tmp_path / "elsewhere", parent)
    assert mod._sampling_matches(dict(SAMPLING), SAMPLING)
    bad = dict(SAMPLING)
    bad["rollouts_per_task"] = 8
    assert not mod._sampling_matches(bad, SAMPLING)


def test_adversarial_matching_wrong_checkpoint_set_rejected(tmp_path: Path) -> None:
    """Even if sidecar+detail are internally consistent, wrong checkpoint must fail."""
    wrong = "adversarial-wrong-checkpoint:not-frozen"
    k8, side, det, _tids = _good_artifacts(tmp_path, lambda i, tid: 2)
    srows = [json.loads(line) for line in side.read_text().splitlines() if line.strip()]
    drows = [json.loads(line) for line in det.read_text().splitlines() if line.strip()]
    for r in srows:
        r["probe_checkpoint"] = wrong
    for r in drows:
        r["probe_checkpoint"] = wrong
    _write_jsonl(side, srows)
    _write_jsonl(det, drows)
    proc = _run_overlay(k8, side, det, tmp_path / "out")
    assert proc.returncode != 0
    out = proc.stderr + proc.stdout
    assert "checkpoint" in out
    assert "not-frozen" in out or wrong in out or "mismatch" in out


def test_scalar_type_coercion_rejected(tmp_path: Path) -> None:
    """Reject string/bool coercion for k, success_count, rollout_index, strict_success."""
    cases: list[tuple[str, str, Any]] = [
        ("sidecar", "k", "16"),
        ("sidecar", "k", True),
        ("sidecar", "success_count", "1"),
        ("sidecar", "success_count", True),
        ("detail", "rollout_index", "0"),
        ("detail", "rollout_index", True),
        ("detail", "strict_success", "1"),
        ("detail", "strict_success", "true"),
        ("detail", "strict_success", 2),
        ("detail", "k", "16"),
        ("detail", "k", True),
    ]
    for kind, field, bad_val in cases:
        k8, side, det, _tids = _good_artifacts(
            tmp_path / f"{kind}_{field}_{type(bad_val).__name__}_{bad_val!r}",
            lambda i, tid: 1,
        )
        if kind == "sidecar":
            rows = [json.loads(line) for line in side.read_text().splitlines() if line.strip()]
            rows[0][field] = bad_val
            if field == "success_count" and type(bad_val) is int:
                rows[0]["pass_rate"] = bad_val / 16.0
            _write_jsonl(side, rows)
        else:
            rows = [json.loads(line) for line in det.read_text().splitlines() if line.strip()]
            # mutate first row of first task only
            rows[0][field] = bad_val
            _write_jsonl(det, rows)
        proc = _run_overlay(
            k8,
            side,
            det,
            tmp_path / "out" / f"{kind}_{field}_{type(bad_val).__name__}",
        )
        assert proc.returncode != 0, f"expected fail for {kind}.{field}={bad_val!r}"


def test_cli_has_no_probe_checkpoint_override() -> None:
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, str(OVERLAY_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        env=env,
        cwd="/",
    )
    assert proc.returncode == 0
    assert "--probe-checkpoint" not in proc.stdout
    text = OVERLAY_SCRIPT.read_text(encoding="utf-8")
    assert "FROZEN_PROBE_CHECKPOINT" in text
    assert 'add_argument(\n        "--probe-checkpoint"' not in text
    assert '--probe-checkpoint"' not in text or "FROZEN" in text
