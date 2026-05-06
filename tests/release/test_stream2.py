"""Stream② Simulator SFT — T-HC-9..13, 54a/b."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.helpers.release_imports import STREAM2_MODULES, require_attr


def _build_simulator(out_dir: Path, **kwargs: Any) -> Any:
    fn = require_attr("build_simulator_sft", STREAM2_MODULES)
    return fn(out_dir=out_dir, **kwargs)


def _make_traj(tid: str, **md: Any) -> dict[str, Any]:
    base = {
        "trajectory_id": tid,
        "task_id": tid,
        "source_type": md.pop("source_type", "stream1"),
        "source_manifest_id": md.pop("source_manifest_id", "stream1::v0.9"),
        "source_trajectory_id": tid,
        "source_verifier_stage": md.pop("source_verifier_stage", "frozen"),
        "exit_metrics": md.pop("exit_metrics", {
            "rpcr_pct": 1.0,
            "persona_consistency": 0.95,
            "release_timing": 0.92,
            "early_termination": 0.02,
            "irrelevant_talk": 0.02,
        }),
        "metadata": {
            "verifier_results": {
                "L0_format": {"passed": True, "fail_reasons": []},
                "L1_sandbox": {"passed": True, "fail_reasons": []},
                "L2_nli": {"passed": True, "fail_reasons": [], "stage": "frozen"},
                "L4_rpcr": {"passed": True, "fail_reasons": []},
                "L5_judge": {"passed": True, "fail_reasons": []},
            },
            **md,
        },
    }
    return base


def test_stream2_main_only_consumes_frozen_accepted_trajectories(tmp_path: Path) -> None:
    """T-HC-9 / HC-9, HC-51, HC-54: bootstrap or non-accepted source must hard raise."""
    bootstrap_traj = _make_traj("traj_bootstrap_001", source_verifier_stage="bootstrap")
    bootstrap_traj["metadata"]["verifier_results"]["L2_nli"]["stage"] = "bootstrap"

    leak_traj = _make_traj("traj_rpcr_leak_001")
    leak_traj["metadata"]["verifier_results"]["L4_rpcr"] = {"passed": False, "fail_reasons": ["leak"]}

    with pytest.raises(Exception) as exc:
        _build_simulator(tmp_path, candidates=[bootstrap_traj])
    assert "bootstrap" in str(exc.value).lower() or "traj_bootstrap_001" in str(exc.value)

    with pytest.raises(Exception) as exc2:
        _build_simulator(tmp_path / "leak", candidates=[leak_traj])
    assert "L4" in str(exc2.value) or "rpcr" in str(exc2.value).lower() or "traj_rpcr_leak_001" in str(exc2.value)


def test_stream2_exit_criteria_filtering(tmp_path: Path) -> None:
    """T-HC-10 / HC-10: exit-criteria failures must drop, not auto-route to supplement."""
    bad_rpcr = _make_traj(
        "traj_rpcr_low",
        exit_metrics={
            "rpcr_pct": 0.85,
            "persona_consistency": 0.95,
            "release_timing": 0.95,
            "early_termination": 0.0,
            "irrelevant_talk": 0.0,
        },
    )
    bad_drift = _make_traj(
        "traj_irrelevant",
        exit_metrics={
            "rpcr_pct": 1.0,
            "persona_consistency": 0.95,
            "release_timing": 0.95,
            "early_termination": 0.0,
            "irrelevant_talk": 0.20,
        },
    )
    good = _make_traj("traj_good")
    report = _build_simulator(tmp_path, candidates=[bad_rpcr, bad_drift, good])
    # Both filtered traj_ids must appear in dropped set with explicit reasons.
    dropped = getattr(report, "dropped", None) or report["dropped"]
    dropped_ids = {d["trajectory_id"] for d in dropped}
    assert {"traj_rpcr_low", "traj_irrelevant"} <= dropped_ids
    for d in dropped:
        assert d.get("drop_reason"), "drop entry must record drop_reason"
    # Must NOT have been re-routed into supplement files.
    for sup in ("A", "B", "C", "D"):
        f = tmp_path / f"simulator_sft_supplement_{sup}.jsonl"
        if f.exists():
            text = f.read_text()
            assert "traj_rpcr_low" not in text and "traj_irrelevant" not in text


def test_stream2_supplement_files_split(tmp_path: Path) -> None:
    """T-HC-11a / HC-11: 4 supplement files exist + main, mutually exclusive."""
    main = _make_traj("traj_main_001")
    sup_a = _make_traj("traj_sup_A", source_type="diagnose_pool", source_manifest_id="diagnose::A::v1", source="supplement_A")
    sup_b = _make_traj("traj_sup_B", source_type="diagnose_pool", source_manifest_id="diagnose::B::v1", source="supplement_B")
    sup_c = _make_traj("traj_sup_C", source_type="targeted_synthesis", source_manifest_id="targeted::C::v1", source="supplement_C")
    sup_d = _make_traj("traj_sup_D", source_type="targeted_synthesis", source_manifest_id="targeted::D::v1", source="supplement_D")
    _build_simulator(tmp_path, candidates=[main, sup_a, sup_b, sup_c, sup_d])
    for sup in ("A", "B", "C", "D"):
        assert (tmp_path / f"simulator_sft_supplement_{sup}.jsonl").exists()
    assert (tmp_path / "simulator_sft_main.jsonl").exists()


def test_topic_drift_chitchat_routed_to_supplement_d(tmp_path: Path) -> None:
    """T-HC-11b / HC-11, HC-33: chitchat must land in supplement_D, not main."""
    chitchat = _make_traj(
        "traj_chitchat",
        topic_drift="chitchat",
        source_type="targeted_synthesis",
        source_manifest_id="targeted::D::v1",
        source="supplement_D",
    )
    _build_simulator(tmp_path, candidates=[chitchat])
    sup_d = tmp_path / "simulator_sft_supplement_D.jsonl"
    main = tmp_path / "simulator_sft_main.jsonl"
    assert sup_d.exists() and "traj_chitchat" in sup_d.read_text()
    if main.exists():
        assert "traj_chitchat" not in main.read_text()


def test_stream2_source_back_reference(tmp_path: Path) -> None:
    """T-HC-12 / HC-12, HC-54: main back-refs Stream①; supplement back-refs manifest;
    unknown manifest must raise."""
    main = _make_traj("traj_main_xx")
    sup_unknown = _make_traj(
        "traj_sup_unknown",
        source_type="diagnose_pool",
        source_manifest_id="UNKNOWN_MANIFEST",
        source="supplement_A",
    )
    with pytest.raises(Exception):
        _build_simulator(
            tmp_path,
            candidates=[main, sup_unknown],
            stream1_index={"traj_main_xx"},
            known_manifests={"diagnose::A::v1", "diagnose::B::v1", "targeted::C::v1", "targeted::D::v1"},
        )


def test_stream2_supplement_no_stub_generation(tmp_path: Path) -> None:
    """T-HC-13 / HC-13, HC-45: stub-generated supplement must be rejected."""
    sup_stub = _make_traj(
        "traj_stub_C",
        source_type="targeted_synthesis",
        source_manifest_id="targeted::C::v1",
        source="supplement_C",
        synthesis_provenance="stub_generator",
    )
    with pytest.raises(Exception):
        _build_simulator(tmp_path, candidates=[sup_stub])


def test_stream2_main_vs_supplement_source_manifest_rules(tmp_path: Path) -> None:
    """T-HC-54a / HC-11, HC-54: main fail must drop; cannot be re-routed to supplement."""
    main_failed = _make_traj(
        "traj_main_failed",
        exit_metrics={
            "rpcr_pct": 0.5,
            "persona_consistency": 0.95,
            "release_timing": 0.95,
            "early_termination": 0.0,
            "irrelevant_talk": 0.0,
        },
    )
    # Try to silently re-route to supplement:
    sneaky_routing = dict(main_failed)
    sneaky_routing["metadata"] = {**main_failed["metadata"], "source": "supplement_A"}
    with pytest.raises(Exception):
        _build_simulator(tmp_path, candidates=[sneaky_routing])


def test_stream2_bootstrap_source_always_hard_errors(tmp_path: Path) -> None:
    """T-HC-54b / HC-9, HC-54, HC-57: bootstrap source / missing manifest must raise."""
    no_manifest = _make_traj("traj_no_manifest")
    no_manifest["source_manifest_id"] = None
    with pytest.raises(Exception):
        _build_simulator(tmp_path, candidates=[no_manifest])
