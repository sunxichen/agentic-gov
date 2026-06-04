"""Stream② Simulator SFT — T-HC-9..13, 54a/b."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.helpers.release_imports import STREAM2_MODULES, require_attr


def _build_simulator(out_dir: Path, **kwargs: Any) -> Any:
    fn = require_attr("build_simulator_sft", STREAM2_MODULES)
    return fn(out_dir=out_dir, **kwargs)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _make_traj(tid: str, **md: Any) -> dict[str, Any]:
    base = {
        "trajectory_id": tid,
        "task_id": tid,
        "source_type": md.pop("source_type", "stream1"),
        "source_manifest_id": md.pop("source_manifest_id", "stream1::v0.9"),
        "source_trajectory_id": tid,
        "source_verifier_stage": md.pop("source_verifier_stage", "frozen"),
        "exit_metrics": md.pop(
            "exit_metrics",
            {
                "rpcr_pct": 1.0,
                "persona_consistency": 0.95,
                "release_timing": 0.92,
                "early_termination": 0.02,
                "irrelevant_talk": 0.02,
            },
        ),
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
    leak_traj["metadata"]["verifier_results"]["L4_rpcr"] = {
        "passed": False,
        "fail_reasons": ["leak"],
    }

    with pytest.raises(Exception) as exc:
        _build_simulator(tmp_path, candidates=[bootstrap_traj])
    assert "bootstrap" in str(exc.value).lower() or "traj_bootstrap_001" in str(exc.value)

    with pytest.raises(Exception) as exc2:
        _build_simulator(tmp_path / "leak", candidates=[leak_traj])
    assert (
        "L4" in str(exc2.value)
        or "rpcr" in str(exc2.value).lower()
        or "traj_rpcr_leak_001" in str(exc2.value)
    )


def test_stream2_exit_criteria_filtering(tmp_path: Path) -> None:
    """T-HC-10 / HC-10: exit-criteria failures must drop from release outputs."""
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
    # Must NOT appear in main file
    main_rows = _load_jsonl(tmp_path / "simulator_sft_main.jsonl")
    main_ids = {r.get("trajectory_id") or r.get("task_id") for r in main_rows}
    assert "traj_rpcr_low" not in main_ids, "exit-criteria-failed sample must not enter main"
    assert "traj_irrelevant" not in main_ids, "exit-criteria-failed sample must not enter main"
    # Must NOT have been re-routed into supplement files.
    for sup in ("A", "B", "C", "D"):
        sup_rows = _load_jsonl(tmp_path / f"simulator_sft_supplement_{sup}.jsonl")
        sup_ids = {r.get("trajectory_id") or r.get("task_id") for r in sup_rows}
        assert "traj_rpcr_low" not in sup_ids
        assert "traj_irrelevant" not in sup_ids


def test_stream2_supplement_files_split(tmp_path: Path) -> None:
    """T-HC-11a / HC-11: 4 supplement files exist + main, mutually exclusive by task_id."""
    main = _make_traj("traj_main_001")
    sup_a = _make_traj(
        "traj_sup_A",
        source_type="diagnose_pool",
        source_manifest_id="diagnose::A::v1",
        source="supplement_A",
    )
    sup_b = _make_traj(
        "traj_sup_B",
        source_type="diagnose_pool",
        source_manifest_id="diagnose::B::v1",
        source="supplement_B",
    )
    sup_c = _make_traj(
        "traj_sup_C",
        source_type="targeted_synthesis",
        source_manifest_id="targeted::C::v1",
        source="supplement_C",
    )
    sup_d = _make_traj(
        "traj_sup_D",
        source_type="targeted_synthesis",
        source_manifest_id="targeted::D::v1",
        source="supplement_D",
    )
    _build_simulator(tmp_path, candidates=[main, sup_a, sup_b, sup_c, sup_d])
    for sup in ("A", "B", "C", "D"):
        assert (tmp_path / f"simulator_sft_supplement_{sup}.jsonl").exists()
    assert (tmp_path / "simulator_sft_main.jsonl").exists()

    # Cross-file task_id disjointness
    all_ids_by_file: dict[str, set[str]] = {}
    for name in ("main", "supplement_A", "supplement_B", "supplement_C", "supplement_D"):
        fname = f"simulator_sft_{name}.jsonl"
        rows = _load_jsonl(tmp_path / fname)
        ids = {
            task_id
            for r in rows
            if isinstance(task_id := (r.get("trajectory_id") or r.get("task_id")), str)
        }
        all_ids_by_file[name] = ids
    file_names = list(all_ids_by_file)
    for i in range(len(file_names)):
        for j in range(i + 1, len(file_names)):
            overlap = all_ids_by_file[file_names[i]] & all_ids_by_file[file_names[j]]
            assert not overlap, (
                f"task_id overlap between {file_names[i]} and {file_names[j]}: {overlap}"
            )


def test_stream2_writes_manifest_with_counts_hashes_and_source_manifests(tmp_path: Path) -> None:
    """Stream② release output must include manifest/count/hash/source provenance."""
    main = _make_traj("traj_main_001", source_manifest_id="stream1::phase2_v1.0-rc1")
    sup_c = _make_traj(
        "traj_sup_C",
        source_type="targeted_synthesis",
        source_manifest_id="targeted::C::v1",
        source="supplement_C",
    )

    _build_simulator(tmp_path, candidates=[main, sup_c])

    manifest = yaml.safe_load((tmp_path / "manifest.yaml").read_text())
    assert manifest["stream"] == "stream2"
    assert manifest["files"]["simulator_sft_main.jsonl"]["rows"] == 1
    assert manifest["files"]["simulator_sft_supplement_C.jsonl"]["rows"] == 1
    assert manifest["files"]["simulator_sft_main.jsonl"]["sha256"].startswith("sha256:")
    assert set(manifest["source_manifest_ids"]) == {
        "stream1::phase2_v1.0-rc1",
        "targeted::C::v1",
    }


def test_topic_drift_chitchat_routed_to_supplement_d(tmp_path: Path) -> None:
    """T-HC-11b / HC-11, HC-33: chitchat must land in supplement_D, not main,
    and must NOT trigger Stream① ≥50 lower bound."""
    chitchat = _make_traj(
        "traj_chitchat",
        topic_drift="chitchat",
        source_type="targeted_synthesis",
        source_manifest_id="targeted::D::v1",
        source="supplement_D",
    )
    report = _build_simulator(tmp_path, candidates=[chitchat])
    sup_d = tmp_path / "simulator_sft_supplement_D.jsonl"
    main = tmp_path / "simulator_sft_main.jsonl"
    assert sup_d.exists() and "traj_chitchat" in sup_d.read_text()
    if main.exists():
        assert "traj_chitchat" not in main.read_text()
    # Verify that the coverage/expansion report does NOT show chitchat
    # as a Stream① deficit requiring ≥50 compression.
    report_dict = report if isinstance(report, dict) else {}
    # The report must not indicate any "stream1_min_50" or similar gate
    # triggered by chitchat (HC-33: chitchat doesn't count toward Stream① ≥50)
    if report_dict:
        for key in ("coverage", "stream1_deficit", "expansion"):
            section = report_dict.get(key, {})
            if isinstance(section, dict):
                for item in (
                    section.get("deficits", []) if isinstance(section.get("deficits"), list) else []
                ):
                    if isinstance(item, dict):
                        assert item.get("topic_drift") not in ("chitchat", "vent"), (
                            "chitchat/vent must not appear as Stream① deficit requiring ≥50"
                        )


@pytest.mark.parametrize(
    "source_case",
    [
        "positive_stream1_main",
        "positive_manifest_supplement_a",
        "positive_manifest_supplement_c",
        "missing_manifest",
        "unknown_manifest",
        "bootstrap_manifest",
    ],
)
def test_stream2_source_back_reference(tmp_path: Path, source_case: str) -> None:
    """T-HC-12 / HC-12, HC-54: parametrize positive/negative source cases.

    Positive cases verify source_trajectory_id (not trajectory_id fallback) is set
    and exists in the manifest_index. Two positive supplement cases cover
    diagnose_pool (supplement_A) and targeted_synthesis (supplement_C).
    """
    known_manifests = {
        "stream1::v0.9",
        "diagnose::A::v1",
        "diagnose::B::v1",
        "targeted::C::v1",
        "targeted::D::v1",
    }

    if source_case == "positive_stream1_main":
        main = _make_traj("traj_main_ok")
        stream1_index = {"traj_main_ok"}
        _build_simulator(
            tmp_path,
            candidates=[main],
            stream1_index=stream1_index,
            known_manifests=known_manifests,
        )
        # main file must exist and contain the trajectory
        main_rows = _load_jsonl(tmp_path / "simulator_sft_main.jsonl")
        main_ids = {r.get("trajectory_id") or r.get("task_id") for r in main_rows}
        assert "traj_main_ok" in main_ids
        for r in main_rows:
            src_tid = r.get("source_trajectory_id")
            assert src_tid is not None, (
                "main Stream② rows must carry explicit source_trajectory_id, "
                "not rely on trajectory_id fallback"
            )
            assert src_tid in stream1_index, (
                f"main Stream② source_trajectory_id {src_tid!r} must back-reference "
                "the provided Stream① index"
            )
            assert r.get("source_manifest_id") == "stream1::v0.9"
            assert r.get("source_type") == "stream1"

    elif source_case == "positive_manifest_supplement_a":
        # supplement_A (diagnose_pool) positive case
        manifest_index = {
            "diagnose::A::v1": {"traj_sup_A_ok", "other_diag_A"},
            "diagnose::B::v1": {"other_diag_B"},
            "targeted::C::v1": {"other_targeted_C"},
            "targeted::D::v1": {"other_targeted_D"},
        }
        sup_a = _make_traj(
            "traj_sup_A_ok",
            source_type="diagnose_pool",
            source_manifest_id="diagnose::A::v1",
            source="supplement_A",
        )
        _build_simulator(
            tmp_path,
            candidates=[sup_a],
            known_manifests=known_manifests,
            manifest_index=manifest_index,
        )
        sup_rows = _load_jsonl(tmp_path / "simulator_sft_supplement_A.jsonl")
        sup_ids = {r.get("trajectory_id") or r.get("task_id") for r in sup_rows}
        assert "traj_sup_A_ok" in sup_ids
        # source_trajectory_id must be explicitly set — no fallback to trajectory_id
        for r in sup_rows:
            src_tid = r.get("source_trajectory_id")
            assert src_tid is not None, (
                "source_trajectory_id must be explicitly set, not inferred from "
                "trajectory_id (HC-54)"
            )
            src_mid = r.get("source_manifest_id", "")
            if src_mid in manifest_index:
                assert src_tid in manifest_index[src_mid], (
                    f"source_trajectory_id {src_tid!r} must exist in manifest {src_mid!r}"
                )

    elif source_case == "positive_manifest_supplement_c":
        # supplement_C (targeted_synthesis) positive case
        manifest_index = {
            "targeted::C::v1": {"traj_sup_C_ok", "other_targeted_C"},
            "targeted::D::v1": {"other_targeted_D"},
        }
        sup_c = _make_traj(
            "traj_sup_C_ok",
            source_type="targeted_synthesis",
            source_manifest_id="targeted::C::v1",
            source="supplement_C",
        )
        _build_simulator(
            tmp_path,
            candidates=[sup_c],
            known_manifests=known_manifests,
            manifest_index=manifest_index,
        )
        sup_rows = _load_jsonl(tmp_path / "simulator_sft_supplement_C.jsonl")
        sup_ids = {r.get("trajectory_id") or r.get("task_id") for r in sup_rows}
        assert "traj_sup_C_ok" in sup_ids
        # source_trajectory_id must be explicitly set — no fallback
        for r in sup_rows:
            src_tid = r.get("source_trajectory_id")
            assert src_tid is not None, (
                "source_trajectory_id must be explicitly set for targeted_synthesis "
                "supplement_C (HC-54)"
            )
            src_mid = r.get("source_manifest_id", "")
            if src_mid in manifest_index:
                assert src_tid in manifest_index[src_mid], (
                    f"source_trajectory_id {src_tid!r} must exist in targeted::C manifest"
                )

    elif source_case == "missing_manifest":
        no_manifest = _make_traj("traj_no_manifest")
        no_manifest["source_manifest_id"] = None
        with pytest.raises(Exception):
            _build_simulator(
                tmp_path,
                candidates=[no_manifest],
                known_manifests=known_manifests,
            )

    elif source_case == "unknown_manifest":
        sup_unknown = _make_traj(
            "traj_sup_unknown",
            source_type="diagnose_pool",
            source_manifest_id="UNKNOWN_MANIFEST",
            source="supplement_A",
        )
        with pytest.raises(Exception):
            _build_simulator(
                tmp_path,
                candidates=[sup_unknown],
                known_manifests=known_manifests,
            )

    elif source_case == "bootstrap_manifest":
        bootstrap_source = _make_traj(
            "traj_bootstrap_manifest",
            source_type="stream1",
            source_manifest_id="bootstrap_manifest_id",
            source_verifier_stage="bootstrap",
        )
        bootstrap_source["metadata"]["verifier_results"]["L2_nli"]["stage"] = "bootstrap"
        with pytest.raises(Exception):
            _build_simulator(
                tmp_path,
                candidates=[bootstrap_source],
                known_manifests=known_manifests,
            )


def test_stream2_supplement_no_stub_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-HC-13 / HC-13, HC-45: stub-generated supplement must be rejected.

    Tests both: (1) metadata provenance string, (2) real stub generator object.
    Error must mention stub/manifest/source gate as the reason.
    """
    # Case 1: metadata provenance indicates stub
    # Provide valid manifest context so back-reference passes;
    # only synthesis_provenance="stub_generator" triggers rejection.
    sup_stub = _make_traj(
        "traj_stub_C",
        source_type="targeted_synthesis",
        source_manifest_id="targeted::C::v1",
        source="supplement_C",
        synthesis_provenance="stub_generator",
    )
    with pytest.raises(Exception) as exc1:
        _build_simulator(
            tmp_path,
            candidates=[sup_stub],
            known_manifests={"targeted::C::v1"},
            manifest_index={"targeted::C::v1": {"traj_stub_C"}},
        )
    msg1 = str(exc1.value).lower()
    assert "stub" in msg1 or "provenance" in msg1 or "manifest" in msg1 or "source" in msg1, (
        "error must indicate stub/manifest/source gate as the rejection reason"
    )

    # Case 2: actual stub generator object injected as supplement source
    class _StubGenerator:
        """A generator that is clearly not a real Task Factory / U13 entry."""

        name = "stub"

        def generate(self, *a: Any, **k: Any) -> Any:
            return [{"task_id": "stub_output"}]

    with pytest.raises(Exception) as exc2:
        _build_simulator(
            tmp_path / "stub_obj",
            candidates=[],
            supplement_generators={"C": _StubGenerator()},
        )
    msg2 = str(exc2.value).lower()
    assert "stub" in msg2 or "factory" in msg2 or "generator" in msg2, (
        "error must mention stub/factory/generator as the rejection reason"
    )


def test_stream2_main_vs_supplement_source_manifest_rules(tmp_path: Path) -> None:
    """T-HC-54a / HC-11, HC-54: main fail must drop; cannot be re-routed to supplement.

    The sneaky re-route sets metadata.source / metadata.source_type /
    metadata.source_manifest_id (the fields the implementation actually
    consumes), not just top-level source keys.
    """
    # Good main that passes exit criteria
    good_main = _make_traj("traj_main_good")
    # Main that fails exit criteria (low RPCR)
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
    # Valid supplement from diagnose_pool
    valid_sup = _make_traj(
        "traj_valid_sup",
        source_type="diagnose_pool",
        source_manifest_id="diagnose::A::v1",
        source="supplement_A",
    )
    # Attempt to re-route a main-failed sample into supplement_A by
    # setting metadata-level source fields that the implementation reads.
    import copy

    sneaky = copy.deepcopy(main_failed)
    sneaky["metadata"]["source"] = "supplement_A"
    sneaky["metadata"]["source_type"] = "diagnose_pool"
    sneaky["metadata"]["source_manifest_id"] = "diagnose::A::v1"
    sneaky["source_type"] = "diagnose_pool"
    sneaky["source_manifest_id"] = "diagnose::A::v1"

    # The good main + valid supplement should work;
    # the sneaky re-route must be rejected (main-fail auto-routing to supplement is forbidden).
    # manifest_index ensures valid_sup's back-reference passes so only the reroute triggers failure.
    with pytest.raises(Exception) as exc:
        _build_simulator(
            tmp_path,
            candidates=[good_main, valid_sup, sneaky],
            known_manifests={"stream1::v0.9", "diagnose::A::v1"},
            manifest_index={"diagnose::A::v1": {"traj_valid_sup", "traj_main_failed"}},
        )
    msg = str(exc.value).lower()
    assert (
        "reroute" in msg or "supplement" in msg or "main" in msg or "drop" in msg or "auto" in msg
    )


@pytest.mark.parametrize(
    "violation",
    [
        "bootstrap_source_main",
        "bootstrap_source_supplement",
        "missing_manifest_id",
    ],
)
def test_stream2_bootstrap_source_always_hard_errors(tmp_path: Path, violation: str) -> None:
    """T-HC-54b / HC-9, HC-54, HC-57: bootstrap source / missing manifest must raise."""
    if violation == "bootstrap_source_main":
        bs_main = _make_traj("traj_bs_main", source_verifier_stage="bootstrap")
        bs_main["metadata"]["verifier_results"]["L2_nli"]["stage"] = "bootstrap"
        with pytest.raises(Exception):
            _build_simulator(tmp_path, candidates=[bs_main])

    elif violation == "bootstrap_source_supplement":
        bs_sup = _make_traj(
            "traj_bs_sup",
            source_type="diagnose_pool",
            source_manifest_id="bootstrap_manifest_id",
            source_verifier_stage="bootstrap",
            source="supplement_A",
        )
        bs_sup["metadata"]["verifier_results"]["L2_nli"]["stage"] = "bootstrap"
        with pytest.raises(Exception):
            _build_simulator(
                tmp_path,
                candidates=[bs_sup],
                known_manifests={"bootstrap_manifest_id"},
            )

    elif violation == "missing_manifest_id":
        no_manifest = _make_traj("traj_no_manifest")
        no_manifest["source_manifest_id"] = None
        with pytest.raises(Exception):
            _build_simulator(tmp_path, candidates=[no_manifest])
