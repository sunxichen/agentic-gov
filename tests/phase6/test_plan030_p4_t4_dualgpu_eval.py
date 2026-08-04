"""CPU-only tests for P4-T4 dual-GPU parallel two-arm eval + finalizer.

No CUDA, model load, or subprocess vLLM occurs. Tests combine frozen-schedule
fakes with real harmless subprocesses to exercise production Popen, logging,
timeout, interruption, and process-group cleanup paths.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from phase6.plan030_p4_t3_eval_driver import load_executable_schedules

from phase6 import plan030_p4_t3_live_eval as live_eval
from phase6 import plan030_p4_t3_live_train as live_train
from phase6 import plan030_p4_t3_packet as packet
from phase6 import plan030_p4_t3_pipeline as pipeline

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "phase6/data/plan030_p4_t3_packet_v1"

# Exact owner-pinned continuation pins (P4-T4 shutdown evidence).
TRAIN_RECEIPT_SHA = "2bdfb5c17994a620f3c27f4dceef5327ff9f49ea957fecf263f8028827484b99"
TRAIN_TREE = "29c63bf70549f9709e382ef7e560853ce512afa2a7b05094904c67404e241a99"
TRAIN_REPORT_SELF_SHA = "913fc8192d5aa8826073c4b21be1d0a2610d98b71697f3e295b030ad2c819af4"
MERGE_RECEIPT_SHA = "ad7b71032a7e902eef35c502bca69b1d4cffcfb809b70e0779b799fd5c519f7c"
MERGED_TREE = "a3079a2100ccec2b1ae5e6f5231a529ea4212d9814af5c6df1a28e5d3d9c1f55"
MERGE_REPORT_SELF_SHA = "8abdf499c8261d2ef849f99ffff79e3d4deeacee60beed515aa93322c0b5f0a0"
ATTEMPT1_TREE = "f45e493601ab0845c1ab5ae531cbab3978935bf703e5643fbb9eb33408a2084c"
IMPLEMENTATION_COMMIT = "96d64fe74481f0bb5db56a0518b9747050d3ec8a"


@pytest.fixture(scope="module")
def freeze_pins() -> dict[str, str]:
    if not (DATA / "packet_freeze.json").is_file():
        pytest.skip("packet not materialized")
    fr = packet.read_json(DATA / "packet_freeze.json")
    return {
        "freeze": str(fr["freeze_contract_sha256"]),
        "comp": packet.file_sha256(DATA / "training_composition_480.jsonl"),
    }


@pytest.fixture(autouse=True)
def _clear_injectables() -> Any:
    yield
    live_train.set_runtime_gate_impl(None)
    live_train.set_run_root_bind_impl(None)
    live_eval.set_live_eval_backend_factory(None)
    live_eval.set_eval_runtime_gate_impl(None)
    live_eval.set_identity_bundle_impl(None)
    live_eval.set_arm_worker_runner_impl(None)
    live_eval.set_arm_executor_impl(None)
    live_eval.set_git_head_resolver(None)


def _install_cpu_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_runtime_gate(**kwargs: Any) -> dict[str, Any]:
        return {"status": "RUNTIME_GATE_PASS_TEST", "phase": kwargs.get("phase"), "cuda": False}

    def fake_identity(**kwargs: Any) -> dict[str, Any]:
        return {"status": "IDENTITY_BUNDLE_FAKE"}

    live_train.set_runtime_gate_impl(fake_runtime_gate)
    live_eval.set_eval_runtime_gate_impl(fake_runtime_gate)
    live_eval.set_identity_bundle_impl(fake_identity)
    live_train.set_run_root_bind_impl(lambda **kwargs: Path(kwargs["run_root"]))
    monkeypatch.setenv(live_train.OWNER_APPROVAL_ENV, "1")
    monkeypatch.setenv(live_train.OWNER_LAUNCH_ENV, "1")


def _write_fake_train_report(run_root: Path, freeze_pins: dict[str, str]) -> tuple[str, str]:
    report = {
        "program": packet.PROGRAM_ID,
        "freeze_contract_sha256": freeze_pins["freeze"],
        "composition_sha256": freeze_pins["comp"],
        "receipt_sha256": TRAIN_RECEIPT_SHA,
        "report_sha256": TRAIN_REPORT_SELF_SHA,
        "train_result": {
            "checkpoint_label": "C15-FWRP2",
            "checkpoint_tree_sha256": TRAIN_TREE,
            "adapter_tree_sha256": TRAIN_TREE,
            "adapter_path": str(run_root / "checkpoints" / "C15-FWRP2"),
            "checkpoint_dir": str(run_root / "checkpoints" / "C15-FWRP2"),
            "row_count": 480,
            "optimizer_steps": 240,
            "sft_executed": True,
            "model_load": True,
        },
    }
    path = run_root / "train" / "train_driver_report.json"
    packet.write_json(path, report)
    return packet.file_sha256(path), TRAIN_REPORT_SELF_SHA


def _write_fake_merge_report(
    run_root: Path,
    freeze_pins: dict[str, str],
    *,
    merged_tree: str = MERGED_TREE,
    receipt_sha256: str = MERGE_RECEIPT_SHA,
) -> tuple[str, str]:
    report = {
        "program": packet.PROGRAM_ID,
        "merge_executed": True,
        "adapter": {
            "path": str(run_root / "checkpoints" / "C15-FWRP2"),
            "tree_sha256": TRAIN_TREE,
        },
        "merged": {
            "path": str(run_root / "merged" / "C15-FWRP2"),
            "tree_sha256": merged_tree,
        },
        "freeze_contract_sha256": freeze_pins["freeze"],
        "composition_sha256": freeze_pins["comp"],
        "receipt_sha256": receipt_sha256,
        "report_sha256": MERGE_REPORT_SELF_SHA,
    }
    path = run_root / "merged" / "merge_report.json"
    packet.write_json(path, report)
    return packet.file_sha256(path), MERGE_REPORT_SELF_SHA


def _fake_dualgpu_receipt(
    *,
    freeze_sha: str,
    comp_sha: str,
    run_root: Path,
    train_report_file_sha: str,
    merge_report_file_sha: str,
    merged_tree: str = MERGED_TREE,
    **overrides: Any,
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "document_type": "ORCHESTRATOR_RECORDED_OWNER_P4_T3_GPU_C_EXECUTION_AUTHORIZATION_RECEIPT",
        "task_id": "P4-T3",
        "program": packet.PROGRAM_ID,
        "execution_authorized": True,
        "owner_compute_approved": True,
        "continuation_authorized": True,
        "eval_finalize_only": True,
        "freeze_contract_sha256": freeze_sha,
        "composition_sha256": comp_sha,
        "row_count": 480,
        "optimizer_steps": 240,
        "batch_size": 2,
        "shuffle": False,
        "num_epochs": 1,
        "learning_rate": 5e-6,
        "starting_checkpoint_label": "C15",
        "output_checkpoint_label": "C15-FWRP2",
        "never_start_from": "C15-FWRP",
        "external_provider_call_budget": 0,
        "grpo_authorized": False,
        "bridge_authorized": False,
        "fresh_retraining_authorized": False,
        "retrain_authorized": False,
        "fresh_remerge_authorized": False,
        "remerge_authorized": False,
        "attempt1_output_admitted": False,
        "attempt1_checkpoint_reuse_authorized": False,
        "episode_concurrency": 8,
        "eval_wall_clock_hours_max": 4.0,
        "implementation_commit": IMPLEMENTATION_COMMIT,
        "run_root": str(run_root),
        "continuation_from_train_receipt_sha256": TRAIN_RECEIPT_SHA,
        "continuation_from_merge_receipt_sha256": MERGE_RECEIPT_SHA,
        "eval": {
            "arms": ["C15", "C15-FWRP2"],
            "execution_mode": live_eval.DUAL_GPU_EXECUTION_MODE,
            "arm_physical_gpu_mapping": {"C15": 0, "C15-FWRP2": 1},
            "gpu_count": 2,
            "two_card_utilization_plan": (
                "C15 arm worker on physical GPU 0; C15-FWRP2 arm worker on physical "
                "GPU 1; both allocated GPUs used concurrently"
            ),
            "episode_concurrency": 8,
            "per_arm_episodes": 2144,
            "two_arm_episodes": 4288,
            "executable_schedules": 8,
            "formal_heldout_execution_mode": "REPORTING_SUBSET_OF_HARD_VAL",
            "formal_heldout_additional_executions": 0,
        },
        "admitted_train_output": {
            "run_root": str(run_root),
            "checkpoint_label": "C15-FWRP2",
            "checkpoint_tree_sha256": TRAIN_TREE,
            "original_train_receipt_sha256": TRAIN_RECEIPT_SHA,
            "train_driver_report_file_sha256": train_report_file_sha,
            "train_driver_report_self_sha256": TRAIN_REPORT_SELF_SHA,
        },
        "admitted_merge_output": {
            "run_root": str(run_root),
            "merged_label": "C15-FWRP2",
            "merged_tree_sha256": merged_tree,
            "merge_receipt_sha256": MERGE_RECEIPT_SHA,
            "merge_report_file_sha256": merge_report_file_sha,
            "merge_report_self_sha256": MERGE_REPORT_SELF_SHA,
        },
    }
    base.update(overrides)
    return base


def _materialize_fake_merged_dir(tmp_path: Path) -> tuple[Path, str]:
    from phase6.plan030_p3_t6_common import tree_sha256

    merged = tmp_path / "merged_host" / "C15-FWRP2"
    merged.mkdir(parents=True)
    (merged / "model.safetensors").write_bytes(b"fake-merged-weights")
    (merged / "tokenizer.json").write_text("{}", encoding="utf-8")
    return merged, tree_sha256(merged)


# ---------------------------------------------------------------------------
# Worker spec partition / mapping
# ---------------------------------------------------------------------------


def test_worker_specs_exact_partition_and_deterministic_gpu_mapping(tmp_path: Path) -> None:
    specs = live_eval.build_worker_specs(
        eval_root=tmp_path / "eval",
        staging_root=tmp_path / "eval" / "staging",
        data_dir=DATA,
        run_root=tmp_path / "run",
        receipt_path=tmp_path / "receipt.json",
        receipt_sha256="a" * 64,
        merged_path=tmp_path / "merged" / "C15-FWRP2",
        merged_tree_sha256=MERGED_TREE,
        c15_merged_path=Path(live_eval.C15_MERGED_AGENT_PATH),
        train_checkpoint_dir=tmp_path / "checkpoints" / "C15-FWRP2",
        train_checkpoint_tree_sha256=TRAIN_TREE,
        episode_concurrency=8,
        expected_implementation_commit="b" * 40,
        base_env={"PATH": "/usr/bin", "VLLM_WORKER_MULTIPROC_METHOD": "fork"},
    )
    assert [s["arm"] for s in specs] == ["C15", "C15-FWRP2"]
    c15, fwrp2 = specs
    assert c15["physical_gpu"] == 0 and fwrp2["physical_gpu"] == 1
    assert c15["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert fwrp2["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert c15["schedule_keys"] == list(live_eval.ARM_SCHEDULE_KEYS["C15"])
    assert fwrp2["schedule_keys"] == list(live_eval.ARM_SCHEDULE_KEYS["C15-FWRP2"])
    assert c15["schedule_keys"] + fwrp2["schedule_keys"] == list(packet.EXECUTABLE_SCHEDULE_KEYS)
    assert not set(c15["schedule_keys"]) & set(fwrp2["schedule_keys"])
    assert c15["tmpdir"] == "/tmp/p4c-aaaaaaaa-c15"
    assert fwrp2["tmpdir"] == "/tmp/p4c-aaaaaaaa-c15_fwrp2"
    for spec in specs:
        live_eval.assert_worker_tmpdir_safe(spec["tmpdir"])
        cmd = spec["command"]
        assert "--arm-worker" in cmd and spec["arm"] in cmd
        assert "--cuda-visible-devices" in cmd
        assert spec["cuda_visible_devices"] in cmd
        assert "--expected-implementation-commit" in cmd
        assert "b" * 40 in cmd
        assert spec["expected_implementation_commit"] == "b" * 40
        assert spec["env"]["TMPDIR"] == spec["tmpdir"]
        assert spec["env"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
        # Forced to spawn even when the parent environment presets fork.
        assert spec["env"]["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"


def test_worker_tmpdir_length_validation() -> None:
    live_eval.assert_worker_tmpdir_safe("/tmp/p4c-ad7b7103-c15")
    live_eval.assert_worker_tmpdir_safe("/tmp/p4c-ad7b7103-c15_fwrp2")
    with pytest.raises(packet.P4T3Error, match="absolute"):
        live_eval.assert_worker_tmpdir_safe("relative/tmp")
    with pytest.raises(packet.P4T3Error, match="too long"):
        live_eval.assert_worker_tmpdir_safe("/tmp/" + "x" * 40)
    with pytest.raises(packet.P4T3Error, match="required"):
        live_eval.assert_worker_tmpdir_safe("")


# ---------------------------------------------------------------------------
# Receipt gate: wrong/missing GPU mapping and continuation rejections
# ---------------------------------------------------------------------------


def _gate_receipt(freeze_pins: dict[str, str], run_root: Path) -> dict[str, Any]:
    return _fake_dualgpu_receipt(
        freeze_sha=freeze_pins["freeze"],
        comp_sha=freeze_pins["comp"],
        run_root=run_root,
        train_report_file_sha="0" * 64,
        merge_report_file_sha="1" * 64,
    )


def _gate_kwargs(freeze_pins: dict[str, str], run_root: Path) -> dict[str, Any]:
    return {
        "freeze_contract_sha256": freeze_pins["freeze"],
        "composition_sha256_value": freeze_pins["comp"],
        "run_root": run_root,
        "episode_concurrency": 8,
        "train_checkpoint_tree_sha256": TRAIN_TREE,
        "merged_tree_sha256": MERGED_TREE,
        "expected_implementation_commit": IMPLEMENTATION_COMMIT,
    }


def test_dualgpu_receipt_gate_accepts_exact_receipt(
    freeze_pins: dict[str, str], tmp_path: Path
) -> None:
    receipt = _gate_receipt(freeze_pins, tmp_path)
    gate = live_eval.validate_dualgpu_eval_receipt(receipt, **_gate_kwargs(freeze_pins, tmp_path))
    assert gate["status"] == "RECEIPT_VALID_FOR_DUAL_GPU_PARALLEL_EVAL"
    assert gate["arm_physical_gpu_mapping"] == {"C15": 0, "C15-FWRP2": 1}
    assert gate["original_train_receipt_sha256"] == TRAIN_RECEIPT_SHA
    assert gate["merge_receipt_sha256"] == MERGE_RECEIPT_SHA
    assert gate["implementation_commit"] == IMPLEMENTATION_COMMIT


@pytest.mark.parametrize(
    "mutate",
    [
        "mapping_swapped",
        "mapping_missing",
        "eval_block_missing",
        "single_card_execution",
        "serial_execution_mode",
        "eval_concurrency_4",
        "top_concurrency_4",
        "retrain_enabled",
        "fresh_retrain_enabled",
        "remerge_enabled",
        "fresh_remerge_enabled",
        "attempt1_admitted",
        "attempt1_tree_admitted",
        "merged_tree_mismatch",
        "bad_implementation_commit",
        "merge_admitted_missing",
        "utilization_plan_missing",
        "gpu_count_1",
        "scope_not_eval_finalize",
        "top_train_receipt_mismatch",
        "top_merge_receipt_mismatch",
    ],
)
def test_dualgpu_receipt_gate_rejections(
    freeze_pins: dict[str, str], tmp_path: Path, mutate: str
) -> None:
    receipt = _gate_receipt(freeze_pins, tmp_path)
    if mutate == "mapping_swapped":
        receipt["eval"]["arm_physical_gpu_mapping"] = {"C15": 1, "C15-FWRP2": 0}
    elif mutate == "mapping_missing":
        del receipt["eval"]["arm_physical_gpu_mapping"]
    elif mutate == "eval_block_missing":
        del receipt["eval"]
    elif mutate == "single_card_execution":
        receipt["eval"]["single_card_execution"] = True
    elif mutate == "serial_execution_mode":
        receipt["eval"]["execution_mode"] = "SERIAL_TWO_ARM_SINGLE_PROCESS"
    elif mutate == "eval_concurrency_4":
        receipt["eval"]["episode_concurrency"] = 4
    elif mutate == "top_concurrency_4":
        receipt["episode_concurrency"] = 4
    elif mutate == "retrain_enabled":
        receipt["retrain_authorized"] = True
    elif mutate == "fresh_retrain_enabled":
        receipt["fresh_retraining_authorized"] = True
    elif mutate == "remerge_enabled":
        receipt["remerge_authorized"] = True
    elif mutate == "fresh_remerge_enabled":
        receipt["fresh_remerge_authorized"] = True
    elif mutate == "attempt1_admitted":
        receipt["attempt1_output_admitted"] = True
    elif mutate == "attempt1_tree_admitted":
        receipt["admitted_train_output"]["checkpoint_tree_sha256"] = ATTEMPT1_TREE
    elif mutate == "merged_tree_mismatch":
        receipt["admitted_merge_output"]["merged_tree_sha256"] = "9" * 64
    elif mutate == "bad_implementation_commit":
        receipt["implementation_commit"] = "0" * 40
    elif mutate == "merge_admitted_missing":
        del receipt["admitted_merge_output"]
    elif mutate == "utilization_plan_missing":
        receipt["eval"]["two_card_utilization_plan"] = "  "
    elif mutate == "gpu_count_1":
        receipt["eval"]["gpu_count"] = 1
    elif mutate == "scope_not_eval_finalize":
        receipt["eval_finalize_only"] = False
    elif mutate == "top_train_receipt_mismatch":
        receipt["continuation_from_train_receipt_sha256"] = "8" * 64
    elif mutate == "top_merge_receipt_mismatch":
        receipt["continuation_from_merge_receipt_sha256"] = "7" * 64
    with pytest.raises(packet.P4T3Error):
        live_eval.validate_dualgpu_eval_receipt(receipt, **_gate_kwargs(freeze_pins, tmp_path))


@pytest.mark.parametrize("field", ["train", "merge"])
def test_dualgpu_receipt_gate_rejects_actual_report_self_hash_mismatch(
    freeze_pins: dict[str, str], tmp_path: Path, field: str
) -> None:
    train_path = tmp_path / "train" / "train_driver_report.json"
    merge_path = tmp_path / "merged" / "merge_report.json"
    packet.write_json(train_path, {"report_sha256": TRAIN_REPORT_SELF_SHA})
    packet.write_json(merge_path, {"report_sha256": MERGE_REPORT_SELF_SHA})
    receipt = _fake_dualgpu_receipt(
        freeze_sha=freeze_pins["freeze"],
        comp_sha=freeze_pins["comp"],
        run_root=tmp_path,
        train_report_file_sha=packet.file_sha256(train_path),
        merge_report_file_sha=packet.file_sha256(merge_path),
    )
    if field == "train":
        receipt["admitted_train_output"]["train_driver_report_self_sha256"] = "6" * 64
    else:
        receipt["admitted_merge_output"]["merge_report_self_sha256"] = "5" * 64
    with pytest.raises(packet.P4T3Error, match="self-hash mismatch"):
        live_eval.validate_dualgpu_eval_receipt(
            receipt,
            **_gate_kwargs(freeze_pins, tmp_path),
            train_report_path=train_path,
            merge_report_path=merge_path,
        )


# ---------------------------------------------------------------------------
# Arm worker environment gates (no executor reached)
# ---------------------------------------------------------------------------


def _worker_kwargs(tmp_path: Path) -> dict[str, Any]:
    return {
        "arm": "C15",
        "staging_dir": tmp_path / "staging",
        "data_dir": DATA,
        "run_root": tmp_path,
        "receipt_path": tmp_path / "receipt.json",
        "receipt_sha256": "0" * 64,
        "cuda_visible_devices": "0",
        "worker_tmpdir": "/tmp/p4c-00000000-c15",
        "merged_path": tmp_path,
        "merged_tree_sha256": "0" * 64,
        "c15_merged_path": tmp_path,
        "episode_concurrency": 8,
        "expected_implementation_commit": IMPLEMENTATION_COMMIT,
    }


_SPAWN_ENV = {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"}


def test_arm_worker_rejects_wrong_cuda_visibility(tmp_path: Path) -> None:
    kwargs = _worker_kwargs(tmp_path)
    kwargs["environ"] = {
        "CUDA_VISIBLE_DEVICES": "1",
        "TMPDIR": "/tmp/p4c-00000000-c15",
        **_SPAWN_ENV,
    }
    with pytest.raises(packet.P4T3Error, match="CUDA_VISIBLE_DEVICES"):
        live_eval.run_arm_worker(**kwargs)


def test_arm_worker_rejects_wrong_gpu_pin_argument(tmp_path: Path) -> None:
    kwargs = _worker_kwargs(tmp_path)
    kwargs["cuda_visible_devices"] = "1"
    kwargs["environ"] = {
        "CUDA_VISIBLE_DEVICES": "1",
        "TMPDIR": "/tmp/p4c-00000000-c15",
        **_SPAWN_ENV,
    }
    with pytest.raises(packet.P4T3Error, match="physical GPU 0"):
        live_eval.run_arm_worker(**kwargs)


def test_arm_worker_rejects_tmpdir_mismatch(tmp_path: Path) -> None:
    kwargs = _worker_kwargs(tmp_path)
    kwargs["environ"] = {"CUDA_VISIBLE_DEVICES": "0", "TMPDIR": "/tmp/other", **_SPAWN_ENV}
    with pytest.raises(packet.P4T3Error, match="TMPDIR"):
        live_eval.run_arm_worker(**kwargs)


def test_arm_worker_rejects_non_spawn_multiproc(tmp_path: Path) -> None:
    kwargs = _worker_kwargs(tmp_path)
    kwargs["environ"] = {
        "CUDA_VISIBLE_DEVICES": "0",
        "TMPDIR": "/tmp/p4c-00000000-c15",
        "VLLM_WORKER_MULTIPROC_METHOD": "fork",
    }
    with pytest.raises(packet.P4T3Error, match="spawn"):
        live_eval.run_arm_worker(**kwargs)


def test_arm_worker_rejects_commit_mismatch_vs_checkout(tmp_path: Path) -> None:
    kwargs = _worker_kwargs(tmp_path)
    kwargs["expected_implementation_commit"] = "0" * 40
    kwargs["environ"] = {
        "CUDA_VISIBLE_DEVICES": "0",
        "TMPDIR": "/tmp/p4c-00000000-c15",
        **_SPAWN_ENV,
    }
    live_eval.set_git_head_resolver(lambda: IMPLEMENTATION_COMMIT)
    with pytest.raises(packet.P4T3Error, match="checkout HEAD"):
        live_eval.run_arm_worker(**kwargs)


# ---------------------------------------------------------------------------
# Freshness preflight / quarantine-before-start
# ---------------------------------------------------------------------------


def test_fresh_eval_destination_quarantine_fail_closed(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    eval_root = run_root / "eval"
    eval_root.mkdir(parents=True)
    rows = [{"episode_id": "x1", "k": 8}, {"episode_id": "x2", "k": 8}]
    packet.write_jsonl(eval_root / "c15_probe48_episodes.jsonl", rows)
    packet.write_json(eval_root / "c15_probe48_panel_manifest.json", {"episode_count": 2})
    packet.write_json(eval_root / "eval_driver_report.json", {"status": "PARTIAL"})
    # Unknown/gate/log files must also be preserved by whole-dir quarantine.
    packet.write_json(eval_root / "runtime_identity_gate.json", {"status": "OLD_GATE"})
    (eval_root / "logs").mkdir()
    (eval_root / "logs" / "worker_c15.log").write_text("old log\n", encoding="utf-8")

    with pytest.raises(packet.P4T3Error, match="quarantine-before-start"):
        live_eval.assert_fresh_eval_destination(eval_root=eval_root, run_root=run_root)
    # Nothing moved on refusal.
    assert (eval_root / "c15_probe48_episodes.jsonl").is_file()

    report = live_eval.assert_fresh_eval_destination(
        eval_root=eval_root, run_root=run_root, quarantine_existing=True
    )
    assert report["status"] == "QUARANTINE_BEFORE_START_EXECUTED"
    assert report["file_count"] == 5
    qdir = Path(report["quarantine_dir"])
    moved = qdir / "eval" / "c15_probe48_episodes.jsonl"
    assert moved.is_file()
    assert (qdir / "eval" / "runtime_identity_gate.json").is_file()
    assert (qdir / "eval" / "logs" / "worker_c15.log").is_file()
    manifest = packet.read_json(qdir / "quarantine_manifest.json")
    entry = next(e for e in manifest["entries"] if e["relpath"] == "c15_probe48_episodes.jsonl")
    assert entry["rows"] == 2
    assert entry["sha256"] == packet.file_sha256(moved)
    # Whole prior eval directory moved atomically.
    assert not eval_root.exists()

    fresh = live_eval.assert_fresh_eval_destination(eval_root=eval_root, run_root=run_root)
    assert fresh["status"] == "FRESH_EMPTY_EVAL_DESTINATION"
    # A later interrupted attempt gets a distinct additive quarantine directory.
    eval_root.mkdir(parents=True)
    packet.write_jsonl(eval_root / "c15_probe48_episodes.jsonl", rows)
    second = live_eval.assert_fresh_eval_destination(
        eval_root=eval_root, run_root=run_root, quarantine_existing=True
    )
    second_qdir = Path(second["quarantine_dir"])
    assert second_qdir != qdir
    assert second_qdir.is_dir()
    assert qdir.is_dir()
    assert (second_qdir / "eval" / "c15_probe48_episodes.jsonl").is_file()


# ---------------------------------------------------------------------------
# Fake arm worker runner (test seam)
# ---------------------------------------------------------------------------


class _FakeHandle:
    def __init__(self) -> None:
        self._done = threading.Event()
        self._rc: int | None = None
        self.terminated = False
        self._thread: threading.Thread | None = None

    def start(self, fn: Any) -> None:
        def _run() -> None:
            try:
                self._rc = int(fn())
            except Exception:
                self._rc = 1
            finally:
                self._done.set()

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()

    def poll(self) -> int | None:
        return self._rc if self._done.is_set() else None

    def wait(self) -> int:
        self._done.wait(timeout=180)
        return int(self._rc if self._rc is not None else 1)

    def terminate(self) -> None:
        self.terminated = True


def _synthetic_arm_executor(
    *,
    arm: str,
    arm_schedules: Any,
    catalog: Any,
    staging_dir: Path,
    episode_concurrency: int,
    agent_path: Path,
    require_cuda: bool,
) -> None:
    live_eval.run_arm_schedules(
        schedules=arm_schedules,
        backend=live_eval.synthetic_outcome_for_row,
        out_root=Path(staging_dir),
        episode_concurrency=episode_concurrency,
    )


def _execute_spec_in_thread(spec: dict[str, Any]) -> int:
    live_eval.run_arm_worker(
        arm=spec["arm"],
        staging_dir=Path(spec["staging_dir"]),
        data_dir=Path(spec["data_dir"]),
        run_root=Path(spec["run_root"]),
        receipt_path=Path(spec["receipt_path"]),
        receipt_sha256=spec["receipt_sha256"],
        cuda_visible_devices=spec["cuda_visible_devices"],
        worker_tmpdir=spec["tmpdir"],
        merged_path=Path(spec["merged_path"]),
        merged_tree_sha256=spec["merged_tree_sha256"],
        c15_merged_path=Path(spec["c15_merged_path"]),
        train_checkpoint_dir=(
            Path(spec["train_checkpoint_dir"]) if spec["train_checkpoint_dir"] else None
        ),
        train_checkpoint_tree_sha256=spec["train_checkpoint_tree_sha256"],
        episode_concurrency=spec["episode_concurrency"],
        expected_implementation_commit=spec["expected_implementation_commit"],
        environ=spec["env"],
    )
    return 0


def _make_fake_runner(
    *,
    barrier: threading.Barrier | None = None,
    launch_log: list[str] | None = None,
    fail_arm: str | None = None,
    block_until_terminate_for: str | None = None,
    handles: list[_FakeHandle] | None = None,
) -> Any:
    def runner(spec: dict[str, Any]) -> _FakeHandle:
        handle = _FakeHandle()
        if handles is not None:
            handles.append(handle)

        def work() -> int:
            if launch_log is not None:
                launch_log.append(spec["arm"])
            if barrier is not None:
                barrier.wait(timeout=120)
            if fail_arm == spec["arm"]:
                return 1
            if block_until_terminate_for == spec["arm"]:
                deadline = time.time() + 60
                while not handle.terminated and time.time() < deadline:
                    time.sleep(0.01)
                return -15 if handle.terminated else 0
            return _execute_spec_in_thread(spec)

        handle.start(work)
        return handle

    return runner


def _dual_eval_fixture(
    freeze_pins: dict[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    _install_cpu_gates(monkeypatch)
    live_eval.set_arm_executor_impl(_synthetic_arm_executor)
    run_root = tmp_path / "run"
    merged, merged_tree = _materialize_fake_merged_dir(tmp_path)
    train_file_sha, _ = _write_fake_train_report(run_root, freeze_pins)
    merge_file_sha, _ = _write_fake_merge_report(run_root, freeze_pins, merged_tree=merged_tree)
    adapter = run_root / "checkpoints" / "C15-FWRP2"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    commit = live_eval.resolve_implementation_commit()
    receipt = _fake_dualgpu_receipt(
        freeze_sha=freeze_pins["freeze"],
        comp_sha=freeze_pins["comp"],
        run_root=run_root,
        train_report_file_sha=train_file_sha,
        merge_report_file_sha=merge_file_sha,
        merged_tree=merged_tree,
        implementation_commit=commit,
    )
    receipt_path = tmp_path / "owner_receipt.json"
    packet.write_json(receipt_path, receipt)
    worker_tmp_root = tempfile.mkdtemp(prefix="p4-", dir="/tmp")
    return {
        "run_root": run_root,
        "merged": merged,
        "merged_tree": merged_tree,
        "adapter": adapter,
        "receipt": receipt,
        "receipt_path": receipt_path,
        "receipt_sha256": packet.file_sha256(receipt_path),
        "worker_tmp_root": worker_tmp_root,
        "commit": commit,
    }


def test_dualgpu_parallel_eval_barrier_partition_and_canonical_order(
    freeze_pins: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _dual_eval_fixture(freeze_pins, tmp_path, monkeypatch)
    barrier = threading.Barrier(2)
    launch_log: list[str] = []
    live_eval.set_arm_worker_runner_impl(_make_fake_runner(barrier=barrier, launch_log=launch_log))
    try:
        report = live_eval.run_live_eval(
            data_dir=DATA,
            run_root=fx["run_root"],
            receipt=fx["receipt"],
            receipt_sha256=fx["receipt_sha256"],
            receipt_path=fx["receipt_path"],
            train_checkpoint_tree_sha256=TRAIN_TREE,
            train_checkpoint_dir=fx["adapter"],
            merged_path=fx["merged"],
            merged_tree_sha256=fx["merged_tree"],
            cpu_dry_run=False,
            require_launch=True,
            expected_implementation_commit=fx["commit"],
            worker_tmp_root=fx["worker_tmp_root"],
        )
    finally:
        shutil.rmtree(fx["worker_tmp_root"], ignore_errors=True)
    # True concurrent launch: both workers reached the barrier before either ran.
    assert sorted(launch_log) == ["C15", "C15-FWRP2"]
    assert report["status"] == "LIVE_EVAL_OK"
    assert report["episode_counts"]["total"] == 4288
    assert report["episode_counts"]["unique_episode_ids"] == 4288
    assert report["episode_concurrency"] == 8
    dual = report["dual_gpu_execution"]
    assert dual["execution_mode"] == live_eval.DUAL_GPU_EXECUTION_MODE
    assert dual["arm_physical_gpu_mapping"] == {"C15": 0, "C15-FWRP2": 1}
    assert dual["workers"] == 2
    assert dual["retrain"] is False and dual["remerge"] is False
    assert dual["destination_preflight"]["status"] == "FRESH_EMPTY_EVAL_DESTINATION"
    assert [w["returncode"] for w in dual["worker_results"]] == [0, 0]

    # Deterministic canonical 8-file order + exact frozen episode order/hashes.
    eval_root = fx["run_root"] / "eval"
    schedules = load_executable_schedules(data_dir=DATA)
    all_ids: list[str] = []
    for key in packet.EXECUTABLE_SCHEDULE_KEYS:
        rows = packet.read_jsonl(eval_root / f"{key}_episodes.jsonl")
        frozen = schedules[key]
        assert [r["episode_id"] for r in rows] == [r["episode_id"] for r in frozen]
        assert [r["episode_row_sha256"] for r in rows] == [r["episode_row_sha256"] for r in frozen]
        all_ids.extend(r["episode_id"] for r in rows)
        manifest = packet.read_json(eval_root / f"{key}_panel_manifest.json")
        assert manifest["episode_count"] == len(frozen)
    expected_ids = [
        r["episode_id"] for key in packet.EXECUTABLE_SCHEDULE_KEYS for r in schedules[key]
    ]
    assert all_ids == expected_ids
    assert len(set(all_ids)) == 4288
    per_arm = sum(
        1
        for key in packet.EXECUTABLE_SCHEDULE_KEYS
        if key.startswith("c15_") and not key.startswith("c15_fwrp2")
    )
    assert per_arm == 4
    assert (eval_root / "dual_gpu_receipt_gate.json").is_file()
    assert (eval_root / "eval_driver_report.json").is_file()
    # Staging preserved after success.
    assert (eval_root / "staging" / "c15" / "worker_manifest.json").is_file()
    assert (eval_root / "staging" / "c15_fwrp2" / "worker_manifest.json").is_file()


def test_dualgpu_sibling_failure_terminates_and_publishes_nothing(
    freeze_pins: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _dual_eval_fixture(freeze_pins, tmp_path, monkeypatch)
    handles: list[_FakeHandle] = []
    live_eval.set_arm_worker_runner_impl(
        _make_fake_runner(
            fail_arm="C15",
            block_until_terminate_for="C15-FWRP2",
            handles=handles,
        )
    )
    try:
        with pytest.raises(packet.P4T3Error, match="canonical eval NOT published"):
            live_eval.run_live_eval(
                data_dir=DATA,
                run_root=fx["run_root"],
                receipt=fx["receipt"],
                receipt_sha256=fx["receipt_sha256"],
                receipt_path=fx["receipt_path"],
                train_checkpoint_tree_sha256=TRAIN_TREE,
                train_checkpoint_dir=fx["adapter"],
                merged_path=fx["merged"],
                merged_tree_sha256=fx["merged_tree"],
                cpu_dry_run=False,
                require_launch=True,
                worker_tmp_root=fx["worker_tmp_root"],
            )
    finally:
        shutil.rmtree(fx["worker_tmp_root"], ignore_errors=True)
    # Sibling was terminated.
    assert len(handles) == 2
    assert handles[1].terminated is True
    # No partial canonical publication.
    eval_root = fx["run_root"] / "eval"
    assert not list(eval_root.glob("*_episodes.jsonl"))
    assert not list(eval_root.glob("*_panel_manifest.json"))
    assert not (eval_root / "eval_driver_report.json").exists()
    # Staging + worker dirs preserved for forensics.
    assert (eval_root / "staging").is_dir()


def test_dualgpu_rejects_preexisting_partial_panel_without_quarantine(
    freeze_pins: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _dual_eval_fixture(freeze_pins, tmp_path, monkeypatch)
    eval_root = fx["run_root"] / "eval"
    eval_root.mkdir(parents=True, exist_ok=True)
    # Simulated quarantined-style leftover (384-row partial panel shape).
    packet.write_jsonl(
        eval_root / "c15_probe48_episodes.jsonl",
        [{"episode_id": f"stale-{i}", "k": 8} for i in range(3)],
    )
    live_eval.set_arm_worker_runner_impl(_make_fake_runner())
    try:
        with pytest.raises(packet.P4T3Error, match="quarantine-before-start"):
            live_eval.run_live_eval(
                data_dir=DATA,
                run_root=fx["run_root"],
                receipt=fx["receipt"],
                receipt_sha256=fx["receipt_sha256"],
                receipt_path=fx["receipt_path"],
                train_checkpoint_tree_sha256=TRAIN_TREE,
                train_checkpoint_dir=fx["adapter"],
                merged_path=fx["merged"],
                merged_tree_sha256=fx["merged_tree"],
                cpu_dry_run=False,
                require_launch=True,
                worker_tmp_root=fx["worker_tmp_root"],
            )
    finally:
        shutil.rmtree(fx["worker_tmp_root"], ignore_errors=True)
    assert not (eval_root / "eval_driver_report.json").exists()
    assert not (eval_root / "staging").exists()


# ---------------------------------------------------------------------------
# Three-stage receipt chain finalizer
# ---------------------------------------------------------------------------


def _build_three_stage(
    freeze_pins: dict[str, str],
    root: Path,
    *,
    receipt_mut: Any = None,
    eval_mut: Any = None,
    merge_report_receipt: str = MERGE_RECEIPT_SHA,
) -> tuple[Path, Path, str]:
    run_root = root / "run"
    train_file_sha, _ = _write_fake_train_report(run_root, freeze_pins)
    merge_file_sha, _ = _write_fake_merge_report(
        run_root, freeze_pins, receipt_sha256=merge_report_receipt
    )
    receipt = _fake_dualgpu_receipt(
        freeze_sha=freeze_pins["freeze"],
        comp_sha=freeze_pins["comp"],
        run_root=run_root,
        train_report_file_sha=train_file_sha,
        merge_report_file_sha=merge_file_sha,
    )
    if receipt_mut is not None:
        receipt_mut(receipt)
    receipt_path = root / "owner_receipt.json"
    packet.write_json(receipt_path, receipt)
    bound = packet.file_sha256(receipt_path)
    eval_report: dict[str, Any] = {
        "program": packet.PROGRAM_ID,
        "freeze_contract_sha256": freeze_pins["freeze"],
        "composition_sha256": freeze_pins["comp"],
        "receipt_sha256": bound,
        "train_adapter_tree_sha256": TRAIN_TREE,
        "adapter_path": str(run_root / "checkpoints" / "C15-FWRP2"),
        "merged_tree_sha256": MERGED_TREE,
        "merged_path": str(run_root / "merged" / "C15-FWRP2"),
        "episode_counts": {"total": 4288, "per_arm": 2144, "unique_episode_ids": 4288},
        "formal_heldout_escalate_v2": {
            "execution_mode": packet.FORMAL_HELDOUT_EXECUTION_MODE,
            "additional_executions": 0,
        },
        "k8_executed": True,
        "model_load": True,
        "report_sha256": "2" * 64,
        "dual_gpu_execution": {
            "execution_mode": live_eval.DUAL_GPU_EXECUTION_MODE,
            "arm_physical_gpu_mapping": {"C15": 0, "C15-FWRP2": 1},
            "workers": 2,
            "per_arm_episode_concurrency": 8,
            "per_arm_episodes": 2144,
            "implementation_commit": IMPLEMENTATION_COMMIT,
            "wall_clock_seconds_budget": 14400.0,
            "retrain": False,
            "remerge": False,
        },
    }
    if eval_mut is not None:
        eval_mut(eval_report)
    packet.write_json(run_root / "eval" / "eval_driver_report.json", eval_report)
    return run_root, receipt_path, bound


def test_pipeline_accepts_exact_three_stage_receipt_chain(
    freeze_pins: dict[str, str], tmp_path: Path
) -> None:
    run_root, receipt_path, bound = _build_three_stage(freeze_pins, tmp_path)
    pack = pipeline.finalize_split_pipeline(
        run_root=run_root,
        receipt_sha256=bound,
        owner_receipt_path=receipt_path,
        skip_gpu=True,
    )
    assert pack["status"] == "PIPELINE_COMPLETE"
    assert pack["receipt_sha256"] == bound
    assert pack["train_receipt_sha256"] == TRAIN_RECEIPT_SHA
    assert pack["merge_receipt_sha256"] == MERGE_RECEIPT_SHA
    chain = pack["receipt_chain"]
    assert chain["status"] == "AUTHORIZED_THREE_STAGE_RECEIPT_CHAIN"
    assert chain["train_receipt_sha256"] == TRAIN_RECEIPT_SHA
    assert chain["merge_receipt_sha256"] == MERGE_RECEIPT_SHA
    assert chain["continuation_receipt_sha256"] == bound
    assert chain["fresh_retraining_authorized"] is False
    assert chain["fresh_remerge_authorized"] is False
    assert pack["merged_tree_sha256"] == MERGED_TREE
    assert pack["train_checkpoint_tree_sha256"] == TRAIN_TREE
    assert pack["episode_counts"]["total"] == 4288


@pytest.mark.parametrize(
    "case",
    [
        "wrong_merge_receipt_in_report",
        "wrong_merge_report_file_sha",
        "wrong_merged_tree",
        "wrong_run_root",
        "attempt1_admitted",
        "retrain_enabled",
        "remerge_enabled",
        "fresh_remerge_enabled",
        "missing_dual_block",
        "wrong_dual_mapping",
        "wrong_dual_commit",
        "wrong_dual_concurrency",
        "wrong_dual_wall_clock",
        "wrong_eval_receipt",
    ],
)
def test_pipeline_three_stage_rejections(
    freeze_pins: dict[str, str], tmp_path: Path, case: str
) -> None:
    receipt_mut: Any = None
    eval_mut: Any = None
    merge_report_receipt = MERGE_RECEIPT_SHA
    if case == "wrong_merge_receipt_in_report":
        merge_report_receipt = "9" * 64
    elif case == "wrong_merge_report_file_sha":
        receipt_mut = lambda r: r["admitted_merge_output"].update(  # noqa: E731
            {"merge_report_file_sha256": "0" * 64}
        )
    elif case == "wrong_merged_tree":
        receipt_mut = lambda r: r["admitted_merge_output"].update(  # noqa: E731
            {"merged_tree_sha256": "0" * 64}
        )
    elif case == "wrong_run_root":
        receipt_mut = lambda r: r.update({"run_root": "/root/autodl-tmp/runs/other"})  # noqa: E731
    elif case == "attempt1_admitted":
        receipt_mut = lambda r: r.update({"attempt1_output_admitted": True})  # noqa: E731
    elif case == "retrain_enabled":
        receipt_mut = lambda r: r.update({"fresh_retraining_authorized": True})  # noqa: E731
    elif case == "remerge_enabled":
        receipt_mut = lambda r: r.update({"remerge_authorized": True})  # noqa: E731
    elif case == "fresh_remerge_enabled":
        receipt_mut = lambda r: r.update({"fresh_remerge_authorized": True})  # noqa: E731
    elif case == "missing_dual_block":
        eval_mut = lambda e: e.pop("dual_gpu_execution")  # noqa: E731
    elif case == "wrong_dual_mapping":
        eval_mut = lambda e: e["dual_gpu_execution"].update(  # noqa: E731
            {"arm_physical_gpu_mapping": {"C15": 1, "C15-FWRP2": 0}}
        )
    elif case == "wrong_dual_commit":
        eval_mut = lambda e: e["dual_gpu_execution"].update(  # noqa: E731
            {"implementation_commit": "0" * 40}
        )
    elif case == "wrong_dual_concurrency":
        eval_mut = lambda e: e["dual_gpu_execution"].update(  # noqa: E731
            {"per_arm_episode_concurrency": 4}
        )
    elif case == "wrong_dual_wall_clock":
        eval_mut = lambda e: e["dual_gpu_execution"].update(  # noqa: E731
            {"wall_clock_seconds_budget": 7200.0}
        )
    elif case == "wrong_eval_receipt":
        eval_mut = lambda e: e.update({"receipt_sha256": "8" * 64})  # noqa: E731
    run_root, receipt_path, bound = _build_three_stage(
        freeze_pins,
        tmp_path / case,
        receipt_mut=receipt_mut,
        eval_mut=eval_mut,
        merge_report_receipt=merge_report_receipt,
    )
    with pytest.raises(packet.P4T3Error):
        pipeline.finalize_split_pipeline(
            run_root=run_root,
            receipt_sha256=bound,
            owner_receipt_path=receipt_path,
            skip_gpu=True,
        )
    # Fail-closed: no pipeline report published on rejection.
    assert not (run_root / "pipeline_report.json").exists()


def test_parent_remains_cuda_free_and_no_heavy_imports() -> None:
    text = (REPO / "phase6/plan030_p4_t3_live_eval.py").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line[:1].isspace():
            continue
        s = line.strip()
        if not (s.startswith("import ") or s.startswith("from ")):
            continue
        for heavy in ("torch", "peft", "art", "transformers", "vllm"):
            if s.startswith(f"import {heavy}") or s.startswith(f"from {heavy}"):
                raise AssertionError(f"top-level heavy import: {s}")
    # Worker spawns use fresh subprocesses, never fork of an initialized CUDA parent.
    assert "start_new_session=True" in text
    assert "CUDA_VISIBLE_DEVICES" in text


# ---------------------------------------------------------------------------
# Real CPU subprocess tests for the production Popen runner + cleanup (F1/F4)
# ---------------------------------------------------------------------------


def _real_sleep_spec(arm: str, tmp_path: Path, seconds: int, grace: float = 1.0) -> dict[str, Any]:
    return {
        "arm": arm,
        "physical_gpu": 0 if arm == "C15" else 1,
        "log_path": str(tmp_path / f"worker_{arm}.log"),
        "command": [sys.executable, "-c", f"import time; time.sleep({seconds})"],
        "env": {"PATH": os.environ.get("PATH", "/usr/bin")},
        "terminate_grace_seconds": grace,
    }


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_production_runner_executes_real_subprocess_and_logs(tmp_path: Path) -> None:
    spec = {
        "arm": "C15",
        "physical_gpu": 0,
        "log_path": str(tmp_path / "worker_c15.log"),
        "command": [sys.executable, "-c", "import sys; sys.stdout.write('worker-ok\\n')"],
        "env": {"PATH": os.environ.get("PATH", "/usr/bin")},
    }
    handle = live_eval.default_arm_worker_runner(spec)
    rc = handle.wait()
    assert rc == 0
    assert handle.poll() == 0
    assert "worker-ok" in Path(spec["log_path"]).read_text(encoding="utf-8")


def test_production_terminate_kills_process_group_and_grandchild(tmp_path: Path) -> None:
    pidfile = tmp_path / "pids.txt"
    code = (
        "import os, subprocess, time;"
        "g = subprocess.Popen(['sleep', '120']);"
        f"open({str(pidfile)!r}, 'w').write(str(os.getpid()) + ' ' + str(g.pid));"
        "time.sleep(120)"
    )
    spec = {
        "arm": "C15",
        "physical_gpu": 0,
        "log_path": str(tmp_path / "worker_c15.log"),
        "command": [sys.executable, "-c", code],
        "env": {"PATH": os.environ.get("PATH", "/usr/bin")},
        "terminate_grace_seconds": 2.0,
    }
    handle = live_eval.default_arm_worker_runner(spec)
    deadline = time.time() + 15
    while not pidfile.exists() and time.time() < deadline:
        time.sleep(0.05)
    leader_s, grandchild_s = pidfile.read_text(encoding="utf-8").split()
    leader, grandchild = int(leader_s), int(grandchild_s)
    assert _pid_alive(leader) and _pid_alive(grandchild)
    handle.terminate()
    deadline = time.time() + 10
    while time.time() < deadline and (_pid_alive(leader) or _pid_alive(grandchild)):
        time.sleep(0.05)
    assert not _pid_alive(leader), "worker leader survived process-group kill"
    assert not _pid_alive(grandchild), "grandchild survived process-group kill"


def test_production_terminate_kills_ignoring_grandchild_after_leader_exits(
    tmp_path: Path,
) -> None:
    pidfile = tmp_path / "leader_and_ignoring_grandchild.txt"
    grandchild_code = (
        "import os,signal,time;signal.signal(signal.SIGTERM, signal.SIG_IGN);time.sleep(120)"
    )
    code = (
        "import os,subprocess,sys,time;"
        f"g=subprocess.Popen([sys.executable,'-c',{grandchild_code!r}]);"
        f"open({str(pidfile)!r},'w').write(str(os.getpid())+' '+str(g.pid));"
        "time.sleep(120)"
    )
    spec = {
        "arm": "C15",
        "physical_gpu": 0,
        "log_path": str(tmp_path / "worker_c15.log"),
        "command": [sys.executable, "-c", code],
        "env": {"PATH": os.environ.get("PATH", "/usr/bin")},
        "terminate_grace_seconds": 0.3,
    }
    handle = live_eval.default_arm_worker_runner(spec)
    deadline = time.time() + 15
    while not pidfile.exists() and time.time() < deadline:
        time.sleep(0.05)
    leader_s, grandchild_s = pidfile.read_text(encoding="utf-8").split()
    leader, grandchild = int(leader_s), int(grandchild_s)
    assert _pid_alive(leader) and _pid_alive(grandchild)
    time.sleep(0.3)  # let the grandchild install its SIGTERM ignore handler
    handle.terminate()
    deadline = time.time() + 10
    while time.time() < deadline and (_pid_alive(leader) or _pid_alive(grandchild)):
        time.sleep(0.05)
    assert not _pid_alive(leader)
    assert not _pid_alive(grandchild), "ignoring grandchild survived leader exit and group cleanup"


def test_production_terminate_escalates_to_sigkill_for_sigterm_ignorer(tmp_path: Path) -> None:
    code = "import signal, time;signal.signal(signal.SIGTERM, signal.SIG_IGN);time.sleep(120)"
    spec = {
        "arm": "C15",
        "physical_gpu": 0,
        "log_path": str(tmp_path / "worker_c15.log"),
        "command": [sys.executable, "-c", code],
        "env": {"PATH": os.environ.get("PATH", "/usr/bin")},
        "terminate_grace_seconds": 0.3,
    }
    handle = live_eval.default_arm_worker_runner(spec)
    time.sleep(0.5)  # let the child install its SIGTERM handler
    started = time.monotonic()
    handle.terminate()
    elapsed = time.monotonic() - started
    assert elapsed < 15, f"SIGKILL escalation too slow: {elapsed:.1f}s"
    assert handle.poll() is not None


def test_execute_workers_second_spawn_failure_cleans_first(tmp_path: Path) -> None:
    specs = [
        _real_sleep_spec("C15", tmp_path, 120),
        _real_sleep_spec("C15-FWRP2", tmp_path, 120),
    ]
    spawned: list[Any] = []

    def runner(spec: dict[str, Any]) -> Any:
        if len(spawned) == 1:
            raise RuntimeError("injected second-spawn failure")
        handle = live_eval.default_arm_worker_runner(spec)
        spawned.append(handle)
        return handle

    with pytest.raises(RuntimeError, match="injected second-spawn failure"):
        live_eval.execute_dual_gpu_workers(specs, runner=runner, wall_clock_seconds=60)
    assert len(spawned) == 1
    assert spawned[0].poll() is not None, "first worker survived second-spawn failure"


def test_execute_workers_parent_interrupt_cleans_both(tmp_path: Path) -> None:
    specs = [
        _real_sleep_spec("C15", tmp_path, 120),
        _real_sleep_spec("C15-FWRP2", tmp_path, 120),
    ]
    real_handles: list[Any] = []

    class InterruptingHandle:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def poll(self) -> int | None:
            raise KeyboardInterrupt("simulated parent interruption")

        def wait(self) -> int:
            return self._inner.wait()

        def terminate(self) -> None:
            self._inner.terminate()

    def runner(spec: dict[str, Any]) -> Any:
        handle = live_eval.default_arm_worker_runner(spec)
        real_handles.append(handle)
        if len(real_handles) == 1:
            return InterruptingHandle(handle)
        return handle

    with pytest.raises(KeyboardInterrupt):
        live_eval.execute_dual_gpu_workers(specs, runner=runner, wall_clock_seconds=60)
    assert len(real_handles) == 2
    for handle in real_handles:
        assert handle.poll() is not None, "worker survived parent interruption"


def test_execute_workers_timeout_terminates_and_reaps(tmp_path: Path) -> None:
    specs = [
        _real_sleep_spec("C15", tmp_path, 120, grace=1.0),
        _real_sleep_spec("C15-FWRP2", tmp_path, 120, grace=1.0),
    ]
    started = time.monotonic()
    with pytest.raises(packet.P4T3Error, match="wall clock"):
        live_eval.execute_dual_gpu_workers(specs, wall_clock_seconds=0.5)
    elapsed = time.monotonic() - started
    assert elapsed < 60, f"timeout enforcement too slow: {elapsed:.1f}s"


# ---------------------------------------------------------------------------
# Promotion rollback: no partial canonical publication on injected failure
# ---------------------------------------------------------------------------


def test_promotion_rollback_on_injected_copy_failure(tmp_path: Path) -> None:
    staging_root = tmp_path / "staging"
    eval_root = tmp_path / "eval"
    eval_root.mkdir()
    for key in packet.EXECUTABLE_SCHEDULE_KEYS:
        tag = live_eval.ARM_TAGS[live_eval.SCHEDULE_KEY_ARM[key]]
        panel_dir = staging_root / tag
        panel_dir.mkdir(parents=True, exist_ok=True)
        for suffix in (f"{key}_episodes.jsonl", f"{key}_panel_manifest.json"):
            (panel_dir / suffix).write_text("staged\n", encoding="utf-8")
    calls = {"n": 0}

    def bad_copy(src: Path, dst: Path) -> None:
        calls["n"] += 1
        if calls["n"] == 5:
            raise OSError("injected copy failure")
        shutil.copyfile(src, dst)

    with pytest.raises(packet.P4T3Error, match="rolled back"):
        live_eval.promote_staging_to_canonical(
            staging_root=staging_root, eval_root=eval_root, copy_impl=bad_copy
        )
    assert not list(eval_root.glob("*_episodes.jsonl"))
    assert not list(eval_root.glob("*_panel_manifest.json"))
    assert not list(eval_root.glob("*.tmp"))
    # Staging preserved untouched for forensics.
    assert len(list(staging_root.rglob("*_episodes.jsonl"))) == 8
    assert len(list(staging_root.rglob("*_panel_manifest.json"))) == 8


def test_promotion_success_writes_exact_16_canonical_files(tmp_path: Path) -> None:
    staging_root = tmp_path / "staging"
    eval_root = tmp_path / "eval"
    eval_root.mkdir()
    for key in packet.EXECUTABLE_SCHEDULE_KEYS:
        tag = live_eval.ARM_TAGS[live_eval.SCHEDULE_KEY_ARM[key]]
        panel_dir = staging_root / tag
        panel_dir.mkdir(parents=True, exist_ok=True)
        for suffix in (f"{key}_episodes.jsonl", f"{key}_panel_manifest.json"):
            (panel_dir / suffix).write_text("staged\n", encoding="utf-8")
    result = live_eval.promote_staging_to_canonical(staging_root=staging_root, eval_root=eval_root)
    assert result["file_count"] == 16
    assert len(list(eval_root.glob("*_episodes.jsonl"))) == 8
    assert len(list(eval_root.glob("*_panel_manifest.json"))) == 8


# ---------------------------------------------------------------------------
# Exact staging validation: full field comparison, hash recompute, manifest
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def staged_c15(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    if not (DATA / "schedule_manifest.json").is_file():
        pytest.skip("packet not materialized")
    schedules = load_executable_schedules(data_dir=DATA)
    staging = tmp_path_factory.mktemp("staged_c15") / "c15"
    arm_schedules = {k: schedules[k] for k in live_eval.ARM_SCHEDULE_KEYS["C15"]}
    live_eval.run_arm_schedules(
        schedules=arm_schedules,
        backend=live_eval.synthetic_outcome_for_row,
        out_root=staging,
        episode_concurrency=8,
    )
    packet.write_json(
        staging / "worker_manifest.json",
        {
            "status": "ARM_WORKER_OK",
            "arm": "C15",
            "physical_gpu": 0,
            "cuda_visible_devices": "0",
            "tmpdir": "/tmp/p4c-aaaaaaaa-c15",
            "episode_concurrency": 8,
            "per_arm_episodes": 2144,
            "per_schedule": {k: len(v) for k, v in arm_schedules.items()},
            "receipt_gate": "RECEIPT_VALID_FOR_DUAL_GPU_PARALLEL_EVAL",
            "receipt_sha256": "a" * 64,
            "implementation_commit": "b" * 40,
        },
    )
    return {"schedules": schedules, "staging": staging}


def _validate_c15(staged: dict[str, Any], staging: Path) -> None:
    live_eval.validate_arm_staging(
        arm="C15",
        schedules=staged["schedules"],
        staging_dir=staging,
        expected_receipt_sha256="a" * 64,
        expected_episode_concurrency=8,
    )


def test_staging_validation_accepts_exact_staging(staged_c15: dict[str, Any]) -> None:
    result = _validate_c15_result = live_eval.validate_arm_staging(
        arm="C15",
        schedules=staged_c15["schedules"],
        staging_dir=staged_c15["staging"],
        expected_receipt_sha256="a" * 64,
        expected_episode_concurrency=8,
    )
    assert result["total"] == 2144
    assert _validate_c15_result["per_schedule"]["c15_probe48"] == 384


def _tampered_copy(staged_c15: dict[str, Any], tmp_path: Path) -> Path:
    dest = tmp_path / "c15"
    shutil.copytree(staged_c15["staging"], dest)
    return dest


def _rewrite_first_record(path: Path, mutate: Any) -> None:
    rows = packet.read_jsonl(path)
    mutate(rows[0])
    packet.write_jsonl(path, rows)


def test_staging_validation_rejects_task_id_drift(
    staged_c15: dict[str, Any], tmp_path: Path
) -> None:
    staging = _tampered_copy(staged_c15, tmp_path)
    _rewrite_first_record(
        staging / "c15_probe48_episodes.jsonl",
        lambda rec: rec.update({"task_id": "forged-task-id"}),
    )
    with pytest.raises(packet.P4T3Error, match="task_id"):
        _validate_c15(staged_c15, staging)


def test_staging_validation_rejects_record_hash_recompute_mismatch(
    staged_c15: dict[str, Any], tmp_path: Path
) -> None:
    staging = _tampered_copy(staged_c15, tmp_path)
    _rewrite_first_record(
        staging / "c15_probe48_episodes.jsonl",
        lambda rec: rec.update({"strict_success": not rec["strict_success"]}),
    )
    with pytest.raises(packet.P4T3Error, match="record_sha256 recompute mismatch"):
        _validate_c15(staged_c15, staging)


def test_staging_validation_rejects_panel_drift(staged_c15: dict[str, Any], tmp_path: Path) -> None:
    staging = _tampered_copy(staged_c15, tmp_path)
    _rewrite_first_record(
        staging / "c15_probe48_episodes.jsonl",
        lambda rec: rec.update({"panel": "hard_val_v1_prime"}),
    )
    with pytest.raises(packet.P4T3Error, match="panel"):
        _validate_c15(staged_c15, staging)


def test_staging_validation_rejects_worker_manifest_gpu_drift(
    staged_c15: dict[str, Any], tmp_path: Path
) -> None:
    staging = _tampered_copy(staged_c15, tmp_path)
    manifest = packet.read_json(staging / "worker_manifest.json")
    manifest["physical_gpu"] = 1
    packet.write_json(staging / "worker_manifest.json", manifest)
    with pytest.raises(packet.P4T3Error, match="GPU"):
        _validate_c15(staged_c15, staging)


def test_staging_validation_rejects_worker_manifest_receipt_drift(
    staged_c15: dict[str, Any], tmp_path: Path
) -> None:
    staging = _tampered_copy(staged_c15, tmp_path)
    manifest = packet.read_json(staging / "worker_manifest.json")
    manifest["receipt_sha256"] = "9" * 64
    packet.write_json(staging / "worker_manifest.json", manifest)
    with pytest.raises(packet.P4T3Error, match="receipt sha"):
        _validate_c15(staged_c15, staging)


def test_staging_validation_rejects_panel_concurrency_drift(
    staged_c15: dict[str, Any], tmp_path: Path
) -> None:
    staging = _tampered_copy(staged_c15, tmp_path)
    manifest = packet.read_json(staging / "c15_probe48_panel_manifest.json")
    manifest["episode_concurrency"] = 4
    packet.write_json(staging / "c15_probe48_panel_manifest.json", manifest)
    with pytest.raises(packet.P4T3Error, match="concurrency"):
        _validate_c15(staged_c15, staging)
