"""CPU-only tests for P4-T3 launcher correctives + final runtime corrections."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from phase6 import plan030_p4_t3_art_native_train as p4_art
from phase6 import plan030_p4_t3_live_eval as live_eval
from phase6 import plan030_p4_t3_live_train as live_train
from phase6 import plan030_p4_t3_merge as merge
from phase6 import plan030_p4_t3_packet as packet
from phase6 import plan030_p4_t3_pipeline as pipeline
from phase6 import plan030_p4_t3_task_catalog as catalog

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "phase6/data/plan030_p4_t3_packet_v1"
LAUNCHER = REPO / "phase6/cuda-packets/PLAN030-P4-GPUC-FWRP2/launch_gpuc_fwrp2.sh"
TEMPLATE = DATA / "owner_gpu_c_receipt_template.json"
NATIVE_TRAIN_SRC = REPO / "phase6/plan030_p4_t3_art_native_train.py"


def _fake_receipt(*, freeze_sha: str, comp_sha: str, **overrides: Any) -> dict[str, Any]:
    base = {
        "document_type": "ORCHESTRATOR_RECORDED_OWNER_P4_T3_GPU_C_EXECUTION_AUTHORIZATION_RECEIPT",
        "task_id": "P4-T3",
        "program": packet.PROGRAM_ID,
        "execution_authorized": True,
        "owner_compute_approved": True,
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
        "episode_concurrency": 8,
        "c15_identity": {
            "merged_path": live_train.C15_MERGED_AGENT_PATH,
            "served_merged_tree_sha256": merge.C15_BASE_TREE_PIN,
            "lora_rank": 128,
            "lora_alpha": 64,
        },
        "training": {
            "backend": "art_native_train_sft",
            "batch_size": 2,
            "shuffle": False,
            "lr_schedule": "constant_no_warmup",
            "load_in_4bit": False,
            "lora_rank": 128,
            "lora_alpha": 64,
            "lora_dropout": 0.05,
            "optimizer_steps": 240,
            "target_modules": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        },
    }
    base.update(overrides)
    return base


def _install_cpu_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Monkeypatch runtime gates so normal tests remain CPU-safe without host assets."""

    def fake_runtime_gate(**kwargs: Any) -> dict[str, Any]:
        return {"status": "RUNTIME_GATE_PASS_TEST", "phase": kwargs.get("phase"), "cuda": False}

    def fake_identity(**kwargs: Any) -> dict[str, Any]:
        return {
            "status": "IDENTITY_BUNDLE_FAKE",
            "train_checkpoint_tree_sha256": kwargs.get("train_checkpoint_tree_sha256"),
            "merged_tree_sha256": kwargs.get("merged_tree_sha256"),
        }

    live_train.set_runtime_gate_impl(fake_runtime_gate)
    live_eval.set_eval_runtime_gate_impl(fake_runtime_gate)
    live_eval.set_identity_bundle_impl(fake_identity)
    monkeypatch.setenv(live_train.OWNER_APPROVAL_ENV, "1")
    monkeypatch.setenv(live_train.OWNER_LAUNCH_ENV, "1")


@pytest.fixture(autouse=True)
def _clear_injectables() -> Any:
    yield
    live_train.set_live_train_impl(None)
    live_train.set_runtime_gate_impl(None)
    live_train.set_run_root_bind_impl(None)
    live_eval.set_live_eval_backend_factory(None)
    live_eval.set_eval_runtime_gate_impl(None)
    live_eval.set_identity_bundle_impl(None)


@pytest.fixture(scope="module")
def freeze_pins() -> dict[str, str]:
    if not (DATA / "packet_freeze.json").is_file():
        pytest.skip("packet not materialized")
    fr = packet.read_json(DATA / "packet_freeze.json")
    return {
        "freeze": str(fr["freeze_contract_sha256"]),
        "comp": packet.file_sha256(DATA / "training_composition_480.jsonl"),
    }


def test_receipt_template_has_merge_runtime_and_rule3_fields() -> None:
    tmpl = packet.read_json(TEMPLATE)
    assert tmpl["execution_authorized"] is False
    assert tmpl["template"] is True
    assert tmpl["exact_bindings_required"]["row_count"] == 480
    assert tmpl["exact_bindings_required"]["optimizer_steps"] == 240
    assert tmpl["exact_bindings_required"]["unique_eval_tasks"] == 268
    assert tmpl["exact_bindings_required"]["episode_concurrency"] == 8
    assert tmpl["episode_concurrency"] == 8
    assert "merged_output_contract" in tmpl
    assert tmpl["merged_output_contract"]["label"] == "C15-FWRP2"
    assert tmpl["adapter_output_contract"]["path_under_run_root"] == "checkpoints/C15-FWRP2"
    assert "c15_identity" in tmpl
    assert "dual_interpreter_pins" in tmpl
    assert "run_root_binding" in tmpl
    assert tmpl.get("run_root_prefix") or tmpl.get("run_root")
    assert tmpl["training"]["backend"] == "art_native_train_sft"
    assert tmpl["training"]["batch_size"] == 2
    assert tmpl["training"]["optimizer_steps"] == 240


def test_launcher_train_merge_eval_chain_and_rule3() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "plan030_p4_t3_live_train" in text
    assert "plan030_p4_t3_merge" in text
    assert "plan030_p4_t3_live_eval" in text
    assert "plan030_p4_t3_pipeline" in text
    assert "--merged-path" in text
    assert "--merged-tree-sha256" in text
    assert "--train-checkpoint-dir" in text
    assert "MERGE_TIMEOUT_SEC" in text
    assert "plan030_p3_t8_train_driver" not in text
    assert "from phase6.plan030_p3_t8_art_adapter import run_art_native_train_sft" not in text
    assert "run_art_native_train_sft(" not in text
    # Rule-3 binding
    assert "plan030_receipt_binding" in text
    assert "validate-run-root" in text
    assert "resolve-run-root" in text
    assert text.index("live_train") < text.index("plan030_p4_t3_merge")
    assert text.index("plan030_p4_t3_merge") < text.index("live_eval")


def test_forbids_p3_run_art_native_and_p3_config_assert() -> None:
    p4_art.assert_source_forbids_p3_run_art_native()
    live_src = (REPO / "phase6/plan030_p4_t3_live_train.py").read_text(encoding="utf-8")
    assert "from phase6.plan030_p3_t8_art_adapter import run_art_native_train_sft" not in live_src
    assert "run_art_native_train_sft(" not in live_src
    assert "run_p4_art_native_train_sft" in live_src
    native = NATIVE_TRAIN_SRC.read_text(encoding="utf-8")
    assert "assert_p4_train_sft_config_bindings" in native
    # No executable import of the P3 assert (returns optimizer_steps=144).
    for ln in native.splitlines():
        if ln.lstrip().startswith("#"):
            continue
        if "import" in ln and "assert_train_sft_config_bindings" in ln and "assert_p4" not in ln:
            raise AssertionError(f"P3 config assert import forbidden: {ln}")


def test_p4_config_bindings_report_240_not_144() -> None:
    class FakeCfg:
        batch_size = 2
        learning_rate = 5e-6

    b = p4_art.assert_p4_train_sft_config_bindings(FakeCfg())
    assert b["batch_size"] == 2
    assert b["learning_rate"] == 5e-6
    assert b["optimizer_steps"] == 240
    assert b["gradient_accumulation_steps"] == 1
    # contamination guard
    with pytest.raises(packet.P4T3Error):
        p4_art.assert_no_p3_scientific_contamination(
            {"row_count": 288, "label": "C15-FWRP2", "program": packet.PROGRAM_ID}
        )
    with pytest.raises(packet.P4T3Error):
        p4_art.assert_no_p3_scientific_contamination({"optimizer_steps": 144, "label": "C15-FWRP2"})
    with pytest.raises(packet.P4T3Error):
        p4_art.assert_no_p3_scientific_contamination({"label": "C15-FWRP"})
    p4_art.assert_no_p3_scientific_contamination(
        {
            "row_count": 480,
            "optimizer_steps": 240,
            "label": "C15-FWRP2",
            "program": packet.PROGRAM_ID,
        }
    )


def test_promoted_checkpoint_guard_accepts_fwrp2_and_rejects_bare_fwrp(
    tmp_path: Path,
) -> None:
    p4_art.assert_p4_promoted_checkpoint_path(tmp_path / "checkpoints" / "C15-FWRP2")
    with pytest.raises(packet.P4T3Error, match="C15-FWRP2"):
        p4_art.assert_p4_promoted_checkpoint_path(tmp_path / "checkpoints" / "C15-FWRP")


def test_default_train_impl_promotes_c15_fwrp2_via_monkeypatch(
    freeze_pins: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_impl(
        *,
        examples: Any,
        run_root: Path,
        lora_rank: int,
        lora_alpha: int,
        base_model: str,
    ) -> dict[str, Any]:
        assert len(examples) == 480
        assert examples[0]["program"] == packet.PROGRAM_ID
        dest = run_root / "checkpoints" / "C15-FWRP2"
        dest.mkdir(parents=True)
        (dest / "adapter_config.json").write_text("{}", encoding="utf-8")
        (dest / "train_identity.json").write_text(
            '{"label":"C15-FWRP2","row_count":480,"optimizer_steps":240}',
            encoding="utf-8",
        )
        tree = "d" * 64
        return {
            "status": "LIVE_SFT_COMPLETE",
            "checkpoint_label": "C15-FWRP2",
            "checkpoint_dir": str(dest),
            "adapter_path": str(dest),
            "checkpoint_tree_sha256": tree,
            "adapter_tree_sha256": tree,
            "row_count": 480,
            "optimizer_steps": 240,
            "sft_executed": True,
            "model_load": True,
            "cuda": True,
            "p3_run_art_native_train_sft_used": False,
            "batch_size": 2,
            "learning_rate": 5e-6,
            "num_epochs": 1,
        }

    live_train.set_live_train_impl(fake_impl)
    _install_cpu_gates(monkeypatch)
    receipt = _fake_receipt(freeze_sha=freeze_pins["freeze"], comp_sha=freeze_pins["comp"])
    report = live_train.run_live_train(
        data_dir=DATA,
        run_root=tmp_path / "run",
        receipt=receipt,
        receipt_sha256="a" * 64,
    )
    tr = report["train_result"]
    assert tr["checkpoint_label"] == "C15-FWRP2"
    assert Path(tr["checkpoint_dir"]).name == "C15-FWRP2"
    assert tr["row_count"] == 480
    assert tr["optimizer_steps"] == 240
    assert tr["p3_run_art_native_train_sft_used"] is False
    assert report["runtime_identity"]["status"] == "RUNTIME_GATE_PASS_TEST"
    assert report["receipt_sha256"] == "a" * 64
    assert report["freeze_contract_sha256"] == freeze_pins["freeze"]
    assert (tmp_path / "run" / "train" / "runtime_identity_gate.json").is_file()


def test_merge_fake_tree_handoffs(
    freeze_pins: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = tmp_path / "checkpoints" / "C15-FWRP2"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"fake")
    out = tmp_path / "merged" / "C15-FWRP2"
    out.mkdir(parents=True)
    (out / "model.safetensors").write_bytes(b"merged")
    (out / "tokenizer.json").write_text("{}", encoding="utf-8")
    adapter_tree = merge.sha256_tree_v1(adapter)
    merged_tree = merge.sha256_tree_v1(out)
    report = {
        "schema_version": 1,
        "program": packet.PROGRAM_ID,
        "status": "MERGE_COMPLETE",
        "merge_executed": True,
        "adapter": {
            "path": str(adapter),
            "tree_sha256": adapter_tree["tree_sha256"],
        },
        "merged": {
            "path": str(out),
            "tree_sha256": merged_tree["tree_sha256"],
        },
        "freeze_contract_sha256": freeze_pins["freeze"],
        "composition_sha256": freeze_pins["comp"],
        "receipt_sha256": "e" * 64,
        "finite_weight_scan": True,
        "report_sha256": "e" * 64,
    }
    packet.write_json(tmp_path / "merged" / "merge_report.json", report)
    assert out.name == "C15-FWRP2"
    assert adapter.name == "C15-FWRP2"
    assert report["adapter"]["tree_sha256"] == adapter_tree["tree_sha256"]
    assert report["merged"]["tree_sha256"] == merged_tree["tree_sha256"]


def test_default_eval_factory_constructible_under_monkeypatch(
    freeze_pins: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from phase6.plan030_p4_t3_eval_driver import load_executable_schedules

    sched = load_executable_schedules(data_dir=DATA)
    cat = catalog.build_task_catalog_for_schedules(sched)
    assert len(cat) == catalog.UNIQUE_EVAL_TASKS == 268

    def fake_factory(**kwargs: Any) -> live_eval.EpisodeBackend:
        assert "catalog" in kwargs
        assert kwargs["c15_fwrp2_merged_path"].name == "C15-FWRP2"
        assert kwargs["c15_fwrp2_merged_tree_sha256"]
        assert kwargs.get("episode_concurrency") == 8
        return live_eval.synthetic_outcome_for_row

    live_eval.set_live_eval_backend_factory(fake_factory)
    _install_cpu_gates(monkeypatch)
    merged = tmp_path / "merged" / "C15-FWRP2"
    merged.mkdir(parents=True)
    (merged / "x").write_text("1", encoding="utf-8")
    from phase6.plan030_p3_t6_common import tree_sha256

    msha = tree_sha256(merged)
    adapter = tmp_path / "checkpoints" / "C15-FWRP2"
    adapter.mkdir(parents=True)
    (adapter / "a").write_text("1", encoding="utf-8")
    report = live_eval.run_live_eval(
        data_dir=DATA,
        run_root=tmp_path / "run",
        receipt=_fake_receipt(freeze_sha=freeze_pins["freeze"], comp_sha=freeze_pins["comp"]),
        receipt_sha256="b" * 64,
        train_checkpoint_tree_sha256="a" * 64,
        train_checkpoint_dir=adapter,
        merged_path=merged,
        merged_tree_sha256=msha,
        cpu_dry_run=False,
        require_launch=True,
    )
    assert report["episode_counts"]["total"] == 4288
    assert report["merged_tree_sha256"] == msha
    assert report["adapter_path"] == str(adapter)
    assert report["train_adapter_tree_sha256"] == "a" * 64
    assert report["episode_concurrency"] == 8
    assert report["unique_eval_tasks"] == 268
    assert report["formal_heldout_escalate_v2"]["additional_executions"] == 0
    assert report["runtime_identity"]["status"] == "RUNTIME_GATE_PASS_TEST"
    assert report["receipt_sha256"] == "b" * 64


def test_panel_concurrency_preserves_order(tmp_path: Path) -> None:
    """CPU fake: concurrency path runs with workers>1 but output order is frozen."""
    report = live_eval.run_live_eval(
        data_dir=DATA,
        run_root=tmp_path / "run_conc",
        cpu_dry_run=True,
        require_launch=False,
        episode_concurrency=4,
    )
    assert report["episode_counts"]["total"] == 4288
    assert report["episode_counts"]["unique_episode_ids"] == 4288
    assert report["episode_concurrency"] == 4
    # Order fidelity: episode_ids match frozen schedule order
    from phase6.plan030_p4_t3_packet import read_jsonl

    schedule_rows = read_jsonl(DATA / "schedules/c15_probe48_k8_schedule.jsonl")
    out_rows = read_jsonl(tmp_path / "run_conc/eval/c15_probe48_episodes.jsonl")
    assert [r["episode_id"] for r in out_rows] == [r["episode_id"] for r in schedule_rows]
    # Manifest records concurrency
    man = packet.read_json(tmp_path / "run_conc/eval/c15_probe48_panel_manifest.json")
    assert man["episode_concurrency"] == 4


def test_pipeline_requires_merge_and_4288(
    freeze_pins: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_root = tmp_path / "run"
    receipt_sha = "c" * 64

    def fake_impl(**kwargs: Any) -> dict[str, Any]:
        dest = kwargs["run_root"] / "checkpoints" / "C15-FWRP2"
        dest.mkdir(parents=True)
        return {
            "status": "FAKE",
            "checkpoint_label": "C15-FWRP2",
            "checkpoint_dir": str(dest),
            "adapter_path": str(dest),
            "checkpoint_tree_sha256": "b" * 64,
            "adapter_tree_sha256": "b" * 64,
            "row_count": 480,
            "optimizer_steps": 240,
            "sft_executed": True,
            "model_load": True,
            "cuda": True,
            "p3_run_art_native_train_sft_used": False,
        }

    live_train.set_live_train_impl(fake_impl)
    _install_cpu_gates(monkeypatch)
    receipt = _fake_receipt(freeze_sha=freeze_pins["freeze"], comp_sha=freeze_pins["comp"])
    train_report = live_train.run_live_train(
        data_dir=DATA, run_root=run_root, receipt=receipt, receipt_sha256=receipt_sha
    )
    (run_root / "merged").mkdir(parents=True)
    packet.write_json(
        run_root / "merged" / "merge_report.json",
        {
            "merge_executed": True,
            "adapter": {
                "tree_sha256": "b" * 64,
                "path": str(run_root / "checkpoints" / "C15-FWRP2"),
            },
            "merged": {
                "path": str(run_root / "merged" / "C15-FWRP2"),
                "tree_sha256": "d" * 64,
            },
            "freeze_contract_sha256": freeze_pins["freeze"],
            "composition_sha256": freeze_pins["comp"],
            "receipt_sha256": receipt_sha,
            "report_sha256": "f" * 64,
        },
    )
    live_eval.run_live_eval(
        data_dir=DATA,
        run_root=run_root,
        receipt=receipt,
        receipt_sha256=receipt_sha,
        train_checkpoint_tree_sha256=train_report["train_result"]["checkpoint_tree_sha256"],
        train_checkpoint_dir=run_root / "checkpoints" / "C15-FWRP2",
        merged_path=run_root / "merged" / "C15-FWRP2",
        merged_tree_sha256="d" * 64,
        cpu_dry_run=False,
        require_launch=True,
        backend=live_eval.synthetic_outcome_for_row,
    )
    pack = pipeline.finalize_split_pipeline(
        run_root=run_root,
        receipt_sha256=receipt_sha,
        skip_gpu=True,
        cpu_dry_run=False,
    )
    assert pack["status"] == "PIPELINE_COMPLETE"
    assert pack["merge_executed"] is True
    assert pack["merged_tree_sha256"] == "d" * 64
    assert pack["episode_counts"]["total"] == 4288
    assert pack["receipt_sha256"] == receipt_sha
    assert pack["freeze_contract_sha256"] == freeze_pins["freeze"]
    assert pack["composition_sha256"] == freeze_pins["comp"]


def test_pipeline_accepts_exact_owner_authorized_continuation_receipt_chain(
    freeze_pins: dict[str, str], tmp_path: Path
) -> None:
    run_root = tmp_path / "continuation"
    old_receipt_sha = "a" * 64
    adapter_tree = "b" * 64
    merged_tree = "d" * 64
    adapter_path = run_root / "checkpoints" / "C15-FWRP2"
    merged_path = run_root / "merged" / "C15-FWRP2"
    train_path = run_root / "train" / "train_driver_report.json"
    merge_path = run_root / "merged" / "merge_report.json"
    eval_path = run_root / "eval" / "eval_driver_report.json"

    packet.write_json(
        train_path,
        {
            "program": packet.PROGRAM_ID,
            "freeze_contract_sha256": freeze_pins["freeze"],
            "composition_sha256": freeze_pins["comp"],
            "receipt_sha256": old_receipt_sha,
            "report_sha256": "e" * 64,
            "train_result": {
                "checkpoint_label": "C15-FWRP2",
                "checkpoint_tree_sha256": adapter_tree,
                "adapter_tree_sha256": adapter_tree,
                "adapter_path": str(adapter_path),
                "checkpoint_dir": str(adapter_path),
                "row_count": 480,
                "optimizer_steps": 240,
                "sft_executed": True,
                "model_load": True,
            },
        },
    )
    train_file_sha = packet.file_sha256(train_path)
    owner_receipt_path = tmp_path / "continuation_owner_receipt.json"
    packet.write_json(
        owner_receipt_path,
        {
            "document_type": "ORCHESTRATOR_RECORDED_OWNER_P4_T3_GPU_C_EXECUTION_AUTHORIZATION_RECEIPT",
            "execution_authorized": True,
            "continuation_authorized": True,
            "fresh_retraining_authorized": False,
            "merge_eval_finalize_only": True,
            "attempt1_output_admitted": False,
            "run_root": str(run_root),
            "continuation_from_train_receipt_sha256": old_receipt_sha,
            "admitted_train_output": {
                "run_root": str(run_root),
                "checkpoint_tree_sha256": adapter_tree,
                "train_driver_report_file_sha256": train_file_sha,
                "train_driver_report_self_sha256": "e" * 64,
                "original_train_receipt_sha256": old_receipt_sha,
            },
        },
    )
    current_receipt_sha = packet.file_sha256(owner_receipt_path)
    packet.write_json(
        merge_path,
        {
            "merge_executed": True,
            "adapter": {"tree_sha256": adapter_tree, "path": str(adapter_path)},
            "merged": {"tree_sha256": merged_tree, "path": str(merged_path)},
            "freeze_contract_sha256": freeze_pins["freeze"],
            "composition_sha256": freeze_pins["comp"],
            "receipt_sha256": current_receipt_sha,
            "report_sha256": "f" * 64,
        },
    )
    packet.write_json(
        eval_path,
        {
            "program": packet.PROGRAM_ID,
            "freeze_contract_sha256": freeze_pins["freeze"],
            "composition_sha256": freeze_pins["comp"],
            "receipt_sha256": current_receipt_sha,
            "train_adapter_tree_sha256": adapter_tree,
            "adapter_path": str(adapter_path),
            "merged_tree_sha256": merged_tree,
            "merged_path": str(merged_path),
            "episode_counts": {"total": 4288, "per_arm": 2144, "unique_episode_ids": 4288},
            "formal_heldout_escalate_v2": {
                "execution_mode": packet.FORMAL_HELDOUT_EXECUTION_MODE,
                "additional_executions": 0,
            },
            "k8_executed": True,
            "model_load": True,
            "report_sha256": "1" * 64,
        },
    )

    with pytest.raises(packet.P4T3Error, match="owner receipt required"):
        pipeline.finalize_split_pipeline(
            run_root=run_root,
            receipt_sha256=current_receipt_sha,
            skip_gpu=True,
        )

    pack = pipeline.finalize_split_pipeline(
        run_root=run_root,
        receipt_sha256=current_receipt_sha,
        owner_receipt_path=owner_receipt_path,
        skip_gpu=True,
    )
    assert pack["status"] == "PIPELINE_COMPLETE"
    assert pack["receipt_sha256"] == current_receipt_sha
    assert pack["train_receipt_sha256"] == old_receipt_sha
    assert pack["receipt_chain"]["status"] == "AUTHORIZED_CONTINUATION_RECEIPT_CHAIN"


def test_task_catalog_exact_268_and_p4_additions() -> None:
    from phase6.plan030_p4_t3_eval_driver import load_executable_schedules

    sched = load_executable_schedules(data_dir=DATA)
    cat = catalog.build_task_catalog_for_schedules(sched)
    proof = catalog.assert_catalog_covers_schedules(sched, cat)
    assert proof["p4_t2c_probe_tasks"] == 24
    assert proof["p4_t2c_absdel_tasks"] == 16
    assert proof["scheduled_unique_tasks"] == 268
    assert proof["unique_eval_tasks"] == 268
    assert proof["stale_296_absent"] is True
    assert catalog.UNIQUE_EVAL_TASKS == 268
    n = len({str(r["task_id"]) for rows in sched.values() for r in rows})
    assert n == 268
    assert n != 296
    # Payload task_id matches key
    for tid, payload in cat.items():
        assert payload["task_id"] == tid
        assert isinstance(payload["opening_message"], str) and payload["opening_message"]


def test_no_top_level_heavy_imports() -> None:
    for rel in (
        "phase6/plan030_p4_t3_art_native_train.py",
        "phase6/plan030_p4_t3_merge.py",
        "phase6/plan030_p4_t3_live_train.py",
        "phase6/plan030_p4_t3_live_eval.py",
    ):
        text = (REPO / rel).read_text(encoding="utf-8")
        for line in text.splitlines():
            if line[:1].isspace():
                continue
            s = line.strip()
            if not (s.startswith("import ") or s.startswith("from ")):
                continue
            if s.startswith("import torch") or s.startswith("from torch"):
                raise AssertionError(f"{rel}: top-level {s}")
            if s.startswith("from peft") or s.startswith("import peft"):
                raise AssertionError(f"{rel}: top-level {s}")
            if s.startswith("from art") or s.startswith("import art"):
                raise AssertionError(f"{rel}: top-level {s}")
            if s.startswith("from transformers") or s.startswith("import transformers"):
                raise AssertionError(f"{rel}: top-level {s}")
            if s.startswith("import vllm") or s.startswith("from vllm"):
                raise AssertionError(f"{rel}: top-level {s}")
