"""CPU-only tests for P3-T8 ART-native SFT + split dual-runtime gates.

No CUDA, model load, SFT, K8, provider, or network.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from phase6 import plan030_p3_t6_common as t6
from phase6 import plan030_p3_t6_executor as t6_exec
from phase6 import plan030_p3_t8_art_adapter as art_ad
from phase6 import plan030_p3_t8_common as common
from phase6 import plan030_p3_t8_pipeline as pipeline
from phase6 import plan030_p3_t8_runtime_identity as rt
from phase6 import plan030_p3_t8_train_driver as train_drv

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "phase6/data/plan030_p3_t6_packet_v1"
EVIDENCE_HASHES = REPO / "phase6/artifacts/plan030_p3_t6_evidence/hashes.json"
PACKET = REPO / "phase6/cuda-packets/PLAN030-P3-GPUA-FWRP"


def _minimal_examples(n: int = 2) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(n):
        out.append(
            {
                "sample_order_index": i,
                "training_row_id": f"row_{i}",
                "messages": [
                    {"role": "user", "content": f"q{i}"},
                    {"role": "assistant", "content": f"a{i}"},
                ],
                "example_sha256": "a" * 64,
            }
        )
    return out


def test_no_live_hf_trainer_path_in_modules() -> None:
    train_src = Path(train_drv.__file__).read_text(encoding="utf-8")
    # Live call sites / definitions must be gone (comments may mention removal).
    assert "def _execute_peft_sft" not in train_src
    assert "from transformers import" not in train_src
    assert "Trainer(" not in train_src
    assert "TrainingArguments" not in train_src
    assert "get_peft_model" not in train_src
    assert "run_art_native_train_sft" in train_src
    assert "art_native" in train_src or "ART" in train_src
    adapter_src = Path(art_ad.__file__).read_text(encoding="utf-8")
    assert ".train_sft(" in adapter_src or "train_sft" in adapter_src
    art_ad.assert_no_forbidden_sft_helpers_in_source(adapter_src)


def test_art_adapter_preserves_order_and_content() -> None:
    examples = _minimal_examples(3)
    # Deliberately reverse input; adapter must sort by sample_order_index.
    shuffled = [examples[2], examples[0], examples[1]]
    payloads = art_ad.supervised_examples_to_trajectory_payloads(shuffled)
    assert [p["sample_order_index"] for p in payloads] == [0, 1, 2]
    assert payloads[0]["messages"][0]["content"] == "q0"
    assert payloads[1]["messages"][1]["content"] == "a1"
    assert all(p["reward"] is None for p in payloads)
    assert all(p.get("tools") is None for p in payloads)


def test_art_adapter_rejects_non_contiguous_order() -> None:
    bad = _minimal_examples(2)
    bad[1]["sample_order_index"] = 5
    with pytest.raises(t6.P3T6Error, match="contiguous"):
        art_ad.supervised_examples_to_trajectory_payloads(bad)


def test_train_sft_config_kwargs_exact_lr_and_batch() -> None:
    assert t6.ART_TRAIN_SFT_BATCH_SIZE == 2
    assert t6.ART_TRAIN_SFT_OPTIMIZER_STEPS == 144
    assert t6.ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS == 1
    kw = art_ad.build_train_sft_config_kwargs(learning_rate=5e-6, batch_size=2)
    assert kw == {"learning_rate": 5e-6, "batch_size": 2}
    with pytest.raises(t6.P3T6Error):
        art_ad.build_train_sft_config_kwargs(learning_rate=1e-5, batch_size=2)
    with pytest.raises(t6.P3T6Error, match="exact owner pin"):
        art_ad.build_train_sft_config_kwargs(learning_rate=5e-6, batch_size=0)
    with pytest.raises(t6.P3T6Error, match="exact owner pin"):
        art_ad.build_train_sft_config_kwargs(learning_rate=5e-6, batch_size=1)
    with pytest.raises(t6.P3T6Error, match="exact owner pin"):
        art_ad.build_train_sft_config_kwargs(learning_rate=5e-6, batch_size=16)
    with pytest.raises(t6.P3T6Error):
        art_ad.build_train_sft_config_kwargs(learning_rate=5e-6, batch_size="auto")  # type: ignore[arg-type]


def test_train_sft_config_bindings_readback() -> None:
    class _Cfg:
        def __init__(self) -> None:
            self.learning_rate = 5e-6
            self.batch_size = 2

    facts = art_ad.assert_train_sft_config_bindings(_Cfg())
    assert facts["batch_size"] == 2
    assert facts["optimizer_steps"] == 144
    assert facts["gradient_accumulation_steps"] == 1

    class _BadBatch:
        learning_rate = 5e-6
        batch_size = 16

    with pytest.raises(t6.P3T6Error, match="batch_size"):
        art_ad.assert_train_sft_config_bindings(_BadBatch())

    class _Accum:
        learning_rate = 5e-6
        batch_size = 2
        gradient_accumulation_steps = 8

    with pytest.raises(t6.P3T6Error, match="accumulation"):
        art_ad.assert_train_sft_config_bindings(_Accum())

    # TypedDict / plain-mapping read-back (ART 0.5.18 shape).
    map_facts = art_ad.assert_train_sft_config_bindings(
        {"learning_rate": 5e-6, "batch_size": 2}
    )
    assert map_facts["batch_size"] == 2
    assert map_facts["optimizer_steps"] == 144
    with pytest.raises(t6.P3T6Error, match="batch_size"):
        art_ad.assert_train_sft_config_bindings({"learning_rate": 5e-6, "batch_size": 16})
    with pytest.raises(t6.P3T6Error, match="accumulation"):
        art_ad.assert_train_sft_config_bindings(
            {
                "learning_rate": 5e-6,
                "batch_size": 2,
                "gradient_accumulation_steps": 8,
            }
        )


def test_lora_config_mapping_lineage_pins() -> None:
    cfg = art_ad.build_lora_config_mapping()
    assert cfg["rank"] == 128
    assert cfg["alpha"] == 64
    assert cfg["dropout"] == 0.05
    assert cfg["bias"] == "none"
    assert cfg["load_in_4bit"] is False
    assert cfg["target_modules"] == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    with pytest.raises(t6.P3T6Error):
        art_ad.build_lora_config_mapping(rank=8)


def test_batch_size_receipt_required_exact_two() -> None:
    with pytest.raises(common.P3T8Error, match="batch_size"):
        rt.require_positive_batch_size({"training": {"backend": "art_native_train_sft"}})
    with pytest.raises(common.P3T8Error, match="batch_size"):
        rt.require_positive_batch_size({"training": {"batch_size": "auto"}})
    with pytest.raises(common.P3T8Error, match="exact owner pin"):
        rt.require_positive_batch_size({"training": {"batch_size": 0}})
    with pytest.raises(common.P3T8Error, match="exact owner pin"):
        rt.require_positive_batch_size({"training": {"batch_size": 1}})
    with pytest.raises(common.P3T8Error, match="exact owner pin"):
        rt.require_positive_batch_size({"training": {"batch_size": 16}})
    assert rt.require_positive_batch_size({"training": {"batch_size": 2}}) == 2


def test_art_native_training_block_gates() -> None:
    good = {
        "training": {
            "backend": "art_native_train_sft",
            "batch_size": 2,
            "shuffle": False,
            "lr_schedule": "constant_no_warmup",
            "load_in_4bit": False,
            "lora_rank": 128,
            "lora_alpha": 64,
            "lora_dropout": 0.05,
            "target_modules": list(art_ad.LORA_TARGET_MODULES),
        }
    }
    assert rt.require_art_native_training_block(good)["backend"] == "art_native_train_sft"
    bad = dict(good)
    bad["training"] = dict(good["training"])
    bad["training"]["backend"] = "hf_trainer"
    with pytest.raises(common.P3T8Error, match="art_native_train_sft"):
        rt.require_art_native_training_block(bad)
    bad16 = dict(good)
    bad16["training"] = dict(good["training"])
    bad16["training"]["batch_size"] = 16
    with pytest.raises(common.P3T8Error, match="exact owner pin"):
        rt.require_art_native_training_block(bad16)


def test_legacy_single_interpreter_receipt_fails() -> None:
    receipt = {
        "interpreter_identity": {
            "resolved_path": t6.FIXED_INTERPRETER,
            "sha256": "a" * 64,
        }
    }
    with pytest.raises(common.P3T8Error, match="train_interpreter_identity"):
        rt.verify_dual_interpreter_receipt_fields(receipt)


def test_dual_interpreter_path_pins() -> None:
    receipt = {
        "train_interpreter_identity": {
            "resolved_path": rt.TRAIN_INTERPRETER_PATH,
            "binary_sha256": "a" * 64,
            "pyvenv_cfg_sha256": "b" * 64,
            "package_version_fingerprint_sha256": "c" * 64,
        },
        "eval_interpreter_identity": {
            "resolved_path": rt.EVAL_INTERPRETER_PATH,
            "binary_sha256": "d" * 64,
            "pyvenv_cfg_sha256": "e" * 64,
            "package_version_fingerprint_sha256": "f" * 64,
        },
    }
    rt.verify_dual_interpreter_receipt_fields(receipt)
    bad = dict(receipt)
    bad["train_interpreter_identity"] = dict(receipt["train_interpreter_identity"])
    bad["train_interpreter_identity"]["resolved_path"] = "/wrong/python"
    with pytest.raises(common.P3T8Error, match="train interpreter path"):
        rt.verify_dual_interpreter_receipt_fields(bad)


def test_interpreter_identity_mismatch_fail_closed(tmp_path: Path) -> None:
    # Build a synthetic venv-like tree.
    venv = tmp_path / "venv"
    bin_dir = venv / "bin"
    bin_dir.mkdir(parents=True)
    py = bin_dir / "python"
    py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    py.chmod(0o755)
    (venv / "pyvenv.cfg").write_text(
        "home = /tmp\ninclude-system-site-packages = false\n", encoding="utf-8"
    )
    # Real binary for hashing: use py itself (no symlink).
    observed = {
        "resolved_path": str(py),
        "binary_sha256": t6.file_sha256(py),
        "pyvenv_cfg_sha256": t6.file_sha256(venv / "pyvenv.cfg"),
        "package_version_fingerprint_sha256": "a" * 64,
    }
    expected = dict(observed)
    expected["package_version_fingerprint_sha256"] = "b" * 64
    with pytest.raises(common.P3T8Error, match="fingerprint"):
        rt.compare_interpreter_identity(expected=expected, observed=observed, phase="train")


def test_host_asset_constant_pins_on_receipt() -> None:
    receipt = {
        "c15_identity": {
            "served_merged_tree_sha256": rt.EXPECTED_C15_SERVED_TREE_SHA256,
            "tokenizer_identity_sha256": rt.EXPECTED_TOKENIZER_IDENTITY_SHA256,
            "tokenizer_chat_template_sha256": rt.EXPECTED_CHAT_TEMPLATE_SHA256,
        },
        "simulator_identity": {
            "base_tree_sha256": rt.EXPECTED_SIMULATOR_BASE_TREE_SHA256,
            "lora_tree_sha256": rt.EXPECTED_SIMULATOR_LORA_TREE_SHA256,
        },
        "train_interpreter_identity": {
            "resolved_path": rt.TRAIN_INTERPRETER_PATH,
            "binary_sha256": "a" * 64,
            "pyvenv_cfg_sha256": "b" * 64,
            "package_version_fingerprint_sha256": "c" * 64,
        },
        "eval_interpreter_identity": {
            "resolved_path": rt.EVAL_INTERPRETER_PATH,
            "binary_sha256": "d" * 64,
            "pyvenv_cfg_sha256": "e" * 64,
            "package_version_fingerprint_sha256": "f" * 64,
        },
        "art_runtime_identity": {
            "git_head": rt.ART_GIT_HEAD,
            "openpipe_art_version": "0.5.18",
            "source_hashes_sha256": dict(rt.ART_CRITICAL_SOURCE_HASHES),
        },
    }
    report = rt.gate_runtime_before_phase(
        receipt=receipt,
        phase="train",
        measure_assets=True,
        measure_interpreter=True,
        measure_art=False,
    )
    assert report["status"] == "RUNTIME_GATE_PASS"
    # Mismatch chat template on receipt fails before model import.
    bad = json.loads(json.dumps(receipt))
    bad["c15_identity"]["tokenizer_chat_template_sha256"] = "0" * 64
    with pytest.raises(common.P3T8Error, match="chat template"):
        rt.gate_runtime_before_phase(
            receipt=bad, phase="eval", measure_art=False, measure_interpreter=False
        )


def test_receipt_template_has_dual_runtime_and_art_native() -> None:
    tmpl = t6_exec.build_owner_receipt_template(data_dir=DATA)
    assert tmpl["training"]["backend"] == "art_native_train_sft"
    assert tmpl["training"]["batch_size"] == 2
    assert tmpl["training"]["batch_size"] == t6.ART_TRAIN_SFT_BATCH_SIZE
    assert tmpl["training"]["gradient_accumulation_steps"] == 1
    assert tmpl["training"]["optimizer_steps"] == 144
    assert tmpl["training"]["shuffle"] is False
    assert tmpl["training"]["lora_rank"] == 128
    assert "train_interpreter_identity" in tmpl
    assert "eval_interpreter_identity" in tmpl
    assert "art_runtime_identity" in tmpl
    assert tmpl["art_runtime_identity"]["git_head"] == rt.ART_GIT_HEAD
    with pytest.raises(t6.P3T6Error):
        t6_exec.validate_owner_receipt(tmpl, packet_sha="a" * 64)


def test_validate_owner_receipt_rejects_non_two_batch_size() -> None:
    good = _approved_receipt_base()
    t6_exec.validate_owner_receipt(good, packet_sha="b" * 64)
    for bad_bs in (1, 16, 0, "auto", None):
        bad = json.loads(json.dumps(good))
        if bad_bs is None:
            bad["training"].pop("batch_size", None)
        else:
            bad["training"]["batch_size"] = bad_bs
        with pytest.raises(t6.P3T6Error, match="batch_size"):
            t6_exec.validate_owner_receipt(bad, packet_sha="b" * 64)


def test_validate_owner_receipt_rejects_legacy_single_interpreter() -> None:
    tmpl = t6_exec.build_owner_receipt_template(data_dir=DATA)
    # Craft almost-valid receipt with only legacy interpreter.
    receipt = dict(tmpl)
    receipt["status"] = "OWNER_APPROVED"
    receipt["owner_compute_approved"] = True
    receipt["execution_authorized"] = True
    receipt["implementation_commit"] = "a" * 40
    receipt["run_root"] = "/tmp/plan030-p3-test"
    receipt["packet_sha256"] = "b" * 64
    receipt["training"] = dict(tmpl["training"])
    # Template already emits batch_size=2; keep explicit for legacy clarity.
    receipt["training"]["batch_size"] = t6.ART_TRAIN_SFT_BATCH_SIZE
    receipt.pop("train_interpreter_identity", None)
    receipt.pop("eval_interpreter_identity", None)
    receipt["interpreter_identity"] = {
        "resolved_path": t6.FIXED_INTERPRETER,
        "sha256": "c" * 64,
    }
    with pytest.raises(t6.P3T6Error, match="train_interpreter_identity"):
        t6_exec.validate_owner_receipt(receipt, packet_sha="b" * 64)


def test_split_shell_command_ordering_and_timeouts() -> None:
    text = (PACKET / "launch_gpua_fwrp.sh").read_text(encoding="utf-8")
    # Order: preflight → train → handoff tree → eval → finalize
    i_pre = text.index("cpu-preflight")
    i_train = text.index("plan030_p3_t8_train_driver")
    i_tree = text.index("checkpoint_tree_sha256")
    i_eval = text.index("plan030_p3_t8_eval_driver")
    i_fin = text.index("finalize-split")
    assert i_pre < i_train < i_tree < i_eval < i_fin
    assert "TRAIN_TIMEOUT_SEC" in text
    assert "EVAL_TIMEOUT_SEC" in text
    assert "TOTAL_TIMEOUT_SEC" in text
    assert "5400" in text  # 1.5h
    assert "14400" in text  # 4h
    assert "19800" in text  # 5.5h
    assert "train-checkpoint-tree-sha256" in text


def test_live_in_process_pipeline_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PLAN030_P3_GPUA_OWNER_APPROVAL", "1")
    monkeypatch.setenv("PLAN030_P3_GPUA_LAUNCH_APPROVAL", "1")
    with pytest.raises(common.P3T8Error, match="split ART-train"):
        pipeline.run_pipeline(
            receipt_path=tmp_path / "r.json",
            receipt_sha256="a" * 64,
            run_root=tmp_path / "run",
            cpu_dry_run=False,
            require_launch_env=True,
        )


def test_finalize_split_pipeline_requires_execution_facts(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    train_dir = run_root / "train"
    eval_dir = run_root / "eval"
    train_dir.mkdir(parents=True)
    eval_dir.mkdir(parents=True)
    train_report = {
        "report_sha256": "a" * 64,
        "lora_resolution": {"lora_rank": 128, "lora_alpha": 64},
        "train_result": {
            "checkpoint_tree_sha256": "b" * 64,
            "sft_executed": False,
            "model_load": False,
            "cuda": False,
            "backend": "art_native_train_sft",
        },
    }
    eval_report = {
        "report_sha256": "c" * 64,
        "episode_counts": {"total": 3520},
        "c15_probe_rerun": False,
        "k8_executed": False,
        "model_load": False,
        "train_checkpoint_tree_sha256": "b" * 64,
        "result_tree_sha256": {},
    }
    t6.write_json(train_dir / "train_driver_report.json", train_report)
    t6.write_json(eval_dir / "eval_driver_report.json", eval_report)
    with pytest.raises(t6.P3T6Error, match="sft_executed"):
        pipeline.finalize_split_pipeline(run_root=run_root, skip_gpu=True, cpu_dry_run=False)

    # Dry-run finalizer accepts non-scientific flags.
    pack = pipeline.finalize_split_pipeline(run_root=run_root, skip_gpu=True, cpu_dry_run=True)
    assert pack["status"] == "CPU_DRY_RUN_PIPELINE_OK"
    assert pack["sft_executed"] is False
    assert pack["k8_executed"] is False


def test_finalize_split_handoff_tree_mismatch_fail_closed(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    (run_root / "train").mkdir(parents=True)
    (run_root / "eval").mkdir(parents=True)
    t6.write_json(
        run_root / "train" / "train_driver_report.json",
        {
            "report_sha256": "a" * 64,
            "train_result": {
                "checkpoint_tree_sha256": "b" * 64,
                "sft_executed": True,
                "model_load": True,
                "cuda": True,
            },
        },
    )
    t6.write_json(
        run_root / "eval" / "eval_driver_report.json",
        {
            "report_sha256": "c" * 64,
            "episode_counts": {"total": 3520},
            "c15_probe_rerun": False,
            "k8_executed": True,
            "train_checkpoint_tree_sha256": "d" * 64,  # mismatch
        },
    )
    with pytest.raises(t6.P3T6Error, match="handoff drift"):
        pipeline.finalize_split_pipeline(run_root=run_root, skip_gpu=True, cpu_dry_run=False)


def test_cpu_dry_run_never_scientific(tmp_path: Path) -> None:
    run_root = tmp_path / "run_train"
    run_root.mkdir()
    report = train_drv.run_train_driver(
        data_dir=DATA,
        run_root=run_root,
        cpu_dry_run=True,
        evidence_hashes=EVIDENCE_HASHES,
        skip_gpu=True,
        skip_git=True,
    )
    assert report["cpu_dry_run"] is True
    assert report["train_result"]["sft_executed"] is False
    assert report["train_result"].get("scientific") is False
    assert report["train_result"]["backend"] == "art_native_train_sft"


def test_frozen_composition_to_trajectory_order() -> None:
    examples, _binding = train_drv.load_and_materialize_composition(
        data_dir=DATA,
        tokenizer_identity=rt.EXPECTED_TOKENIZER_IDENTITY_SHA256,
        chat_template_identity=rt.EXPECTED_CHAT_TEMPLATE_SHA256,
    )
    payloads = art_ad.supervised_examples_to_trajectory_payloads(examples)
    assert len(payloads) == 288
    assert [p["sample_order_index"] for p in payloads] == list(range(288))
    assert payloads[0]["messages"]
    assert any(m["role"] == "assistant" for m in payloads[0]["messages"])


def test_art_git_head_constant_matches_audit() -> None:
    assert rt.ART_GIT_HEAD == "e7606bf92e109981d9793c6e592d2c261253f11e"
    assert "src/art/preprocessing/response_masking.py" in rt.ART_CRITICAL_SOURCE_HASHES
    assert (
        rt.ART_CRITICAL_SOURCE_HASHES["src/art/preprocessing/response_masking.py"]
        == "02668318a7d6235d3390e736b7f96b6f2a83016dfea2e8b29800adf2960ab12d"
    )


# ---------------------------------------------------------------------------
# F-ART-01..05 remediation fail-closed tests
# ---------------------------------------------------------------------------


def _approved_receipt_base() -> dict[str, Any]:
    """Almost-valid owner receipt for validate_owner_receipt tamper tests."""
    tmpl = t6_exec.build_owner_receipt_template(data_dir=DATA)
    receipt = dict(tmpl)
    receipt["status"] = "OWNER_APPROVED"
    receipt["owner_compute_approved"] = True
    receipt["execution_authorized"] = True
    receipt["implementation_commit"] = "a" * 40
    receipt["run_root"] = "/tmp/plan030-p3-art-remediation-test"
    receipt["packet_sha256"] = "b" * 64
    receipt["training"] = dict(tmpl["training"])
    receipt["training"]["batch_size"] = t6.ART_TRAIN_SFT_BATCH_SIZE
    receipt["training"]["target_modules"] = list(art_ad.LORA_TARGET_MODULES)
    receipt["train_interpreter_identity"] = {
        "resolved_path": rt.TRAIN_INTERPRETER_PATH,
        "binary_sha256": "a" * 64,
        "pyvenv_cfg_sha256": "b" * 64,
        "package_version_fingerprint_sha256": "c" * 64,
    }
    receipt["eval_interpreter_identity"] = {
        "resolved_path": rt.EVAL_INTERPRETER_PATH,
        "binary_sha256": "d" * 64,
        "pyvenv_cfg_sha256": "e" * 64,
        "package_version_fingerprint_sha256": "f" * 64,
    }
    receipt["art_runtime_identity"] = {
        "git_head": rt.ART_GIT_HEAD,
        "openpipe_art_version": rt.ART_PACKAGE_VERSION,
        "critical_source_hashes": dict(rt.ART_CRITICAL_SOURCE_HASHES),
        "source_hashes_sha256": dict(rt.ART_CRITICAL_SOURCE_HASHES),
    }
    return receipt


def test_f_art_01_cpu_preflight_dual_runtime_fields_present(
    tmp_path: Path,
) -> None:
    """F-ART-01: cpu_preflight report includes dual train/eval runtime gates."""
    from phase6 import plan030_p3_t6_freeze as freeze_mod

    packet_dir = tmp_path / "packet"
    packet_dir.mkdir()
    for name in ("task_packet.md", "launch_gpua_fwrp.sh", "sync_and_preflight.sh"):
        (packet_dir / name).write_text(f"test-{name}\n", encoding="utf-8")

    data_src = DATA
    evidence_hashes = EVIDENCE_HASHES
    expected = t6_exec.load_expected_packet_digests(evidence_hashes)
    freeze_doc = freeze_mod.read_json(data_src / "packet_freeze.json")
    reuse = freeze_mod.read_json(data_src / "reuse_audit.json")
    receipt = _approved_receipt_base()
    receipt["packet_sha256"] = t6_exec.packet_sha256(packet_dir=packet_dir)
    receipt["freeze_contract_sha256"] = freeze_doc["freeze_contract_sha256"]
    receipt["reuse_audit_sha256"] = reuse["audit_sha256"]
    receipt["training_composition_sha256"] = expected["training_composition_288.jsonl"]
    receipt["packet_data_digests"] = expected
    receipt["episode_ceiling"] = 3520
    receipt["run_root"] = "/tmp/plan030-p3-fart01-run"
    receipt_path = tmp_path / "owner_receipt.json"
    receipt_path.write_bytes(t6.canonical(receipt))
    report = t6_exec.cpu_preflight(
        receipt_path=receipt_path,
        receipt_sha256=t6.file_sha256(receipt_path),
        expected_run_root=Path("/tmp/plan030-p3-fart01-run"),
        data_dir=data_src,
        packet_dir=packet_dir,
        evidence_hashes_path=evidence_hashes,
        require_clean_git=False,
        check_gpu=False,
    )
    assert "dual_runtime_preflight" in report
    assert report["dual_runtime_preflight"]["train"]["status"] == "RUNTIME_GATE_PASS"
    assert report["dual_runtime_preflight"]["eval"]["status"] == "RUNTIME_GATE_PASS"
    # Interpreter paths absent on laptop → receipt-pinned status, not silent skip of gate.
    train_interp = report["dual_runtime_preflight"]["train"]["interpreter"]
    eval_interp = report["dual_runtime_preflight"]["eval"]["interpreter"]
    assert train_interp["status"] in {
        "MATCH",
        "RECEIPT_PINNED_INTERPRETER_PATH_ABSENT",
    }
    assert eval_interp["status"] in {
        "MATCH",
        "RECEIPT_PINNED_INTERPRETER_PATH_ABSENT",
    }


def test_f_art_01_cpu_preflight_interpreter_fingerprint_tamper_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-ART-01: live dual measure fail-closed when fingerprint drifts from receipt."""
    from phase6 import plan030_p3_t6_freeze as freeze_mod

    packet_dir = tmp_path / "packet"
    packet_dir.mkdir()
    for name in ("task_packet.md", "launch_gpua_fwrp.sh", "sync_and_preflight.sh"):
        (packet_dir / name).write_text(f"test-{name}\n", encoding="utf-8")

    expected = t6_exec.load_expected_packet_digests(EVIDENCE_HASHES)
    freeze_doc = freeze_mod.read_json(DATA / "packet_freeze.json")
    reuse = freeze_mod.read_json(DATA / "reuse_audit.json")
    receipt = _approved_receipt_base()
    receipt["packet_sha256"] = t6_exec.packet_sha256(packet_dir=packet_dir)
    receipt["freeze_contract_sha256"] = freeze_doc["freeze_contract_sha256"]
    receipt["reuse_audit_sha256"] = reuse["audit_sha256"]
    receipt["training_composition_sha256"] = expected["training_composition_288.jsonl"]
    receipt["packet_data_digests"] = expected
    receipt["episode_ceiling"] = 3520
    receipt["run_root"] = "/tmp/plan030-p3-fart01-tamper"

    # Synthetic train venv path exists; force measure to observe mismatch.
    venv = tmp_path / "train_venv"
    (venv / "bin").mkdir(parents=True)
    py = venv / "bin" / "python"
    py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    py.chmod(0o755)
    (venv / "pyvenv.cfg").write_text("home = /tmp\n", encoding="utf-8")
    receipt["train_interpreter_identity"] = {
        "resolved_path": str(py),
        # Wrong fingerprint → compare fails when measured.
        "binary_sha256": "0" * 64,
        "pyvenv_cfg_sha256": "1" * 64,
        "package_version_fingerprint_sha256": "2" * 64,
    }
    # Path pin check in verify_dual_interpreter_receipt_fields will fail first
    # (path must be TRAIN_INTERPRETER_PATH). Use monkeypatch to allow measure path.
    monkeypatch.setattr(rt, "TRAIN_INTERPRETER_PATH", str(py))
    # validate_owner_receipt still pins FIXED_INTERPRETER — keep path as FIXED and
    # instead force measure via gate path existence under expected fixed path is hard.
    # Direct unit: gate_runtime_before_phase with synthetic path in receipt after
    # dual field path pin is satisfied by monkeypatching TRAIN path constant used
    # by both validate (via FIXED_INTERPRETER) — t6 uses FIXED_INTERPRETER separately.
    # Exercise measure mismatch through compare_interpreter_identity path inside gate
    # by monkeypatching the path pin check constants and validate path.
    monkeypatch.setattr(t6, "FIXED_INTERPRETER", str(py))
    monkeypatch.setattr(t6_exec, "FIXED_INTERPRETER", str(py))
    receipt["train_interpreter_identity"]["resolved_path"] = str(py)

    # Package fingerprint subprocess will fail or return non-matching SHA on fake py.
    # Stub measure_interpreter_identity to return a deliberate mismatch.
    def _fake_measure(path: Path) -> dict[str, str]:
        return {
            "resolved_path": str(path),
            "resolved_binary_path": str(path),
            "binary_sha256": "a" * 64,
            "pyvenv_cfg_sha256": "b" * 64,
            "package_version_fingerprint_sha256": "c" * 64,
        }

    monkeypatch.setattr(rt, "measure_interpreter_identity", _fake_measure)
    receipt_path = tmp_path / "owner_receipt.json"
    receipt_path.write_bytes(t6.canonical(receipt))
    with pytest.raises(
        (t6.P3T6Error, common.P3T8Error), match=r"identity drift|fingerprint|binary"
    ):
        t6_exec.cpu_preflight(
            receipt_path=receipt_path,
            receipt_sha256=t6.file_sha256(receipt_path),
            expected_run_root=Path("/tmp/plan030-p3-fart01-tamper"),
            data_dir=DATA,
            packet_dir=packet_dir,
            evidence_hashes_path=EVIDENCE_HASHES,
            require_clean_git=False,
            check_gpu=False,
        )


def test_f_art_02_internal_config_readback_fail_closed() -> None:
    """F-ART-02: empty InitArgs / unbound template / 4bit drift raise P3T8Error."""

    class _InitArgsOk:
        def __init__(self, load_in_4bit: bool = True) -> None:
            self.load_in_4bit = load_in_4bit

    class _InitArgsRejects:
        def __init__(self, **kwargs: Any) -> None:
            if "load_in_4bit" in kwargs:
                raise TypeError("unexpected load_in_4bit")
            # Empty construct would be the old silent fallback — still rejected
            # because load_in_4bit kw is required by our caller.

    class _InternalOk:
        def __init__(self, **kwargs: Any) -> None:
            self.init_args = kwargs.get("init_args")
            self.chat_template = kwargs.get("chat_template")
            self.chat_template_path = kwargs.get("chat_template_path")
            if "load_in_4bit" in kwargs:
                self.load_in_4bit = kwargs["load_in_4bit"]

    class _DevOk:
        InitArgs = _InitArgsOk
        InternalModelConfig = _InternalOk

    chat_path = Path("/tmp/fake_c15/chat_template.jinja")
    chat_text = "{% raw %}corrected-c15-chatml{% endraw %}"
    internal = art_ad.build_internal_model_config(
        _DevOk(), chat_path=chat_path, chat_text=chat_text
    )
    facts = art_ad.assert_internal_config_bindings(
        internal, chat_path=chat_path, chat_text=chat_text
    )
    assert facts["load_in_4bit"] is False
    assert facts["chat_bind_key"] in {"chat_template", "chat_template_path"}

    # InitArgs rejects load_in_4bit → fail closed (no empty InitArgs).
    class _DevReject:
        InitArgs = _InitArgsRejects
        InternalModelConfig = _InternalOk

    with pytest.raises((common.P3T8Error, t6.P3T6Error), match=r"InitArgs|load_in_4bit|API-shape"):
        art_ad.build_internal_model_config(_DevReject(), chat_path=chat_path, chat_text=chat_text)

    # Unbound chat template → fail closed.
    class _InternalNoChat:
        def __init__(self, **kwargs: Any) -> None:
            self.init_args = kwargs.get("init_args") or _InitArgsOk(load_in_4bit=False)
            # Refuse chat fields.

        def __setattr__(self, name: str, value: Any) -> None:
            if name in {"chat_template", "chat_template_path"}:
                raise AttributeError(name)
            object.__setattr__(self, name, value)

    class _DevNoChat:
        InitArgs = _InitArgsOk
        InternalModelConfig = _InternalNoChat

    with pytest.raises((common.P3T8Error, t6.P3T6Error), match="chat template"):
        art_ad.build_internal_model_config(_DevNoChat(), chat_path=chat_path, chat_text=chat_text)

    # load_in_4bit read-back True → fail closed.
    class _Bad4bit:
        def __init__(self) -> None:
            self.load_in_4bit = True
            self.chat_template = chat_text

    with pytest.raises((common.P3T8Error, t6.P3T6Error), match="load_in_4bit"):
        art_ad.assert_internal_config_bindings(_Bad4bit(), chat_path=chat_path, chat_text=chat_text)


def test_f_art_03_lora_bias_explicit_and_readback() -> None:
    """F-ART-03: LoRAConfig gets bias='none' explicitly; missing bias fails closed."""

    class _LoRAWithBias:
        def __init__(
            self,
            rank: int,
            alpha: int,
            dropout: float,
            target_modules: list[str],
            bias: str = "all",
        ) -> None:
            self.rank = rank
            self.alpha = alpha
            self.dropout = dropout
            self.target_modules = target_modules
            self.bias = bias

    class _Dev:
        LoRAConfig = _LoRAWithBias

    lora_map = art_ad.build_lora_config_mapping()
    cfg = art_ad.build_lora_config_for_art(_Dev(), lora_map)
    assert cfg.bias == "none"

    # No bias field at all → fail closed.
    class _LoRANoBias:
        def __init__(
            self,
            rank: int,
            alpha: int,
            dropout: float,
            target_modules: list[str],
        ) -> None:
            self.rank = rank
            self.alpha = alpha
            self.dropout = dropout
            self.target_modules = target_modules

    class _DevNoBias:
        LoRAConfig = _LoRANoBias

    with pytest.raises((common.P3T8Error, t6.P3T6Error), match="bias"):
        art_ad.build_lora_config_for_art(_DevNoBias(), lora_map)

    # Dict fallback always includes bias.
    dict_cfg = art_ad.build_lora_config_for_art(None, lora_map)
    assert isinstance(dict_cfg, dict)
    assert dict_cfg["bias"] == "none"


def test_f_art_03_lora_typeddict_bias_readback() -> None:
    """ART 0.5.18 LoRAConfig is TypedDict → plain dict; mapping read-back must pass."""
    from typing import TypedDict

    class _LoRAConfig(TypedDict, total=False):
        rank: int
        alpha: int
        dropout: float
        target_modules: list[str]
        bias: str

    class _Dev:
        LoRAConfig = _LoRAConfig

    lora_map = art_ad.build_lora_config_mapping()
    cfg = art_ad.build_lora_config_for_art(_Dev(), lora_map)
    assert isinstance(cfg, dict)
    assert cfg["bias"] == "none"
    assert cfg["rank"] == 128
    assert cfg["alpha"] == 64
    assert float(cfg["dropout"]) == 0.05
    assert list(cfg["target_modules"]) == list(art_ad.LORA_TARGET_MODULES)
    # hasattr-only would falsely fail; ensure we do not regress to that gate.
    assert not hasattr(cfg, "bias")

    # TypedDict without bias key → fail closed (cannot pin).
    class _LoRANoBiasTD(TypedDict, total=False):
        rank: int
        alpha: int
        dropout: float
        target_modules: list[str]

    class _DevNoBiasTD:
        LoRAConfig = _LoRANoBiasTD

    with pytest.raises((common.P3T8Error, t6.P3T6Error), match="bias"):
        art_ad.build_lora_config_for_art(_DevNoBiasTD(), lora_map)

    # Wrong bias value after construction fails closed on read-back.
    class _LoRAWrongBias:
        def __init__(
            self,
            rank: int,
            alpha: int,
            dropout: float,
            target_modules: list[str],
            bias: str = "none",
        ) -> None:
            self.rank = rank
            self.alpha = alpha
            self.dropout = dropout
            self.target_modules = target_modules
            self.bias = "all"  # silently ignore requested pin

    class _DevWrong:
        LoRAConfig = _LoRAWrongBias

    with pytest.raises((common.P3T8Error, t6.P3T6Error), match="bias"):
        art_ad.build_lora_config_for_art(_DevWrong(), lora_map)


def test_f_art_02_internal_config_typeddict_shape() -> None:
    """ART 0.5.18 InitArgs/InternalModelConfig TypedDicts return dicts; pins hold."""
    from typing import TypedDict

    class _InitArgs(TypedDict, total=False):
        load_in_4bit: bool

    class _Internal(TypedDict, total=False):
        init_args: dict[str, Any]
        chat_template: str
        chat_template_path: str
        load_in_4bit: bool

    class _Dev:
        InitArgs = _InitArgs
        InternalModelConfig = _Internal

    chat_path = Path("/tmp/fake_c15/chat_template.jinja")
    chat_text = "{% raw %}corrected-c15-chatml{% endraw %}"
    internal = art_ad.build_internal_model_config(
        _Dev(), chat_path=chat_path, chat_text=chat_text
    )
    assert isinstance(internal, dict)
    facts = art_ad.assert_internal_config_bindings(
        internal, chat_path=chat_path, chat_text=chat_text
    )
    assert facts["load_in_4bit"] is False
    assert facts["chat_bind_key"] in {"chat_template", "chat_template_path"}
    # Nested init_args pin.
    init_args = internal.get("init_args")
    assert isinstance(init_args, Mapping)
    assert init_args.get("load_in_4bit") is False

    # Mapping-shaped load_in_4bit True → fail closed.
    with pytest.raises((common.P3T8Error, t6.P3T6Error), match="load_in_4bit"):
        art_ad.assert_internal_config_bindings(
            {"load_in_4bit": True, "chat_template": chat_text},
            chat_path=chat_path,
            chat_text=chat_text,
        )

    # Mapping missing chat bind → fail closed.
    with pytest.raises((common.P3T8Error, t6.P3T6Error), match="chat template"):
        art_ad.assert_internal_config_bindings(
            {"load_in_4bit": False, "init_args": {"load_in_4bit": False}},
            chat_path=chat_path,
            chat_text=chat_text,
        )


def test_f_art_04_validate_requires_target_modules_and_art_hashes() -> None:
    """F-ART-04: missing target_modules or ART critical hashes fail at validate."""
    good = _approved_receipt_base()
    t6_exec.validate_owner_receipt(good, packet_sha="b" * 64)

    # Tamper target_modules.
    bad_targets = json.loads(json.dumps(good))
    bad_targets["training"]["target_modules"] = ["q_proj", "v_proj"]
    with pytest.raises(t6.P3T6Error, match="target_modules"):
        t6_exec.validate_owner_receipt(bad_targets, packet_sha="b" * 64)

    # Missing one ART critical source hash key.
    bad_hash = json.loads(json.dumps(good))
    hashes = dict(bad_hash["art_runtime_identity"]["critical_source_hashes"])
    hashes.pop("src/art/loss.py")
    bad_hash["art_runtime_identity"]["critical_source_hashes"] = hashes
    bad_hash["art_runtime_identity"]["source_hashes_sha256"] = hashes
    with pytest.raises(t6.P3T6Error, match="missing ART critical source hash"):
        t6_exec.validate_owner_receipt(bad_hash, packet_sha="b" * 64)

    # Wrong hash value.
    bad_val = json.loads(json.dumps(good))
    bad_val["art_runtime_identity"]["critical_source_hashes"]["src/art/loss.py"] = "0" * 64
    bad_val["art_runtime_identity"]["source_hashes_sha256"]["src/art/loss.py"] = "0" * 64
    with pytest.raises(t6.P3T6Error, match="ART critical source hash drift"):
        t6_exec.validate_owner_receipt(bad_val, packet_sha="b" * 64)

    # Receipt template includes full map.
    tmpl = t6_exec.build_owner_receipt_template(data_dir=DATA)
    crit = tmpl["art_runtime_identity"]["critical_source_hashes"]
    assert set(crit) == set(rt.ART_CRITICAL_SOURCE_HASHES)
    assert crit == dict(rt.ART_CRITICAL_SOURCE_HASHES)


def test_f_art_05_measured_tokenizer_identity_constant_pin() -> None:
    """F-ART-05: require_constants pins measured tokenizer aggregate to bfeb2cd7…"""
    measured_ok = {
        "c15": {
            "tree_sha256": rt.EXPECTED_C15_SERVED_TREE_SHA256,
            "tokenizer_identity_sha256": rt.EXPECTED_TOKENIZER_IDENTITY_SHA256,
            "tokenizer_chat_template_sha256": rt.EXPECTED_CHAT_TEMPLATE_SHA256,
        },
        "simulator": {
            "base_tree_sha256": rt.EXPECTED_SIMULATOR_BASE_TREE_SHA256,
            "lora_tree_sha256": rt.EXPECTED_SIMULATOR_LORA_TREE_SHA256,
        },
    }
    report = rt.verify_host_assets(measured=measured_ok, require_constants=True)
    assert report["status"] == "HOST_ASSETS_MATCH"

    measured_bad = json.loads(json.dumps(measured_ok))
    measured_bad["c15"]["tokenizer_identity_sha256"] = "0" * 64
    with pytest.raises(common.P3T8Error, match="tokenizer identity"):
        rt.verify_host_assets(measured=measured_bad, require_constants=True)

    assert (
        rt.EXPECTED_TOKENIZER_IDENTITY_SHA256
        == "bfeb2cd71b29cf06c381c988347a432f56bbae668d8bf8e2b58dec0f4345ae5f"
    )


def test_measure_c15_assets_tokenizer_aggregate_canonical_newline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Corrected C15 measurement must use canonical(+\\n) aggregate = bfeb2cd7…; tamper fails."""
    # Remote-measured intermediate digests (files unchanged); aggregate pin is
    # sha256_bytes(canonical({tree, tokenizer_digest, chat_template})).
    tree = rt.EXPECTED_C15_SERVED_TREE_SHA256
    chat = rt.EXPECTED_CHAT_TEMPLATE_SHA256
    digest = "d0918b21666734c3a4d6d976bfe7cb0354786320034c2d7dde3ef6510c30fb5d"
    expected = "bfeb2cd71b29cf06c381c988347a432f56bbae668d8bf8e2b58dec0f4345ae5f"
    assert rt.EXPECTED_TOKENIZER_IDENTITY_SHA256 == expected

    c15_root = tmp_path / "c15"
    c15_root.mkdir()
    (c15_root / "chat_template.jinja").write_text("placeholder", encoding="utf-8")

    def _fake_tree(root: Path) -> dict[str, Any]:
        return {"tree_sha256": tree, "path": str(root)}

    def _fake_tokenizer(root: Path) -> dict[str, Any]:
        return {
            "path": str(root),
            "digest_sha256": digest,
            "file_ledger": [
                {"path": "tokenizer_config.json", "sha256": "b" * 64},
                {"path": "tokenizer.json", "sha256": "c" * 64},
                {"path": "chat_template.jinja", "sha256": chat},
            ],
        }

    monkeypatch.setattr(
        "phase6.plan030_s1_hardval_eval_executor.checkpoint_tree_identity",
        _fake_tree,
    )
    monkeypatch.setattr(
        "phase6.plan030_s1_hardval_eval_executor.validate_tokenizer_identity",
        _fake_tokenizer,
    )

    measured = rt.measure_c15_assets(c15_path=c15_root)
    assert measured["tree_sha256"] == tree
    assert measured["tokenizer_chat_template_sha256"] == chat
    assert measured["tokenizer_digest_sha256"] == digest
    assert measured["tokenizer_identity_sha256"] == expected
    # Explicit: canonical trailing newline, not bare json.dumps.
    assert measured["tokenizer_identity_sha256"] == t6.sha256_bytes(
        t6.canonical(
            {
                "tree_sha256": tree,
                "tokenizer_digest_sha256": digest,
                "chat_template_sha256": chat,
            }
        )
    )
    bare = t6.sha256_bytes(
        json.dumps(
            {
                "tree_sha256": tree,
                "tokenizer_digest_sha256": digest,
                "chat_template_sha256": chat,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
    )
    assert bare == "b3cfa04dc02cb4c9bdb345534f80aef7f3a6df66b9ea371965c8feea641553ae"
    assert measured["tokenizer_identity_sha256"] != bare

    host = {
        "c15": measured,
        "simulator": {
            "base_tree_sha256": rt.EXPECTED_SIMULATOR_BASE_TREE_SHA256,
            "lora_tree_sha256": rt.EXPECTED_SIMULATOR_LORA_TREE_SHA256,
        },
    }
    assert rt.verify_host_assets(measured=host, require_constants=True)["status"] == "HOST_ASSETS_MATCH"

    # Any tamper of intermediate digest → aggregate drifts → fail closed.
    def _tampered_tokenizer(root: Path) -> dict[str, Any]:
        out = _fake_tokenizer(root)
        out["digest_sha256"] = "0" * 64
        return out

    monkeypatch.setattr(
        "phase6.plan030_s1_hardval_eval_executor.validate_tokenizer_identity",
        _tampered_tokenizer,
    )
    tampered = rt.measure_c15_assets(c15_path=c15_root)
    assert tampered["tokenizer_identity_sha256"] != expected
    host_bad = {
        "c15": tampered,
        "simulator": host["simulator"],
    }
    with pytest.raises(common.P3T8Error, match="tokenizer identity"):
        rt.verify_host_assets(measured=host_bad, require_constants=True)


def test_exactly_one_train_sft_call_receives_batch_size_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Owner pin: single train_sft invocation gets TrainSFTConfig(batch_size=2)."""
    calls: list[dict[str, Any]] = []

    class _TrainSFTConfig:
        def __init__(self, *, learning_rate: float, batch_size: int) -> None:
            self.learning_rate = learning_rate
            self.batch_size = batch_size

    class _InitArgs:
        def __init__(self, load_in_4bit: bool = True) -> None:
            self.load_in_4bit = load_in_4bit

    class _Internal:
        def __init__(self, **kwargs: Any) -> None:
            self.init_args = kwargs.get("init_args")
            self.chat_template = kwargs.get("chat_template")
            self.chat_template_path = kwargs.get("chat_template_path")
            if "load_in_4bit" in kwargs:
                self.load_in_4bit = kwargs["load_in_4bit"]

    class _LoRA:
        def __init__(
            self,
            rank: int,
            alpha: int,
            dropout: float,
            target_modules: list[str],
            bias: str = "all",
        ) -> None:
            self.rank = rank
            self.alpha = alpha
            self.dropout = dropout
            self.target_modules = target_modules
            self.bias = bias

    class _Dev:
        InitArgs = _InitArgs
        InternalModelConfig = _Internal
        LoRAConfig = _LoRA
        TrainSFTConfig = _TrainSFTConfig

    class _Art:
        dev = _Dev
        TrainSFTConfig = _TrainSFTConfig

        class TrainableModel:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs
                self.output_dir = str(tmp_path / "art_out")

            async def register(self, backend: Any) -> None:
                return None

            async def train_sft(self, trajectories: Any, config: Any) -> None:
                calls.append(
                    {
                        "n_traj": len(list(trajectories)),
                        "batch_size": getattr(config, "batch_size", None),
                        "learning_rate": getattr(config, "learning_rate", None),
                    }
                )

    class _LocalBackend:
        def __init__(self, path: str) -> None:
            self.path = path

    # Minimal C15-like tree with chat template.
    c15 = tmp_path / "c15"
    c15.mkdir()
    (c15 / "chat_template.jinja").write_text("{% raw %}x{% endraw %}", encoding="utf-8")

    art_out = tmp_path / "art_out"
    ckpt = art_out / "proj" / "models" / "C15-FWRP" / "checkpoints" / "0001"
    ckpt.mkdir(parents=True)
    (ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(art_ad, "_import_art", lambda: _Art)
    # LocalBackend import path: inject a fake module via sys.modules is heavy;
    # patch run path by providing art.local in import — intercept after import fails.
    import sys
    import types

    local_mod = types.ModuleType("art.local")
    local_mod.LocalBackend = _LocalBackend  # type: ignore[attr-defined]
    art_pkg = types.ModuleType("art")
    art_pkg.local = local_mod  # type: ignore[attr-defined]
    art_pkg.TrainableModel = _Art.TrainableModel  # type: ignore[attr-defined]
    art_pkg.TrainSFTConfig = _TrainSFTConfig  # type: ignore[attr-defined]
    art_pkg.dev = _Dev  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "art", art_pkg)
    monkeypatch.setitem(sys.modules, "art.local", local_mod)

    # find_latest expects files under model dir; place under expected candidates.
    model_dir = tmp_path / "run" / "art" / "plan030-p3-gpua" / "models" / "C15-FWRP"
    model_dir.mkdir(parents=True)
    latest = model_dir / "checkpoints" / "final"
    latest.mkdir(parents=True)
    (latest / "adapter_config.json").write_text("{}", encoding="utf-8")

    # materialize: return plain list of n items matching payloads
    monkeypatch.setattr(
        art_ad,
        "materialize_art_trajectories",
        lambda payloads: list(payloads),
    )
    monkeypatch.setattr(
        art_ad,
        "find_latest_art_checkpoint",
        lambda model_dir: latest,
    )

    examples = _minimal_examples(288)
    wall = common.WallClockGuard(hours_max=1.5, label="test")
    result = art_ad.run_art_native_train_sft(
        examples=examples,
        batch_size=2,
        run_root=tmp_path / "run",
        wall_clock=wall,
        base_model=str(c15),
        expected_row_count=288,
    )
    assert len(calls) == 1
    assert calls[0]["batch_size"] == 2
    assert calls[0]["learning_rate"] == 5e-6
    assert calls[0]["n_traj"] == 288
    assert result["train_sft_calls"] == 1
    assert result["batch_size"] == 2
    assert result["optimizer_steps"] == 144
    assert result["gradient_accumulation_steps"] == 1

    with pytest.raises(t6.P3T6Error, match="exact owner pin"):
        art_ad.run_art_native_train_sft(
            examples=examples,
            batch_size=16,
            run_root=tmp_path / "run2",
            wall_clock=common.WallClockGuard(hours_max=1.5, label="test2"),
            base_model=str(c15),
            expected_row_count=288,
        )
