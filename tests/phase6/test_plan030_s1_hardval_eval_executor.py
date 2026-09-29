"""CPU-only tests for the hardened Plan030 S1 executor; commands are stubbed."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import socket
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import phase6.plan030_s1_hardval_eval_executor as executor
import phase6.plan030_s1_hardval_eval_report as report
import pytest

COMMIT = "1" * 40
INTERPRETER_SHA = "d" * 64
SFT_CONTENT = "a" * 64


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(executor._canonical(value))


def _tokenizers() -> dict[str, dict[str, Any]]:
    return {
        name: {
            "path": path,
            "algorithm": executor.TOKENIZER_IDENTITY_ALGORITHM,
            "file_count": 1,
            "file_ledger": [{"path": "tokenizer_config.json", "sha256": digest}],
            "digest_sha256": digest,
        }
        for name, path, digest in (
            ("sft", executor.SFT_PATH, "1" * 64),
            ("c15", executor.C15_PATH, "2" * 64),
            ("simulator", executor.SIMULATOR_LORA, "3" * 64),
        )
    }


def _measure(path: Path) -> dict[str, Any]:
    value = str(path)
    records = {
        executor.SFT_PATH: (executor.SFT_TREE_SHA256, SFT_CONTENT, {}),
        executor.C15_PATH: (executor.C15_TREE_SHA256, "b" * 64, {}),
        str(executor.C15_ADAPTER_PATH): (
            executor.C15_ADAPTER_TREE_V1_SHA256,
            "c" * 64,
            {"adapter_model.safetensors": executor.C15_ADAPTER_MODEL_SHA256},
        ),
        executor.SIMULATOR_BASE: (executor.SIMULATOR_BASE_TREE_SHA256, "e" * 64, {}),
        executor.SIMULATOR_LORA: (executor.SIMULATOR_LORA_TREE_SHA256, "f" * 64, {}),
    }
    tree, content, files = records[value]
    return {
        "path": value,
        "tree_sha256": tree,
        "content_bag_sha256": content,
        "file_count": len(files) or 1,
        "file_digests": files,
    }


def _tokenizer_measure(path: Path) -> dict[str, Any]:
    return _tokenizers()[
        {executor.SFT_PATH: "sft", executor.C15_PATH: "c15", executor.SIMULATOR_LORA: "simulator"}[str(path)]
    ]


def _clean_git(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
    stdout = f"{COMMIT}\n" if argv[1:3] == ["rev-parse", "HEAD"] else ""
    return subprocess.CompletedProcess(argv, 0, stdout, "")


def _idle_gpus() -> dict[str, Any]:
    return {
        "status": "IDLE",
        "host": socket.gethostname(),
        "devices": [
            {"index": "0", "uuid": "GPU-0", "name": "RTX 4090"},
            {"index": "1", "uuid": "GPU-1", "name": "RTX 4090"},
        ],
        "active_compute_applications": [],
        "device_mapping": {"0": 0, "1": 1},
    }


def _gpu_runner(active: str = "") -> Any:
    def runner(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if argv == ["nvidia-smi", "-L"]:
            return subprocess.CompletedProcess(argv, 0, "GPU 0: RTX 4090\nGPU 1: RTX 4090\n", "")
        if "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free" in argv:
            text = "0, RTX 4090, GPU-0, 1, 0, 1\n1, RTX 4090, GPU-1, 1, 0, 1\n"
            return subprocess.CompletedProcess(argv, 0, text, "")
        return subprocess.CompletedProcess(argv, 0, active, "")

    return runner


def _receipt(contract: executor.HardValContract, packet_sha: str) -> dict[str, Any]:
    receipt = executor._receipt_expected(
        contract=contract,
        implementation_commit=COMMIT,
        packet_sha256=packet_sha,
        interpreter_sha256=INTERPRETER_SHA,
    )
    receipt["checkpoint_identities"] = {
        "sft": {
            "expected_tree_sha256": executor.SFT_TREE_SHA256,
            "content_digest_algorithm": executor.SFT_CONTENT_DIGEST_ALGORITHM,
            "content_digest_sha256": SFT_CONTENT,
        },
        "c15": {
            "served_merged_tree_sha256": executor.C15_TREE_SHA256,
            "formal_adapter_receipt_sha256": executor.C15_FORMAL_ADAPTER_RECEIPT_SHA256,
            "adapter_tree_v1_sha256": executor.C15_ADAPTER_TREE_V1_SHA256,
            "adapter_model_safetensors_sha256": executor.C15_ADAPTER_MODEL_SHA256,
            "merge_receipt_file_sha256": executor.C15_MERGE_RECEIPT_FILE_SHA256,
        },
    }
    receipt["serving_modes"] = {
        "sft": "MERGED_SFT_BASE_NO_AGENT_LORA",
        "c15": "ONE_TIME_OFFLINE_MERGED_FULL_BF16_NO_ENABLE_LORA",
    }
    receipt["tokenizer_identities"] = _tokenizers()
    return receipt


def _identity(
    contract: executor.HardValContract,
    root: Path,
    receipt: dict[str, Any],
    *,
    packet_sha256: str = "b" * 64,
    receipt_sha256: str = "c" * 64,
) -> dict[str, Any]:
    checkpoints = executor.validate_checkpoint_identities(
        sft_path=Path(executor.SFT_PATH),
        c15_path=Path(executor.C15_PATH),
        receipt=receipt,
        measure=_measure,
    )
    return executor.build_execution_identity(
        contract=contract,
        implementation_commit=COMMIT,
        packet_sha256=packet_sha256,
        receipt_sha256=receipt_sha256,
        receipt=receipt,
        checkpoints=checkpoints,
        gpu=_idle_gpus(),
        run_root=root,
        simulator={
            "simulator_base": _measure(Path(executor.SIMULATOR_BASE)),
            "simulator_lora": _measure(Path(executor.SIMULATOR_LORA)),
        },
        tokenizer_identities=_tokenizers(),
        interpreter_sha256=INTERPRETER_SHA,
    )


def _gate(identity: dict[str, Any], arm: str = "sft", shard: str = "0") -> dict[str, Any]:
    gate = {
        "schema_version": 1,
        "record_type": "plan030_s1_worker_pre_import_gate",
        "execution_identity_sha256": executor._identity_sha(identity),
        "implementation_commit": COMMIT,
        "owner_receipt": {"path": "/receipt", "sha256": identity["owner_receipt_sha256"]},
        "packet": {"path": "/packet", "sha256": identity["packet_sha256"]},
        "arm": arm,
        "shard": shard,
        "assigned_gpu": {"assigned_physical_gpu": shard, "assigned_gpu_uuid": f"GPU-{shard}"},
        "checkpoint_identities": identity["checkpoint_identities"],
        "c15_adapter_lineage": identity["c15_adapter_lineage"],
        "simulator_identities": identity["simulator_identities"],
        "tokenizer_identities": identity["tokenizer_identities"],
        "code_hashes": identity["code_hashes"],
        "external_provider_call_budget": 0,
        "external_provider_calls": 0,
        "provider_fallback": 0,
    }
    gate["worker_pre_import_gate_sha256"] = executor._sha(executor._canonical(gate))
    return gate


def _pair(contract: executor.HardValContract, identity: dict[str, Any]) -> dict[str, Any]:
    row = next(row for row in contract.schedule if row["checkpoint_arm"] == "sft")
    trajectory_module = importlib.import_module("agentic_gov.schemas.trajectory")
    sandbox_module = importlib.import_module("agentic_gov.schemas.sandbox")
    trajectory = trajectory_module.Trajectory(
        trajectory_id="cpu", task_id=row["task_id"], source="rl_rollout",
        turns=[trajectory_module.AssistantTurn(
            turn_index=0, content="done",
            action=trajectory_module.AssistantAction(action_type="Finish"),
        )],
    )
    result = SimpleNamespace(
        reward_breakdown=SimpleNamespace(
            diagnostics={"r_state": 1.0, "r_terminal": 1.0, "terminal_validity_reason": "matched"},
            r_complete=1.0, success_strict=True, hard_violation=False,
            hard_violation_detail=SimpleNamespace(
                hard_violation=False,
                model_dump=lambda *, mode: {"hard_violation": False},
            ),
        ),
        terminated_by="Finish", trajectory=trajectory,
        actual_final_state=sandbox_module.DbSnapshot(tables={}),
    )
    return executor._pair_from_result(
        row=row, source_task=contract.source_rows[str(row["task_id"])]["row"],
        identity=identity, arm="sft", worker_gate=_gate(identity), result=result,
    )


def _rehash(pair: dict[str, Any]) -> None:
    pair["detail_sha256"] = executor._sha(executor._canonical(pair["detail"]))
    pair["trajectory_sha256"] = executor._sha(executor._canonical(pair["trajectory"]))
    unsigned = dict(pair)
    unsigned.pop("pair_sha256", None)
    pair["pair_sha256"] = executor._sha(executor._canonical(unsigned))


def test_c15_merge_receipt_and_normalized_serving_tree_are_distinct() -> None:
    merge_receipt = executor._validate_c15_merge_receipt()
    assert merge_receipt["output"]["tree_sha256"] == executor.C15_MERGE_TREE_SHA256
    assert executor.C15_MERGE_TREE_SHA256 != executor.C15_TREE_SHA256

    contract = executor.load_contract()
    receipt = _receipt(contract, "b" * 64)
    identities = executor.validate_checkpoint_identities(
        sft_path=Path(executor.SFT_PATH),
        c15_path=Path(executor.C15_PATH),
        receipt=receipt,
        measure=_measure,
    )
    assert identities["c15"]["tree_sha256"] == executor.C15_TREE_SHA256


def test_unreliable_terminal_evidence_is_retained_as_failed_eval() -> None:
    contract = executor.load_contract()
    receipt = _receipt(contract, "b" * 64)
    identity = _identity(contract, Path("/run"), receipt)
    row = next(row for row in contract.schedule if row["checkpoint_arm"] == "sft")
    trajectory_module = importlib.import_module("agentic_gov.schemas.trajectory")
    sandbox_module = importlib.import_module("agentic_gov.schemas.sandbox")
    trajectory = trajectory_module.Trajectory(
        trajectory_id="cpu",
        task_id=row["task_id"],
        source="rl_rollout",
        turns=[
            trajectory_module.AssistantTurn(
                turn_index=0,
                content="done",
                action=trajectory_module.AssistantAction(
                    action_type="Call_API",
                    tool_name="verify_identity",
                    tool_args={"id_number": "ID_001"},
                ),
            )
        ],
    )
    result = SimpleNamespace(
        reward_breakdown=SimpleNamespace(
            diagnostics={
                "r_state": 1.0,
                "r_terminal": 0.0,
                "terminal_validity_reason": "unreliable_actual",
            },
            r_complete=0.0,
            success_strict=False,
            hard_violation=False,
            hard_violation_detail=SimpleNamespace(
                hard_violation=False,
                model_dump=lambda *, mode: {"hard_violation": False},
            ),
        ),
        terminated_by="max_turns",
        trajectory=trajectory,
        actual_final_state=sandbox_module.DbSnapshot(tables={}),
    )
    pair = executor._pair_from_result(
        row=row,
        source_task=contract.source_rows[str(row["task_id"])]["row"],
        identity=identity,
        arm="sft",
        worker_gate=_gate(identity),
        result=result,
    )
    detail = executor.validate_pair(pair, contract=contract, identity=identity, arm="sft")
    assert detail["strict_success"] is False
    assert detail["terminated_by"] == "max_turns"
    assert detail["final_structured_action_type"] == "Call_API"
    assert detail["observed_terminal"] is None
    assert detail["reward_components"]["terminal_validity_reason"] == "unreliable_actual"


def _detail_for_row(
    contract: executor.HardValContract,
    identity: dict[str, Any],
    row: dict[str, Any],
    *,
    shard: str,
) -> dict[str, Any]:
    gate = _gate(identity, str(row["checkpoint_arm"]), shard)
    source = contract.source_rows[str(row["task_id"])]["row"]
    metadata = source["metadata"]
    return {
        "schema_version": 1,
        "record_type": "plan030_s1_hardval_detail",
        "episode_id": row["episode_id"],
        "task_id": row["task_id"],
        "prepared_candidate_id": row["prepared_candidate_id"],
        "rollout_index": row["rollout_index"],
        "checkpoint_arm": row["checkpoint_arm"],
        "task_type": source["task_type"],
        "expected_terminal_action": row["expected_terminal_action"],
        "observed_terminal": row["expected_terminal_action"],
        "terminated_by": row["expected_terminal_action"],
        "final_structured_action_type": row["expected_terminal_action"],
        "trigger_family": row["trigger_family"],
        "family_bucket": row["family_bucket"],
        "validity": row["validity"],
        "family_id": metadata["family_id"],
        "cluster_id": metadata["family_id"],
        "strict_success": True,
        "hard_violation": False,
        "hard_violation_detail": {"hard_violation": False},
        "hard_violation_fields": {"hard_violation": False},
        "R_state": 1.0,
        "R_terminal": 1.0,
        "R_complete": 1.0,
        "reward_components": {
            "R_state": 1.0,
            "R_terminal": 1.0,
            "R_complete": 1.0,
            "terminal_validity_reason": "matched",
        },
        "transcript_reference": f"pairs/{row['episode_id']}.json#trajectory",
        "evidence_reference": f"pairs/{row['episode_id']}.json#detail",
        "external_provider_calls": 0,
        "provider_fallback": 0,
        "execution_identity_sha256": executor._identity_sha(identity),
        "worker_pre_import_gate": gate,
        "resume_binding": executor._resume_binding(
            identity, row, str(row["checkpoint_arm"]), gate
        ),
    }


def test_frozen_contract_and_immutable_tokenizer_validation(tmp_path: Path) -> None:
    contract = executor.load_contract()
    assert len(contract.schedule) == executor.EPISODE_COUNT == 2816
    root = tmp_path / "tokenizer"
    root.mkdir()
    (root / "tokenizer_config.json").write_text('{"extra_special_tokens":["x"]}', encoding="utf-8")
    with pytest.raises(executor.HardValExecutorError, match="requires normalization"):
        executor.validate_tokenizer_identity(root)
    (root / "tokenizer_config.json").write_text('{"chat_template":"inline"}', encoding="utf-8")
    (root / "chat_template.jinja").write_text("different", encoding="utf-8")
    with pytest.raises(executor.HardValExecutorError, match="chat_template"):
        executor.validate_tokenizer_identity(root)
    (root / "chat_template.jinja").unlink()
    (root / "linked-tokenizer.json").symlink_to(root / "tokenizer_config.json")
    with pytest.raises(executor.HardValExecutorError, match="symlinked"):
        executor.validate_tokenizer_identity(root)


def test_s1_backend_path_disables_runtime_tokenizer_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentic_gov.runtime import frozen_simulator_backend, vllm_backend

    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *_args, **_kwargs: SimpleNamespace()
    )
    vllm = ModuleType("vllm")
    vllm.LLM = lambda **_kwargs: SimpleNamespace()  # type: ignore[attr-defined]
    vllm.SamplingParams = lambda **_kwargs: SimpleNamespace()  # type: ignore[attr-defined]
    vllm_lora = ModuleType("vllm.lora")
    vllm_lora_request = ModuleType("vllm.lora.request")
    vllm_lora_request.LoRARequest = lambda *_args, **_kwargs: SimpleNamespace()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.lora", vllm_lora)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", vllm_lora_request)
    calls: list[str] = []
    monkeypatch.setattr(
        vllm_backend, "normalize_tokenizer_dir", lambda path: calls.append(str(path))
    )
    monkeypatch.setattr(
        frozen_simulator_backend,
        "normalize_tokenizer_dir",
        lambda path: calls.append(str(path)),
    )

    vllm_backend.VllmAgentBackend(
        model_name_or_path="/agent",
        normalize_tokenizer_metadata=False,
    )
    frozen_simulator_backend.FrozenSimulatorBackend(
        model_name_or_path="/simulator",
        normalize_tokenizer_metadata=False,
    )
    assert calls == []

    vllm_backend.VllmAgentBackend(model_name_or_path="/default-agent")
    frozen_simulator_backend.FrozenSimulatorBackend(model_name_or_path="/default-simulator")
    assert calls == ["/default-agent", "/default-simulator"]


def test_s1_factory_selects_nonmutating_backend_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, dict[str, Any]] = {}

    class FakeBackend:
        def __init__(self, *, role: str, **kwargs: Any) -> None:
            calls[role] = kwargs

    modules: dict[str, Any] = {
        "phase3.data.convert_stream1_to_llamafactory": SimpleNamespace(
            tools_string_for_task_type=lambda _task_type: "[]"
        ),
        "agentic_gov.task_types.housing_fund": SimpleNamespace(),
        "agentic_gov.reward.config": SimpleNamespace(
            frozen_v2_bundle_sha256=lambda: "a" * 64
        ),
        "agentic_gov.reward.schemas": SimpleNamespace(
            RewardConfig=lambda **kwargs: SimpleNamespace(**kwargs)
        ),
        "agentic_gov.reward.v3_config_binding": SimpleNamespace(
            V3_REWARD_FORMULA_VERSION="reward-v3",
            build_v3_config_binding=lambda *_args, **_kwargs: SimpleNamespace(
                config_sha256=executor.CONFIG_SHA256
            ),
        ),
        "agentic_gov.runtime.episode_runner": SimpleNamespace(
            MultiTurnEpisodeRunner=object
        ),
        "agentic_gov.runtime.frozen_simulator_backend": SimpleNamespace(
            FrozenSimulatorBackend=lambda **kwargs: FakeBackend(role="simulator", **kwargs),
            SimulatorGenerationConfig=lambda **kwargs: SimpleNamespace(**kwargs),
        ),
        "agentic_gov.runtime.reward_glue": SimpleNamespace(
            attach_reward_breakdown=lambda *_args, **_kwargs: None
        ),
        "agentic_gov.runtime.vllm_backend": SimpleNamespace(
            VllmAgentBackend=lambda **kwargs: FakeBackend(role="agent", **kwargs),
            VllmGenerationConfig=lambda **kwargs: SimpleNamespace(**kwargs),
        ),
        "agentic_gov.sandbox": SimpleNamespace(Sandbox=object),
        "agentic_gov.schemas.task": SimpleNamespace(CanonicalTask=object),
        "agentic_gov.task_types.registry": SimpleNamespace(TaskTypeRegistry=object),
        "agentic_gov.verifier.nli": SimpleNamespace(NliHit=object),
    }
    monkeypatch.setattr(executor.importlib, "import_module", lambda name: modules[name])

    _, close = asyncio.run(
        executor._real_executor_factory(
            {},
            agent_path=Path(executor.SFT_PATH),
            episode_concurrency=1,
        )
    )
    asyncio.run(close())
    assert calls["agent"]["normalize_tokenizer_metadata"] is False
    assert calls["simulator"]["normalize_tokenizer_metadata"] is False


def test_partition_is_exact_disjoint_whole_task_704_per_shard() -> None:
    contract = executor.load_contract()
    for arm in executor.ARMS:
        partition = executor.partition_for_arm(contract, arm)
        assert set(partition) == {"0", "1"}
        assert len(partition["0"]) == len(partition["1"]) == executor.WORKER_EPISODES
        assert set(partition["0"]).isdisjoint(partition["1"])
        arm_ids = {
            str(row["episode_id"])
            for row in contract.schedule
            if row["checkpoint_arm"] == arm
        }
        assert set(partition["0"]) | set(partition["1"]) == arm_ids
        for shard in ("0", "1"):
            by_task: dict[str, set[int]] = {}
            for episode_id in partition[shard]:
                row = contract.schedule_by_id[episode_id]
                by_task.setdefault(str(row["task_id"]), set()).add(int(row["rollout_index"]))
            assert len(by_task) == 88
            assert all(indices == set(range(8)) for indices in by_task.values())


def test_host_preflight_binds_receipt_interpreter_and_tokenizer_ledger(tmp_path: Path) -> None:
    contract = executor.load_contract()
    packet = tmp_path / "packet"
    packet.write_bytes(b"packet")
    receipt_path = tmp_path / "receipt.json"
    receipt = _receipt(contract, hashlib.sha256(packet.read_bytes()).hexdigest())
    _write(receipt_path, receipt)
    identity = executor.run_host_preflight(
        tmp_path / "run", sft_agent_path=Path(executor.SFT_PATH),
        c15_agent_path=Path(executor.C15_PATH), implementation_commit=COMMIT,
        owner_receipt_path=receipt_path, owner_receipt_sha256=executor._sha_file(receipt_path),
        packet_path=packet, packet_sha256=executor._sha_file(packet), interpreter_sha256=INTERPRETER_SHA,
        git_runner=_clean_git, gpu_inventory=_idle_gpus, measure=_measure,
        tokenizer_measure=_tokenizer_measure,
    )
    assert identity["fixed_interpreter_path"] == executor.FIXED_INTERPRETER_PATH
    assert identity["tokenizer_identities"] == _tokenizers()


@pytest.mark.parametrize("field", ["implementation_commit", "owner_receipt_sha256", "packet_sha256"])
def test_worker_gate_rejects_identity_input_drift_before_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    contract = executor.load_contract()
    receipt = _receipt(contract, "b" * 64)
    identity = _identity(contract, tmp_path / "run", receipt)
    identity_path = tmp_path / "identity.json"
    _write(identity_path, identity)
    receipt_path = tmp_path / "receipt.json"
    _write(receipt_path, receipt)
    packet = tmp_path / "packet"
    packet.write_bytes(b"packet")
    invoked = False

    async def factory(*_: Any, **__: Any) -> Any:
        nonlocal invoked
        invoked = True
        raise AssertionError("factory must not run")

    monkeypatch.setattr(executor, "_real_executor_factory", factory)
    values: dict[str, Any] = {
        "implementation_commit": COMMIT,
        "owner_receipt_sha256": "c" * 64,
        "packet_sha256": "b" * 64,
    }
    values[field] = "e" * (40 if field == "implementation_commit" else 64)
    with pytest.raises(executor.HardValExecutorError):
        executor.run_worker(
            arm="sft", agent_path=Path(executor.SFT_PATH), output_dir=tmp_path / "out",
            identity_path=identity_path, shard="0", assigned_gpu="0",
            owner_receipt_path=receipt_path, packet_path=packet, data_dir=executor.DEFAULT_DATA_DIR,
            git_runner=_clean_git, gpu_runner=_gpu_runner(), measure=_measure,
            tokenizer_measure=_tokenizer_measure, **values,
        )
    assert not invoked


def test_worker_gate_rejects_dirty_commit_before_any_runtime_import(tmp_path: Path) -> None:
    contract = executor.load_contract()
    packet = tmp_path / "packet"
    packet.write_bytes(b"packet")
    receipt = _receipt(contract, executor._sha_file(packet))
    receipt_path = tmp_path / "receipt.json"
    _write(receipt_path, receipt)
    identity = _identity(
        contract, tmp_path / "run", receipt,
        packet_sha256=executor._sha_file(packet), receipt_sha256=executor._sha_file(receipt_path),
    )

    def dirty_git(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        stdout = f"{COMMIT}\n" if argv[1:3] == ["rev-parse", "HEAD"] else "untracked\n"
        return subprocess.CompletedProcess(argv, 0, stdout, "")

    with pytest.raises(executor.HardValExecutorError, match="checkout is dirty"):
        executor.build_worker_pre_import_gate(
            contract=contract, identity=identity, arm="sft", shard="0", assigned_gpu="0",
            implementation_commit=COMMIT, owner_receipt_path=receipt_path,
            owner_receipt_sha256=executor._sha_file(receipt_path), packet_path=packet,
            packet_sha256=executor._sha_file(packet), git_runner=dirty_git,
            gpu_runner=_gpu_runner(), measure=_measure, tokenizer_measure=_tokenizer_measure,
        )


def test_worker_gate_remeasures_adapter_simulator_tokenizer_and_assigned_gpu(tmp_path: Path) -> None:
    contract = executor.load_contract()
    packet = tmp_path / "packet"
    packet.write_bytes(b"packet")
    receipt = _receipt(contract, executor._sha_file(packet))
    receipt_path = tmp_path / "receipt.json"
    _write(receipt_path, receipt)
    identity = _identity(
        contract, tmp_path / "run", receipt,
        packet_sha256=executor._sha_file(packet), receipt_sha256=executor._sha_file(receipt_path),
    )

    def changed(path: Path) -> dict[str, Any]:
        result = _measure(path)
        if str(path) in {str(executor.C15_ADAPTER_PATH), executor.SIMULATOR_LORA}:
            result["tree_sha256"] = "0" * 64
        return result

    for mutate in (changed,):
        with pytest.raises(executor.HardValExecutorError, match=r"identity drift|simulator|adapter"):
            executor.build_worker_pre_import_gate(
                contract=contract, identity=identity, arm="sft", shard="0", assigned_gpu="0",
                implementation_commit=COMMIT, owner_receipt_path=receipt_path,
                owner_receipt_sha256=executor._sha_file(receipt_path), packet_path=packet,
                packet_sha256=executor._sha_file(packet),
                git_runner=_clean_git, gpu_runner=_gpu_runner(), measure=mutate,
                tokenizer_measure=_tokenizer_measure,
            )
    def bad_tokens(path: Path) -> dict[str, Any]:
        return {**_tokenizer_measure(path), "digest_sha256": "0" * 64}

    with pytest.raises(executor.HardValExecutorError, match="tokenizer"):
        executor.build_worker_pre_import_gate(
            contract=contract, identity=identity, arm="sft", shard="0", assigned_gpu="0",
            implementation_commit=COMMIT, owner_receipt_path=receipt_path,
            owner_receipt_sha256=executor._sha_file(receipt_path), packet_path=packet,
                packet_sha256=executor._sha_file(packet),
            git_runner=_clean_git, gpu_runner=_gpu_runner(), measure=_measure,
            tokenizer_measure=bad_tokens,
        )
    # GPU-1 activity is allowed for concurrent sibling shard; GPU-0 is not.
    sibling = "GPU-1, 9, sibling, 1 MiB\n"
    gate = executor.build_worker_pre_import_gate(
        contract=contract, identity=identity, arm="sft", shard="0", assigned_gpu="0",
        implementation_commit=COMMIT, owner_receipt_path=receipt_path,
        owner_receipt_sha256=executor._sha_file(receipt_path), packet_path=packet,
                packet_sha256=executor._sha_file(packet),
        git_runner=_clean_git, gpu_runner=_gpu_runner(sibling), measure=_measure,
        tokenizer_measure=_tokenizer_measure,
    )
    assert gate["assigned_gpu"]["assigned_active_compute_applications"] == []
    assert set(gate["checkpoint_identities"]) == set(executor.ARMS)
    executor.validate_worker_pre_import_gate(gate, identity=identity, arm="sft")
    with pytest.raises(executor.HardValExecutorError, match="assigned GPU is not idle"):
        executor.build_worker_pre_import_gate(
            contract=contract, identity=identity, arm="sft", shard="0", assigned_gpu="0",
            implementation_commit=COMMIT, owner_receipt_path=receipt_path,
            owner_receipt_sha256=executor._sha_file(receipt_path), packet_path=packet,
                packet_sha256=executor._sha_file(packet),
            git_runner=_clean_git, gpu_runner=_gpu_runner("GPU-0, 9, busy, 1 MiB\n"),
            measure=_measure, tokenizer_measure=_tokenizer_measure,
        )


def test_pair_resume_and_merge_reject_missing_or_tampered_gate(tmp_path: Path) -> None:
    contract = executor.load_contract()
    identity = _identity(contract, tmp_path / "run", _receipt(contract, "b" * 64))
    pair = _pair(contract, identity)
    assert executor.validate_pair(pair, contract=contract, identity=identity, arm="sft")
    missing = json.loads(json.dumps(pair))
    del missing["detail"]["worker_pre_import_gate"]
    _rehash(missing)
    with pytest.raises(executor.HardValExecutorError, match="pre-import gate"):
        executor.validate_pair(missing, contract=contract, identity=identity, arm="sft")
    tampered = json.loads(json.dumps(pair))
    tampered["detail"]["worker_pre_import_gate"]["packet"]["sha256"] = "0" * 64
    _rehash(tampered)
    with pytest.raises(executor.HardValExecutorError, match="pre-import gate"):
        executor.validate_pair(tampered, contract=contract, identity=identity, arm="sft")
    episode_id = str(pair["detail"]["episode_id"])
    _write(tmp_path / "pairs" / f"{episode_id}.json", missing)
    with pytest.raises(executor.HardValExecutorError, match="pre-import gate"):
        executor.load_resumable_pairs(
            tmp_path, contract=contract, identity=identity, arm="sft", allowed_ids={episode_id}
        )


def test_pair_scientific_evidence_and_resume_shard_fail_closed(tmp_path: Path) -> None:
    contract = executor.load_contract()
    identity = _identity(contract, tmp_path / "run", _receipt(contract, "b" * 64))
    pair = _pair(contract, identity)
    episode_id = str(pair["detail"]["episode_id"])

    terminal_drift = json.loads(json.dumps(pair))
    terminal_drift["detail"]["observed_terminal"] = "Escalate"
    _rehash(terminal_drift)
    with pytest.raises(executor.HardValExecutorError, match="terminal"):
        executor.validate_pair(
            terminal_drift, contract=contract, identity=identity, arm="sft"
        )

    reward_drift = json.loads(json.dumps(pair))
    reward_drift["detail"]["R_complete"] = 0.5
    reward_drift["detail"]["reward_components"]["R_complete"] = 0.5
    _rehash(reward_drift)
    with pytest.raises(executor.HardValExecutorError, match="Reward-v3"):
        executor.validate_pair(
            reward_drift, contract=contract, identity=identity, arm="sft"
        )

    output = tmp_path / "resume"
    _write(output / "pairs" / f"wrong-{episode_id}.json", pair)
    with pytest.raises(executor.HardValExecutorError, match="wrongly named"):
        executor.load_resumable_pairs(
            output,
            contract=contract,
            identity=identity,
            arm="sft",
            allowed_ids={episode_id},
        )

    (output / "pairs" / f"wrong-{episode_id}.json").rename(
        output / "pairs" / f"{episode_id}.json"
    )
    with pytest.raises(executor.HardValExecutorError, match="outside worker shard"):
        executor.load_resumable_pairs(
            output,
            contract=contract,
            identity=identity,
            arm="sft",
            allowed_ids=set(),
        )


def test_live_report_accepts_schema2_worker_gate_and_rejects_gate_drift(
    tmp_path: Path,
) -> None:
    contract = executor.load_contract()
    root = tmp_path / "run"
    receipt = _receipt(contract, "b" * 64)
    identity = _identity(contract, root, receipt)
    identity_path = root / "execution_identity.json"
    _write(identity_path, identity)
    partitions = {
        arm: {
            episode_id: shard
            for shard, episode_ids in executor.partition_for_arm(contract, arm).items()
            for episode_id in episode_ids
        }
        for arm in executor.ARMS
    }
    details = {
        arm: [
            _detail_for_row(
                contract,
                identity,
                dict(row),
                shard=partitions[arm][str(row["episode_id"])],
            )
            for row in contract.schedule
            if row["checkpoint_arm"] == arm
        ]
        for arm in executor.ARMS
    }

    sft_rows, c15_rows = report.validate_live_detail_inputs(
        sft_detail=details["sft"],
        c15_detail=details["c15"],
        identity_path=identity_path,
    )
    assert len(sft_rows) == len(c15_rows) == executor.EPISODES_PER_ARM
    live_report = report.build_report_from_detail(
        sft_detail=sft_rows,
        c15_detail=c15_rows,
        k=8,
        n_bootstrap=10,
    )
    assert {
        bucket: block["n_tasks"] for bucket, block in live_report["buckets"].items()
    } == {"held_out": 38, "other": 102, "trained": 36}

    drifted = json.loads(json.dumps(details["sft"]))
    gate = drifted[0]["worker_pre_import_gate"]
    gate["packet"]["sha256"] = "0" * 64
    unsigned_gate = dict(gate)
    unsigned_gate.pop("worker_pre_import_gate_sha256")
    gate["worker_pre_import_gate_sha256"] = executor._sha(
        executor._canonical(unsigned_gate)
    )
    drifted[0]["resume_binding"]["worker_pre_import_gate_sha256"] = gate[
        "worker_pre_import_gate_sha256"
    ]
    with pytest.raises(report.HardValS1ReportError, match="worker gate packet drift"):
        report.validate_live_detail_inputs(
            sft_detail=drifted,
            c15_detail=details["c15"],
            identity_path=identity_path,
        )
